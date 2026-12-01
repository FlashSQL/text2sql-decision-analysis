#!/usr/bin/env python3
"""Gated, cost-capped BigQuery execution backend for the refinement harness (Spider 2.0-Lite BigQuery checkpoints).

Nothing is sent to BigQuery unless BOTH hold:
  * the run was started with ``--bigquery on`` (``BQSettings.mode == "on"``), and
  * the environment variable ``REFINEMENT_ALLOW_BIGQUERY`` equals ``"1"``.
Otherwise ``make_executor`` raises ``SkipCheckpoint("bigquery_off")`` (mode off) or ``BigQueryRefused`` (mode on, gate env
missing).  Importing this module makes no network call and creates no client.

Reused by import:
  * ``core.bigquery_probe.CostGatedBigQueryProbeExecutor`` / ``BigQueryProbeBudget`` -- the executor of the agent runs and
    the scorer: table-scope allowlist check, dry run first (use_query_cache=False), per-query scan cap, live job with
    ``maximum_bytes_billed`` = cap and use_query_cache=True, ``job.result(timeout, max_results=max_rows+1)``.
  * ``core.bigquery_probe._client_from_config`` + ``core.local_config.bigquery_config`` -- credentials/project resolution
    (env GOOGLE_APPLICATION_CREDENTIALS, BIGQUERY_PROJECT / GOOGLE_CLOUD_PROJECT, else agent_env/bigquery_credential.json).
  * ``core.db._read_only_query`` (single SELECT/WITH; probe/full roles) and
    ``agent.ex.bigquery_read_only`` (scoring guard; ``score`` role).

Added here:
  * result cache keyed by the SQL sha (``dbcache/bq/<k[:2]>/<k>.json``): every live job fetches the full result
    (FETCH_ROWS + 1 rows) once, and every later request (any max_rows, any arm, probe or full or score) is served by slicing.
    Successful results and dry-run errors are cached; execution errors / timeouts / cost rejections are not.
  * byte ledger (``dbcache/bq/ledger.jsonl``, file-locked): a per-run budget (this process) and a hard cap over every
    statement ever recorded in the ledger.  Before each live statement the role cap (or what is left, if smaller) is
    reserved; after it the reservation is settled with the billed bytes.  When the remaining budget is under the
    10 MiB billing minimum the statement is refused without any request.  Budget refusals RAISE BigQueryBudgetExhausted
    (the run stops); they are never returned to the model as a database error.  Per-query cap rejections (a statement
    above the role cap) are returned as an error, as in the agent runs.
  * per-statement provenance (ledger line + ``last_meta`` + ``provenance`` list): role, item, sql sha, cache tier, dry-run
    estimate, processed/billed bytes, BigQuery cache hit, job id, duration, rejection reason.

Roles and per-query caps (defaults = the values of the agent runs):
  probe : repair-turn PROBE / EXECUTE / CHECK (ProbeTool asks max_rows=20)  -> 6 GB
  full  : system execution of Q0 / final SQL (review_loop.execute_full, 100,000 rows) -> 20 GB
  score : EX scoring (bigquery_score)                                           -> 20 GB, scoring guard and scope
When ``role`` is not given it is inferred from max_rows (>= 1,000 -> full, else probe).

Registry hook:
    import bigquery_backend
    bigquery_backend.configure(bigquery_backend.settings_from_args(args))   # after argparse; args from bigquery_backend.add_cli_args(ap)
    bigquery_backend.register(executor.<BACKEND_REGISTRY>)          # dict -> sets ["bigquery"]; or a register_backend(name, fn)
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import sys
import threading
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

HARNESS = Path(__file__).resolve().parent
REPO = HARNESS.parent
for _p in (str(HARNESS), str(REPO)):
    if _p not in sys.path:
        sys.path.append(_p)

GATE_ENV = "REFINEMENT_ALLOW_BIGQUERY"
EXECUTOR_VERSION = "refinement-bq-full-v1"
GB = 1_000_000_000
TIB = 1024**4
MIN_BILL_BYTES = 10 * 1024 * 1024  # on-demand minimum billed per query
PROBE_BYTES = 6 * GB  # agent/run.py BIGQUERY_PER_QUERY_BYTES
FULL_BYTES = 20 * GB  # agent/ex.py BQ_PER_QUERY_BYTES ("20 GB")
FETCH_ROWS = 100_000  # = ex.py BQ_MAX_ROWS = review_loop.FULL_ROW_CAP
TIMEOUT_S = 120.0  # timeout of the agent runs
DEFAULT_CACHE_DIR = HARNESS / "dbcache" / "bq"
TIMEOUT_RE = re.compile(r"timeout|timed out|deadline", re.I)


class BigQueryRefused(RuntimeError):
    """Raised instead of sending anything to BigQuery."""


class BigQueryHeld(BaseException):
    """--bq-dry-run-only: a billed (non-dry-run) job was about to be sent.  A BaseException on purpose: nothing between
    here and the top of the run may turn it into a database error or a skipped row."""


class BigQueryBudgetExhausted(BigQueryRefused):
    """The run budget or the hard cap would be passed.  Raised (never shown to the model as a DB error), so the run stops
    instead of continuing in an environment where statements fail for budget reasons."""


def _skip(reason):
    try:
        from executor import SkipCheckpoint
    except Exception:  # noqa: BLE001

        class SkipCheckpoint(Exception):  # noqa: N801  (fallback when executor is not importable)
            def __init__(self, r):
                super().__init__(r)
                self.reason = r

    return SkipCheckpoint(reason)


def _assert_inside(path) -> Path:
    p = Path(path).resolve()
    if p != HARNESS and HARNESS not in p.parents:
        raise ValueError(f"refusing to write outside {HARNESS}: {p}")
    return p


# ----------------------------------------------------------------------------- settings and gate


@dataclass
class BQSettings:
    """BigQuery settings: mode, byte budgets, timeout, cache folders and run ID."""
    mode: str = "off"  # "off" | "on"  (--bigquery)
    probe_bytes: int = PROBE_BYTES
    full_bytes: int = FULL_BYTES
    run_bytes: int = 0  # per-run (process) budget; 0 means "not set" -> refused when mode on
    hard_cap_bytes: int = 0  # over the whole ledger; 0 means "not set" -> refused when mode on
    timeout_s: float = TIMEOUT_S
    fetch_rows: int = FETCH_ROWS
    cache_dir: str = str(DEFAULT_CACHE_DIR)
    columns_dir: str = ""  # sidecar files with result column names; default <cache_dir>/columns
    dry_run_only: bool = False  # refuse every billed job (cached results and free dry runs still work)
    run_id: str = ""

    def __post_init__(self):
        if self.mode not in ("off", "on"):
            raise ValueError(f"--bigquery must be off|on, got {self.mode!r}")
        _assert_inside(self.cache_dir)
        if not self.columns_dir:
            self.columns_dir = str(Path(self.cache_dir) / "columns")
        _assert_inside(self.columns_dir)
        if not self.run_id:
            self.run_id = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]


def add_cli_args(ap: argparse.ArgumentParser) -> None:
    """Add the --bigquery and --bq-* options to an argument parser."""
    g = ap.add_argument_group("BigQuery (Spider2 BigQuery checkpoints)")
    g.add_argument(
        "--bigquery",
        choices=("off", "on"),
        default="off",
        help=f"on also needs env {GATE_ENV}=1; off skips BigQuery checkpoints",
    )
    g.add_argument("--bq-run-bytes", type=float, default=0, help="per-run byte budget (required when on)")
    g.add_argument(
        "--bq-hard-cap-bytes", type=float, default=0, help="hard cap over dbcache/bq/ledger.jsonl (required when on)"
    )
    g.add_argument("--bq-probe-bytes", type=float, default=PROBE_BYTES)
    g.add_argument("--bq-full-bytes", type=float, default=FULL_BYTES)
    g.add_argument("--bq-timeout", type=float, default=TIMEOUT_S)
    g.add_argument(
        "--bq-dry-run-only",
        action="store_true",
        help="never send a billed job: cached results and free dry runs only; a billed job aborts the run",
    )
    g.add_argument(
        "--bq-columns-dir", default="", help="where result column names are kept (default: dbcache/bq/columns)"
    )


def settings_from_args(a) -> BQSettings:
    """Build BQSettings from parsed command-line arguments."""
    return BQSettings(
        mode=a.bigquery,
        run_bytes=int(a.bq_run_bytes),
        hard_cap_bytes=int(a.bq_hard_cap_bytes),
        probe_bytes=int(a.bq_probe_bytes),
        full_bytes=int(a.bq_full_bytes),
        timeout_s=float(a.bq_timeout),
        columns_dir=str(Path(a.bq_columns_dir).resolve()) if getattr(a, "bq_columns_dir", "") else "",
        dry_run_only=bool(getattr(a, "bq_dry_run_only", False)),
    )


def gate_status(settings: BQSettings, environ=None) -> tuple[bool, str]:
    """Return (open, reason) saying whether BigQuery statements may be sent."""
    env = os.environ if environ is None else environ
    if settings.mode != "on":
        return False, "BigQuery is off (--bigquery off)"
    if env.get(GATE_ENV) != "1":
        return False, f"--bigquery on was given but env {GATE_ENV}=1 is not set; nothing is sent to BigQuery"
    if settings.run_bytes <= 0 or settings.hard_cap_bytes <= 0:
        return False, "--bq-run-bytes and --bq-hard-cap-bytes must both be set (> 0) before any BigQuery statement"
    if settings.run_bytes > settings.hard_cap_bytes:
        return False, "--bq-run-bytes is larger than --bq-hard-cap-bytes"
    return True, "open"


def assert_gate(settings: BQSettings, environ=None) -> None:
    """Raise BigQueryRefused unless the BigQuery gate is open."""
    ok, why = gate_status(settings, environ)
    if not ok:
        raise BigQueryRefused(f"BigQuery refused: {why}")


# ----------------------------------------------------------------------------- guard, scope, keys


def normalize_sql(sql: str) -> str:
    """Text actually sent and hashed: outer whitespace and trailing semicolons removed (review_loop.execute_full strips them too)."""
    s = (sql or "").strip()
    while s.endswith(";"):
        s = s[:-1].rstrip()
    return s


def strict_guard(sql):
    """Single SELECT/WITH statement (core.db._read_only_query, the probe guard of the agent and of the review loop)."""
    from core.db import _read_only_query

    return _read_only_query(sql)


def scoring_guard(sql):
    """agent/ex.bigquery_read_only (scripts ending in one query; the scoring rule)."""
    from agent.ex import bigquery_read_only

    return bigquery_read_only(sql)


_TABLE_RE = re.compile(r"\b(?:FROM|JOIN)\s+(`[^`]+`|[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*){2})", re.I)


def outside_scope(sql, prefixes):
    """Same regex and rule as CostGatedBigQueryProbeExecutor; checked before any cache lookup."""
    pre = tuple(p.rstrip(".") + "." for p in prefixes)
    if not pre:
        return ["<no allowlist>"]
    tables = [t.strip("`") for t in _TABLE_RE.findall(sql) if t.strip("`").count(".") >= 2]
    return [t for t in tables if not any(t.startswith(p) for p in pre)]


def sql_sha(sql: str) -> str:
    """Return the SHA-256 hex digest of a SQL string."""
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()


def cache_key(norm_sql: str, fetch_rows: int) -> str:
    """Return the result-cache key for a normalized SQL string and fetch row limit."""
    return hashlib.sha256(
        json.dumps(
            {"executor": EXECUTOR_VERSION, "sql_sha256": sql_sha(norm_sql), "fetch_rows": int(fetch_rows)},
            sort_keys=True,
        ).encode()
    ).hexdigest()


def to_csv_row(row):
    """Convert a result row to CSV cells in the Spider2 scoring representation."""
    from core.datasets.spider2_lite import _to_csv_cell  # the Spider2 EX representation

    return [_to_csv_cell(v) for v in row]


# ----------------------------------------------------------------------------- cache


class ResultCache:
    """On-disk JSON cache of query results, keyed by cache key."""
    def __init__(self, root):
        self.root = _assert_inside(root)

    def _path(self, key):
        return self.root / key[:2] / f"{key}.json"

    def get(self, key):
        p = self._path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            return None

    def put(self, key, doc):
        p = _assert_inside(self._path(key))
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(doc, default=str, ensure_ascii=False))
        tmp.replace(p)


# ----------------------------------------------------------------------------- byte ledger


class ByteLedger:
    """Append-only, file-locked ledger.  committed = billed of settled statements + reservations not yet settled."""

    def __init__(self, path, run_bytes, hard_cap_bytes, run_id):
        self.path = _assert_inside(path)
        self.lock_path = _assert_inside(Path(str(path) + ".lock"))
        self.run_bytes, self.hard_cap_bytes, self.run_id = int(run_bytes), int(hard_cap_bytes), run_id
        self.run_committed = 0
        self.tlock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def _locked(self):
        with self.tlock, open(self.lock_path, "a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def _read(self):
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]

    def total_committed(self):
        open_res, billed = {}, 0
        for e in self._read():
            if e["kind"] == "reserve":
                open_res[e["rid"]] = e["bytes"]
            elif e["kind"] == "settle":
                open_res.pop(e["rid"], None)
                billed += int(e.get("billed_bytes") or 0)
        return billed + sum(open_res.values())

    def _append(self, rec):
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    def reserve(self, want_bytes, meta):
        """-> (rid, granted_bytes) or (None, reason).  granted <= want; refused when under the billing minimum."""
        with self._locked():
            hard_left = self.hard_cap_bytes - self.total_committed()
            run_left = self.run_bytes - self.run_committed
            left = min(hard_left, run_left)
            if left < MIN_BILL_BYTES:
                which = "hard_cap" if hard_left <= run_left else "run_budget"
                return None, f"{which}_exhausted"
            grant = int(min(want_bytes, left))
            rid = uuid.uuid4().hex
            self.run_committed += grant
            self._append(
                {"kind": "reserve", "rid": rid, "bytes": grant, "run_id": self.run_id, "ts": time.time(), **meta}
            )
            return rid, grant

    def settle(self, rid, granted, billed, provenance):
        with self._locked():
            self.run_committed += int(billed or 0) - int(granted)
            self._append(
                {
                    "kind": "settle",
                    "rid": rid,
                    "billed_bytes": int(billed or 0),
                    "run_id": self.run_id,
                    "ts": time.time(),
                    **provenance,
                }
            )

    def note(self, provenance):
        """Statements that sent nothing billable (cache hits, guard/scope refusals) are logged too."""
        with self._locked():
            self._append({"kind": "note", "run_id": self.run_id, "ts": time.time(), **provenance})

    def summary(self):
        with self._locked():
            return {
                "run_id": self.run_id,
                "run_bytes": self.run_bytes,
                "hard_cap_bytes": self.hard_cap_bytes,
                "run_committed_bytes": self.run_committed,
                "ledger_committed_bytes": self.total_committed(),
            }


# ----------------------------------------------------------------------------- backend (one per process)


def _google_job_config(**kw):
    from google.cloud import bigquery

    return bigquery.QueryJobConfig(**kw)


def _inner_class():
    from core.bigquery_probe import CostGatedBigQueryProbeExecutor

    class _Inner(CostGatedBigQueryProbeExecutor):
        """The agent's BigQuery executor; only the job-config builder is swapped (fake clients, and a server-side job
        timeout)."""

        def __init__(self, *a, job_config_factory=None, **kw):
            super().__init__(*a, **kw)
            self._jcf = job_config_factory or _google_job_config

        def _job_config(self, **kw):  # instance method shadows the parent's staticmethod
            if not kw.get("dry_run") and self.timeout_s:
                kw.setdefault("job_timeout_ms", int(self.timeout_s * 1000))
            return self._jcf(**kw)

    return _Inner


def default_client_factory():
    """Credentials/project through core.local_config.bigquery_config (env var names only; nothing is printed)."""
    from core.local_config import bigquery_config
    from core.bigquery_probe import _client_from_config

    cfg = bigquery_config()
    if not cfg or not cfg.get("project"):
        raise BigQueryRefused(
            "BigQuery project/credentials are not configured "
            "(GOOGLE_APPLICATION_CREDENTIALS, BIGQUERY_PROJECT, or agent_env/bigquery_credential.json)"
        )
    return _client_from_config(cfg), cfg


class _SchemaRecorder:
    """Passes everything to the real client and remembers the query jobs, so the result column names can be read from
    the (free) dry-run job the agent's executor sends anyway."""

    def __init__(self, client, dry_run_only=False):
        self._client, self.jobs, self._dry_only = client, [], dry_run_only

    def __getattr__(self, name):
        return getattr(self._client, name)

    def query(self, *a, **kw):
        if self._dry_only and not getattr(kw.get("job_config"), "dry_run", False):
            raise BigQueryHeld("--bq-dry-run-only: refused to send a billed BigQuery job")
        job = self._client.query(*a, **kw)
        self.jobs.append(job)
        return job

    def columns(self):
        for job in self.jobs:
            names = _schema_names(job)
            if names:
                return names
        return None


def _schema_names(job):
    try:
        schema = getattr(job, "schema", None)
        names = [getattr(f, "name", None) for f in (schema or [])]
        return names if names and all(isinstance(n, str) for n in names) else None
    except Exception:  # noqa: BLE001
        return None


class BQBackend:
    """Shared client, cache, ledger and counters for one process."""

    def __init__(self, settings: BQSettings, client_factory=None, environ=None):
        self.settings = settings
        self.environ = environ
        self._client_factory = client_factory
        self._client = None
        self.cfg = {}
        self.cache = ResultCache(settings.cache_dir)
        self.ledger = ByteLedger(
            Path(settings.cache_dir) / "ledger.jsonl", settings.run_bytes, settings.hard_cap_bytes, settings.run_id
        )
        self.lock = threading.Lock()
        self.totals = Counter()
        self.columns_dir = _assert_inside(settings.columns_dir)

    # ---- result column names (display only).  A cached result without column names has them read once with a DRY
    # RUN (0 bytes, not a billed statement) and kept in a sidecar file, never by re-running.
    def _columns_path(self, key):
        return self.columns_dir / key[:2] / f"{key}.json"

    def columns_for(self, key, norm_sql, doc=None):
        if doc and "columns" in doc:  # written by this version: the names (or None) were read from the job
            return doc["columns"]
        p = self._columns_path(key)
        if p.exists():
            try:
                return json.loads(p.read_text())["columns"]
            except Exception:  # noqa: BLE001
                pass
        cols, how = None, "dry_run"
        try:
            client = self.client()
            factory = getattr(client, "job_config_factory", None) or _google_job_config
            job = client.query(norm_sql, job_config=factory(dry_run=True, use_query_cache=False))
            cols = _schema_names(job)
        except BigQueryRefused:
            raise
        except Exception as exc:  # noqa: BLE001 - display only: no names is not an execution error
            how = f"dry_run_failed:{type(exc).__name__}"
        with self.lock:
            self.totals["schema_dry_runs"] += 1
        self.put_columns(key, cols, how)  # also remembers "no names available", so the dry run is not repeated
        return cols

    def put_columns(self, key, cols, how):
        p = _assert_inside(self._columns_path(key))
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"columns": cols, "source": how, "at": time.time()}))
        tmp.replace(p)

    def client(self):
        assert_gate(self.settings, self.environ)  # checked again right before anything could be sent
        with self.lock:
            if self._client is None:
                if self._client_factory is not None:
                    self._client = self._client_factory()
                else:
                    self._client, self.cfg = default_client_factory()
            return self._client

    def role_cap(self, role):
        return self.settings.probe_bytes if role == "probe" else self.settings.full_bytes

    def run(self, sql, *, item, role, scope, guard):
        """-> result dict (status, rows, csv_rows, error, provenance).  Full result, cached by SQL sha."""
        t0 = time.monotonic()
        norm = normalize_sql(sql)
        prov = {
            "role": role,
            "item": item,
            "sql_sha256": sql_sha(norm),
            "status": None,
            "source": None,
            "estimated_bytes_processed": None,
            "actual_bytes_processed": 0,
            "actual_bytes_billed": 0,
            "bigquery_cache_hit": None,
            "job_id": None,
            "rejection_reason": None,
            "per_query_cap": self.role_cap(role),
        }

        columns_out = {}

        def done(status, source, rows=None, csv_rows=None, error=None, n_total=None, complete=None, **extra):
            prov.update(status=status, source=source, duration_ms=round((time.monotonic() - t0) * 1000, 3), **extra)
            with self.lock:
                self.totals[f"{source}:{status}"] += 1
                self.totals["billed_bytes"] += int(prov.get("actual_bytes_billed") or 0)
            return {
                "status": status,
                "rows": rows,
                "csv_rows": csv_rows,
                "error": error,
                "n_total": n_total,
                "complete": complete,
                "columns": columns_out.get("v"),
                "provenance": dict(prov),
            }

        ok, reason = guard(norm)
        if not ok:
            self.ledger.note(dict(prov, status="guard_rejected", rejection_reason="read_only_guard"))
            return done(
                "guard_rejected",
                "none",
                error=reason or "read-only guard rejected query",
                rejection_reason="read_only_guard",
            )
        out = outside_scope(norm, scope)
        if out:
            why = "missing_scope_allowlist" if out == ["<no allowlist>"] else "outside_table_scope"
            self.ledger.note(dict(prov, status="scope_rejected", rejection_reason=why))
            return done(
                "scope_rejected",
                "none",
                error="BigQuery statement references a table outside the frozen item scope",
                rejection_reason=why,
            )
        key = cache_key(norm, self.settings.fetch_rows)
        prov["cache_key"] = key
        hit = self.cache.get(key)
        if hit is not None:
            est = hit.get("estimated_bytes_processed")
            cap = self.role_cap(role)
            if hit["status"] == "ok" and est is not None and est > cap:
                # the cached result was admitted under a larger cap; this role would have been refused -> same refusal
                prov["estimated_bytes_processed"] = est
                self.ledger.note(
                    dict(prov, status="cost_rejected", rejection_reason="per_query_scan_limit", source="own_cache")
                )
                return done(
                    "cost_rejected",
                    "own_cache",
                    error=f"BigQuery statement rejected by per-query scan limit ({est} > {cap} bytes)",
                    rejection_reason="per_query_scan_limit",
                )
            prov["estimated_bytes_processed"] = est
            self.ledger.note(dict(prov, status=hit["status"], source="own_cache"))
            if hit["status"] == "ok":
                if role != "score":  # column names are for the model-visible preview only
                    columns_out["v"] = self.columns_for(key, norm, hit)
                return done(
                    "ok",
                    "own_cache",
                    rows=hit["rows"],
                    csv_rows=hit["csv_rows"],
                    n_total=hit["n_total"],
                    complete=hit["complete"],
                    first_executed_at=hit.get("executed_at"),
                )
            return done(hit["status"], "own_cache", error=hit.get("error"))
        # ---- live: gate, reserve, execute, settle
        client = self.client()
        cap = self.role_cap(role)
        rid, grant = self.ledger.reserve(cap, {"role": role, "item": item, "sql_sha256": prov["sql_sha256"]})
        if rid is None:
            self.ledger.note(dict(prov, status="budget_refused", rejection_reason=grant))
            done("budget_refused", "none", rejection_reason=grant)
            raise BigQueryBudgetExhausted(
                f"BigQuery refused: {grant}; stop the run (nothing was sent for this statement)"
            )
        from core.bigquery_probe import BigQueryProbeBudget

        budget = BigQueryProbeBudget(per_query_bytes=min(cap, grant), campaign_bytes=grant)
        recorder = _SchemaRecorder(client, self.settings.dry_run_only)
        inner = _inner_class()(
            {},
            budget,
            item,
            timeout_s=self.settings.timeout_s,
            client=recorder,
            allowed_table_prefixes=tuple(scope),
            job_config_factory=getattr(client, "job_config_factory", None),
        )
        rows, err, meta = None, None, {}
        try:
            rows, err = inner.execute_capped(norm, self.settings.fetch_rows)
            meta = dict(inner.last_meta or {})
        finally:
            billed = int(meta.get("actual_bytes_billed") or 0)
            prov.update(
                estimated_bytes_processed=meta.get("estimated_bytes_processed"),
                actual_bytes_processed=int(meta.get("actual_bytes_processed") or 0),
                actual_bytes_billed=billed,
                bigquery_cache_hit=meta.get("cache_hit"),
                job_id=meta.get("job_id"),
                latency_ms=meta.get("latency_ms"),
                failure_stage=meta.get("failure_stage"),
            )
            self.ledger.settle(rid, grant, billed, dict(prov, status=meta.get("status")))
        est = meta.get("estimated_bytes_processed")
        if err is not None:
            rr = meta.get("rejection_reason")
            if rr == "campaign_scan_limit" or (rr == "per_query_scan_limit" and est is not None and est <= cap):
                done("budget_refused", "live", rejection_reason="budget")
                raise BigQueryBudgetExhausted(
                    f"BigQuery refused: the statement's dry-run estimate ({est} bytes) exceeds what is "
                    "left of the run budget / hard cap; stop the run (only a free dry run was sent)"
                )
            if rr == "per_query_scan_limit":
                return done("cost_rejected", "live", error=err, rejection_reason=rr)
            if rr in ("outside_table_scope", "missing_scope_allowlist"):
                return done("scope_rejected", "live", error=err, rejection_reason=rr)
            stage = meta.get("failure_stage")
            status = (
                "dry_run_error"
                if stage == "dry_run"
                else ("timeout" if TIMEOUT_RE.search(str(err)) else "execution_error")
            )
            if status == "dry_run_error":  # deterministic and free: cache so a repeat sends nothing
                self.cache.put(key, {"status": status, "error": err, "sql": norm, "executed_at": time.time()})
            return done(status, "live", error=err)
        native = [tuple(r) for r in rows]
        csv_rows = [to_csv_row(r) for r in native]
        json_rows = json.loads(json.dumps([list(r) for r in native], default=str))
        complete = len(native) <= self.settings.fetch_rows
        columns_out["v"] = recorder.columns()
        doc = {
            "status": "ok",
            "sql": norm,
            "columns": columns_out["v"],
            "rows": json_rows,
            "csv_rows": csv_rows,
            "n_total": len(native),
            "complete": complete,
            "estimated_bytes_processed": est,
            "actual_bytes_billed": billed,
            "job_id": meta.get("job_id"),
            "executed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "fetch_rows": self.settings.fetch_rows,
        }
        self.cache.put(key, doc)
        return done("ok", "live", rows=json_rows, csv_rows=csv_rows, n_total=len(native), complete=complete)

    def summary(self):
        with self.lock:
            t = dict(self.totals)
        return {
            "settings": {k: v for k, v in asdict(self.settings).items()},
            "totals": t,
            "ledger": self.ledger.summary(),
        }


_STATE = {"settings": BQSettings(), "backend": None, "client_factory": None, "environ": None}


def configure(settings: BQSettings, client_factory=None, environ=None):
    """Set this process's BigQuery settings (call once, after argparse).  Tests pass a fake client_factory."""
    _STATE.update(settings=settings, backend=None, client_factory=client_factory, environ=environ)
    return settings


_BACKEND_LOCK = threading.Lock()


def backend() -> BQBackend:
    """Return the process-wide BigQuery backend, creating it on first use."""
    with _BACKEND_LOCK:  # one backend per process even when worker threads ask at once (the run budget lives in it)
        if _STATE["backend"] is None:
            _STATE["backend"] = BQBackend(_STATE["settings"], _STATE["client_factory"], _STATE["environ"])
        return _STATE["backend"]


# ----------------------------------------------------------------------------- harness-facing executor


class GatedBigQueryExecutor:
    """execute_capped(sql, max_rows) -> (rows | None, error | None), like the harness's other executors.

    Returns at most max_rows + 1 rows (so callers can mark truncation) sliced from the cached full result; never adds LIMIT.
    ``last_meta`` carries status, cached flag, n_total (full row count up to FETCH_ROWS+1), bytes and the provenance."""

    backend = "bigquery"

    def __init__(self, be: BQBackend, item, scope, stats=None, role=None, guard=None):
        self.be, self.item, self.scope = be, item, tuple(scope or ())
        self.stats = stats if stats is not None else Counter()
        self.role, self._guard = role, guard
        self.last_meta, self.provenance, self.last_columns = {}, [], None

    def execute(self, sql):
        return self.execute_capped(sql, 20)

    def _role(self, max_rows):
        return self.role or ("full" if int(max_rows) >= 1000 else "probe")

    def execute_capped(self, sql, max_rows):
        role = self._role(max_rows)
        guard = self._guard or (scoring_guard if role == "score" else strict_guard)
        self.stats["statements"] += 1
        res = self.be.run(sql, item=self.item, role=role, scope=self.scope, guard=guard)
        p = res["provenance"]
        self.provenance.append(p)
        self.last_columns = res.get("columns")
        cached = p["source"] == "own_cache"
        if cached:
            self.stats["cache_hit"] += 1
        elif p["source"] == "live":
            self.stats["timeout" if res["status"] == "timeout" else "executed"] += 1
        self.last_meta = {
            "backend": "bigquery",
            "status": {"ok": "executed"}.get(res["status"], res["status"]),
            "cached": cached,
            "n_total": res["n_total"],
            "rows_complete": res["complete"],
            "estimated_bytes_processed": p.get("estimated_bytes_processed"),
            "total_bytes_processed": p.get("actual_bytes_processed"),
            "actual_bytes_billed": p.get("actual_bytes_billed"),
            "cache_hit": p.get("bigquery_cache_hit"),
            "job_id": p.get("job_id"),
            "rejection_reason": p.get("rejection_reason"),
            "role": role,
            "provenance": p,
        }
        if res["rows"] is None:
            return None, res["error"]
        n = max(1, int(max_rows)) + 1
        return [tuple(r) for r in res["rows"][:n]], None


def make_executor(cp, resources, cfg, stats=None, role=None):
    """Same signature as executor.make_executor (plus role).  mode off -> SkipCheckpoint; gate closed -> BigQueryRefused."""
    settings = _STATE["settings"]
    mode = getattr(cfg, "bigquery", None) or settings.mode
    if mode != "on":
        raise _skip("bigquery_off")
    if settings.mode != "on":
        raise BigQueryRefused(
            "BigQuery refused: harness config says on but bigquery_backend.configure() was not given --bigquery on"
        )
    assert_gate(settings, _STATE["environ"])
    rec = resources[cp["dataset"]]["items"][cp["item"]]
    if rec.get("backend") != "bigquery":
        raise ValueError(f"{cp['item']}: not a BigQuery item")
    return GatedBigQueryExecutor(backend(), cp["item"], rec.get("allowed_table_prefixes") or (), stats, role)


def register(target):
    """Plug into the harness backend registry: a dict (sets target['bigquery']) or a callable register_backend(name, fn)."""
    if callable(target) and not isinstance(target, dict):
        target("bigquery", make_executor)
    else:
        target["bigquery"] = make_executor
    return make_executor
