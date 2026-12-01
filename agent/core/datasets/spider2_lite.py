#!/usr/bin/env python3
"""Spider2-lite dataset adapter (three execution backends).

Spider2-lite mixes three backends, routed per example by the ``instance_id``
prefix::

    local*  -> local SQLite file   (resource/databases/spider2-localdb/<db>.sqlite)
    bq* / ga*  -> Google BigQuery   (cloud; credentials via core.local_config)
    sf*     -> Snowflake            (cloud; credentials via core.local_config)

Two properties of the benchmark shape this adapter:

1. **Gold-SQL vs answer-only.**  Only some examples ship a gold SQL file
   (``evaluation_suite/gold/sql/<id>.sql``); the rest provide only a result set
   (``.../gold/exec_result/<id>[_x].csv``).  Every example has an answer set, so
   scoring is always possible, but ``oracle_schema`` only applies to gold-SQL
   items.  ``has_gold_sql(item)`` exposes the distinction.

2. **Gold rows come from the shipped answer CSV**, not from re-executing gold
   (cloud gold cannot be freely re-run).  ``gold_rows`` therefore parses the
   answer CSV for BOTH gold-SQL and answer-only items -- gold is scoring-only.

Cloud execution is credential-gated and fails gracefully with a clear
"credentials not configured" message; this module never calls a cloud API unless
credentials are present.  Schema/metadata is read from the checked-in
``resource/databases/<backend>/<db>/*.json`` catalog, so ``oracle_schema`` works
fully offline for every backend.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import re
from functools import cached_property
from pathlib import Path

from .. import local_config as config
from ..db import Executor, SQLiteExecutor
from .base import Dataset

# Table reference right after FROM/JOIN: a quoted/bracketed name (may contain
# spaces/dots) or a bare, possibly schema-qualified, identifier.  A qualified
# name is a dotted chain whose segments may EACH be quoted -- Snowflake gold
# writes ``"DB"."SCHEMA"."TABLE"``, so matching only the first quoted segment
# would pick up the database name instead of the table.  Unlike a
# terminator-anchored pattern, this also captures names butted against ")"
# (e.g. ``FROM t)`` at the end of a subquery).
_IDENT_SEG = r'(?:`[^`]+`|"[^"]+"|\[[^\]]+\]|[A-Za-z_][\w*-]*)'
_TBL_RE = re.compile(r"(?:\bFROM\b|\bJOIN\b)\s+" r"(" + _IDENT_SEG + r"(?:\." + _IDENT_SEG + r")*)", re.I)
# CTE definitions introduced by ``WITH name AS (`` or ``, name AS (`` (optionally
# RECURSIVE / with a column list).  These names are NOT base tables.
_CTE_RE = re.compile(
    r"(?:\bWITH\b|,)\s+(?:RECURSIVE\s+)?" r'(`[^`]+`|"[^"]+"|\[[^\]]+\]|[A-Za-z_]\w*)\s*(?:\([^)]*\))?\s+AS\s*\(', re.I
)
_COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)


def _strip_name(raw: str) -> str:
    """Quoted/bracketed -> bare; schema-qualified -> last part."""
    raw = raw.strip('`"[]')
    return raw.split(".")[-1].strip('`"[]')


# ============================================ official Spider2-lite scoring port
# Pure-Python port of evaluation_suite/evaluate.py's compare_pandas_table: the
# score is column-containment (every condition-restricted GOLD column must be
# matched, as a vector, by SOME predicted column) with numeric tolerance 1e-2,
# NaN normalized to 0, and per-column sorting when ignore_order.  Type inference
# mirrors pandas.read_csv per column so pred (round-tripped through CSV) and gold
# compare identically.  Verified byte-for-byte against the pandas reference on
# all 24 SQLite gold items (gold self-consistency: 0 disagreements).
_NAN = float("nan")


def _is_int(s: str) -> bool:
    try:
        int(s)
        return True
    except (ValueError, TypeError):
        return False


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


def _infer_column(strs: list[str]) -> list:
    """Per-column type inference matching pandas.read_csv ('' = missing cell)."""
    nonempty = [s for s in strs if s != ""]
    has_empty = len(nonempty) != len(strs)
    if nonempty and all(_is_int(s) for s in nonempty):
        if not has_empty:
            return [int(s) for s in strs]
        return [_NAN if s == "" else float(int(s)) for s in strs]
    if nonempty and all(_is_float(s) for s in nonempty):
        return [_NAN if s == "" else float(s) for s in strs]
    return [_NAN if s == "" else s for s in strs]


def _to_csv_cell(v) -> str:
    """Mimic pandas.to_csv rendering of one Python/sqlite value."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        if v == int(v) and abs(v) < 1e16:
            return str(int(v))
        return repr(v)
    return str(v)


def _rows_to_columns(rows: list) -> list[list]:
    """rows (native types) -> inferred typed columns (to_csv -> read_csv trip)."""
    if not rows:
        return []
    n = len(rows[0])
    return [_infer_column([_to_csv_cell(r[j]) for r in rows]) for j in range(n)]


def _csv_to_columns(path) -> list[list]:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return []
    n = len(rows[0])
    body = rows[1:]
    return [_infer_column([(r[j] if j < len(r) else "") for r in body]) for j in range(n)]


def _norm(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return 0
    return v


def _vectors_match(v1, v2, ignore_order=False, tol=1e-2) -> bool:
    v1 = [_norm(x) for x in v1]
    v2 = [_norm(x) for x in v2]
    if ignore_order:
        key = lambda x: (x is None, str(x), isinstance(x, (int, float)))
        v1 = sorted(v1, key=key)
        v2 = sorted(v2, key=key)
    if len(v1) != len(v2):
        return False
    for a, b in zip(v1, v2):
        an = isinstance(a, (int, float)) and not isinstance(a, bool)
        bn = isinstance(b, (int, float)) and not isinstance(b, bool)
        if an and bn:
            if not math.isclose(float(a), float(b), abs_tol=tol):
                return False
        elif a != b:
            return False
    return True


def _compare_columns(pred_cols, gold_cols, condition_cols=None, ignore_order=False) -> int:
    if condition_cols:
        if not isinstance(condition_cols, (list, tuple)):
            condition_cols = [condition_cols]
        sel = [gold_cols[i] for i in condition_cols]
    else:
        sel = gold_cols
    for gcol in sel:
        if not any(_vectors_match(gcol, pcol, ignore_order) for pcol in pred_cols):
            return 0
    return 1


def _compare_multi(pred_cols, multi_gold_cols, multi_condition_cols=None, ignore_order=False) -> int:
    if not multi_gold_cols:
        return 0
    mcc = multi_condition_cols
    if mcc in (None, [], [[]], [None]):
        mcc = [[] for _ in multi_gold_cols]
    elif len(multi_gold_cols) > 1 and not all(isinstance(s, list) for s in mcc):
        mcc = [mcc for _ in multi_gold_cols]
    for i, gcols in enumerate(multi_gold_cols):
        cc = mcc[i] if i < len(mcc) else []
        if _compare_columns(pred_cols, gcols, cc, ignore_order):
            return 1
    return 0


# ======================================================================= engines


class _UnconfiguredCloud(Executor):
    """Stand-in engine returned when a cloud backend has no credentials.  It
    never calls out; every ``execute`` returns a clear configuration error."""

    def __init__(self, backend: str, hint: str):
        self.backend = backend
        self.hint = hint

    def execute(self, sql: str):
        return None, (
            f"{self.backend} credentials not configured -- {self.hint}. "
            f"This harness never calls a cloud API without credentials."
        )


class BigQueryEngine(Executor):
    """Executor that runs SQL on BigQuery using the configured project and credentials."""
    def __init__(self, cfg: dict, timeout_s: float = 120.0):
        self.cfg = cfg
        self.timeout_s = timeout_s

    def execute(self, sql: str):
        try:
            from google.cloud import bigquery  # noqa: F401
        except Exception as e:
            return None, f"google-cloud-bigquery not installed: {e}"
        try:
            from google.cloud import bigquery

            kw = {}
            if self.cfg.get("project"):
                kw["project"] = self.cfg["project"]
            if self.cfg.get("credentials_path"):
                from google.oauth2 import service_account

                kw["credentials"] = service_account.Credentials.from_service_account_file(self.cfg["credentials_path"])
            client = bigquery.Client(**kw)
            job = client.query(sql)
            rows = [tuple(r.values()) for r in job.result(timeout=self.timeout_s)]
            return rows, None
        except Exception as e:
            return None, str(e)[:300]


# ------------------------------------------------ BigQuery AGENT-PROBE cost gate
# (additive; used only for agent probes on BigQuery items.)  Agent probes
# (structure fan-out, domain profiling, value grounding) route their live queries
# through ``context['executor'].execute``.  On BigQuery a single fan-out probe can
# scan an entire table, so this wrapper DRY-RUNS every probe first and refuses to
# run any whose estimate exceeds a per-probe cap, and stops all probing once a
# global scan budget is spent.  A refused probe returns ``(None, SKIP_marker)``:
# the probe machinery already maps a probe execution error to "no fact" (never a
# hard candidate error), so a skipped probe simply contributes no evidence.
#
# Candidate SQL execution is NOT gated here -- it goes through a separate executor
# object with its own 20 GB dry-run check.  This wrapper is exclusively the
# agent-probe seam.


def bq_dry_run_gb(cfg: dict, sql: str):
    """(estimated GB scanned, error) via a $0 dry-run job.  A dry-run failure is
    the query's own compile/name error surfaced for free -- return it as the
    error so the caller records no fact and spends nothing."""
    try:
        from google.cloud import bigquery

        kw = {}
        if cfg.get("project"):
            kw["project"] = cfg["project"]
        if cfg.get("credentials_path"):
            from google.oauth2 import service_account

            kw["credentials"] = service_account.Credentials.from_service_account_file(cfg["credentials_path"])
        client = bigquery.Client(**kw)
        job = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
        return (job.total_bytes_processed or 0) / 1e9, None
    except Exception as e:
        return None, str(e)[:300]


class SnowflakeEngine(Executor):
    """Executor that runs SQL on Snowflake, optionally with a default database and schema."""
    def __init__(self, cfg: dict, timeout_s: float = 120.0, database: str | None = None, schema: str | None = None):
        self.cfg = cfg
        self.timeout_s = timeout_s
        # Per-item name-resolution context.  Spider2 gold uses fully-qualified
        # ``"DB"."SCHEMA"."TABLE"`` names, so the connection ships without a
        # default database/schema; setting them here lets unqualified table
        # references (which the model may still emit) resolve against the right
        # database, mirroring the official per-question Snowflake harness.
        self.database = database
        self.schema = schema

    def execute(self, sql: str):
        try:
            import snowflake.connector  # noqa: F401
        except Exception as e:
            return None, f"snowflake-connector-python not installed: {e}"
        try:
            import snowflake.connector

            conn = snowflake.connector.connect(**self.cfg)
            try:
                cur = conn.cursor()
                cur.execute(f"ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = " f"{int(self.timeout_s)}")
                if self.database:
                    cur.execute(f'USE DATABASE "{self.database}"')
                    if self.schema:
                        cur.execute(f'USE SCHEMA "{self.database}"."{self.schema}"')
                cur.execute(sql)
                return [tuple(r) for r in cur.fetchall()], None
            finally:
                conn.close()
        except Exception as e:
            return None, str(e)[:300]


# ======================================================================= dataset


def backend_of(instance_id: str) -> str:
    """Return the backend (sqlite, snowflake, or bigquery) implied by a Spider2-Lite instance id prefix."""
    if instance_id.startswith("local"):
        return "sqlite"
    if instance_id.startswith("sf"):
        return "snowflake"
    return "bigquery"  # bq*, ga*


class Spider2LiteDataset(Dataset):
    """Spider2-Lite dataset loader; items span SQLite, BigQuery, and Snowflake backends."""
    name = "spider2_lite"
    # dialect is per-item; this default is only a fallback label.
    dialect = "SQLite"
    gold_sql_key = "SQL"

    # backend -> resource metadata subdir
    _META_SUBDIR = {"sqlite": "sqlite", "bigquery": "bigquery", "snowflake": "snowflake"}
    _DIALECT = {"sqlite": "SQLite", "bigquery": "BigQuery", "snowflake": "Snowflake"}

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else config.spider2_lite_root()
        self._eval_dir = self.root / "evaluation_suite" / "gold"

    # ---- loading ------------------------------------------------------------

    def _require(self, path: Path, what: str) -> Path:
        if not path.exists():
            raise FileNotFoundError(
                f"Spider2-lite {what} not found at {path}. Clone xlang-ai/Spider2 "
                f"into data/spider2/ (or set SPIDER2_LITE_ROOT). This harness never "
                f"downloads data."
            )
        return path

    @cached_property
    def _eval_meta(self) -> dict:
        p = self._eval_dir / "spider2lite_eval.jsonl"
        if not p.exists():
            return {}
        out = {}
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["instance_id"]] = r
        return out

    @cached_property
    def items(self) -> list[dict]:
        jl = self._require(self.root / "spider2-lite.jsonl", "spider2-lite.jsonl")
        gold_sql_dir = self._eval_dir / "sql"
        items = []
        for line in jl.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            iid = r["instance_id"]
            be = backend_of(iid)
            sql_path = gold_sql_dir / f"{iid}.sql"
            items.append(
                {
                    "id": iid,
                    "instance_id": iid,
                    "question": r["question"],
                    "external_knowledge": r.get("external_knowledge") or "",
                    "db": r["db"],
                    "backend": be,
                    "SQL": sql_path.read_text() if sql_path.exists() else None,
                }
            )
        return items

    # ---- accessors ----------------------------------------------------------

    def item_id(self, item: dict) -> str:
        return item["instance_id"]

    def dialect_for(self, item: dict) -> str:
        return self._DIALECT[item["backend"]]

    def extra_knowledge(self, item: dict) -> str:
        """Resolve the external_knowledge markdown reference to its file content
        (documents dir), else return the raw reference."""
        ref = item.get("external_knowledge") or ""
        if not ref:
            return ""
        p = self.root / "resource" / "documents" / ref
        if p.exists():
            try:
                return p.read_text()
            except Exception:
                return ref
        return ref

    def has_gold_sql(self, item: dict) -> bool:
        return bool(item.get("SQL"))

    # ---- execution ----------------------------------------------------------

    def sqlite_path(self, db: str) -> Path:
        return config.spider2_localdb_dir() / f"{db}.sqlite"

    def executor_for(self, item: dict) -> Executor:
        be = item["backend"]
        if be == "sqlite":
            p = self.sqlite_path(item["db"])
            if not p.exists():
                return _UnconfiguredCloud(
                    "local SQLite",
                    f"database file {p} missing; download the Spider2-lite local DB "
                    f"archive into {config.spider2_localdb_dir()}",
                )
            return SQLiteExecutor(str(p))
        if be == "bigquery":
            cfg = config.bigquery_config()
            if cfg is None:
                return _UnconfiguredCloud("BigQuery", "set GOOGLE_APPLICATION_CREDENTIALS and BIGQUERY_PROJECT")
            return BigQueryEngine(cfg)
        if be == "snowflake":
            cfg = config.snowflake_config()
            if cfg is None:
                return _UnconfiguredCloud("Snowflake", "set SNOWFLAKE_ACCOUNT / SNOWFLAKE_USER / SNOWFLAKE_PASSWORD")
            db, schema = self._snowflake_context(item)
            return SnowflakeEngine(cfg, database=db, schema=schema)
        return _UnconfiguredCloud(be, "unknown backend")

    def _snowflake_context(self, item: dict) -> tuple[str | None, str | None]:
        """(database, schema) to USE for this item.  Derived from the item's own
        gold tables' ``table_fullname`` (``DB.SCHEMA.TABLE``) in the checked-in
        metadata catalog; falls back to the ``db`` field with no schema."""
        db, schema = item.get("db"), None
        if item.get("SQL"):
            metas = self._load_table_metas(item)
            for t in self.gold_tables(item["SQL"]):
                m = metas.get(t.lower()) or metas.get(t.split(".")[-1].lower())
                if m:
                    fn = str(m.get("table_fullname") or "").split(".")
                    if len(fn) >= 3:
                        return fn[0], fn[1]
        return db, schema

    # ---- gold (answer set) --------------------------------------------------

    def _answer_csvs(self, iid: str) -> list[Path]:
        ed = self._eval_dir / "exec_result"
        exact = ed / f"{iid}.csv"
        if exact.exists():
            return [exact]
        return sorted(Path(p) for p in glob.glob(str(ed / f"{iid}_*.csv")))

    def gold_answer_sets(self, item: dict) -> list[list[tuple]]:
        """All acceptable answer sets (Spider2 ships _a/_b/_c variants) as lists
        of row tuples (header row dropped)."""
        sets = []
        for p in self._answer_csvs(self.item_id(item)):
            try:
                with open(p, newline="") as f:
                    rows = list(csv.reader(f))
                sets.append([tuple(r) for r in rows[1:]] if rows else [])
            except Exception:
                continue
        return sets

    def gold_rows(self, item: dict):
        """Primary answer set (the first CSV variant) as scoring gold.  Never
        executes gold SQL -- the shipped answer set IS the ground truth."""
        sets = self.gold_answer_sets(item)
        if not sets:
            return None, f"no answer CSV for {self.item_id(item)}"
        return sets[0], None

    def ex(self, pred_rows, gold_rows_) -> bool:
        # Kept for interface symmetry; prefer score() which honours multi-answer.
        return super().ex(pred_rows, gold_rows_)

    def score(self, pred_rows, item: dict) -> bool:
        """Official Spider2-lite EX: column-containment against ANY accepted
        answer set, honouring ``condition_cols`` and ``ignore_order`` from the
        eval metadata (``evaluation_suite/gold/spider2lite_eval.jsonl``).

        This is a pure-Python port of ``evaluate_utils.compare_pandas_table``:
        every condition-restricted GOLD column must be matched, as a (sorted,
        when ignore_order) vector with numeric tolerance 1e-2, by SOME predicted
        column.  Answer CSV cells and predicted rows are both put through
        pandas-``read_csv``-equivalent per-column type inference so a stringy CSV
        ``'5'`` compares equal to a SQLite integer ``5`` (the previous
        row-multiset check treated these as unequal and badly under-counted EX).
        """
        if pred_rows is None:
            return False
        iid = self.item_id(item)
        meta = self._eval_meta.get(iid, {})
        condition_cols = meta.get("condition_cols")
        ignore_order = meta.get("ignore_order", False)
        pred_cols = _rows_to_columns(pred_rows)
        gold_paths = self._answer_csvs(iid)
        multi_gold = [_csv_to_columns(p) for p in gold_paths]
        if len(multi_gold) == 1:
            return bool(_compare_columns(pred_cols, multi_gold[0], condition_cols, ignore_order))
        return bool(_compare_multi(pred_cols, multi_gold, condition_cols, ignore_order))

    # ---- oracle schema (offline, from checked-in resource catalog) ----------

    @staticmethod
    def _norm_db(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", name.lower())

    def _db_meta_dir(self, item: dict) -> Path:
        base = self.root / "resource" / "databases" / self._META_SUBDIR[item["backend"]]
        exact = base / item["db"]
        if exact.exists():
            return exact
        # The metadata catalog directory is sometimes cased/punctuated
        # differently from the ``db`` field (e.g. db ``Db-IMDB`` -> dir
        # ``DB_IMDB``; ``sqlite-sakila`` -> ``SQLITE_SAKILA``).  Fall back to a
        # punctuation/case-insensitive match among sibling directories.
        if base.exists():
            want = self._norm_db(item["db"])
            for d in base.iterdir():
                if d.is_dir() and self._norm_db(d.name) == want:
                    return d
        return exact

    def _load_table_metas(self, item: dict) -> dict[str, dict]:
        """table-name(lower) -> metadata dict, for both short and full names."""
        d = self._db_meta_dir(item)
        out = {}
        if not d.exists():
            return out
        # SQLite metadata sits flat under the db dir; BigQuery/Snowflake nest it
        # one level deeper (``<db>/<project.dataset>/<table>.json``).  Glob both.
        for p in glob.glob(str(d / "*.json")) + glob.glob(str(d / "*" / "*.json")):
            try:
                m = json.loads(Path(p).read_text())
            except Exception:
                continue
            for key in (m.get("table_name"), m.get("table_fullname")):
                if key:
                    # Some BigQuery catalog entries carry stray whitespace in the
                    # name (e.g. table_name ' accident_2016'); strip so lookups hit.
                    k = str(key).strip().lower()
                    out[k] = m
                    out[k.split(".")[-1].strip()] = m
        return out

    def gold_tables(self, sql: str) -> list[str]:
        """Base tables actually referenced by the gold SQL.

        Comments are stripped first; CTE names (``WITH x AS (...)``) are excluded
        because a CTE alias is not a base table."""
        sql = _COMMENT_RE.sub(" ", sql)
        ctes = {_strip_name(m.group(1)).lower() for m in _CTE_RE.finditer(sql)}
        seen, out = set(), []
        for m in _TBL_RE.finditer(sql):
            t = _strip_name(m.group(1))
            tl = t.lower()
            if tl in ctes or tl in seen:
                continue
            seen.add(tl)
            out.append(t)
        return out

    def _schema_block(self, m: dict, quote: bool = False, bq_qualify: bool = False) -> str:
        # Snowflake stores object names case-sensitively (Spider2's BigQuery-
        # migrated catalogs keep DB/SCHEMA/TABLE upper-case but COLUMNS lower-
        # case).  Rendering identifiers bare makes the model write unquoted refs
        # that Snowflake folds to UPPER-CASE, so lower-case columns fail with
        # ``invalid identifier``.  When ``quote`` is set, emit every identifier
        # double-quoted with its exact stored casing (and fully qualify the
        # table via ``table_fullname``) so the model reproduces the true names.
        if quote:
            full = m.get("table_fullname") or m.get("table_name") or ""
            name = ".".join(f'"{seg}"' for seg in str(full).split(".") if seg)
        elif bq_qualify:
            # BigQuery requires the fully-qualified ``project.dataset.table`` (a
            # bare table name is an invalid reference); the whole dotted path goes
            # inside ONE backtick pair (the project id contains hyphens).  Segments
            # are stripped because some catalog fullnames carry stray whitespace.
            full = m.get("table_fullname") or m.get("table_name") or ""
            segs = [s.strip() for s in str(full).split(".") if s.strip()]
            name = "`" + ".".join(segs) + "`"
        else:
            name = m.get("table_name") or m.get("table_fullname")
        cols = m.get("column_names") or []
        types = m.get("column_types") or []
        if quote:
            col_lines = ",\n".join(f'  "{c}" {t}' for c, t in zip(cols, types)) or "  -- (columns unknown)"
        else:
            col_lines = ",\n".join(f"  {c} {t}" for c, t in zip(cols, types)) or "  -- (columns unknown)"
        block = [f"CREATE TABLE {name} (\n{col_lines}\n);"]
        sample = m.get("sample_rows") or []
        if sample:
            keys = list(sample[0].keys()) if isinstance(sample[0], dict) else []
            head = ", ".join(keys)[:200]
            lines = []
            for r in sample[:3]:
                vals = [r.get(k) for k in keys] if keys else list(r.values() if isinstance(r, dict) else r)
                lines.append("  (" + ", ".join(repr(str(v)[:40]) for v in vals) + ")")
            block.append(f"-- {name} sample rows ({head}):\n" + "\n".join(lines))
        return "\n\n".join(block)

    def oracle_schema(self, item: dict) -> str:
        if not self.has_gold_sql(item):
            raise ValueError(
                f"{self.item_id(item)} is answer-only (no gold SQL); it has no "
                f"oracle schema. Guard with has_gold_sql()."
            )
        metas = self._load_table_metas(item)
        quote = item["backend"] == "snowflake"
        bq_qualify = item["backend"] == "bigquery"
        blocks = []
        for t in self.gold_tables(item["SQL"]):
            m = metas.get(t.lower()) or metas.get(t.split(".")[-1].lower())
            if m is None and t.endswith("*"):
                # BigQuery wildcard table (``events_*``, ``gsod*``): the daily
                # shards share one schema, so any matching shard's metadata works.
                prefix = t.rstrip("*").split(".")[-1].lower()
                if prefix:
                    for k in sorted(metas):
                        if k.startswith(prefix):
                            m = metas[k]
                            break
            if m:
                blocks.append(self._schema_block(m, quote=quote, bq_qualify=bq_qualify))
        return "\n\n".join(sorted(blocks))

    def formatted_schema(self, item: dict) -> str:
        """Beaver/BIRD-format schema string (``# Table:`` blocks) for the gold-
        referenced tables, so the frozen value/domain agents (which parse
        ``item['formatted_schema']``) have their schema input on Spider2 too.

        Table names are emitted BARE (last dotted segment) to match the agents'
        ``# Table: (\\w+)`` parser.  On the cloud backends a bare name is not an
        executable reference, so the value/domain probes that build ``FROM <name>``
        queries simply fail and contribute no fact -- the honest behaviour of a
        toolset built before cloud name-qualification.  The C4 structure probe is
        unaffected (it reads the candidate SQL's own qualified references)."""
        if not self.has_gold_sql(item):
            return f"[DB_ID] {item.get('db','')}\n# Schema"
        metas = self._load_table_metas(item)
        lines = [f"[DB_ID] {item.get('db','')}", "# Schema"]
        for t in self.gold_tables(item["SQL"]):
            m = metas.get(t.lower()) or metas.get(t.split(".")[-1].lower())
            if m is None and t.endswith("*"):
                prefix = t.rstrip("*").split(".")[-1].lower()
                if prefix:
                    for k in sorted(metas):
                        if k.startswith(prefix):
                            m = metas[k]
                            break
            if not m:
                continue
            bare = str(m.get("table_name") or t).strip().split(".")[-1].strip('`"[]')
            cols = m.get("column_names") or []
            types = m.get("column_types") or []
            lines.append(f"# Table: {bare}")
            lines.append("[")
            for c, ty in zip(cols, types):
                lines.append(f"({c}:{ty}),")
            lines.append("]")
        return "\n".join(lines)

    # ---- cache / materials paths -------------------------------------------

    @property
    def llm_cache_path(self) -> Path:
        return config.REPO_ROOT / "cache" / "run_lever_cache.json"

    @property
    def gold_cache_path(self) -> Path:
        return config.REPO_ROOT / "cache" / "spider2_gold.pkl"

    @property
    def materials_dir(self) -> Path:
        return config.REPO_ROOT / "materials" / "spider2_lite"
