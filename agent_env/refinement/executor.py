"""DB executors for the refinement harness, behind a small backend registry.

Executor interface (what the harness needs from a backend):
    execute_capped(sql, max_rows) -> (rows | None, error | None)     fetches at most max_rows + 1 rows; never edits the SQL
    last_columns                   -> list of column names of the last successful call (or None when unknown)
    last_meta                      -> dict (optional)
Registry:  register_backend(name, factory)  with  factory(cp, resources, cfg) -> executor.
``cp["backend"]`` selects the backend.  Built in:
  sqlite   BIRD, Spider2 local.  Read-only connection (mode=ro + query_only), 30 s cap, on-disk result cache under
           refinement/dbcache/.
  mysql    BEAVER.  cfg.mysql == "off" -> SkipCheckpoint("mysql_off"); "live" -> read-only local MySQL (read-only guard,
           read-only transaction, 30 s statement cap), same cache.
  bigquery NOT built in.  With cfg.bigquery == "off" (default) the checkpoint is skipped ("bigquery_off").  With "on" the
           runner calls the optional plug-in's documented hook (bigquery_backend.configure(...), bigquery_backend.register(
           register_backend)); if no backend is registered the checkpoint is skipped ("bigquery_backend_not_registered").
           This file never imports a BigQuery client.
An executor reports a failing statement as (None, error).  An exception RAISED by execute_capped is treated by the
runner as fatal for the run (for example a backend budget refusal): it is never shown to the model as a database error.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import re
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path

import settings as CFG

QUERY_SECONDS = 30
CACHE_MAX_ROWS = 20000
TIMEOUT_RE = re.compile(
    r"maximum statement execution time|execution was interrupted|interrupted|wall-clock budget", re.I
)
BACKENDS: dict = {}
_MYSQL_CONNECT_LOCK = threading.Lock()
PLUGIN_MODULES = {"bigquery": "bigquery_backend"}


class SkipCheckpoint(Exception):
    """Raised when a checkpoint cannot be run; carries the reason."""
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def register_backend(name, factory):
    """factory(cp, resources, cfg) -> executor (see module docstring).  Later registrations replace earlier ones."""
    BACKENDS[name] = factory


def _key(db_key, sql, max_rows):
    return hashlib.sha256(json.dumps([db_key, sql, max_rows, QUERY_SECONDS]).encode()).hexdigest()


class SQLiteReadOnly:
    """Read-only SQLite executor with a time limit and row cap."""
    backend = "sqlite"

    def __init__(self, path, timeout=QUERY_SECONDS):
        self.path, self.timeout = Path(path).resolve(), timeout
        self.last_meta, self.last_columns = {}, None

    def execute_capped(self, sql, max_rows):
        conn = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        conn.execute("PRAGMA query_only = ON")
        timer = threading.Timer(self.timeout, conn.interrupt)
        try:
            timer.start()
            cur = conn.execute(sql)
            self.last_columns = [d[0] for d in cur.description] if cur.description else []
            return [tuple(r) for r in cur.fetchmany(max_rows + 1)], None
        except Exception as exc:  # noqa: BLE001 - reported to the trace
            self.last_columns = None
            return None, str(exc)[:200]
        finally:
            timer.cancel()
            conn.close()


class LiveMySQL:
    """Read-only MySQL with a per-statement time cap; keeps the column names of the last result."""

    backend = "mysql"

    def __init__(self, seconds=QUERY_SECONDS):
        from core.datasets.beaver import DB_PARAMS

        self.params, self.seconds, self.last_meta, self.last_columns = dict(DB_PARAMS), seconds, {}, None

    def execute_capped(self, sql, max_rows):
        import mysql.connector
        from core.db import _read_only_query

        self.last_columns = None
        safe, reason = _read_only_query(sql)
        if not safe:
            return None, reason
        with (
            _MYSQL_CONNECT_LOCK
        ):  # mysql_real_connect in the C extension crashed (SIGSEGV) when threads connected at once
            conn = mysql.connector.connect(**self.params)
        try:
            cur = conn.cursor()
            cur.execute(f"SET SESSION MAX_EXECUTION_TIME={int(self.seconds * 1000)}")
            conn.start_transaction(readonly=True)
            cur.execute(sql)
            rows = cur.fetchmany(max(1, int(max_rows)) + 1)
            self.last_columns = list(cur.column_names or [])
            return rows, None
        except Exception as e:  # noqa: BLE001
            return None, str(e)[:200]
        finally:
            try:
                conn.rollback()
            except Exception:  # noqa: BLE001
                pass
            conn.close()


class CachedExecutor:
    """Disk cache by (db key, sql, max_rows) around an executor; keeps the column names with the rows."""

    def __init__(self, inner, db_key, cache_dir):
        self.inner, self.db_key = inner, db_key
        self.cache_dir = CFG.assert_inside(cache_dir)
        self.last_meta, self.last_columns = {}, None

    def execute_capped(self, sql, max_rows):
        h = _key(self.db_key, sql, max_rows)
        p = self.cache_dir / h[:2] / f"{h}.json"
        if p.exists():
            try:
                d = json.loads(p.read_text())
                self.last_meta = {
                    "status": "timeout" if d["timeout"] else ("error" if d["error"] else "ok"),
                    "cached": True,
                }
                self.last_columns = d.get("columns")
                return (None if d["rows"] is None else [tuple(r) for r in d["rows"]]), d["error"]
            except Exception:  # noqa: BLE001 - corrupt entry: recompute
                pass
        t0 = time.monotonic()
        rows, err = self.inner.execute_capped(sql, max_rows)
        dt = time.monotonic() - t0
        self.last_columns = getattr(self.inner, "last_columns", None)
        to = bool(err) and bool(TIMEOUT_RE.search(str(err)))
        self.last_meta = {
            "status": "timeout" if to else ("error" if err else "ok"),
            "cached": False,
            "secs": round(dt, 2),
        }
        if rows is None or len(rows) <= CACHE_MAX_ROWS:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = CFG.assert_inside(p.with_suffix(f".{threading.get_ident()}.tmp"))
            tmp.write_text(
                json.dumps(
                    {
                        "db": self.db_key,
                        "sql": sql,
                        "max_rows": max_rows,
                        "timeout": to,
                        "error": err,
                        "columns": self.last_columns,
                        "rows": None if rows is None else [list(r) for r in rows],
                        "query_seconds": QUERY_SECONDS,
                    },
                    default=str,
                )
            )
            tmp.replace(p)
        return rows, err


class Counting:
    """Counts the statements one episode sends to its backend and forwards everything else."""

    def __init__(self, inner, stats: Counter):
        self.inner, self.stats = inner, stats

    @property
    def last_columns(self):
        return getattr(self.inner, "last_columns", None)

    @property
    def last_meta(self):
        return getattr(self.inner, "last_meta", {}) or {}

    def execute_capped(self, sql, max_rows):
        self.stats["statements"] += 1
        rows, err = self.inner.execute_capped(sql, max_rows)
        self.stats["cache_hit" if self.last_meta.get("cached") else "executed"] += 1
        return rows, err


def _sqlite_factory(cp, resources, cfg):
    from inputs import sqlite_path

    path = sqlite_path(cp["dataset"], resources[cp["dataset"]]["items"][cp["item"]])
    if not path.exists():
        raise SkipCheckpoint(f"sqlite_missing:{path.name}")
    return CachedExecutor(SQLiteReadOnly(path), "sqlite:" + str(path), cfg.db_cache_dir)


def _mysql_factory(cp, resources, cfg):
    if cfg.mysql == "off":
        raise SkipCheckpoint("mysql_off")
    return CachedExecutor(LiveMySQL(QUERY_SECONDS), "mysql:dw", cfg.db_cache_dir)


register_backend("sqlite", _sqlite_factory)
register_backend("mysql", _mysql_factory)


def backend_available(backend, cfg):
    """-> (ok, skip_reason).  Loads the optional plug-in for a backend that is switched on but not registered yet."""
    if backend == "bigquery" and cfg.bigquery == "off":
        return False, "bigquery_off"
    if backend not in BACKENDS and backend in PLUGIN_MODULES:
        try:
            importlib.import_module(PLUGIN_MODULES[backend])
        except ImportError:
            pass
    if backend not in BACKENDS:
        return False, f"{backend}_backend_not_registered"
    return True, None


def make_executor(cp, resources, cfg, stats: Counter, role=None):
    """Executor for one checkpoint, or SkipCheckpoint.  ``stats`` collects the statement counts of the caller.
    ``role`` ("full" = system execution of Q0 / final SQL, "probe" = repair-turn PROBE / EXECUTE / CHECK) is passed to
    factories that take a ``role`` argument (a backend with per-role byte caps needs it: the preview fetches up to
    count_cap + 1 rows for probes too, so the role cannot be inferred from max_rows)."""
    ok, why = backend_available(cp["backend"], cfg)
    if not ok:
        raise SkipCheckpoint(why)
    factory = BACKENDS[cp["backend"]]
    try:
        takes_role = "role" in inspect.signature(factory).parameters
    except (TypeError, ValueError):
        takes_role = False
    inner = factory(cp, resources, cfg, role=role) if takes_role else factory(cp, resources, cfg)
    return Counting(inner, stats)
