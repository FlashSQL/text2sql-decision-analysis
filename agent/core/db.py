#!/usr/bin/env python3
"""SQL execution behind a dataset-agnostic :class:`Executor` seam.

Every executor uses a FRESH connection per query and drains/guards so one bad
(multi-statement or runaway) prediction can never poison later scoring -- the
semantics established for the MySQL path in the original harness.  ``.execute``
returns ``(rows | None, err | None)``.
"""
from __future__ import annotations

import threading
from abc import ABC, abstractmethod

# The MySQL C extension can crash when several threads open their first connections at the same moment;
# connection setup is therefore serialized (queries still run concurrently).
_MYSQL_CONNECT_LOCK = threading.Lock()


def _mysql_connect(params):
    import mysql.connector

    with _MYSQL_CONNECT_LOCK:
        return mysql.connector.connect(**params)


def _read_only_query(sql: str) -> tuple[bool, str | None]:
    """Conservatively admit one SELECT/CTE and reject mutation/side effects."""
    import re
    import sqlparse
    from sqlparse import tokens as T

    statements = [s for s in sqlparse.parse(sql) if str(s).strip()]
    if len(statements) != 1:
        return False, f"read-only guard: expected one statement, got {len(statements)}"
    statement = statements[0]
    meaningful = [t for t in statement.flatten() if not t.is_whitespace and t.ttype not in T.Comment]
    if not meaningful:
        return False, "read-only guard: empty statement"
    first = meaningful[0].normalized.upper()
    if first not in {"SELECT", "WITH"}:
        return False, f"read-only guard: statement starts with {first!r}"
    for token in meaningful:
        word = token.normalized.upper()
        if token.ttype in T.Keyword.DDL:
            return False, f"read-only guard: DDL token {word!r}"
        if token.ttype in T.Keyword.DML and word != "SELECT":
            return False, f"read-only guard: DML token {word!r}"
    normalized = " ".join(t.normalized.upper() for t in meaningful if t.ttype not in T.Literal.String)
    if re.search(r"\bINTO\s+(?:OUTFILE|DUMPFILE)\b", normalized):
        return False, "read-only guard: file-writing SELECT"
    if re.search(r"\b(?:LOAD_FILE|SLEEP|BENCHMARK|GET_LOCK|RELEASE_LOCK)\s*\(", normalized):
        return False, "read-only guard: side-effecting or blocking function"
    return True, None


class Executor(ABC):
    """Abstract SQL executor for one database backend."""
    @abstractmethod
    def execute(self, sql: str) -> tuple[list | None, str | None]:
        """Run ``sql`` and return ``(rows, None)`` or ``(None, error_string)``."""
        raise NotImplementedError


class MySQLExecutor(Executor):
    """Fresh connection per query; drains extra result sets so one bad
    (multi-statement) prediction can never poison later scoring.  Caps SELECT
    execution at 120s so pathological correlated subqueries surface as an error
    instead of running for days.  (Copy semantics from the original harness.)"""

    def __init__(self, host: str = "127.0.0.1", user: str = "root", password: str = "", database: str = "dw"):
        self.params = dict(host=host, user=user, password=password, database=database)

    def execute(self, sql: str) -> tuple[list | None, str | None]:
        safe, reason = _read_only_query(sql)
        if not safe:
            return None, reason
        conn = _mysql_connect(self.params)
        try:
            cur = conn.cursor()
            cur.execute("SET SESSION MAX_EXECUTION_TIME=120000")
            conn.start_transaction(readonly=True)
            cur.execute(sql)
            rows = cur.fetchall()
            while cur.nextset():
                cur.fetchall()
            return rows, None
        except Exception as e:
            return None, str(e)[:200]
        finally:
            try:
                conn.rollback()
            except Exception:
                pass
            conn.close()

    def execute_capped(self, sql: str, max_rows: int) -> tuple[list | None, str | None]:
        """Execute a diagnostic query without transferring an unbounded result.

        Agent probes display only a small prefix. Fetch one extra row so the
        renderer can signal truncation, while leaving the uncapped ``execute``
        path unchanged for exact-result scoring.
        """
        safe, reason = _read_only_query(sql)
        if not safe:
            return None, reason
        conn = _mysql_connect(self.params)
        try:
            cur = conn.cursor()
            cur.execute("SET SESSION MAX_EXECUTION_TIME=120000")
            conn.start_transaction(readonly=True)
            cur.execute(sql)
            rows = cur.fetchmany(max(1, int(max_rows)) + 1)
            return rows, None
        except Exception as e:
            return None, str(e)[:200]
        finally:
            try:
                conn.rollback()
            except Exception:
                pass
            conn.close()


class SQLiteExecutor(Executor):
    """Fresh connection per query against a SQLite file, 120s cap via a
    ``threading.Timer`` that calls ``conn.interrupt()``.  Rows returned as
    tuples (mirrors the MySQL path)."""

    def __init__(self, db_path: str, timeout_s: float = 40.0):
        self.db_path = str(db_path)
        self.timeout_s = timeout_s

    def execute(self, sql: str) -> tuple[list | None, str | None]:
        import sqlite3
        import threading

        conn = sqlite3.connect(self.db_path)
        timer = threading.Timer(self.timeout_s, conn.interrupt)
        try:
            timer.start()
            cur = conn.cursor()
            cur.execute(sql)
            rows = [tuple(r) for r in cur.fetchall()]
            return rows, None
        except Exception as e:
            return None, str(e)[:200]
        finally:
            timer.cancel()
            conn.close()

    def execute_capped(self, sql: str, max_rows: int) -> tuple[list | None, str | None]:
        """Execute a diagnostic query without materializing an unbounded result.

        The MySQL counterpart of this method: fetch ``max_rows + 1`` rows, so
        the caller can tell "exactly this many" from "at least this many" while
        never pulling a whole table into memory for a PROBE that displays 20
        rows.  The uncapped ``execute`` is left alone for exact-result scoring.
        """
        import sqlite3
        import threading

        conn = sqlite3.connect(self.db_path)
        timer = threading.Timer(self.timeout_s, conn.interrupt)
        try:
            timer.start()
            cur = conn.cursor()
            cur.execute(sql)
            rows = [tuple(r) for r in cur.fetchmany(max(1, int(max_rows)) + 1)]
            return rows, None
        except Exception as e:
            return None, str(e)[:200]
        finally:
            timer.cancel()
            conn.close()
