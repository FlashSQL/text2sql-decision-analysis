"""Execution accuracy (EX) of one SQL query against the gold result, with the rule the paper used per benchmark.

  BIRD     gold = the reference SQL of dev.json run on the SQLite database; EX = same SET of result rows
           (BIRD's official rule, core.scoring.bird_official_set_ex).
  BEAVER   gold = the reference SQL of dev_dw.json (field ``sql``) run on the MySQL ``dw`` database;
           EX = same multiset of result rows (core.scoring.multiset_ex).
  Spider 2.0-Lite
           no reference SQL is run; the prediction's full result is compared with the shipped answer CSVs by
           Spider 2.0-Lite's column-containment rule (ex_official). For BigQuery questions the paper also
           compared with re-executed reference results (ex_refrozen, only with a refrozen-results file); EX is
           ex_official OR ex_refrozen.

Every scorer has ``score(item, sql) -> (ex, status)``: ex is None when the gold result is unavailable
(status "reference_error"); a missing, failing or refused prediction scores False. Read-only throughout.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path

TIMEOUT_S = 120.0
BQ_PER_QUERY_BYTES = 20_000_000_000
BQ_CAMPAIGN_BYTES = 2_000_000_000_000
BQ_MAX_ROWS = 100_000


def execute_sqlite(db_path, sql, timeout_seconds=TIMEOUT_S):
    """Execute one guarded SELECT fully on a read-only SQLite connection; return (rows, error)."""
    from core.db import _read_only_query

    try:
        safe, reason = _read_only_query(sql)
    except Exception as exc:
        return None, f"read-only guard parse error: {type(exc).__name__}: {str(exc)[:160]}"
    if not safe:
        return None, reason or "read-only guard rejected query"
    path = Path(db_path).resolve()
    conn = timer = None
    timed_out = threading.Event()
    try:
        conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        conn.execute("PRAGMA query_only=ON")

        def interrupt():
            timed_out.set()
            try:
                conn.interrupt()
            except sqlite3.Error:
                pass

        timer = threading.Timer(timeout_seconds, interrupt)
        timer.daemon = True
        timer.start()
        rows = [tuple(row) for row in conn.execute(sql).fetchall()]
        if timed_out.is_set():
            return None, f"deadline exceeded ({timeout_seconds:g}s)"
        return rows, None
    except Exception as exc:
        if timed_out.is_set():
            return None, f"deadline exceeded ({timeout_seconds:g}s)"
        return None, f"{type(exc).__name__}: {str(exc)[:240]}"
    finally:
        if timer is not None:
            timer.cancel()
        if conn is not None:
            conn.close()


class _GoldCache:
    """Per-process gold results, computed once per question."""

    def __init__(self, compute):
        self.compute, self.rows, self.lock = compute, {}, threading.Lock()
        self.locks = {}

    def get(self, item):
        with self.lock:
            lock = self.locks.setdefault(item, threading.Lock())
        with lock:
            if item not in self.rows:
                self.rows[item] = self.compute(item)
            return self.rows[item]


def _has_sql(sql):
    return isinstance(sql, str) and bool(sql.strip())


class BirdEX:
    """BIRD: set-of-rows equality against the reference SQL's result on the same SQLite file."""

    def __init__(self, root=None):
        from core import local_config as LC

        self.root = Path(root) if root else LC.bird_root()
        dev = self.root / "dev.json"
        if not dev.is_file():
            raise FileNotFoundError(f"BIRD dev.json not found at {dev} (set BIRD_ROOT)")
        self.dev = json.loads(dev.read_text(encoding="utf-8"))
        self.gold = _GoldCache(lambda item: execute_sqlite(self.db(item), self.dev[int(item.split(":")[1])]["SQL"]))

    def db(self, item):
        db_id = self.dev[int(item.split(":")[1])]["db_id"]
        return self.root / "dev_databases" / db_id / f"{db_id}.sqlite"

    def score(self, item, sql):
        from core.scoring import bird_official_set_ex

        gold, gold_err = self.gold.get(item)
        if gold_err is not None:
            return None, "reference_error"
        rows, err = execute_sqlite(self.db(item), sql) if _has_sql(sql) else (None, "no_sql")
        return bool(bird_official_set_ex(rows, gold)), "ok" if err is None else ("no_sql" if not _has_sql(sql) else "prediction_error")


class BeaverEX:
    """BEAVER: multiset-of-rows equality against the reference SQL's result on MySQL ``dw`` (120 s cap)."""

    def __init__(self, dev_file=None):
        from core import local_config as LC

        path = Path(dev_file) if dev_file else LC.beaver_dev_file()
        if not path.is_file():
            raise FileNotFoundError(f"BEAVER dev_dw.json not found at {path} (set BEAVER_DEV_FILE)")
        self.reference = [row["sql"] for row in json.loads(path.read_text(encoding="utf-8"))]
        self.gold = _GoldCache(lambda item: self._execute(self.reference[int(item.split(":")[1])]))

    @staticmethod
    def _execute(sql):
        from core.datasets.beaver import DB_PARAMS
        from core.db import MySQLExecutor

        rows, err = MySQLExecutor(**DB_PARAMS).execute(sql)
        return ([tuple(r) for r in rows] if err is None else None), err

    def score(self, item, sql):
        from core.scoring import multiset_ex

        gold, gold_err = self.gold.get(item)
        if gold_err is not None:
            return None, "reference_error"
        rows, err = self._execute(sql) if _has_sql(sql) else (None, "no_sql")
        try:
            ex = bool(multiset_ex(rows, gold))
        except TypeError:
            return False, "comparison_error"
        return ex, "ok" if err is None else ("no_sql" if not _has_sql(sql) else "prediction_error")


def bigquery_read_only(sql):
    """Admit a BigQuery query or a read-only script ending in one query: leading DECLARE, SET and CREATE TEMP
    FUNCTION statements are allowed (the forms Spider 2.0-Lite reference SQL uses); every other statement and the
    final statement must be a single SELECT/WITH query."""
    import sqlparse
    from sqlparse import tokens as T

    statements = [s for s in sqlparse.parse(sql) if s.token_first(skip_cm=True, skip_ws=True)]
    if not statements:
        return False, "read-only guard: empty statement"
    for index, statement in enumerate(statements):
        meaningful = [t for t in statement.flatten() if not t.is_whitespace and t.ttype not in T.Comment]
        first = meaningful[0].normalized.upper()
        text = " ".join(t.normalized.upper() for t in meaningful if t.ttype not in T.Literal.String)
        last = index == len(statements) - 1
        if first in {"SELECT", "WITH"}:
            for token in meaningful:
                word = token.normalized.upper()
                if token.ttype in T.Keyword.DDL:
                    return False, f"read-only guard: DDL token {word!r}"
                if token.ttype in T.Keyword.DML and word != "SELECT":
                    return False, f"read-only guard: DML token {word!r}"
            continue
        if last:
            return False, f"read-only guard: final statement starts with {first!r}"
        if first in {"DECLARE", "SET"}:
            if re.search(r"\b(?:INSERT|UPDATE|DELETE|MERGE|DROP|ALTER|TRUNCATE|EXPORT|CALL|EXECUTE)\b", text):
                return False, "read-only guard: side-effecting script statement"
            continue
        if re.match(r"^(?:CREATE\s+(?:TEMP|TEMPORARY)\s+FUNCTION)\b", text, re.I):
            continue
        return False, f"read-only guard: script statement starts with {first!r}"
    return True, None


def scoring_table_scope(question, reference_sql):
    """The question's allowed_table_prefixes plus the project.dataset prefixes the reference SQL reads."""
    prefixes = list(question.get("allowed_table_prefixes") or [])
    if reference_sql:
        for token in re.findall(
            r"\b(?:FROM|JOIN)\s+(`[^`]+`|[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*){2})", reference_sql, flags=re.I
        ):
            name = token.strip("`")
            if name.count(".") >= 2:
                prefix = ".".join(name.split(".")[:2])
                if prefix not in prefixes:
                    prefixes.append(prefix)
    return tuple(prefixes)


class BigQueryRunner:
    """Run predictions on BigQuery through the cost-gated probe executor (dry run first, per-query and total scan
    caps, table scope), full result up to BQ_MAX_ROWS + 1 rows, cells as Spider 2.0-Lite CSV strings."""

    def __init__(self, cfg, per_query_bytes=BQ_PER_QUERY_BYTES, campaign_bytes=BQ_CAMPAIGN_BYTES):
        from core.bigquery_probe import BigQueryProbeBudget, _client_from_config

        self.cfg, self.per_query_bytes = cfg, per_query_bytes
        self.budget = BigQueryProbeBudget(per_query_bytes=per_query_bytes, campaign_bytes=campaign_bytes)
        self.client = _client_from_config(cfg)

    def run(self, item, sql, scope):
        from core.datasets.spider2_lite import _to_csv_cell
        from core.bigquery_probe import CostGatedBigQueryProbeExecutor

        safe, reason = bigquery_read_only(sql)
        if not safe:
            return None, reason
        executor = CostGatedBigQueryProbeExecutor(
            self.cfg, self.budget, item, timeout_s=TIMEOUT_S, client=self.client, allowed_table_prefixes=scope
        )
        rows, err = executor.execute_capped(sql, BQ_MAX_ROWS)
        if err is not None:
            return None, err
        return [tuple(_to_csv_cell(v) for v in row) for row in rows], None


class SpiderEX:
    """Spider 2.0-Lite: column containment against the shipped answer CSVs (and refrozen BigQuery results)."""

    def __init__(self, refrozen_file=None, bigquery=False):
        from core.datasets.spider2_lite import Spider2LiteDataset
        from runner import inputs as IN

        self.ds = Spider2LiteDataset()
        self.items = {f"spider2:{self.ds.item_id(it)}": it for it in self.ds.items}
        self.questions = IN.questions("spider2")["items"]
        self.refrozen = json.loads(Path(refrozen_file).read_text()) if refrozen_file else {}
        self.bq = None
        if bigquery:
            from core.local_config import bigquery_config

            cfg = bigquery_config()
            if cfg is None:
                raise RuntimeError("BigQuery scoring needs GOOGLE_APPLICATION_CREDENTIALS and BIGQUERY_PROJECT")
            self.bq = BigQueryRunner(cfg)

    def has_answers(self, item):
        return bool(self.ds._answer_csvs(item.split(":", 1)[1]))

    def execute(self, item, sql):
        """(rows, error) of a prediction on the question's backend; (None, reason) when it is not run."""
        from core import local_config as LC

        q = self.questions[item]
        if q["backend"] == "sqlite":
            return execute_sqlite(LC.spider2_localdb_dir() / q["sqlite_file"], sql)
        if self.bq is None:
            return None, "bigquery_not_enabled"
        return self.bq.run(item, sql, scoring_table_scope(q, self.items[item].get("SQL")))

    def score_rows(self, item, rows):
        """Pure comparison of a full prediction result with the gold answers -> (ex, status)."""
        from core.spider2_runtime import score_refrozen

        spec = self.items[item]
        iid = self.ds.item_id(spec)
        rf = self.refrozen.get(iid) if self.questions[item]["backend"] == "bigquery" else None
        try:
            official = bool(self.ds.score(rows, spec)) if rows is not None else False
            refrozen = bool(score_refrozen(rows, rf, self.ds._eval_meta.get(iid, {}))) if rf is not None else False
        except Exception:
            return False, "comparison_error"
        return bool(official or refrozen), "ok"

    def score(self, item, sql):
        if not self.has_answers(item):
            return None, "reference_error"
        if not _has_sql(sql):
            return False, "no_sql"
        rows, err = self.execute(item, sql)
        if err == "bigquery_not_enabled":
            return None, err
        ex, status = self.score_rows(item, rows)
        return ex, status if err is None else "prediction_error"


def scorer(dataset, refrozen_file=None, bigquery=False):
    """The EX scorer of one benchmark."""
    if dataset == "bird":
        return BirdEX()
    if dataset == "beaver":
        return BeaverEX()
    return SpiderEX(refrozen_file=refrozen_file, bigquery=bigquery)
