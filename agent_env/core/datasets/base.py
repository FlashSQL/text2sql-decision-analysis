#!/usr/bin/env python3
"""Dataset abstraction -- the extension axis for new benchmarks.

A :class:`Dataset` exposes the items, the SQL dialect, an executor per item, and
the cache/materials locations.  Beaver (MySQL, oracle join_keys/mapping) and BIRD
(SQLite, evidence, no oracle sections) both implement this interface, so the
code that uses it is dataset-agnostic.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path

from ..db import Executor
from ..scoring import gold_rows as _gold_rows_cached

REPO_ROOT = Path(__file__).resolve().parents[2]


class Dataset(ABC):
    """Abstract benchmark dataset: items, per-item executors, and field accessors."""
    name: str
    dialect: str  # "MySQL" | "SQLite" | "BigQuery" | "Snowflake"
    gold_sql_key: str = "sql"  # item field holding the gold SQL

    @property
    @abstractmethod
    def items(self) -> list[dict]:
        """List of items; each exposes (via the accessors below) an id,
        question, extra_knowledge and a gold.  Concretely each is a dict with at
        least question, db_id, gold sql; optionally formatted_schema, evidence,
        join_keys, mapping."""

    @abstractmethod
    def executor_for(self, item: dict) -> Executor: ...

    # ---- item field accessors (id / question / extra_knowledge / gold) -------
    # Concrete datasets override where their field names differ.  Keeping these
    # here lets the condition composer and scorer stay dataset-agnostic.

    def item_id(self, item: dict):
        """Stable per-item id used for gold-row and result keying."""
        for k in ("id", "instance_id", "question_id", "idx"):
            if k in item and item[k] is not None:
                return item[k]
        raise KeyError("item has no id field; override item_id()")

    def question(self, item: dict) -> str:
        return item["question"]

    def extra_knowledge(self, item: dict) -> str:
        """The dataset's own knowledge/hint field (BIRD: evidence; Spider2:
        external_knowledge).  Empty string when the dataset has none.  C0 NEVER
        uses this; C1+ may."""
        return item.get("evidence") or item.get("external_knowledge") or ""

    def has_gold_sql(self, item: dict) -> bool:
        """Whether a gold SQL string is available (some Spider2-lite items ship
        only an answer set)."""
        return bool(self.gold_sql(item))

    # ---- oracle schema -------------------------------------------------------

    @abstractmethod
    def oracle_schema(self, item: dict) -> str:
        """DDL of the gold-referenced tables plus up to 3 sample rows each.  Only
        meaningful for gold-SQL items; answer-only items have no oracle schema."""

    # ---- execution + scoring (gold used ONLY here) ---------------------------

    def execute(self, sql: str, item: dict, timeout: float | None = None):
        """Run ``sql`` against ``item``'s backend; return ``(rows, err)``.

        ``timeout`` (seconds) overrides the executor default when the executor
        supports it; ignored otherwise."""
        ex = self.executor_for(item)
        if timeout is not None and hasattr(ex, "timeout_s"):
            ex.timeout_s = timeout
        return ex.execute(sql)

    def gold_rows(self, item: dict):
        """Cached gold result rows for scoring.  For answer-only items a dataset
        overrides this to return the parsed answer set."""
        return _gold_rows_cached(self.item_id(item), self.gold_sql(item), self.executor_for(item), self.gold_cache_path)

    def normalize_row(self, row) -> tuple:
        """Row -> comparable tuple.  Default is strict (identity).  Override to
        enable value-normalized EX (e.g. rounding floats / casing)."""
        return tuple(row)

    def ex(self, pred_rows, gold_rows_) -> bool:
        """Row-multiset EX: True iff pred and gold are the same multiset of rows
        (order-insensitive, count-sensitive)."""
        if pred_rows is None or gold_rows_ is None:
            return False
        return Counter(self.normalize_row(r) for r in pred_rows) == Counter(self.normalize_row(r) for r in gold_rows_)

    @property
    @abstractmethod
    def llm_cache_path(self) -> Path: ...

    @property
    @abstractmethod
    def gold_cache_path(self) -> Path: ...

    @property
    @abstractmethod
    def materials_dir(self) -> Path: ...

    def gold_sql(self, item: dict) -> str | None:
        return item.get(self.gold_sql_key)
