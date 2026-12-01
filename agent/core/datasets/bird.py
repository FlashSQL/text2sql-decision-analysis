#!/usr/bin/env python3
"""BIRD dev dataset (SQLite, evidence strings, no oracle join/mapping).

Expected local layout (standard BIRD dev release -- download separately, this
module NEVER downloads anything)::

    benchmarks/bird/dev.json
    benchmarks/bird/dev_databases/<db_id>/<db_id>.sqlite

Root overridable via ``BIRD_ROOT`` env var or the constructor ``root`` arg.

Each item exposes: question, evidence (may be empty), db_id, SQL (gold), and a
``formatted_schema`` built from the SQLite catalog to mirror the Beaver format
(PRAGMA table_info + up to 3 deterministic example values per column).  There
are no join_keys / mapping, so those prompt sections are simply omitted; the
evidence, when non-empty, is emitted as a ``# Evidence`` section.
"""
from __future__ import annotations

import json
import re
import sqlite3
from functools import cached_property
from pathlib import Path

from .. import local_config as config
from ..db import Executor, SQLiteExecutor
from .base import REPO_ROOT, Dataset

# Gold-referenced table extraction (FROM/JOIN <name>), copied verbatim from the
# scratchpad C0 harness so the oracle-schema block bytes reproduce the cache.
_TBL_RE = re.compile(r'(?:FROM|JOIN)\s+[`"\[]?([A-Za-z_][\w ]*?)[`"\]]?(?:\s|$|,|\))', re.I)


def _format_examples(values: list) -> str:
    return repr(list(values))


def build_formatted_schema(db_id: str, sqlite_path: str | Path) -> str:
    """Deterministic Beaver-style schema string from a SQLite database."""
    conn = sqlite3.connect(str(sqlite_path))
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' " "AND name NOT LIKE 'sqlite_%' ORDER BY name")
        tables = [r[0] for r in cur.fetchall()]
        blocks = [f"[DB_ID] {db_id}", "# Schema"]
        for t in tables:
            cur.execute(f'PRAGMA table_info("{t}")')
            cols = cur.fetchall()  # (cid, name, type, notnull, dflt, pk)
            blocks.append(f"# Table: {t}")
            blocks.append("[")
            for _, cname, ctype, *_rest in cols:
                ctype = ctype or ""
                try:
                    cur.execute(
                        f'SELECT DISTINCT "{cname}" FROM "{t}" '
                        f'WHERE "{cname}" IS NOT NULL ORDER BY "{cname}" LIMIT 3'
                    )
                    ex = [r[0] for r in cur.fetchall()]
                except Exception:
                    ex = []
                if ex:
                    blocks.append(f"({cname}:{ctype}, Examples: {_format_examples(ex)}),")
                else:
                    blocks.append(f"({cname}:{ctype}),")
            blocks.append("]")
        return "\n".join(blocks)
    finally:
        conn.close()


class BirdDataset(Dataset):
    """BIRD dataset loader, executed on per-database SQLite files."""
    name = "bird"
    dialect = "SQLite"
    gold_sql_key = "SQL"

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else config.bird_root()
        self._schema_cache: dict[str, str] = {}
        self._schema_cache_path = REPO_ROOT / "cache" / "bird_schema.json"
        if self._schema_cache_path.exists():
            try:
                self._schema_cache = json.loads(self._schema_cache_path.read_text())
            except Exception:
                self._schema_cache = {}

    def _require(self, path: Path, what: str) -> Path:
        if not path.exists():
            raise FileNotFoundError(
                f"BIRD {what} not found at {path}. Download the standard BIRD dev "
                f"release and place it so that '{self.root}/dev.json' and "
                f"'{self.root}/dev_databases/<db_id>/<db_id>.sqlite' exist "
                f"(or set BIRD_ROOT). This harness never downloads data."
            )
        return path

    def sqlite_path(self, db_id: str) -> Path:
        return self.root / "dev_databases" / db_id / f"{db_id}.sqlite"

    def formatted_schema(self, db_id: str) -> str:
        if db_id in self._schema_cache:
            return self._schema_cache[db_id]
        p = self._require(self.sqlite_path(db_id), f"database '{db_id}'")
        schema = build_formatted_schema(db_id, p)
        self._schema_cache[db_id] = schema
        try:
            self._schema_cache_path.write_text(json.dumps(self._schema_cache, indent=1))
        except Exception:
            pass
        return schema

    @cached_property
    def items(self) -> list[dict]:
        dev = self._require(self.root / "dev.json", "dev.json")
        raw = json.loads(dev.read_text())
        items = []
        for i, r in enumerate(raw):
            db_id = r["db_id"]
            items.append(
                {
                    "id": r.get("question_id", i),
                    "question": r["question"],
                    "evidence": r.get("evidence", "") or "",
                    "db_id": db_id,
                    "SQL": r.get("SQL") or r.get("query") or r.get("gold"),
                    "formatted_schema": self.formatted_schema(db_id),
                }
            )
        return items

    # ---- oracle schema (gold-referenced tables' DDL + <=3 sample rows) -------
    # This is the C0 baseline schema (a subset), distinct from the full
    # ``formatted_schema`` above.  Byte-format matches the scratchpad C0 harness.

    def gold_tables(self, sql: str) -> set[str]:
        return {m.group(1).strip() for m in _TBL_RE.finditer(sql)}

    def _table_block(self, conn, name: str, ddl: str) -> str:
        parts = [ddl.strip()]
        try:
            rows = conn.execute(f'SELECT * FROM "{name}" LIMIT 3').fetchall()
            cols = [c[1] for c in conn.execute(f'PRAGMA table_info("{name}")')]
            ex = "\n".join("  (" + ", ".join(repr(str(v)[:40]) for v in r) + ")" for r in rows)
            parts.append(f"-- {name} sample rows ({', '.join(cols)[:200]}):\n{ex}")
        except Exception:
            pass
        return "\n\n".join(parts)

    def oracle_schema_blocks(self, item: dict) -> list[str]:
        """One DDL+samples block per gold-referenced table that resolves to a real
        table, in gold-table iteration order.  Returned as a list so the condition
        composer can search table orderings when replaying a response cache that was
        built with non-deterministic set ordering."""
        db = item["db_id"]
        conn = sqlite3.connect(str(self.sqlite_path(db)))
        conn.text_factory = lambda b: b.decode("utf-8", "replace")
        try:
            all_t = {
                r[0].lower(): (r[0], r[1])
                for r in conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table'")
            }
            blocks = []
            for t in self.gold_tables(self.gold_sql(item)):
                hit = all_t.get(t.lower())
                if hit:
                    blocks.append(self._table_block(conn, hit[0], hit[1]))
            return blocks
        finally:
            conn.close()

    def oracle_schema(self, item: dict) -> str:
        """Deterministic oracle schema (blocks joined in a stable order)."""
        return "\n\n".join(sorted(self.oracle_schema_blocks(item)))

    def executor_for(self, item: dict) -> Executor:
        return SQLiteExecutor(self.sqlite_path(item["db_id"]))

    @property
    def llm_cache_path(self) -> Path:
        return REPO_ROOT / "cache" / "run_lever_cache.json"

    @property
    def gold_cache_path(self) -> Path:
        return REPO_ROOT / "cache" / "bird_gold.pkl"

    @property
    def materials_dir(self) -> Path:
        return REPO_ROOT / "materials" / "bird"
