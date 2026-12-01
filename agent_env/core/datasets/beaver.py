#!/usr/bin/env python3
"""Beaver DW 121 dataset (MySQL, oracle-SL inputs).

Items come from ``data/formatted_data.json`` and carry the oracle join_keys and
phrase->column mapping, so the prompt emits both sections.  Execution targets the
local MySQL ``dw`` warehouse.
"""
from __future__ import annotations

import json
import os
from functools import cached_property
from pathlib import Path

from ..db import Executor, MySQLExecutor
from .base import REPO_ROOT, Dataset

# MySQL connection for the BEAVER warehouse (the only place it is defined).  Override with
# BEAVER_MYSQL_HOST / BEAVER_MYSQL_USER / BEAVER_MYSQL_PASSWORD / BEAVER_MYSQL_DATABASE;
# the defaults are the local read-only setup used for the paper runs.
DB_PARAMS = dict(
    host=os.environ.get("BEAVER_MYSQL_HOST", "127.0.0.1"),
    user=os.environ.get("BEAVER_MYSQL_USER", "root"),
    password=os.environ.get("BEAVER_MYSQL_PASSWORD", ""),
    database=os.environ.get("BEAVER_MYSQL_DATABASE", "dw"),
)


class BeaverDataset(Dataset):
    """BEAVER dataset loader, read from a formatted JSON file, executed on MySQL."""
    name = "beaver"
    dialect = "MySQL"

    def __init__(self, data_path: str | Path | None = None):
        self.data_path = Path(data_path) if data_path else REPO_ROOT / "data" / "formatted_data.json"

    @cached_property
    def items(self) -> list[dict]:
        raw = json.loads(self.data_path.read_text())
        # Tag each item with its list index as a stable id (extra key; does not
        # affect the byte-stable prompt, which never reads 'id').
        for i, it in enumerate(raw):
            it.setdefault("id", i)
        return raw

    def executor_for(self, item: dict) -> Executor:
        return MySQLExecutor(**DB_PARAMS)

    def extra_knowledge(self, item: dict) -> str:
        # Beaver oracle-SL inputs are join_keys/mapping (structural), not a free
        # knowledge string; C0 uses none by policy.
        return ""

    def oracle_schema(self, item: dict) -> str:
        # Beaver ships a per-item formatted_schema (the oracle schema view).
        return item["formatted_schema"]

    @property
    def llm_cache_path(self) -> Path:
        return REPO_ROOT / "cache" / "run_lever_cache.json"

    @property
    def gold_cache_path(self) -> Path:
        return REPO_ROOT / "cache" / "gold_cache.pkl"

    @property
    def materials_dir(self) -> Path:
        return REPO_ROOT / "materials" / "beaver"
