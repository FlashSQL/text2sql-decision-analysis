#!/usr/bin/env python3
"""Row-multiset EX scoring + a per-dataset gold-row cache.

GOLD DISCIPLINE: gold SQL and gold rows are used ONLY here, for scoring.  They
never reach a prompt or a repair loop.

``multiset_ex`` is order-insensitive and count-sensitive.
``bird_official_set_ex`` is BIRD's own rule (order- and count-insensitive).  ``gold_rows`` caches
full gold result rows in a per-dataset pickle (so EX semantics and row-diff
diagnostics are unchanged); a failed gold execution is NEVER cached.  The write
path is concurrent-safe (merge latest + atomic replace), matching the original.
"""
from __future__ import annotations

import datetime
import pickle
from collections import Counter
from pathlib import Path

from .db import Executor


def multiset_ex(pred_rows: list | None, gold_rows_: list | None) -> bool:
    """True iff pred and gold are the same multiset of rows."""
    return (
        pred_rows is not None
        and gold_rows_ is not None
        and Counter(map(tuple, pred_rows)) == Counter(map(tuple, gold_rows_))
    )


def bird_official_set_ex(pred_rows: list | None, gold_rows_: list | None) -> bool:
    """BIRD's official execution-accuracy rule: True iff pred and gold are the
    same SET of rows.

    The BIRD evaluator compares ``set(predicted_res) == set(ground_truth_res)``
    over the fetched row tuples, so duplicate rows are ignored and row order
    does not matter.  Rows are compared exactly as ``multiset_ex`` compares
    them (``tuple(row)``, no further normalization: no NULL/'' folding, no
    numeric rounding, column order significant); only the multiplicity rule
    differs.  A multiset match is therefore always a set match.
    """
    return (
        pred_rows is not None and gold_rows_ is not None and set(map(tuple, pred_rows)) == set(map(tuple, gold_rows_))
    )


def gold_rows(idx: int, gold_sql: str, executor: Executor, cache_path: str | Path, refresh: bool = False):
    """Gold result rows, cached in ``cache_path`` (a pickle idx -> {rows, err,
    fetched}).  Golds containing CURDATE()/data-drift can go stale: pass
    ``refresh=True`` to re-execute.  Concurrent-safe: merge with latest on-disk
    cache + atomic replace.  Never caches a failed execution."""
    cache_path = Path(cache_path)
    cache = {}
    if cache_path.exists():
        try:
            cache = pickle.loads(cache_path.read_bytes())
        except Exception:
            cache = {}
    if not refresh and idx in cache:
        return cache[idx]["rows"], cache[idx]["err"]
    rows, err = executor.execute(gold_sql)
    if err is None:  # never cache a failed execution
        try:
            latest = pickle.loads(cache_path.read_bytes()) if cache_path.exists() else {}
        except Exception:
            latest = {}
        latest.update(cache)
        latest[idx] = {"rows": rows, "err": None, "fetched": datetime.date.today().isoformat()}
        tmp = cache_path.with_name(f"{cache_path.name}.{__import__('os').getpid()}.tmp")
        tmp.write_bytes(pickle.dumps(latest))
        tmp.replace(cache_path)
    return rows, err
