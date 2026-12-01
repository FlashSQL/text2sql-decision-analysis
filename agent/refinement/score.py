#!/usr/bin/env python3
"""Post-run EX scorer (no model call; runs after the refinement episodes, in a separate process from the runner).

One SQL at a time, by the rules of runner/ex.py (the Sections 4 and 5 scorer):
  BIRD            set-of-rows equality with the reference SQL's result (read-only SQLite, 120 s).
  Spider2 SQLite  column containment against the official answer CSVs.
  BEAVER          multiset-of-rows equality with the reference SQL's result on MySQL.  Needs --mysql.
  Spider2 BigQuery: scored only through the optional plug-in refinement/bigquery_score.py (--bigquery); default ex = null.

Self-check (--selfcheck): scores each checkpoint's Q0 SQL and compares with the checkpoint's q0_ex.

Usage: python3 -B score.py --rows ../runs/<name>/rows.jsonl [--mysql] [--selfcheck]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import settings as CFG
import inputs as I


def _ex():
    from runner import ex as EX  # agent/ is on sys.path (settings)

    return EX


class BirdScorer:
    """BIRD EX (runner/ex.py BirdEX)."""

    def __init__(self):
        self.ex = _ex().BirdEX()

    def score(self, item, sql):
        if not sql:
            return None, "no_sql"
        ex, status = self.ex.score(item, sql)
        return ex, {"ok": "scored", "prediction_error": "pred_error"}.get(status, status)


class SpiderSqliteScorer:
    """Spider 2.0-Lite SQLite EX (runner/ex.py SpiderEX); BigQuery items are refused."""

    def __init__(self):
        self.ex = _ex().SpiderEX()
        self.res = I.load_resources()

    def score(self, item, sql):
        if self.res["spider2"]["items"][item]["backend"] != "sqlite":
            return None, "bigquery_not_scored"
        if not sql:
            return None, "no_sql"
        ex, status = self.ex.score(item, sql)
        return ex, {"ok": "scored", "prediction_error": "pred_error"}.get(status, status)


class BeaverScorer:
    """BEAVER EX (runner/ex.py BeaverEX)."""

    def __init__(self):
        self.ex = _ex().BeaverEX()

    def score(self, item, sql):
        if not sql:
            return None, "no_sql"
        ex, status = self.ex.score(item, sql)
        return ex, {"ok": "scored", "prediction_error": "pred_error"}.get(status, status)


# ----------------------------------------------------------------------------- scorer registry
# name -> factory() -> object with score(item, sql) -> (ex | None, status).  Names: "bird", "spider2_sqlite", "beaver",
# and (not built in) "spider2_bigquery", which an optional plug-in (refinement/bigquery_score.py) may register.
SCORERS: dict = {}
PLUGIN_MODULES = {"spider2_bigquery": "bigquery_score"}


def register_scorer(name, factory):
    """Register a scorer factory under a dataset/backend name."""
    SCORERS["spider2_bigquery" if name == "bigquery" else name] = factory  # the plug-in registers as "bigquery"


register_scorer("bird", BirdScorer)
register_scorer("spider2_sqlite", SpiderSqliteScorer)
register_scorer("beaver", BeaverScorer)


def scorer_name(dataset, backend):
    """Return the scorer name for a dataset and backend."""
    return f"spider2_{backend}" if dataset == "spider2" else dataset


class Scorers:
    """Dispatch by (dataset, backend).  BEAVER needs mysql=True; BigQuery needs bigquery=True AND a registered scorer."""

    def __init__(self, mysql=False, bigquery=False):
        self.mysql, self.bigquery, self._s = mysql, bigquery, {}

    def score(self, dataset, item, sql, backend=None):
        backend = (
            backend
            or {"bird": "sqlite", "beaver": "mysql"}.get(dataset)
            or I.load_resources()["spider2"]["items"][item]["backend"]
        )
        name = scorer_name(dataset, backend)
        if name == "beaver" and not self.mysql:
            return None, "beaver_needs_--mysql"
        if backend == "bigquery":
            if not self.bigquery:
                return None, "bigquery_off"
            if name not in SCORERS:
                import importlib

                try:
                    mod = importlib.import_module(PLUGIN_MODULES[name])
                    if hasattr(mod, "register"):
                        mod.register(register_scorer)  # bigquery_score's documented hook
                except ImportError:
                    pass
        if name not in SCORERS:
            return None, f"{name}_scorer_not_registered"
        if name not in self._s:
            self._s[name] = SCORERS[name]()
        return self._s[name].score(item, sql)


def main(argv=None):
    """Command-line entry point: score runner rows and write ex_scores.jsonl (and an optional selfcheck)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--selfcheck", action="store_true", help="also rescore each checkpoint's Q0 and compare with q0_ex")
    ap.add_argument("--checkpoints", type=Path, default=CFG.CHECKPOINTS, help="checkpoint file of the run (--selfcheck)")
    ap.add_argument("--mysql", action="store_true", help="score BEAVER on the local read-only MySQL")
    ap.add_argument(
        "--bigquery",
        action="store_true",
        help='use a registered "spider2_bigquery" scorer (plug-in bigquery_score.py); default: not scored',
    )
    a = ap.parse_args(argv)
    rows = I.jl(a.rows)
    sc = Scorers(mysql=a.mysql, bigquery=a.bigquery)
    out, check = [], []
    cps = {c["checkpoint_id"]: c for c in I.load_checkpoints(a.checkpoints)} if a.selfcheck else {}
    for r in rows:
        ex, st = sc.score(r["dataset"], r["item"], r["final_sql"], r.get("backend"))
        out.append(
            {"checkpoint_id": r["checkpoint_id"], "arm": r["arm"], "dataset": r["dataset"], "ex": ex, "ex_status": st}
        )
    if a.selfcheck:
        for cid in sorted({r["checkpoint_id"] for r in rows}):
            cp = cps[cid]
            ex, st = sc.score(cp["dataset"], cp["item"], cp["q0_sql"], cp["backend"])
            check.append(
                {
                    "checkpoint_id": cid,
                    "dataset": cp["dataset"],
                    "q0_ex_stored": cp["q0_ex"],
                    "q0_ex_rescored": ex,
                    "status": st,
                    "agree": None if (cp["q0_ex"] is None or ex is None) else cp["q0_ex"] == ex,
                }
            )
    p = CFG.assert_inside(a.rows.with_name("ex_scores.jsonl"))
    p.write_text("".join(json.dumps(x) + "\n" for x in out))
    if check:
        CFG.assert_inside(a.rows.with_name("ex_selfcheck.jsonl")).write_text(
            "".join(json.dumps(x) + "\n" for x in check)
        )
        from collections import Counter

        print("selfcheck (dataset, agree):", dict(Counter((c["dataset"], c["agree"]) for c in check)))
    print("scored:", sum(1 for x in out if x["ex"] is not None), "/", len(out))


if __name__ == "__main__":
    main()
