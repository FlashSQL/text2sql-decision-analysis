#!/usr/bin/env python3
"""EX scorer for Spider 2.0-Lite BigQuery final SQLs of refinement runs, by the rule of runner/ex.py.

  * reference = Spider 2.0-Lite shipped answer CSVs (evaluation_suite/gold/exec_result, spider2lite_eval.jsonl metadata)
    plus, with --refrozen-results, re-executed reference results.  No gold SQL is executed.  A question without answer
    CSVs is not scored (ex = None, "reference_error").
  * prediction = full result of the SQL on BigQuery through bigquery_backend (scoring guard, dry run first, 20 GB per-query
    cap, scope = allowed_table_prefixes + project.dataset prefixes read by the reference SQL, up to 100,000 + 1 rows),
    cells turned into CSV strings.
  * ex = ex_official OR ex_refrozen; a refused or failing prediction or a comparison exception scores False.

Registry hook:  bigquery_score.register(score.register_scorer)
Usage:  python3 -B bigquery_score.py --rows ../runs/<run>/rows.jsonl --bigquery on --bq-run-bytes ... --bq-hard-cap-bytes ...
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import bigquery_backend as BX

SCORE_MAX_ROWS = 100_000
STATUS_FROM_EXEC = {
    "guard_rejected": "guard_rejected",
    "cost_rejected": "cost_rejected",
    "scope_rejected": "scope_rejected",
    "dry_run_error": "dry_run_error",
    "execution_error": "execution_error",
    "timeout": "execution_error",
    "budget_refused": "budget_refused",
}
REFROZEN = {"path": None}


class BigQueryScorer:
    """score(item, sql) -> (ex | None, status).  ``score_rows`` is the pure comparison (no DB)."""

    def __init__(self, spider=None, backend=None):
        if spider is None:
            from runner import ex as EX

            spider = EX.SpiderEX(refrozen_file=REFROZEN["path"])
        self.spider = spider
        self._backend = backend
        self.totals = Counter()

    def backend(self):
        return self._backend or BX.backend()

    def score_rows(self, item, csv_rows):
        """The comparison on a FULL result (CSV-cell rows).  Never sees the model-visible preview."""
        if csv_rows is None:
            return False, "pred_error"
        ex, status = self.spider.score_rows(item, csv_rows)
        return ex, "scored" if status == "ok" else status

    def rows_for(self, item, sql):
        """-> (csv_rows | None, source, status)."""
        from runner.ex import scoring_table_scope

        scope = scoring_table_scope(self.spider.questions[item], self.spider.items[item].get("SQL"))
        res = self.backend().run(sql, item=item, role="score", scope=scope, guard=BX.scoring_guard)
        if res["status"] != "ok":
            return None, res["provenance"]["source"], STATUS_FROM_EXEC.get(res["status"], res["status"])
        return [list(r) for r in res["csv_rows"][: SCORE_MAX_ROWS + 1]], res["provenance"]["source"], "ok"

    def score(self, item, sql):
        rec = self.spider.questions.get(item) or {}
        if rec.get("backend") != "bigquery":
            return None, "not_bigquery"
        if not sql or not str(sql).strip():
            return None, "no_sql"
        if not self.spider.has_answers(item):
            return None, "reference_error"
        rows, source, status = self.rows_for(item, sql)
        self.totals[source] += 1
        if rows is None:
            return False, status
        return self.score_rows(item, rows)


def register(target):
    """Plug into the scorer registry: a dict (sets target['bigquery']) or a callable register_scorer(name, cls)."""
    if callable(target) and not isinstance(target, dict):
        target("bigquery", BigQueryScorer)
    else:
        target["bigquery"] = BigQueryScorer
    return BigQueryScorer


def main(argv=None):
    """Command-line entry point: score the BigQuery rows of a run into ex_scores_bq.jsonl."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True, help="runner rows.jsonl; writes ex_scores_bq.jsonl beside it")
    ap.add_argument(
        "--refrozen-results",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "spider2_bigquery_gold_results.json",
        help="JSON of re-executed reference results (default: data/spider2_bigquery_gold_results.json)",
    )
    BX.add_cli_args(ap)
    a = ap.parse_args(argv)
    BX.configure(BX.settings_from_args(a))
    REFROZEN["path"] = a.refrozen_results
    sc = BigQueryScorer()
    out = []
    for x in open(a.rows):
        r = json.loads(x)
        if r.get("backend") != "bigquery":
            continue
        ex, st = sc.score(r["item"], r.get("final_sql"))
        out.append({"checkpoint_id": r["checkpoint_id"], "arm": r.get("arm"), "dataset": r.get("dataset"), "ex": ex, "ex_status": st})
    BX._assert_inside(a.rows.with_name("ex_scores_bq.jsonl")).write_text("".join(json.dumps(o) + "\n" for o in out))
    print(
        json.dumps(
            {"scored": sum(o["ex"] is not None for o in out), "n": len(out), "sources": dict(sc.totals), "bigquery": BX.backend().summary()},
            indent=1,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
