#!/usr/bin/env python3
"""Score the final SQL of every trace of one or more runs by execution accuracy (EX; rules in ex.py).

Writes <out>/per_item.csv (run_id, item, ex, status, terminated_by) and <out>/summary.json, and prints the
EX per run. EX is the share of correct questions among the questions with a gold result (the analysis set).

  python3 -B agent/score.py --run-id demo --out scores/demo
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from agent import ex as EX  # noqa: E402

RUNS = REPO / "runs"


def load_run(run_id):
    """(config, {item: trace}) of a finished run."""
    root = RUNS / run_id
    config = json.loads((root / "config.json").read_text())
    traces = {}
    for item in config["items"]:
        path = root / "traces" / (item.replace(":", "__") + ".json")
        if not path.is_file():
            raise ValueError(f"{run_id}: no trace for {item} (the run is not finished)")
        traces[item] = json.loads(path.read_text())
    return config, traces


def main(argv=None):
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", action="append", required=True, help="Run under agent_env/runs/ (repeatable)")
    ap.add_argument("--out", type=Path, required=True, help="Output folder for per_item.csv and summary.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bigquery", action="store_true", help="Run Spider 2.0-Lite BigQuery predictions (billed)")
    ap.add_argument(
        "--refrozen-results",
        type=Path,
        default=REPO.parent / "data" / "spider2_bigquery_gold_results.json",
        help="Spider 2.0-Lite BigQuery: JSON of re-executed reference results, also accepted as gold "
        "(default: data/spider2_bigquery_gold_results.json)",
    )
    a = ap.parse_args(argv)
    runs = [(rid, *load_run(rid)) for rid in a.run_id]
    scorers, rows, summary = {}, [], []
    for rid, config, traces in runs:
        ds = config["dataset"]
        if ds not in scorers:
            scorers[ds] = EX.scorer(ds, refrozen_file=a.refrozen_results, bigquery=a.bigquery)
        sc = scorers[ds]
        items = list(traces)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            results = list(pool.map(lambda i: sc.score(i, traces[i].get("final_sql")), items))
        run_rows = [
            {
                "run_id": rid,
                "item": item,
                "ex": ex,
                "status": status,
                "terminated_by": traces[item].get("terminated_by"),
            }
            for item, (ex, status) in zip(items, results)
        ]
        rows.extend(run_rows)
        scored = [r for r in run_rows if r["ex"] is not None]
        correct = sum(1 for r in scored if r["ex"])
        summary.append(
            {
                "run_id": rid,
                "dataset": ds,
                "condition": config.get("condition"),
                "model": config.get("model"),
                "questions": len(run_rows),
                "scored": len(scored),
                "correct": correct,
                "ex": correct / len(scored) if scored else None,
                "not_scored": {r["item"]: r["status"] for r in run_rows if r["ex"] is None},
            }
        )
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "per_item.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for s in summary:
        print(f"{s['run_id']}: EX {s['correct']}/{s['scored']}" + (f" = {s['ex']:.4f}" if s["ex"] is not None else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
