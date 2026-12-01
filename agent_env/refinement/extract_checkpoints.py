#!/usr/bin/env python3
"""Q0 checkpoints for the refinement harness, from the traces of Default runs.  No model call, no DB query.

One row per (run, question).  Q0 is the SQL of the first candidate_registered event of the trace (payload.sql, else
the candidates[] entry of payload.candidate_id); a run without any candidate event has no Q0 checkpoint the harness can
use (q0_source = final_sql_no_candidate; the runner skips it).  The harness re-reads the prompt of the Q0 call from the
trace (``source_trace``).

With --scores (per_item.csv of agent/score.py for the same runs), q0_ex is the EX of the final SQL
when Q0 equals the final SQL (whitespace, trailing ';' and case ignored); otherwise q0_ex is null.  q0_ex is used only
by the optional E sentence (the paper's runs used --no-e-sentence).

Usage:  python3 -B extract_checkpoints.py --run-id <Default run id> [--run-id ...] [--scores <per_item.csv>]
            [--out checkpoints.jsonl]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent  # agent_env/
RUNS = REPO / "runs"
sys.path.insert(0, str(HERE))
import settings as CFG  # noqa: E402


def sha_text(s):
    """Return the SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def norm_sql(s):
    """Whitespace collapsed, trailing ';' dropped, lower case."""
    return re.sub(r"\s+", " ", (s or "").strip().rstrip(";")).lower()


def q0_from_trace(t):
    """Q0 of a trace: the first registered candidate."""
    ev = t["events"]
    idx, q0 = next(((i, e) for i, e in enumerate(ev) if e["kind"] == "candidate_registered"), (None, None))
    if q0 is not None:
        pl = q0.get("payload") if isinstance(q0.get("payload"), dict) else {}
        sql = pl.get("sql")
        if sql is None:
            cid = pl.get("candidate_id")
            sql = next((c.get("sql") for c in (t.get("candidates") or []) if c.get("candidate_id") == cid), None)
        src, eid, turn, cid = "candidate_registered", q0["event_id"], q0.get("turn_index"), pl.get("candidate_id")
    else:
        sql, src, eid, turn, cid = t.get("final_sql"), "final_sql_no_candidate", None, None, None
    return {
        "q0_sql": sql,
        "q0_source": src,
        "q0_event_id": eid,
        "q0_cutoff": idx,
        "q0_turn_index": turn,
        "q0_candidate_id": cid,
        "final_sql": t.get("final_sql"),
    }


def capture_check(t, q):
    """Checks that the Q0 call can be replayed from the trace; returns a list of failures (recorded only)."""
    if q["q0_source"] != "candidate_registered":
        return ["no_candidate_event"]
    call = next((c for c in t.get("llm_calls") or [] if c.get("turn_index") == q["q0_turn_index"]), None)
    prompt = call.get("prompt") if call else None
    if not isinstance(prompt, str):
        return ["q0_prompt_missing"]
    errs = []
    before = t["events"][: q["q0_cutoff"]]
    vis = [e.get("event_id") for e in before if e.get("kind") in ("tool_result", "rejected")]
    if call.get("context_event_ids") != vis:
        errs.append("context_ids_ne_pre_q0_tool_results")
    return errs


def q0_call_fields(t, q):
    """Fields of the Q0 call the review loop needs (the prompt itself is re-read from the trace)."""
    if q["q0_source"] != "candidate_registered":
        return {
            "q0_event": None,
            "captured_q0_prompt_sha256": None,
            "captured_q0_prompt_chars": None,
            "q0_call_requested_max_output_tokens": None,
            "q0_call_prompt_tokens": None,
            "q0_call_completion_tokens": None,
        }
    reg = t["events"][q["q0_cutoff"]]
    call = next((c for c in t.get("llm_calls") or [] if c.get("turn_index") == q["q0_turn_index"]), None) or {}
    prompt = call.get("prompt")
    usage = call.get("usage") or {}
    return {
        "q0_event": {k: v for k, v in reg.items() if k not in ("raw_payload", "tool_meta")},
        "captured_q0_prompt_sha256": sha_text(prompt) if isinstance(prompt, str) else None,
        "captured_q0_prompt_chars": len(prompt) if isinstance(prompt, str) else None,
        "q0_call_requested_max_output_tokens": call.get("requested_max_output_tokens"),
        "q0_call_prompt_tokens": usage.get("prompt_tokens"),
        "q0_call_completion_tokens": usage.get("completion_tokens"),
    }


def load_scores(path):
    """(run_id, item) -> per_item.csv row of score.py."""
    if path is None:
        return {}
    return {(r["run_id"], r["item"]): r for r in csv.DictReader(open(path, encoding="utf-8"))}


def build(run_ids, scores):
    """Return the checkpoint rows of the given runs."""
    questions = {b: json.loads((CFG.QUESTIONS / f"{b}.json").read_text())["items"] for b in CFG.BENCHES}
    rows = []
    for rid in run_ids:
        config = json.loads((RUNS / rid / "config.json").read_text())
        ds = config["dataset"]
        if config.get("condition", "default") != "default" or config.get("input_condition") != "Standard":
            print(f"warning: {rid} is not a Default run", file=sys.stderr)
        for item in config["items"]:
            p = RUNS / rid / "traces" / (item.replace(":", "__") + ".json")
            if not p.is_file():
                print(f"warning: {rid}: no trace for {item}", file=sys.stderr)
                continue
            raw = p.read_bytes()
            t = json.loads(raw)
            q = q0_from_trace(t)
            qeq = norm_sql(q["q0_sql"]) == norm_sql(q["final_sql"])
            s = scores.get((rid, item))
            final_ex = {"True": True, "False": False}.get((s or {}).get("ex"))
            if s is None:
                q0_ex, why = None, "not_scored"
            elif not qeq:
                q0_ex, why = None, "q0_ne_final"
            elif final_ex is None:
                q0_ex, why = None, "reference_not_ok"
            else:
                q0_ex, why = final_ex, "final_equals_q0"
            model = t.get("model") or config["model"]
            rows.append(
                {
                    "checkpoint_id": f"{rid}::{item}",
                    "model_key": CFG.MODEL_KEYS.get(model, model),
                    "model": model,
                    "dataset": ds,
                    "item": item,
                    "backend": questions[ds][item]["backend"],
                    "run_id": rid,
                    "source_trace": p.relative_to(REPO).as_posix(),
                    "source_trace_sha256": hashlib.sha256(raw).hexdigest(),
                    "q0_sql": q["q0_sql"],
                    "q0_sql_sha256": sha_text(q["q0_sql"] or ""),
                    "q0_event_id": q["q0_event_id"],
                    "q0_source": q["q0_source"],
                    "q0_candidate_id": q["q0_candidate_id"],
                    "q0_cutoff": q["q0_cutoff"],
                    "q0_turn_index": q["q0_turn_index"],
                    "q0_capture_errors": capture_check(t, q),
                    **q0_call_fields(t, q),
                    "standard_prompt_sha256": t.get("standard_prompt_sha256"),
                    "final_sql_sha256": sha_text(q["final_sql"]) if q["final_sql"] is not None else None,
                    "q0_equals_final": qeq,
                    "final_ex": final_ex,
                    "q0_ex": q0_ex,
                    "q0_ex_reason": why,
                }
            )
    return rows


def main(argv=None):
    """Command-line entry point: write the checkpoint file."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", action="append", required=True, help="Default run under agent_env/runs/ (repeatable)")
    ap.add_argument("--scores", type=Path, help="per_item.csv of score.py for these runs (fills q0_ex)")
    ap.add_argument("--out", type=Path, default=CFG.CHECKPOINTS)
    a = ap.parse_args(argv)
    rows = build(a.run_id, load_scores(a.scores))
    out = CFG.assert_inside(a.out)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    usable = sum(r["q0_source"] == "candidate_registered" for r in rows)
    print(json.dumps({"checkpoints": len(rows), "with_q0_candidate": usable, "out": str(out.relative_to(REPO))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
