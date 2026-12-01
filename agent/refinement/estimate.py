#!/usr/bin/env python3
"""Dry estimate for a live trial (NO call of any kind).  Reads a finished MOCK run of the same checkpoints for the real
first-prompt sizes of every (checkpoint, arm) and projects calls, tokens and USD per arm per model.

Assumptions (stated in the output):
  tokens per prompt char  = that checkpoint's Q0 call: stored prompt_tokens / captured prompt chars (provider-counted)
  prompt of call k        = first prompt + 600 chars per earlier call (events appended)
  calls per episode       low 1 (question arms 2), typical 2 (question arms 4: two questions + two review calls),
                          high = the cap, 10 in every arm (question turns are inside it)
  completion per call     typical = that checkpoint's Q0 call completion tokens (reasoning included where the provider
                          reports it); high = episode cap 65,536 spread over the calls (hard ceiling of the loop)
  answerer (EDQ only)     typical 2 calls, high 3; prompt = (ANSWERER_PROMPT + statements + 200 chars) / 4, completion
                          typical 100, high 4,096; counted separately from the agent's calls and included in the cost
  prices                  settings.PRICES = core/settings.py placeholders for the four agent models, assumed for gpt-5-mini

Usage: python3 -B estimate.py --run ../runs/mock_dev   -> <run>/estimate.json and a table on stdout
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import settings as CFG
import inputs as I
import prompt_blocks as PB

GROWTH_CHARS = 600
CALLS = {False: (1, 2, None), True: (2, 4, None)}  # (low, typical, high=cap) for review-only / question arms


def build(run):
    """Project low/typical/high calls, tokens and USD per model and arm from a mock run."""
    rows = I.jl(run / "rows.jsonl")
    cps = {c["checkpoint_id"]: c for c in I.load_checkpoints()}
    caps = CFG.CAPS[json.loads((run / "config.json").read_text())["config"]["caps"]]
    agg = defaultdict(lambda: defaultdict(float))
    for r in rows:
        cp = cps[r["checkpoint_id"]]
        ratio = cp["q0_call_prompt_tokens"] / cp["captured_q0_prompt_chars"]
        first = r["calls"][0]["prompt_chars"]
        q = r["arm"] in CFG.QUESTION_ARMS
        lo, typ, _ = CALLS[q]
        hi = r["llm_calls_cap"]
        comp_typ = cp["q0_call_completion_tokens"] or 0
        price = CFG.PRICES[cp["model"]]
        a = agg[(r["model_key"], r["arm"])]
        a["episodes"] += 1
        for tag, n in (("low", lo), ("typ", typ), ("high", hi)):
            pt = sum((first + GROWTH_CHARS * k) * ratio for k in range(n))
            ct = comp_typ * n if tag != "high" else caps["episode_output_tokens"]
            a[f"calls_{tag}"] += n
            a[f"prompt_tokens_{tag}"] += pt
            a[f"completion_tokens_{tag}"] += ct
            a[f"usd_{tag}"] += pt * price["prompt"] / 1e6 + ct * price["completion"] / 1e6
        if r["arm"] == "EDQ":
            st_chars = len(PB.ANSWERER_PROMPT) + 200 + (r.get("answerer_knowledge_chars") or 3000)
            ap = CFG.PRICES[CFG.ANSWERER_MODEL]
            for tag, n, c in (("typ", 2, 100), ("high", 3, PB.ANSWERER_MAX_OUTPUT_TOKENS)):
                a[f"answerer_calls_{tag}"] += n
                a[f"answerer_usd_{tag}"] += n * (st_chars / 4 * ap["prompt"] / 1e6 + c * ap["completion"] / 1e6)
    table = [
        {"model": m, "arm": arm, **{k: (round(v, 4) if "usd" in k else int(round(v))) for k, v in a.items()}}
        for (m, arm), a in sorted(agg.items())
    ]
    tot = defaultdict(float)
    for t in table:
        for k in (
            "episodes",
            "calls_typ",
            "calls_high",
            "usd_low",
            "usd_typ",
            "usd_high",
            "answerer_calls_typ",
            "answerer_calls_high",
            "answerer_usd_typ",
            "answerer_usd_high",
        ):
            tot[k] += t.get(k, 0)
    tot["usd_typ_with_answerer"] = tot["usd_typ"] + tot["answerer_usd_typ"]
    tot["usd_high_with_answerer"] = tot["usd_high"] + tot["answerer_usd_high"]
    by_model = defaultdict(float)
    for t in table:
        by_model[t["model"] + "|usd_typ"] += t["usd_typ"]
        by_model[t["model"] + "|usd_high"] += t["usd_high"]
    return {
        "run": str(run.relative_to(CFG.HARNESS)),
        "caps": caps,
        "assumptions": __doc__.split("Assumptions")[1].split("Usage")[0],
        "prices_usd_per_mtok": CFG.PRICES,
        "prices_status": CFG.PRICES_STATUS,
        "call_cap": CFG.CALL_CAP,
        "table": table,
        "total": {k: round(v, 2) for k, v in tot.items()},
        "by_model_usd": {k: round(v, 2) for k, v in by_model.items()},
    }


def main(argv=None):
    """Command-line entry point: write estimate.json for a run and print the table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    a = ap.parse_args(argv)
    run = CFG.assert_inside(a.run)
    out = build(run)
    CFG.assert_inside(run / "estimate.json").write_text(json.dumps(out, indent=1))
    print(
        "model      arm  eps calls(typ/high)  prompt_tok(typ/high)  compl_tok(typ/high)  usd(low/typ/high)  answerer calls(typ/high)"
    )
    for t in out["table"]:
        print(
            f"{t['model']:10s} {t['arm']:4s} {t['episodes']:3d} {t['calls_typ']:5d}/{t['calls_high']:<5d} "
            f"{t['prompt_tokens_typ']:9d}/{t['prompt_tokens_high']:<9d} {t['completion_tokens_typ']:8d}/{t['completion_tokens_high']:<9d} "
            f"{t['usd_low']:.2f}/{t['usd_typ']:.2f}/{t['usd_high']:.2f}   {t.get('answerer_calls_typ', 0)}/{t.get('answerer_calls_high', 0)}"
        )
    print("total", out["total"])
    print("by model", out["by_model_usd"])


if __name__ == "__main__":
    main()
