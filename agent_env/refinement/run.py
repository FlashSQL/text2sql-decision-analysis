#!/usr/bin/env python3
"""Refinement harness (Section 6): one refinement pass per (checkpoint, arm) from the Q0 of a Default run.

Arms (codes; the paper's names are Basic = S, Type-guided = TG, Targeted = ED, Informed = EDT, Clarification = EDQ;
settings.PAPER_NAMES).  Every arm: at most 10 model calls, 2 DB actions, one review loop (review_loop.run_review).
  S    general re-review           empty arm block
  E    EX-based error feedback     E sentence
  ED   + decisions to re-examine   E sentence + designated (not-acquired) decisions
  EDQ  + user clarification        ED block + up to 3 question turns, answerer (questions inside the 10 calls)
  EDN  placebo                     ED block + up to 3 question turns, neutral reply (same rules as EDQ)
  EF   explanation given directly  E sentence + the item's Specified text
  EDT  + Targeted explanation      ED block + Specified statements of the listed decisions only (not in the default
                                   --arms; skip reason no_targeted_statement when any listed decision has no statement)
  TG   Type-guided review          E sentence + the fixed eight-type guide (not in the default --arms; no annotations,
                                   no question turn)
The E sentence is applied to every Q0 (EX right -> recorded as false alarm).  ``--no-e-sentence`` drops it from every arm.
``--no-checklist`` replaces the Checklist part of the common review instruction (every arm) by one line.

Every arm starts from the same COMMON context: captured Q0 prompt + Q0 registration + the system execution of Q0
(rendered by prompt_blocks.render_preview) + REVIEW_INSTRUCTION.  Q0 is executed once per checkpoint and shared.
Every later EXECUTE / PROBE / CHECK result uses the same preview rule.

Modes
  default      mock: deterministic scripted client and mock answerer, no API.
  --estimate   mock run, then the live-trial projection (estimate).  No call of any kind.
  --live       real model calls.  Needs --live AND REFINEMENT_ALLOW_LIVE=1 AND a positive --cost-cap-usd.
Checkpoints run concurrently (--per-model-concurrency, default 8 per model; all models at once).  --resume skips the
(checkpoint, arm) rows already in <out>/rows.partial.jsonl.  The final rows.jsonl is in input order x arm order.
BEAVER needs --mysql live (read-only local MySQL).  BigQuery checkpoints are skipped unless --bigquery on AND a backend
named "bigquery" is registered (optional plug-in refinement/bigquery_backend.py).

Outputs (all under --out, which must be inside agent_env/refinement/): rows.jsonl, rows.partial.jsonl, skipped.jsonl,
traces/<cp>/<arm>.json, rows/<cp>/*.json.gz (full results), config.json, ledger.json (when a ledger is used).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import settings as CFG
import inputs as I
import prompt_blocks as PB
import clients as CL
import executor as X
import review_loop as RL
from core.prompts import AGENT_SYSTEM

VERSION = "refinement-runner/1"
FIRST_TURN_DONE = "done_first_turn_instruction_not_followed"


# ----------------------------------------------------------------------------- context shared by all checkpoints


class Context:
    """Shared run state: config, review instruction and caps, inputs, resources, ledger and stop flag."""
    def __init__(self, cfg: CFG.HarnessConfig, live=False, rows_override=None, info_state=None):
        self.cfg, self.live = cfg, live
        self.instruction = PB.review_instruction(cfg.include_checklist, cfg.q0_id_answer)
        self.limits = RL.limits_for(cfg.caps)
        self.out = CFG.assert_inside(cfg.out_dir)
        self.info = I.load_info_state(path=info_state, rows=rows_override)  # selection input (no labels)
        self.revision = I.load_revision(cfg.env)
        self.order = I.decision_order()
        self.resources = I.load_resources()
        self.ledger = None  # CL.CapLedger (required live; optional with the mock, for tests)
        self.stop = threading.Event()  # set when the cost cap refuses a call
        self.stopped_by_cap = None
        self.sink_lock = threading.Lock()
        self.partial = None  # path of rows.partial.jsonl when rows are appended as they finish
        if live:
            CL.require_live(live, "run")


# ----------------------------------------------------------------------------- per-checkpoint preparation


def q0_state(q0_full):
    """Return "error", "empty" or "rows" for the full Q0 execution result."""
    if q0_full["error"] is not None:
        return "error"
    return "empty" if (q0_full["n_rows"] or 0) == 0 else "rows"


def e_signal(cp, include_e):
    """Return the E-signal kind for a checkpoint (false/true alarm or unknown), or None when E is off."""
    if not include_e:
        return None
    if cp["q0_ex"] is None:
        return "q0_ex_unknown"
    return "false_alarm" if cp["q0_ex"] else "true_alarm"


def prepare(ctx: Context, cp):
    """-> dict with the shared starting point, or raises X.SkipCheckpoint(reason)."""
    if cp["q0_source"] != "candidate_registered" or not cp.get("q0_event"):
        raise X.SkipCheckpoint("no_candidate_event")
    if (cp["model_key"], cp["item"]) not in ctx.info:
        raise X.SkipCheckpoint("no_information_state")
    stats = Counter()
    ex = X.make_executor(cp, ctx.resources, ctx.cfg, stats, role="full")
    captured = I.read_captured_prompt(cp)
    lcp = I.loop_cp(cp, captured)
    q0_cid = cp["q0_event"]["payload"]["candidate_id"]
    try:
        q0_full = RL.execute_full(ex, cp["q0_sql"])  # the SQL as written (trailing ';' stripped), up to 100,000 rows
    except Exception as exc:  # noqa: BLE001 - a backend that raises (budget refusal) stops the run
        raise RL.FatalStop(f"{type(exc).__name__}: {exc}") from exc
    q0_columns = ex.last_columns
    q0_path = RL.store_rows(ctx.out, cp["checkpoint_id"], "q0", q0_full)
    exec_event = RL.system_exec_event(lcp, q0_cid, q0_full, q0_columns)
    prefix, context_hash = RL.build_context(lcp, exec_event, ctx.instruction)
    info = ctx.info[(cp["model_key"], cp["item"])]
    ids = I.designated_decisions(info, order=ctx.order.get(cp["item"]))
    qs, dropped = I.designated_texts(cp["item"], ids, ctx.revision)
    sp = ctx.revision["specified"].get(cp["item"]) or {}
    item_dec = sorted(d for d, r in ctx.revision["ask"].items() if r.get("item_id") == cp["item"])
    knowledge = I.answerer_statements(cp["item"], ctx.revision, ctx.cfg.answerer_knowledge, item_dec)
    targeted, targeted_missing = I.targeted_statements(cp["item"], [d for d, _, _ in qs], ctx.revision)  # EDT only
    return {
        "cp": cp,
        "lcp": lcp,
        "q0_cid": q0_cid,
        "q0_full": q0_full,
        "q0_columns": q0_columns,
        "q0_path": q0_path,
        "exec_event": exec_event,
        "prefix": prefix,
        "context_hash": context_hash,
        "designated": qs,
        "targeted": targeted,
        "targeted_missing": targeted_missing,
        "designated_dropped": dropped,
        "specified_text": sp.get("text"),
        "specified_prefix_ok": sp.get("standard_prefix_sha_ok"),
        "answerer_knowledge": knowledge,
        "q0_exec_stats": dict(stats),
        "info_counts": dict(Counter(s["group"] for s in info.values())),
        "neutral": PB.NEUTRAL_REPLY,
        "agent_neutral_reply": ctx.resources[cp["dataset"]]["neutral_reply"],
    }


def eligible(arm, prep):
    """Return (ok, reason) saying whether this arm can run on the prepared checkpoint."""
    if arm in CFG.DESIGNATED_LIST_ARMS and not prep["designated"]:
        return False, "no_designated_decisions"
    if arm in CFG.TARGETED_ARMS and (prep["targeted_missing"] or len(prep["targeted"]) != len(prep["designated"])):
        return False, "no_targeted_statement"  # any listed decision without a statement: no partial block
    if arm in CFG.QUESTION_ARMS and not prep["answerer_knowledge"]:
        return False, "no_answerer_knowledge"  # EDN follows EDQ so the two stay paired
    if arm == "EF" and not prep["specified_text"]:
        return False, "no_specified_text"
    return True, None


def build_block(ctx, prep, arm):
    """Build the arm-specific prompt block for the review turn."""
    if arm in CFG.TARGETED_ARMS:
        if [d for d, _, _ in prep["designated"]] != [d for d, _ in prep["targeted"]]:
            raise ValueError(f"{prep['cp']['checkpoint_id']}: EDT statements not aligned with the designated list")
        return PB.arm_block(
            arm,
            prep["q0_cid"],
            designated_questions=[q for _, q, _ in prep["designated"]],
            include_e_sentence=ctx.cfg.include_e_sentence,
            targeted_statements=[s for _, s in prep["targeted"]],
        )
    return PB.arm_block(
        arm,
        prep["q0_cid"],
        designated_questions=[q for _, q, _ in prep["designated"]],
        specified_text=prep["specified_text"],
        include_e_sentence=ctx.cfg.include_e_sentence,
    )


def targeted_part(prep):
    """The EDT statements part of the block (what EDT adds to ED), for the row's sha."""
    return PB.render_targeted([s for _, s in prep["targeted"]])


# ----------------------------------------------------------------------------- mock scripts


def _h(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest(), 16)


MOCK_MODES = (
    "confirm_q0",
    "revise_answer",
    "probe_then_confirm",
    "candidate_execute_answer",
    "no_submission",
    "exec_error",
)


def mock_review_script(cp, arm, mode=None):
    """Return (mode, scripted mock replies) for a mock review episode of this checkpoint and arm."""
    q0 = cp["q0_event"]["payload"]["candidate_id"]
    body = cp["q0_sql"].strip().rstrip(";")
    variant = f"SELECT * FROM ({body}) mock_query LIMIT 1001"
    mode = mode or MOCK_MODES[_h(cp["checkpoint_id"], arm) % len(MOCK_MODES)]
    script = {
        "confirm_q0": [f'ANSWER {{"candidate_id":"{q0}"}}'],
        "revise_answer": ["ANSWER " + variant, 'ANSWER {"candidate_id":"c2"}'],
        "probe_then_confirm": ["PROBE SELECT 1", f'ANSWER {{"candidate_id":"{q0}"}}'],
        "candidate_execute_answer": [
            f'CANDIDATE {{"sql":{json.dumps(variant)},"parent_candidate_ids":["{q0}"],"operation":"revise"}}',
            "EXECUTE c2",
            'ANSWER {"candidate_id":"c2"}',
        ],
        "no_submission": ["I think the query is fine."],
        "exec_error": ["ANSWER SELECT mock0_no_such_column FROM mock0_no_such_table", 'ANSWER {"candidate_id":"c2"}'],
    }[mode]
    return mode, script


def mock_question_prefix(prep, arm):
    """EDQ/EDN: 0-3 questions then DONE (h % 4), questions built from the designated question texts (+ a generic one).
    0 questions = DONE on the first question turn (the instruction-not-followed path)."""
    qs = [q for _, q, _ in prep["designated"]] + ["Is there any convention for this request that I should follow?"] * 3
    n = {0: 3, 1: 2, 2: 1, 3: 0}[_h(prep["cp"]["checkpoint_id"], "questions") % 4]  # same count for EDQ and EDN
    return n, [f"ASK {q}" for q in qs[:n]] + (["DONE"] if n < 3 else [])


# ----------------------------------------------------------------------------- one arm


def run_arm(ctx: Context, prep, arm, mock_mode=None):
    """Run one review episode for a checkpoint and arm, execute the final SQL, and return the record row."""
    cfg = ctx.cfg
    cp, lcp = prep["cp"], prep["lcp"]
    block = build_block(ctx, prep, arm)
    stats_probe, stats_final = Counter(), Counter()
    probe = RL.PreviewProbeTool(X.make_executor(cp, ctx.resources, cfg, stats_probe, role="probe"))
    scope = cache_scope(cfg, cp["checkpoint_id"], arm)
    mode = None
    n_mock_q = None
    safe = _safe(cp["checkpoint_id"])
    if ctx.live:
        llm = CL.make_real_client(
            cp,
            live=ctx.live,
            cache_path=ctx.out / "cache" / f"{safe}.{arm}.model.json",
            scope=scope,
            ledger=ctx.ledger,
        )
    else:
        mode, script = mock_review_script(cp, arm, mock_mode)
        if arm in CFG.QUESTION_ARMS:
            n_mock_q, pre = mock_question_prefix(prep, arm)
            script = pre + script
        llm = CL.MockClient(script, model=cp["model"])
        if ctx.ledger is not None:  # mock behind the ledger: exercises the cap without a provider
            llm = CL.GuardedClient(llm, ctx.ledger)
    ask_tool = None
    if arm == "EDQ":
        if ctx.live:
            answerer = CL.make_real_answerer(
                cp,
                live=ctx.live,
                cache_path=ctx.out / "cache" / f"{safe}.answerer.json",
                scope=scope,
                ledger=ctx.ledger,
            )
        else:
            answerer = CL.mock_answerer
        ask_tool = CL.AnswerTool(answerer, prep["answerer_knowledge"], prep["neutral"])
    elif arm == "EDN":
        ask_tool = CL.PlaceboTool(prep["neutral"])
    t0 = time.monotonic()
    tr = RL.run_review(  # EDQ and EDN differ only in the tool that answers the questions
        lcp,
        prep["prefix"],
        block,
        llm,
        probe,
        cp["backend"],
        limits=ctx.limits,
        q0_id_answer=cfg.q0_id_answer,
        ask_tool=ask_tool,
        max_questions=CFG.QUESTION_MAX if arm in CFG.QUESTION_ARMS else 0,
    )
    errs = RL.validate_review(tr)
    # final SQL execution (full result, judge/scorer side; never shown to the model)
    final_summary, final_status = None, "no_submission"
    if tr["final_sql"] is not None:
        if tr["final_candidate_id"] == prep["q0_cid"]:
            full, is_q0 = dict(prep["q0_full"], sql=tr["final_sql"]), True
        else:
            ex_final = X.make_executor(cp, ctx.resources, cfg, stats_final, role="full")
            full, is_q0 = RL.execute_full(ex_final, tr["final_sql"]), False
        final_summary = RL.summary_of(full, RL.store_rows(ctx.out, cp["checkpoint_id"], f"{arm}.final", full))
        final_summary["final_is_q0_candidate"] = is_q0
        final_status = "exec_error" if full["error"] is not None else "ok"
    return write_records(
        ctx,
        prep,
        arm,
        block,
        tr,
        errs,
        final_summary,
        final_status,
        stats_probe,
        stats_final,
        ask_tool,
        mode,
        n_mock_q,
        round(time.monotonic() - t0, 3),
    )


def cache_scope(cfg, checkpoint_id, arm):
    """Model / answerer cache scope.  The checklist and Q0-ID keys are added only when the switch is off, so the two
    settings of a switch never share a cache entry."""
    d = {
        "v": VERSION,
        "checkpoint": checkpoint_id,
        "arm": arm,
        "env": cfg.env,
        "caps": cfg.caps,
        "e": cfg.include_e_sentence,
        "call_cap": CFG.CALL_CAP,
        "preview": CFG.PREVIEW,
    }
    if not cfg.include_checklist:
        d["checklist"] = False
    if not cfg.q0_id_answer:
        d["q0_id_answer"] = False
    return CFG.sha_json(d)


def _safe(s):
    return s.replace(":", "_")


def usage_totals(calls):
    """Return summed (prompt, completion, reasoning) token counts over the recorded LLM calls."""
    pt = ct = rt = 0
    for c in calls:
        u = c.get("usage") or {}
        pt += u.get("prompt_tokens") or 0
        ct += u.get("completion_tokens") or 0
        rt += u.get("reasoning_tokens") or 0
    return pt, ct, rt


def db_counts(tr, stats_probe, stats_final):
    """DB statements of one episode.  From events (what was issued) and from the executors (what reached the DB)."""
    c = Counter()
    for e in tr["events"]:
        if e["kind"] == "tool_result" and e.get("channel") == "probe":
            who = "system" if e.get("issued_by") == "system" else "model"
            c[f"{who}_{e.get('action', '?').lower()}"] += 1
    final_exec = stats_final.get("statements", 0)
    return {
        "issued_by_model": {k[6:]: v for k, v in c.items() if k.startswith("model_")},
        "issued_by_system_in_review": {k[7:]: v for k, v in c.items() if k.startswith("system_")},
        "review_statements_total": sum(c.values()),
        "final_full_execution": final_exec,
        "executor_review": dict(stats_probe),
        "executor_final": dict(stats_final),
        "q0_system_execution_shared": 1,
    }


def question_statuses(tr):
    """Statuses of the question turns; DONE on the FIRST question turn is recorded as a distinct status (the turn's
    instruction allows only ASK; the loop accepts DONE and moves on to the review)."""
    out = []
    for i, q in enumerate(tr.get("question_turns") or []):
        out.append(FIRST_TURN_DONE if (i == 0 and q["status"] == "done") else q["status"])
    return out


def write_records(
    ctx,
    prep,
    arm,
    block,
    tr,
    errs,
    final_summary,
    final_status,
    stats_probe,
    stats_final,
    ask_tool,
    mode,
    n_mock_q,
    secs,
):
    """Write the episode trace and return the output row for one checkpoint and arm."""
    cfg, cp = ctx.cfg, prep["cp"]
    calls = tr["llm_calls"]
    pt, ct, rt = usage_totals(calls)
    qlog = list(getattr(ask_tool, "log", []) or [])
    answerer_pt = sum(((q.get("usage") or {}).get("prompt_tokens") or 0) for q in qlog)
    answerer_ct = sum(((q.get("usage") or {}).get("completion_tokens") or 0) for q in qlog)
    final_sql = tr["final_sql"]
    feq = None if final_sql is None else I.norm_sql(final_sql) == I.norm_sql(cp["q0_sql"])
    designated_ids = [d for d, _, _ in prep["designated"]] if arm in CFG.DESIGNATED_LIST_ARMS else []
    is_t = arm in CFG.TARGETED_ARMS
    qstat = question_statuses(tr)
    row = {
        "schema": VERSION,
        "checkpoint_id": cp["checkpoint_id"],
        "arm": arm,
        "paper_name": CFG.PAPER_NAMES[arm],
        "model_key": cp["model_key"],
        "model": cp["model"],
        "dataset": cp["dataset"],
        "item": cp["item"],
        "backend": cp["backend"],
        "mock": not ctx.live,
        "mock_mode": mode,
        "env": cfg.env,
        "caps": cfg.caps,
        "include_e_sentence": cfg.include_e_sentence,
        "include_checklist": cfg.include_checklist,
        "review_instruction_sha256": CFG.sha_text(ctx.instruction),
        "q0_id_answer": cfg.q0_id_answer,
        "q0_id_rejections": sum(
            1 for e in tr["events"] if e["kind"] == "rejected" and e.get("error") == PB.Q0_ID_REJECT
        ),
        "e_signal": e_signal(cp, cfg.include_e_sentence) if arm != "S" else None,
        "q0_ex": cp["q0_ex"],
        "q0_ex_reason": cp["q0_ex_reason"],
        "q0_sql_sha256": cp["q0_sql_sha256"],
        "q0_sql": cp["q0_sql"],
        "q0_execution_summary": RL.summary_of(prep["q0_full"], prep["q0_path"]),
        "q0_state": q0_state(prep["q0_full"]),
        # Q0 execution exactly as shown to the model in the review turn (the system event in the common block).
        # NOT the rendering the agent saw while generating Q0.
        "q0_execution": {
            "sql": cp["q0_sql"],
            "output": prep["exec_event"]["model_visible_output"],
            "error": prep["exec_event"]["error"],
        },
        "q0_columns": prep["q0_columns"],
        "q0_rows_total": prep["q0_full"]["n_rows"],
        "q0_rows_over_cap": not prep["q0_full"]["complete"] if prep["q0_full"]["error"] is None else None,
        "repair_statements": [
            {
                "sql": e["payload"],
                "output": e.get("model_visible_output") if e.get("error") is None else f"ERROR: {e['error']}",
                "action": e.get("action"),
                "issued_by": e.get("issued_by") or "model",
                "event_id": e["event_id"],
            }
            for e in tr["events"]
            if e["kind"] == "tool_result" and e.get("channel") == "probe"
        ],
        "q0_exec_event_sha256": CFG.sha_json(prep["exec_event"]),
        "common_block_sha256": CFG.sha_text(prep["prefix"]),
        "context_hash": prep["context_hash"],
        "arm_block_text": block,
        "arm_block_sha256": CFG.sha_text(block),
        "first_prompt_sha256": calls[0]["prompt_sha256"] if calls else None,
        "designated_decision_ids": designated_ids,
        "designated_text_sources": sorted({s for _, _, s in prep["designated"]}) if designated_ids else [],
        "designated_dropped": prep["designated_dropped"] if arm in CFG.DESIGNATED_LIST_ARMS else [],
        "q0_info_counts": prep["info_counts"],
        "specified_text_sha256": (
            CFG.sha_text(prep["specified_text"]) if (arm == "EF" and prep["specified_text"]) else None
        ),
        # EDT only (None for every other arm): the statements part EDT adds after the ED list
        "targeted_block_sha256": CFG.sha_text(targeted_part(prep)) if is_t else None,
        "targeted_n_statements": len(prep["targeted"]) if is_t else None,
        "targeted_decision_ids": [d for d, _ in prep["targeted"]] if is_t else None,
        "targeted_statement_source": f"{ctx.revision['env']}:ask_answers.specified_statement" if is_t else None,
        "answerer_knowledge_sha256": CFG.sha_text(prep["answerer_knowledge"]) if arm == "EDQ" else None,
        "answerer_knowledge_chars": len(prep["answerer_knowledge"]) if arm == "EDQ" else None,
        "questions": [q["question"] for q in qlog],
        "answers": [q["answer"] for q in qlog],
        "answer_gates": [q["gate"] for q in qlog],
        "n_questions": len(qlog),
        "question_statuses": qstat,
        "first_question_turn_followed_instruction": (qstat[0] == "asked") if qstat else None,
        "n_mock_questions_scripted": n_mock_q,
        "llm_calls": len(calls),
        "llm_calls_cap": CFG.CALL_CAP,
        "action_units_cap": CFG.ACTION_UNITS,
        "question_turns_used": len(qstat),
        "question_turns_max": CFG.QUESTION_MAX if arm in CFG.QUESTION_ARMS else 0,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "reasoning_tokens": rt,
        "calls": [
            {
                "turn": c["turn_index"],
                "prompt_sha256": c["prompt_sha256"],
                "prompt_chars": c["prompt_chars"],
                "max_output_tokens": c["requested_max_output_tokens"],
                "finalization": c["finalization"],
                "finalization_reason": c["finalization_reason"],
                "prompt_tokens": (c.get("usage") or {}).get("prompt_tokens"),
                "completion_tokens": (c.get("usage") or {}).get("completion_tokens"),
                "error": c.get("error"),
            }
            for c in calls
        ],
        "answerer_calls": sum(1 for q in qlog if q.get("usage") is not None),
        "answerer_prompt_tokens": answerer_pt,
        "answerer_completion_tokens": answerer_ct,
        "action_units": tr["counts"]["action_units"],
        "db_statements": db_counts(tr, stats_probe, stats_final),
        "final_sql": final_sql,
        "final_sql_sha256": CFG.sha_text(final_sql) if final_sql else None,
        "final_status": final_status,
        "final_equals_q0": feq,
        "final_execution": final_summary,
        "final_candidate_id": tr["final_candidate_id"],
        "final_unexecuted": tr["final_unexecuted"],
        "terminated_by": tr["terminated_by"],
        "validation_errors": errs,
        "secs": secs,
    }
    tpath = CFG.assert_inside(ctx.out / "traces" / _safe(cp["checkpoint_id"]) / f"{arm}.json")
    tpath.parent.mkdir(parents=True, exist_ok=True)
    trace = {
        **row,
        "config": cfg.as_dict(),
        "system_prompt_sha256": CFG.sha_text(AGENT_SYSTEM),
        "designated_texts": (
            [{"decision_id": d, "text": q, "source": s} for d, q, s in prep["designated"]]
            if arm in CFG.DESIGNATED_LIST_ARMS
            else []
        ),
        "targeted_statements": [{"decision_id": d, "statement": s} for d, s in prep["targeted"]] if is_t else [],
        "neutral_reply": prep["neutral"],
        "agent_neutral_reply_not_used": prep["agent_neutral_reply"],
        "review_instruction_text": ctx.instruction,
        "question_log": qlog,
        "review": {k: v for k, v in tr.items()},
        "common_block_text_chars": len(prep["prefix"]),
    }
    tpath.write_text(json.dumps(trace, ensure_ascii=False, default=str))
    row["trace_path"] = str(tpath.relative_to(ctx.out))
    return row


# ----------------------------------------------------------------------------- driver


def process_checkpoint(ctx, cp, arms, mock_modes, done):
    """All arms of one checkpoint -> (rows in arm order, skipped).  ``done``: rows already finished (resume)."""
    cid = cp["checkpoint_id"]
    have = {a: done[(cid, a)] for a in arms if (cid, a) in done}
    todo = [a for a in arms if a not in have]
    rows, skipped = dict(have), []
    if todo and not ctx.stop.is_set():
        try:
            prep = prepare(ctx, cp)
        except X.SkipCheckpoint as s:
            return [], [{"checkpoint_id": cid, "arm": None, "reason": s.reason}]
        except RL.FatalStop as stop:
            ctx.stop.set()
            ctx.stopped_by_cap = ctx.stopped_by_cap or {
                "checkpoint_id": cid,
                "arm": None,
                "message": str(stop),
                "kind": "backend",
            }
            return [rows[a] for a in arms if a in rows], [
                {"checkpoint_id": cid, "arm": None, "reason": "stopped_by_backend_refusal"}
            ]
        for arm in todo:
            ok, why = eligible(arm, prep)
            if not ok:
                skipped.append({"checkpoint_id": cid, "arm": arm, "reason": why})
                continue
            if ctx.stop.is_set():
                skipped.append({"checkpoint_id": cid, "arm": arm, "reason": "stopped_by_cost_cap"})
                continue
            try:
                row = run_arm(ctx, prep, arm, (mock_modes or {}).get((cid, arm)))
            except RL.BudgetStop as stop:  # hard USD cap: stop the whole run, keep what is finished
                ctx.stop.set()
                ctx.stopped_by_cap = ctx.stopped_by_cap or {"checkpoint_id": cid, "arm": arm, "message": str(stop)}
                skipped.append({"checkpoint_id": cid, "arm": arm, "reason": "stopped_by_cost_cap"})
                continue
            except RL.FatalStop as stop:  # a backend raised (e.g. byte budget): same handling, own reason
                ctx.stop.set()
                ctx.stopped_by_cap = ctx.stopped_by_cap or {
                    "checkpoint_id": cid,
                    "arm": arm,
                    "message": str(stop),
                    "kind": "backend",
                }
                skipped.append({"checkpoint_id": cid, "arm": arm, "reason": "stopped_by_backend_refusal"})
                continue
            rows[arm] = row
            if ctx.partial is not None:
                with ctx.sink_lock, ctx.partial.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    elif todo:
        skipped += [{"checkpoint_id": cid, "arm": a, "reason": "stopped_by_cost_cap"} for a in todo]
    return [rows[a] for a in arms if a in rows], skipped


def run(ctx: Context, checkpoints, arms=None, mock_modes=None, per_model_concurrency=1, done=None):
    """-> (rows, skipped) in input order x arm order, whatever the concurrency."""
    arms = tuple(arms or ctx.cfg.arms)
    done = done or {}
    models = sorted({c["model_key"] for c in checkpoints})
    sems = {m: threading.Semaphore(max(1, per_model_concurrency)) for m in models}

    def work(cp):
        with sems[cp["model_key"]]:
            return process_checkpoint(ctx, cp, arms, mock_modes, done)

    if per_model_concurrency <= 1:
        results = [process_checkpoint(ctx, cp, arms, mock_modes, done) for cp in checkpoints]
    else:
        with ThreadPoolExecutor(max_workers=per_model_concurrency * max(1, len(models))) as pool:
            results = list(pool.map(work, checkpoints))  # map keeps input order
    rows = [r for rs, _ in results for r in rs]
    skipped = [s for _, sk in results for s in sk]
    return rows, skipped


def load_partial(path):
    """Return rows already in a partial JSONL file, keyed by (checkpoint_id, arm)."""
    done = {}
    if path.exists():
        for r in I.jl(path):
            done[(r["checkpoint_id"], r["arm"])] = r
    return done


def write_jsonl(path, rows):
    """Write rows as JSON lines to a path inside the writable folder."""
    p = CFG.assert_inside(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows), encoding="utf-8")


def main(argv=None):
    """Command-line entry point: parse options, run the selected arms, and write the outputs."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", type=Path, default=CFG.CHECKPOINTS)
    ap.add_argument("--ids", type=Path, help="file with one checkpoint_id per line (default: all)")
    ap.add_argument("--out", type=Path, default=CFG.HARNESS / "runs" / "mock", help="Output folder inside refinement/")
    ap.add_argument(
        "--info-state",
        type=Path,
        help="JSON lines (model_key, item, decision_id, group) for Q0 runs other than the paper's Default runs; "
        "default: built from annotations/ and the Section 4 judge labels",
    )
    ap.add_argument("--caps", default=CFG.DEFAULT_CAPS, choices=sorted(CFG.CAPS))
    ap.add_argument("--arms", default=",".join(CFG.ARMS))
    ap.add_argument("--no-e-sentence", action="store_true")
    ap.add_argument(
        "--no-checklist",
        action="store_true",
        help="every arm: replace the Checklist part of the common review instruction by one line",
    )
    ap.add_argument(
        "--no-q0-id-answer",
        action="store_true",
        help="arms without question turns: Q0 cannot be kept by naming its candidate ID (write its SQL text instead)",
    )
    ap.add_argument("--mysql", default="off", choices=CFG.MYSQL_MODES)
    # BigQuery is a plug-in.  Only when --bigquery appears on the command line is refinement/bigquery_backend.py imported; it then
    # owns the --bigquery / --bq-* options, its own gate and byte budgets (bigquery_backend.add_cli_args / configure / register).
    bx = None
    if any(x == "--bigquery" or x.startswith("--bigquery=") for x in (argv if argv is not None else sys.argv[1:])):
        try:
            import bigquery_backend as bx
        except ImportError:
            bx = None
    if bx is not None and hasattr(bx, "add_cli_args"):
        bx.add_cli_args(ap)
    else:
        ap.add_argument(
            "--bigquery",
            default="off",
            choices=CFG.BIGQUERY_MODES,
            help='"on" needs a registered "bigquery" backend (refinement/bigquery_backend.py); default off = skipped',
        )
    ap.add_argument("--answerer-knowledge", default="specified", choices=("specified", "ask_answers"))
    ap.add_argument("--per-model-concurrency", type=int, default=CFG.PER_MODEL_CONCURRENCY)
    ap.add_argument(
        "--resume", action="store_true", help="skip (checkpoint, arm) rows already in <out>/rows.partial.jsonl"
    )
    ap.add_argument(
        "--live", action="store_true", help="real model calls; also needs REFINEMENT_ALLOW_LIVE=1"
    )
    ap.add_argument(
        "--mock-modes",
        default="",
        help="mock only: comma list of mock review modes cycled over (checkpoint, arm) "
        f"instead of the hash-based choice; modes: {','.join(MOCK_MODES)}",
    )
    ap.add_argument(
        "--estimate", action="store_true", help="mock run, then print the live-trial projection (no call of any kind)"
    )
    ap.add_argument(
        "--cost-cap-usd",
        type=float,
        default=0.0,
        help="hard cap: recorded spend (agent models + answerer) never exceeds this; required > 0 with --live",
    )
    a = ap.parse_args(argv)
    if a.estimate and a.live:
        ap.error("--estimate is a dry projection; it cannot be combined with --live")
    cfg = CFG.HarnessConfig(
        caps=a.caps,
        include_e_sentence=not a.no_e_sentence,
        include_checklist=not a.no_checklist,
        q0_id_answer=not a.no_q0_id_answer,
        mysql=a.mysql,
        bigquery=a.bigquery,
        answerer_knowledge=a.answerer_knowledge,
        out_dir=str(a.out),
        arms=tuple(x for x in a.arms.split(",") if x),
    )
    if bx is not None and hasattr(bx, "configure"):
        bx.configure(bx.settings_from_args(a))
        bx.register(X.register_backend)
    ctx = Context(cfg, live=a.live, info_state=a.info_state)
    ctx.partial = CFG.assert_inside(ctx.out / "rows.partial.jsonl")
    ctx.out.mkdir(parents=True, exist_ok=True)
    if ctx.partial.exists() and not a.resume:
        if a.live:
            raise SystemExit(f"{ctx.partial} exists: pass --resume to continue that run, or choose another --out")
        ctx.partial.unlink()
    done = load_partial(ctx.partial) if a.resume else {}
    if a.live:
        ctx.ledger = CL.make_ledger(ctx.out / "ledger.json", a.cost_cap_usd, live=a.live, stop=RL.BudgetStop)
        CL.apply_request_timeout(CFG.REQUEST_TIMEOUT_S)
    cps = I.load_checkpoints(a.checkpoints)
    if a.ids:
        want = [l.strip() for l in a.ids.read_text().splitlines() if l.strip()]
        by = {c["checkpoint_id"]: c for c in cps}
        cps = [by[w] for w in want]
    forced = None
    if a.mock_modes:
        if a.live:
            ap.error("--mock-modes is for mock runs only")
        modes = [m for m in a.mock_modes.split(",") if m]
        if any(m not in MOCK_MODES for m in modes):
            ap.error(f"unknown mock mode in {modes}")
        forced = {
            (c["checkpoint_id"], arm): modes[(i + j) % len(modes)]
            for i, c in enumerate(cps)
            for j, arm in enumerate(cfg.arms)
        }
    rows, skipped = run(ctx, cps, mock_modes=forced, per_model_concurrency=a.per_model_concurrency, done=done)
    write_jsonl(ctx.out / "rows.jsonl", rows)
    write_jsonl(ctx.out / "skipped.jsonl", skipped)
    (CFG.assert_inside(ctx.out / "config.json")).write_text(
        json.dumps(
            {
                "version": VERSION,
                "config": cfg.as_dict(),
                "live": a.live,
                "n_rows": len(rows),
                "n_skipped": len(skipped),
                "n_resumed": len(done),
                "stopped_by_cap": ctx.stopped_by_cap,
                "cost_cap_usd": a.cost_cap_usd,
                "per_model_concurrency": a.per_model_concurrency,
                "request_timeout_s": CFG.REQUEST_TIMEOUT_S,
                "request_retries": CFG.REQUEST_RETRIES,
                "prices_usd_per_mtok": CFG.PRICES,
                "prices_status": CFG.PRICES_STATUS,
                "ledger": (
                    None if ctx.ledger is None else {"spent_usd": ctx.ledger.spent, "refused_calls": ctx.ledger.refused}
                ),
                "bigquery": (
                    None
                    if bx is None or not hasattr(bx, "backend") or getattr(a, "bigquery", "off") != "on"
                    else bx.backend().summary()
                ),
                "neutral_reply": PB.NEUTRAL_REPLY,
                "agent_neutral_reply": {b: r["neutral_reply"] for b, r in ctx.resources.items()},
            },
            indent=1,
            ensure_ascii=False,
            default=str,
        )
    )
    print(
        json.dumps(
            {
                "rows": len(rows),
                "resumed": len(done),
                "skipped": Counter(s["reason"] for s in skipped),
                "stopped_by_cap": ctx.stopped_by_cap,
            },
            default=str,
        )
    )
    if a.estimate:
        import estimate

        estimate.main(["--run", str(ctx.out)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
