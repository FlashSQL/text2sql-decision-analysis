"""The review loop of the refinement harness, with the helpers that build its context and execute SQL.

Prompt of every review call:
    prefix = captured Q0 prompt + "\\n" + POST_Q0_HEADER + "\\n" + json([Q0 registration event, system execution of Q0])
             + "\\n\\n" + review instruction (with the Q0 candidate ID) + "\\n"          (build_context; same in every arm)
    prompt = prefix + "\\n" + arm block + per-turn header + "\\n" + REVIEW_EVENTS_HEADER + "\\n" + json(review events)

The per-turn header is the action list of core.base_loop.instructions (channel "probe" only).  With question turns
(Clarification arms) the first calls carry the question-turn header instead.  Every arm has the same call cap and the
same number of DB actions (settings.CALL_CAP, settings.ACTION_UNITS).

A submitted query that was never executed in the review is not accepted at once: the system executes it, shows the
result and asks for ANSWER again on the next call.  On the last call an unexecuted submission is accepted and flagged
``final_unexecuted``.  Keeping Q0 is accepted at once (the system executed Q0 before the review).
"""

from __future__ import annotations

import gzip
import json
import time

import sqlparse

import settings as CFG  # also puts agent_env/ on sys.path for core.*
import prompt_blocks as PB
from core.base_loop import StudyLimits, digest, instructions
from core.db import _read_only_query
from core.episode import clean_sql
from core.tools import ToolResult, strip_sql_fence

DIALECTS = {"sqlite": "SQLite", "mysql": "MySQL", "bigquery": "BigQuery"}
FULL_ROW_CAP = 100_000  # rows fetched and stored for the system execution of Q0 and of the final SQL (scoring side)
REVIEW_CHANNELS = ("probe",)


class BudgetStop(Exception):
    """Raised by the cost ledger before a call that could pass the USD cap; the loop lets it propagate."""


class FatalStop(BaseException):
    """Raised through the loop (which catches Exception around tool calls) when a backend RAISES instead of returning
    an error, e.g. a byte-budget refusal.  The episode is dropped and the run stops."""


def limits_for(caps):
    """Output-token caps of the review calls for a settings.CAPS key."""
    return StudyLimits(**CFG.CAPS[caps])


def visible(event):
    """The event as shown to the model (raw payload and tool metadata removed)."""
    return {k: v for k, v in event.items() if k not in ("raw_payload", "tool_meta")}


# ----------------------------------------------------------------------------- full executions (scoring side)


def execute_full(executor, sql):
    """Full result of one SQL (trailing ';' stripped), capped at FULL_ROW_CAP rows.  Never shown to the model."""
    t0 = time.monotonic()
    body = sql.strip().rstrip(";")
    rows, err = executor.execute_capped(body, FULL_ROW_CAP)
    complete = rows is not None and len(rows) <= FULL_ROW_CAP
    rows = None if rows is None else [list(r) for r in rows[:FULL_ROW_CAP]]
    rows = None if rows is None else json.loads(json.dumps(rows, default=str))
    return {
        "sql": sql,
        "error": err,
        "rows": rows,
        "n_rows": None if rows is None else len(rows),
        "complete": complete,
        "rows_sha256": None if rows is None else digest(rows),
        "multiset_sha256": None if rows is None else digest(sorted(json.dumps(r, sort_keys=True) for r in rows)),
        "executor_meta": dict(getattr(executor, "last_meta", {}) or {}),
        "latency_ms": round((time.monotonic() - t0) * 1000, 3),
    }


def store_rows(out_dir, cpid, name, result):
    """Write a full result to <out>/rows/<checkpoint>/<name>.json.gz and return its path relative to <out>."""
    path = out_dir / "rows" / cpid.replace(":", "_") / f"{name}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False)
    return str(path.relative_to(out_dir))


def summary_of(result, path):
    """Short record of a full result (no rows)."""
    return {k: result[k] for k in ("error", "n_rows", "complete", "rows_sha256", "multiset_sha256", "latency_ms")} | {
        "rows_path": path,
        "executor_status": result["executor_meta"].get("status"),
        "bytes": result["executor_meta"].get("total_bytes_processed")
        or result["executor_meta"].get("estimated_bytes_processed"),
    }


# ----------------------------------------------------------------------------- execution results as shown to the model


def preview_of(columns, rows, error, cap):
    """(model_visible_output | None, error | None, info) for one execution fetched with ``execute_capped(sql, cap)``."""
    if error is not None:
        return None, error, {"n_rows_fetched": None, "over_cap": None, "columns": None}
    rows = json.loads(json.dumps([list(r) for r in rows], default=str))
    over = len(rows) > cap
    text = PB.render_preview(
        columns,
        rows[:cap] if over else rows,
        over_cap=over,
        max_rows=CFG.PREVIEW["max_rows"],
        cell_max_chars=CFG.PREVIEW["cell_max_chars"],
        max_chars=CFG.PREVIEW["max_chars"],
        count_cap=cap,
    )
    return text, None, {"n_rows_fetched": min(len(rows), cap), "over_cap": over, "columns": columns}


class PreviewProbeTool:
    """Executes PROBE / EXECUTE / CHECK statements and the system's execution of a submitted query.  Read-only guard;
    the SQL is executed unchanged (fetch capped at count_cap + 1 rows only to count them); the result is rendered by
    the common preview rule."""

    def __init__(self, executor):
        self.executor = executor

    def invoke(self, sql):
        sql = strip_sql_fence(sql)
        try:
            safe, reason = _read_only_query(sql)
        except Exception as exc:  # noqa: BLE001 - unparsable SQL
            return ToolResult(
                output=None, error=f"read-only guard: {type(exc).__name__}: {exc}"[:200], meta={"guard": "parse_error"}
            )
        if not safe:
            return ToolResult(output=None, error=reason, meta={"guard": "rejected"})
        cap = CFG.PREVIEW["count_cap"]
        t0 = time.monotonic()
        try:
            rows, err = self.executor.execute_capped(sql, cap)
        except Exception as exc:  # noqa: BLE001 - a backend refusal is not a database error
            raise FatalStop(f"{type(exc).__name__}: {exc}") from exc
        out, err, info = preview_of(self.executor.last_columns, rows, err, cap)
        meta = dict(
            getattr(self.executor, "last_meta", {}) or {},
            db_latency_ms=round((time.monotonic() - t0) * 1000, 3),
            **info,
        )
        meta["raw_payload"] = {
            "output": out,
            "error": err,
            "n_rows_fetched": info["n_rows_fetched"],
            "over_cap": info["over_cap"],
        }
        return ToolResult(output=out, error=err, meta=meta)


# ----------------------------------------------------------------------------- common context


def system_exec_event(cp, q0_cid, q0_full, columns):
    """The system's execution of Q0, the second event of the common block."""
    rows, err = q0_full["rows"], q0_full["error"]
    cap = FULL_ROW_CAP
    if err is None:
        over = not q0_full["complete"]
        output = PB.render_preview(
            columns,
            rows,
            over_cap=over,
            max_rows=CFG.PREVIEW["max_rows"],
            cell_max_chars=CFG.PREVIEW["cell_max_chars"],
            max_chars=CFG.PREVIEW["max_chars"],
            count_cap=cap,
        )
    else:
        output = None
    return {
        "event_id": f"e{cp['cutoff'] + 2}",
        "turn_index": cp["q0_turn_index"],
        "kind": "tool_result",
        "payload": q0_cid,
        "action": "EXECUTE",
        "channel": "probe",
        "sql_role": "candidate",
        "candidate_id": q0_cid,
        "action_cost": 0,
        "issued_by": "system",
        "model_visible_output": output,
        "model_visible_sha256": digest({"output": output, "error": err}),
        "error": err,
    }


def build_context(cp, exec_event, instruction):
    """-> (prefix, its digest).  ``instruction``: prompt_blocks.review_instruction(...), with ``{cid}`` placeholders."""
    cid = cp["q0_event"]["payload"]["candidate_id"]
    prefix = (
        cp["captured_q0_prompt"]
        + "\n"
        + PB.POST_Q0_HEADER
        + "\n"
        + json.dumps([cp["q0_event"], exec_event], ensure_ascii=False)
        + "\n\n"
        + instruction.format(cid=cid)
        + "\n"
    )
    return prefix, digest(prefix)


# ----------------------------------------------------------------------------- review episode


def run_review(
    cp,
    prefix,
    block,
    llm,
    probe_tool,
    dialect,
    *,
    limits,
    call_cap=CFG.CALL_CAP,
    action_units=CFG.ACTION_UNITS,
    q0_id_answer=True,
    ask_tool=None,
    max_questions=0,
):
    """One review episode of at most ``call_cap`` model calls and ``action_units`` DB actions.

    ``q0_id_answer=False``: the per-turn ANSWER line loses its candidate-ID clause, and an ANSWER naming the Q0
    candidate ID before the last call is rejected (no action charged); Q0 can still be kept by writing its SQL text.
    ``ask_tool``: question turns first (Clarification arms).  Up to ``max_questions`` calls carry the question-turn
    header and accept only ASK <question> or DONE; ASK is answered by ``ask_tool`` and costs no DB action.  The first
    DONE or any other reply ends the question phase; the review turns follow inside the same call cap.
    """
    asking = ask_tool is not None
    q0c = dict(cp["q0_event"]["payload"])
    candidates = [dict(q0c, origin="original_trace_q0")]
    by_id = {q0c["candidate_id"]: candidates[0]}
    executed_sql = {clean_sql(q0c["sql"])}  # SQL texts whose execution result the model has seen
    next_event = cp["cutoff"] + 3
    events, calls, transcript = [], [], []
    counts = {"probe": 0}
    if asking:
        counts["ask"] = 0
    counts.update(
        {
            "llm_turns": 0,
            "action_units": 0,
            "action_attempts": 0,
            "rejected": 0,
            "completion_tokens_observed": 0,
            "prompt_tokens_observed": 0,
            "output_tokens_budget_charged": 0,
            "usage_missing_calls": 0,
            "system_executions": 0,
            "deferred_answers": 0,
        }
    )
    final_id = final_sql = error = None
    final_unexecuted = reask_invalid = False
    pending = None  # candidate id awaiting a re-submission after the system executed it
    termination = "llm_budget"
    question_turns = []  # one record per question turn
    q_open = asking  # question phase still open

    def add(kind, payload=None, **fields):
        nonlocal next_event
        e = {
            "event_id": f"e{next_event}",
            "turn_index": counts["llm_turns"] - 1,
            "kind": kind,
            "payload": payload,
            **fields,
        }
        next_event += 1
        events.append(e)
        transcript.append(visible(e))
        return e

    def charge():
        actual = 1 if counts["action_units"] < action_units else 0
        counts["action_attempts"] += 1
        counts["action_units"] += actual
        return actual

    def reject(verb, payload, reason, units=1):
        cost = charge() if units else 0
        counts["rejected"] += 1
        add("rejected", payload, action=verb, error=reason, action_cost=cost)

    def register(obj):
        if not isinstance(obj, dict) or not isinstance(obj.get("sql"), str) or not obj["sql"].strip():
            raise ValueError("candidate needs nonempty sql")
        sql = strip_sql_fence(obj["sql"].strip())
        st = sqlparse.parse(sql)
        if len(st) != 1 or st[0].get_type() != "SELECT":
            raise ValueError("candidate must contain exactly one SELECT/WITH answer query")
        safe, reason = _read_only_query(sql)
        if not safe:
            raise ValueError(f"candidate read-only guard: {reason}")
        sql = clean_sql(sql)
        parents = obj.get("parent_candidate_ids", [])
        if not isinstance(parents, list) or any(p not in by_id for p in parents):
            raise ValueError("parents must refer to already registered candidate IDs")
        op = obj.get("operation", "revise" if parents else "generate")
        if (
            (op == "generate" and parents)
            or (op == "revise" and len(parents) != 1)
            or (op == "combine" and len(parents) < 2)
            or op not in ("generate", "revise", "combine")
        ):
            raise ValueError("operation does not match declared parents")
        c = {
            "candidate_id": f"c{len(candidates) + 1}",
            "sql": sql,
            "parent_candidate_ids": parents,
            "operation": op,
            "base_candidate_id": None,
            "branch_id": "main",
            "source_state_id": f"review:{counts['llm_turns'] - 1}",
            "registered_before_event": f"e{next_event}",
        }
        candidates.append(c)
        by_id[c["candidate_id"]] = c
        add("candidate_registered", c, sql_role="candidate", action_cost=0)
        return c["candidate_id"]

    def record_tool(verb, request, channel, role, cand, cost, result, **extra):
        meta = dict(result.meta)
        raw = meta.pop("raw_payload", {"output": result.output, "error": result.error})
        add(
            "tool_result",
            request,
            action=verb,
            channel=channel,
            sql_role=role,
            candidate_id=cand,
            action_cost=cost,
            **extra,
            raw_payload=raw,
            raw_payload_sha256=digest(raw),
            model_visible_output=result.output,
            model_visible_sha256=digest({"output": result.output, "error": result.error}),
            error=result.error,
            tool_meta=meta,
        )

    def run_tool(verb, request, role, cand, cost, **extra):
        try:
            result = probe_tool.invoke(request)
        except Exception as exc:  # noqa: BLE001
            result = ToolResult(None, error=f"{type(exc).__name__}: {str(exc)[:300]}")
        record_tool(verb, request, "probe", role, cand, cost, result, **extra)
        if verb == "EXECUTE":
            executed_sql.add(clean_sql(by_id[cand]["sql"]))

    def run_ask(question, cost):
        try:
            result = ask_tool.invoke(question)
        except BudgetStop:
            raise
        except Exception as exc:  # noqa: BLE001
            result = ToolResult(None, error=f"{type(exc).__name__}: {str(exc)[:300]}")
        record_tool("ASK", question, "ask", None, None, cost, result)

    def accept(cid, *, unexecuted=False):
        nonlocal final_id, final_sql, final_unexecuted, termination
        final_id, final_sql, final_unexecuted = cid, by_id[cid]["sql"], unexecuted
        fields = {"final_unexecuted": True} if unexecuted else {}
        add("final_submitted", {"candidate_id": final_id, "sql": final_sql}, sql_role="final", action_cost=0, **fields)
        termination = "answer"

    for turn in range(call_cap):
        last_call = turn == call_cap - 1
        remaining = int(action_units) - counts["action_units"]
        output_left = limits.episode_output_tokens - counts["output_tokens_budget_charged"]
        reason = (
            "llm_budget"
            if last_call
            else "answer_after_system_execute"
            if pending is not None
            else "action_budget"
            if remaining == 0
            else "output_budget"
            if output_left <= limits.finalization_output_tokens
            else None
        )
        forced = reason is not None
        cap = min(
            limits.per_call_output_tokens, output_left if forced else output_left - limits.finalization_output_tokens
        )
        cap = max(cap, 1)
        qturn = q_open and turn < max_questions
        if qturn:
            header = PB.question_turn_header(turn, call_cap - turn)
        else:
            header = instructions(DIALECTS[dialect], REVIEW_CHANNELS, remaining, call_cap - turn, forced)
            if not q0_id_answer:
                header = PB.strip_answer_id_clause(header)
        prompt = (
            prefix + "\n" + block + header + "\n" + PB.REVIEW_EVENTS_HEADER + "\n" + json.dumps(transcript, ensure_ascii=False)
        )
        call = {
            "turn_index": turn,
            "prompt": prompt,
            "prompt_sha256": digest(prompt),
            "prompt_chars": len(prompt),
            "context_event_ids": [e["event_id"] for e in transcript],
            "requested_max_output_tokens": cap,
            "finalization": forced,
            "finalization_reason": reason,
            "response_text": None,
            "usage": None,
        }
        calls.append(call)
        counts["llm_turns"] += 1
        try:
            text = llm(prompt, max_output_tokens=cap, turn_index=turn)
            usage = llm.last_usage
        except BudgetStop:
            raise
        except Exception as exc:  # noqa: BLE001
            call["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            counts["usage_missing_calls"] += 1
            counts["output_tokens_budget_charged"] += cap
            error, termination = call["error"], "provider_error"
            break
        call.update(response_text=text, usage=usage, cache_hit=bool(getattr(llm, "last_cache_hit", False)))
        obs = (usage or {}).get("completion_tokens")
        if isinstance(obs, int) and obs >= 0:
            counts["completion_tokens_observed"] += obs
            counts["output_tokens_budget_charged"] += obs
        else:
            counts["usage_missing_calls"] += 1
            counts["output_tokens_budget_charged"] += cap
        if isinstance((usage or {}).get("prompt_tokens"), int):
            counts["prompt_tokens_observed"] += usage["prompt_tokens"]
        parts = (text or "").strip().split(None, 1)
        verb, payload = (parts[0], parts[1].strip()) if len(parts) == 2 else ((parts[0] if parts else ""), "")
        try:
            if qturn:
                rec_q = {"turn": turn, "response_text": text, "status": None, "question": None}
                question_turns.append(rec_q)
                if verb == "ASK" and payload:
                    counts["ask"] += 1
                    rec_q.update(status="asked", question=payload)
                    run_ask(payload, 0)
                elif verb == "DONE" and not payload:
                    rec_q["status"] = "done"
                    q_open = False
                else:
                    rec_q["status"] = "rejected"
                    q_open = False
                    reject(verb, payload, "only ASK or DONE is allowed in a question turn", units=0)
                continue
            if verb == "ANSWER" and payload:
                if payload.startswith("{"):
                    obj = json.loads(payload)
                    if set(obj) == {"candidate_id"}:
                        if obj["candidate_id"] not in by_id:
                            raise ValueError("unknown final candidate ID")
                        cid = obj["candidate_id"]
                        if not q0_id_answer and cid == q0c["candidate_id"] and not last_call:
                            reject(verb, payload, PB.Q0_ID_REJECT, units=0)
                            continue
                    else:
                        cid = register(obj)
                else:
                    cid = register({"sql": payload})
                if clean_sql(by_id[cid]["sql"]) in executed_sql:
                    accept(cid)
                    break
                if last_call:
                    accept(cid, unexecuted=True)
                    break
                # corrected query never executed in this review: the system executes it, then asks again
                counts["deferred_answers"] += 1
                pending = cid
                add(
                    "answer_deferred",
                    {"candidate_id": cid},
                    action="ANSWER",
                    sql_role="candidate",
                    action_cost=0,
                    issued_by="system",
                    message=PB.DEFERRED_MESSAGE.format(cid=cid),
                )
                counts["system_executions"] += 1
                run_tool("EXECUTE", by_id[cid]["sql"], "candidate", cid, 0, issued_by="system", system_initiated=True)
                continue
            if pending is not None:
                # re-ask answered with something other than ANSWER: the submitted (now executed) candidate stands
                reject(verb, payload, "only ANSWER is allowed during finalization", units=0)
                reask_invalid = True
                accept(pending)
                break
            if forced:
                reject(verb, payload, "only ANSWER is allowed during finalization", units=0)
                termination = "invalid_finalization"
                break
            if verb == "CANDIDATE":
                register(json.loads(payload))
                continue
            if verb not in ("PROBE", "EXECUTE", "CHECK") or not payload:
                reject(verb, payload, "unrecognized/unavailable action or empty payload")
                continue
            cand = None
            role = "probe"
            if verb == "PROBE":
                sql = strip_sql_fence(payload)
            elif verb == "EXECUTE":
                cand, role = strip_sql_fence(payload), "candidate"
                if cand not in by_id:
                    raise ValueError("unknown candidate ID")
                sql = by_id[cand]["sql"]
            else:
                obj = json.loads(strip_sql_fence(payload))
                cand, role = obj["candidate_id"], "check"
                if cand not in by_id or not isinstance(obj.get("sql"), str):
                    raise ValueError("CHECK needs a registered candidate_id and sql")
                sql = strip_sql_fence(obj["sql"])
            for request in sqlparse.split(sql) if verb == "PROBE" else [sql]:
                if counts["action_units"] >= action_units:
                    add("batch_limited", {"unexecuted_statements": 1}, action_cost=0)
                    break
                cost = charge()
                counts["probe"] += 1
                run_tool(verb, request, role, cand, cost)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            if pending is not None:
                # malformed re-submission: the submitted (now executed) candidate stands
                reject(verb, payload, str(exc)[:300], units=0)
                reask_invalid = True
                accept(pending)
                break
            reject(verb, payload, str(exc)[:300], units=0 if forced else 1)
            if forced:
                termination = "invalid_finalization"
                break
    out = {
        "events": events,
        "llm_calls": calls,
        "candidates": candidates,
        "final_candidate_id": final_id,
        "final_sql": final_sql,
        "final_unexecuted": final_unexecuted,
        "reask_invalid": reask_invalid,
        "counts": counts,
        "terminated_by": termination,
        "error": error,
    }
    if asking:
        out["question_turn"] = (
            question_turns[0] if question_turns else {"status": None, "question": None, "response_text": None}
        )
        out["question_turns"] = question_turns
        out["llm_turns_cap"] = call_cap
        out["max_questions"] = max_questions
    return out


def validate_review(tr, call_cap=CFG.CALL_CAP, action_units=CFG.ACTION_UNITS):
    """Consistency checks of one episode record; returns a list of problems (empty when consistent)."""
    errs = []
    if tr["counts"]["action_units"] != sum(e.get("action_cost", 0) for e in tr["events"]):
        errs.append("action accounting mismatch")
    if tr["counts"]["action_units"] > action_units or tr["counts"]["llm_turns"] > call_cap:
        errs.append("budget exceeded")
    if any(e.get("system_initiated") and e.get("action_cost", 0) != 0 for e in tr["events"]):
        errs.append("system-initiated execution charged to the model")
    c = {x["candidate_id"]: x for x in tr["candidates"]}
    if tr["final_sql"] is not None:
        if tr["final_candidate_id"] not in c or c[tr["final_candidate_id"]]["sql"] != tr["final_sql"]:
            errs.append("final SQL not in candidate pool")
        # execute-before-accept: the final SQL was Q0 (executed by the system) or was EXECUTEd in the review
        fin = next(i for i, e in enumerate(tr["events"]) if e["kind"] == "final_submitted")
        seen = {clean_sql(tr["candidates"][0]["sql"])} | {
            clean_sql(c[e["candidate_id"]]["sql"])
            for e in tr["events"][:fin]
            if e["kind"] == "tool_result" and e.get("action") == "EXECUTE" and e.get("candidate_id") in c
        }
        executed = clean_sql(tr["final_sql"]) in seen
        if tr.get("final_unexecuted"):
            if executed:
                errs.append("final_unexecuted set on an executed final SQL")
            if tr["counts"]["llm_turns"] != call_cap:
                errs.append("unexecuted final SQL accepted before the turn cap")
        elif not executed:
            errs.append("final SQL accepted without execution")
    for e in tr["events"]:
        if e["kind"] == "tool_result" and digest(e["raw_payload"]) != e["raw_payload_sha256"]:
            errs.append("raw payload hash mismatch")
    return errs
