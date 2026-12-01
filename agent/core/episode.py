#!/usr/bin/env python3
"""The ReAct episode loop, budgets and trace contract.

One episode = one item, one arm, one model.  Each turn the model emits exactly
one action (PROBE / RETRIEVE / ASK / ANSWER); the loop parses it strictly,
enforces the frozen budgets, runs the tool through its cache and appends a step
to the trace.  The trace is the only thing downstream stages read.

Leakage control (§3): the forbidden-string assertion runs ONCE, on the initial
input -- the seed, the routing hint and the action block, assembled before any
tool can have run (see ``run_episode``).  That is the whole of what the harness
authors, and a hit there raises :class:`ForbiddenStringError` and aborts the
episode.  It deliberately does NOT run on later turn prompts: those carry the
observations the agent recovered through PROBE / RETRIEVE / ASK, which may
legitimately entail or even equal an audited statement.  Re-asserting there
would flag the experiment succeeding.
"""
from __future__ import annotations

import datetime as dt
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from . import native_tools as NT
from . import prompts as P
from .tools import Tool, ToolResult, sha

ACTIONS = ("PROBE", "RETRIEVE", "ASK", "ANSWER")
TERMINATED_BY = ("answer", "budget", "error")
TRACE_SCHEMA_VERSION = "agent-trace/v1"

#: How the four actions are handed to the model.  ``text`` describes them in
#: the prompt and parses ``ACTION payload`` back (the original, default, frozen
#: protocol); ``native`` hands the same four as provider function schemas and
#: reads the tool call back.  Nothing else about an episode differs.
TOOL_PROTOCOLS = ("text", "native")

_ACTION_RE = re.compile(r"^\s*(PROBE|RETRIEVE|ASK|ANSWER)\b[ \t:]*(.*)\Z", re.S)
_FENCE_RE = re.compile(r"```(?:sql)?\s*([\s\S]*?)```")
_WS = re.compile(r"\s+")


class ForbiddenStringError(AssertionError):
    """An assembled prompt contained bundle/canonical/gold text (§3)."""


def now() -> str:
    """Return the current UTC time as an ISO-8601 string to the second."""
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------- leakage control


def _normalize(text: str) -> str:
    return _WS.sub(" ", text or "").strip().lower()


def assert_no_forbidden(prompt: str, forbidden: Sequence[str], min_len: int = 40, where: str = "prompt") -> None:
    """Whitespace-insensitive substring check.

    Strings shorter than ``min_len`` normalized characters are skipped: they are
    not distinctive enough to be evidence of a leak (a 20-character audited
    phrase can legitimately occur in a schema dump)."""
    np = _normalize(prompt)
    for f in forbidden:
        nf = _normalize(f)
        if len(nf) < min_len:
            continue
        if nf in np:
            raise ForbiddenStringError(f"forbidden string leaked into {where}: {nf[:80]!r}...")


# ------------------------------------------------------------------- parsing


def strip_fences(text: str) -> str:
    """Return the contents of the first code fence in ``text``, or the whole text, stripped."""
    m = _FENCE_RE.search(text or "")
    return (m.group(1) if m else (text or "")).strip()


def clean_sql(payload: str) -> str | None:
    """Normalize a SQL payload to end with one semicolon; return None if empty."""
    sql = strip_fences(payload).strip()
    sql = sql.rstrip(";").strip()
    return (sql + ";") if sql else None


def parse_action(text: str) -> tuple[str, str] | None:
    """Strict parse: the reply must start with an action verb and a payload."""
    if not text:
        return None
    m = _ACTION_RE.match(text)
    if not m:
        return None
    verb, payload = m.group(1), m.group(2).strip()
    if not payload:
        return None
    return verb, payload


# ------------------------------------------------------------------ mock LLMs


class MockLLM:
    """Scripted actions for --dry-run; zero API calls, fully deterministic."""

    def __init__(self, script: Sequence[str], default: str = "ANSWER SELECT 1"):
        self.script = list(script)
        self.default = default
        self.calls: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        if self.script:
            return self.script.pop(0)
        return self.default


# -------------------------------------------------------------------- episode


@dataclass
class EpisodeSpec:
    """Everything one episode needs; assembled by the runner, not read from disk."""

    item: str
    seed_prompt: str
    seed_prompt_sha: str
    hint: str | None = None
    forbidden: list[str] = field(default_factory=list)
    channels: list[str] = field(default_factory=list)
    # Specified is constructed from this Standard seed plus a declared,
    # hash-checked semantic block. Semantic leakage checks use the Standard
    # seed; evaluation-only strings remain forbidden in the full input.
    standard_seed_prompt: str | None = None
    evaluation_only_forbidden: list[str] = field(default_factory=list)


def assert_no_evaluation_payload(prompt: str, forbidden: Sequence[str]) -> None:
    """Raise if the prompt contains any evaluation-only string, such as reference SQL."""
    # SQL can be shorter than the semantic-text distinctiveness floor.
    assert_no_forbidden(prompt, forbidden, min_len=1, where="initial input evaluation-only payload")


def run_episode(
    spec: EpisodeSpec,
    llm: Callable[[str], str],
    tools: dict[str, Tool],
    *,
    dialect: str,
    budgets,
    top_k: int,
    arm: str,
    model: str,
    manifest_sha: str | None = None,
    config_sha: str | None = None,
    returned_model: str | None = None,
    scaffold: str = "adaptive",
    tool_protocol: str = "text",
    probe_max_rows: int = 20,
) -> dict:
    """Run one item and return a §4-conformant trace dict.

    ``tool_protocol`` selects only HOW the four actions reach the model and how
    the reply is read (see :data:`TOOL_PROTOCOLS`).  The loop below, the
    budgets, the notices, the counters and the trace schema are shared by both
    protocols by construction -- there is one loop, not two.
    """
    if tool_protocol not in TOOL_PROTOCOLS:
        raise ValueError(f"unknown tool_protocol {tool_protocol!r} " f"(have {TOOL_PROTOCOLS})")
    if arm == "direct" and (
        tools
        or budgets.llm_turns != 1
        or budgets.action_units != 0
        or any(budgets.limit_for(c) for c in P.CHANNEL_ORDER)
    ):
        raise ValueError("direct requires zero acquisition tools/budgets and one LLM turn")
    native = tool_protocol == "native"
    steps: list[dict] = []
    counts = {
        "probe": 0,
        "retrieve": 0,
        "ask": 0,
        "llm_turns": 0,
        "rejected": 0,
        "parse_failures": 0,
        "weighted_action_cost": 0.0,
    }
    final_sql: str | None = None
    terminated_by = "budget"
    notice: str | None = None
    retried_parse = False
    error: str | None = None

    # Leakage is an input-construction property.  Check the seed, routing hint,
    # and action instructions before any tool can run.  Later turn prompts
    # legitimately contain observations recovered from PROBE/RETRIEVE/ASK and
    # may therefore entail or even equal a forbidden audit statement.
    # Only the channels this arm actually hands over are described.  The
    # Execution-only arm passes a tools dict with PROBE alone, and its action
    # block must not mention RETRIEVE or ASK at all.
    offered = tuple(c for c in P.CHANNEL_ORDER if c in tools)
    render_block = NT.native_action_block if native else P.action_block
    if arm == "direct":
        render_block = lambda dialect, *_: P.direct_action_block(dialect, native=native)
    initial_instructions = render_block(dialect, budgets, top_k, budgets.action_units, offered)
    initial_prompt = P.build_turn_prompt(spec.seed_prompt, spec.hint, initial_instructions, [], None)
    semantic_check_prompt = (
        P.build_turn_prompt(spec.standard_seed_prompt, spec.hint, initial_instructions, [], None)
        if spec.standard_seed_prompt is not None
        else initial_prompt
    )
    assert_no_forbidden(semantic_check_prompt, spec.forbidden, where=f"{spec.item} initial input")
    assert_no_evaluation_payload(initial_prompt, spec.evaluation_only_forbidden)

    for turn in range(budgets.llm_turns):
        remaining_units = max(0.0, budgets.action_units - counts["weighted_action_cost"])
        last_turn = turn == budgets.llm_turns - 1
        available_costs = [
            budgets.cost_for(c) for c in ("probe", "retrieve", "ask") if c in tools and counts[c] < tools[c].budget
        ]
        tools_exhausted = not available_costs or remaining_units < min(available_costs)
        forced = last_turn or tools_exhausted
        if arm == "direct":
            turn_notice = None
        elif last_turn:
            turn_notice = P.FORCED_ANSWER_NOTICE.format(dialect=dialect)
        elif tools_exhausted:
            turn_notice = P.ACTIONS_EXHAUSTED_NOTICE.format(dialect=dialect)
        else:
            turn_notice = notice
        action_instructions = render_block(dialect, budgets, top_k, remaining_units, offered)
        prompt = P.build_turn_prompt(spec.seed_prompt, spec.hint, action_instructions, steps, turn_notice)
        # Native only: the forced turn must make ANSWER the ONLY callable
        # function, which is the structural equivalent of the forced-answer
        # notice the text protocol already carries in the prompt.
        turn_specs = (
            NT.tool_specs(
                dialect,
                budgets,
                top_k,
                max_rows=probe_max_rows,
                names=(("ANSWER",) if forced else NT.offered_tools(offered)),
            )
            if native
            else None
        )
        turn_tool_choice = ("ANSWER" if forced else "required") if native else None
        llm_started = time.monotonic()
        try:
            if native:
                reply = llm(prompt, turn_specs, turn_tool_choice)
                text = reply.get("text") or ""
            else:
                text = llm(prompt)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
            terminated_by = "error"
            break
        counts["llm_turns"] += 1
        llm_latency_ms = 0.0 if isinstance(llm, MockLLM) else round((time.monotonic() - llm_started) * 1000, 3)
        llm_usage = getattr(llm, "last_usage", None)
        llm_cache_hit = getattr(llm, "last_cache_hit", False)
        notice = None

        # Identical keys, identical order, for both protocols; ``tool_call``
        # is appended in native mode only, so a text trace is byte-for-byte
        # what it was before this protocol existed.
        llm_meta = {"llm_usage": llm_usage, "llm_cache_hit": llm_cache_hit, "llm_latency_ms": llm_latency_ms}
        if native:
            llm_meta["tool_call"] = _tool_call_meta(reply)

        if native:
            parsed, parse_reason = NT.read_tool_call(reply)
        else:
            parsed = parse_action(text or "")
            parse_reason = "expected one action"
        if parsed is None:
            counts["parse_failures"] += 1
            steps.append(
                _step(
                    len(steps),
                    "parse_error",
                    (text or "")[:400],
                    None,
                    f"unparsable reply: {parse_reason}",
                    meta={
                        **llm_meta,
                        "budget_before": remaining_units,
                        "budget_after": remaining_units,
                        "action_cost": 0.0,
                    },
                )
            )
            if not retried_parse and not forced:
                retried_parse = True
                notice = P.PARSE_RETRY_NOTICE
                continue
            # second failure (or failure on the forced turn): salvage SQL, stop
            final_sql = clean_sql(text or "")
            terminated_by = "budget" if forced else "error"
            break

        verb, payload = parsed
        if verb == "ANSWER":
            final_sql = clean_sql(payload)
            steps.append(
                _step(
                    len(steps),
                    "answer",
                    payload,
                    None,
                    None,
                    meta={
                        **llm_meta,
                        "budget_before": remaining_units,
                        "budget_after": remaining_units,
                        "action_cost": 0.0,
                    },
                )
            )
            terminated_by = "answer"
            break

        channel = verb.lower()
        if forced:
            # a non-ANSWER action on the forced turn ends the episode
            steps.append(
                _step(
                    len(steps),
                    channel,
                    payload,
                    None,
                    "rejected: the turn budget is exhausted, ANSWER required",
                    meta={
                        "rejected": True,
                        **llm_meta,
                        "budget_before": remaining_units,
                        "budget_after": remaining_units,
                        "action_cost": 0.0,
                    },
                )
            )
            counts["rejected"] += 1
            terminated_by = "budget"
            break

        tool = tools.get(channel)
        if tool is None:
            steps.append(
                _step(
                    len(steps),
                    channel,
                    payload,
                    None,
                    f"rejected: {channel} is not available in this episode",
                    meta={
                        "rejected": True,
                        **llm_meta,
                        "budget_before": remaining_units,
                        "budget_after": remaining_units,
                        "action_cost": 0.0,
                    },
                )
            )
            counts["rejected"] += 1
            continue
        if counts[channel] >= tool.budget:
            steps.append(
                _step(
                    len(steps),
                    channel,
                    payload,
                    None,
                    P.BUDGET_REJECTION.format(channel=channel.upper(), budget=tool.budget),
                    meta={
                        "rejected": True,
                        **llm_meta,
                        "budget_before": remaining_units,
                        "budget_after": remaining_units,
                        "action_cost": 0.0,
                    },
                )
            )
            counts["rejected"] += 1
            continue

        action_cost = budgets.cost_for(channel)
        if action_cost > remaining_units:
            steps.append(
                _step(
                    len(steps),
                    channel,
                    payload,
                    None,
                    P.SHARED_BUDGET_REJECTION.format(
                        channel=channel.upper(), cost=action_cost, remaining=remaining_units
                    ),
                    meta={
                        "rejected": True,
                        **llm_meta,
                        "budget_before": remaining_units,
                        "budget_after": remaining_units,
                        "action_cost": 0.0,
                    },
                )
            )
            counts["rejected"] += 1
            continue

        result: ToolResult = tool.invoke(payload)
        counts[channel] += 1
        counts["weighted_action_cost"] += action_cost
        after_units = max(0.0, remaining_units - action_cost)
        step_meta = dict(result.meta or {})
        if isinstance(llm, MockLLM):
            # Dry runs are protocol tests, not timing/cache measurements.  Keep
            # them byte-reproducible whether their optional tool cache was
            # already populated or not.
            step_meta.pop("cache", None)
            step_meta["tool_cache_hit"] = False
            step_meta["tool_latency_ms"] = 0.0
        step_meta.update(
            {**llm_meta, "budget_before": remaining_units, "budget_after": after_units, "action_cost": action_cost}
        )
        steps.append(_step(len(steps), channel, payload, result.output, result.error, result.output_sha, step_meta))

    trace = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "item": spec.item,
        "arm": arm,
        "model": model,
        "scaffold": scaffold,
        "seed_prompt_sha": spec.seed_prompt_sha,
        "manifest_sha": manifest_sha,
        "config_sha": config_sha,
        "hint": spec.hint,
        "steps": steps,
        "final_sql": final_sql,
        "terminated_by": terminated_by,
        "counts": counts,
        "error": error,
        "ts": now(),
        "returned_model": returned_model
        or next(
            (
                s.get("meta", {}).get("llm_usage", {}).get("returned_model")
                for s in reversed(steps)
                if isinstance(s.get("meta", {}).get("llm_usage"), dict)
                and s.get("meta", {}).get("llm_usage", {}).get("returned_model")
            ),
            None,
        ),
    }
    return trace


def _tool_call_meta(reply: dict) -> dict | None:
    """What a native step records about the reply, or None when no call came back.

    The FIRST call is the one recorded when a provider emits several (which is
    itself a parse failure); ``arguments_raw`` rides along only when the
    provider returned arguments this harness could not decode, so a malformed
    call is diagnosable from the trace instead of only from a counter.
    """
    if not reply.get("n_tool_calls"):
        return None
    meta = {
        "name": reply.get("tool_name"),
        "arguments": reply.get("arguments"),
        "n_tool_calls": reply.get("n_tool_calls"),
    }
    raw = reply.get("raw") or {}
    if isinstance(raw, dict) and raw.get("arguments") is None and raw.get("arguments_raw"):
        meta["arguments_raw"] = raw["arguments_raw"][:400]
    return meta


def _step(
    i: int,
    action: str,
    tool_input: str,
    output: str | None,
    error: str | None,
    output_sha: str | None = None,
    meta: dict | None = None,
) -> dict:
    return {
        "i": i,
        "action": action,
        "input": tool_input,
        "output": output,
        "output_sha": output_sha if output_sha is not None else (sha(output) if output else None),
        "error": error,
        "meta": meta or {},
    }
