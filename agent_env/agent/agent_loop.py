"""Agent episode loop of the paper (Sections 3.2, 4 and 5): the ReAct controller with PROBE, DESCRIBE, ASK,
EXECUTE (and CHECK), CANDIDATE and ANSWER, the forced first steps of Section 4 (investigation phase), Self-check
(CHECKLIST) and Target list (guidance block), and the per-turn prompt layout.

It extends the base loop (core/base_loop.py) with the DESCRIBE action (benchmark documentation lookup),
offered when the caller passes a ``describe`` tool (describe.py). DESCRIBE costs one action unit on the
``retrieve`` budget channel; the trace adds describe_calls / describe_response_chars.

Text actions only. Explicit candidates are registered before execution. No inferred parents, hidden result
sampling, or estimated tokens masquerading as provider usage.
"""

from __future__ import annotations

import hashlib
import json
import fcntl
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import sqlparse

from core import settings as C
from core.episode import MockLLM, assert_no_evaluation_payload, assert_no_forbidden, clean_sql, now
from core.tools import INSPECT_ACTIONS, ToolResult, strip_sql_fence

VERSION = "agent-standard-v3-study/2026-11-16.3"  # .2 adds the Q0 fields;
# .3 (one bump for the combined 2026-11-16 change, see CHANGES_FROM_V2.md): drops the examples from the Self-check
# CHECKLIST_INSTRUCTION; cuts a CHECKLIST body at the first action line (the rest is recorded, not executed);
# before the list is accepted, recognises CHECKLIST in any case with attached trailing punctuation and rejects
# every other response free of charge;
# hides and rejects EXECUTE/CHECK during a PROBE-first/ASK-first phase; counts one PROBE call once toward the
# phase; records phase compliance (investigation_required/done/satisfied/phase_end). Default and Target list
# prompts and behaviour are unchanged.
# 2026-11-19 (no bump): adds investigation mode pre_tool (PROBE, DESCRIBE and ASK count) and its combination with
# guidance selfcheck/targets. Prompts, configs and traces of every earlier mode/condition are unchanged (byte-
# identity checked on dry runs), so the cache key and trace schema_version stay .3; the code hashes in the run
# config distinguish the files (code_snapshots/<sha>/ keeps the previous agent_loop.py and run.py).
# Q0 = the first complete SQL of the episode: the first candidate registration (CANDIDATE, or ANSWER with SQL
# text, which registers its SQL as a candidate before submitting it). Recorded after the episode, never shown
# to the model: trace["q0"] and, on every tool_result event, before_q0.
Q0_RULE = (
    "first candidate_registered event (CANDIDATE, or ANSWER with SQL text); tool_result events earlier "
    "in the event list have before_q0 = true; with no candidate every tool_result is before Q0"
)
PROVIDER_CAP_VIOLATION_ERROR = "provider reported completion usage above requested cap"
# Opt-in investigation phase (none = the unchanged Agent; no trace/config field is added).
INVESTIGATION_MODES = ("none", "pre", "pre_guided", "pre_probe", "pre_ask", "pre_lookup", "pre_tool")
INVESTIGATION_ACTIONS = ("PROBE", "ASK")
# Actions whose tool calls count toward pre_min_actions. pre / pre_guided (either tool, plus VALUES/ROWS
# when offered) are unchanged; pre_probe (PROBE-first) and pre_ask (ASK-first), 2026-11-12, count one tool.
INVESTIGATION_COUNTED = {
    "pre": INVESTIGATION_ACTIONS,
    "pre_guided": INVESTIGATION_ACTIONS,
    "pre_probe": ("PROBE",),
    "pre_ask": ("ASK",),
    "pre_lookup": ("PROBE", "DESCRIBE"),
    "pre_tool": ("PROBE", "DESCRIBE", "ASK"),
}
# pre_lookup (2026-11-17, section 4.4 "lookup first"): PROBE and DESCRIBE calls both count, so the agent
# checks the material it can reach itself (database and, where offered, benchmark descriptions) before a
# candidate. It behaves like pre_probe in every other respect (per-call count, hidden EXECUTE/CHECK, compliance
# record). Where DESCRIBE is not offered (BEAVER) only PROBE can count and the prompt names PROBE alone.
# pre_tool (2026-11-19, section 4.4 "tool first"): PROBE, DESCRIBE and ASK calls all count; otherwise exactly
# pre_lookup (per-call count, hidden EXECUTE/CHECK, compliance record). The prompt names the counted tools that
# are offered ("PROBE, DESCRIBE or ASK"; BEAVER without DESCRIBE: "PROBE or ASK"). An ASK rejected before the
# tool runs (ASK cap exhausted) does not count, as under pre_ask; PROBE alone can always satisfy the phase.
# pre_tool is the only investigation mode that may be combined with guidance (selfcheck / targets); see
# GUIDANCE_INVESTIGATION_MODES.
SINGLE_TOOL_INVESTIGATION = ("pre_probe", "pre_ask", "pre_lookup", "pre_tool")
GUIDANCE_INVESTIGATION_MODES = ("pre_tool",)
INVESTIGATION_PHASE_REASON = "investigation_phase"
# .3, PROBE-first / ASK-first only: during the phase no candidate can exist, so the candidate tools EXECUTE and
# CHECK are not listed (like ANSWER and CANDIDATE) and one emitted anyway is rejected without an action charge.
# One counted tool call (a PROBE with several statements included) advances the phase count by one.
PHASE_HIDDEN_CANDIDATE_TOOLS = ("EXECUTE", "CHECK")
# How a PROBE-first / ASK-first phase ended (trace investigation_phase_end):
#   satisfied            the k-th counted call was made (the turn is investigation_phase_end_turn);
#   budget_exhausted     the action budget ran out first (finalization_reason action_budget);
#   forced_finalization  the LLM-call or output-token budget forced the final call first (llm_budget/output_budget);
#   terminated           the episode stopped without a finalization call (provider error or cap violation).
INVESTIGATION_PHASE_ENDS = ("satisfied", "budget_exhausted", "forced_finalization", "terminated")
# Opt-in guidance (2026-11-13): selfcheck = the agent writes its own list of open points with one CHECKLIST
# action first; targets = the same block is filled from a file. none = the unchanged Agent.
GUIDANCE_MODES = ("none", "selfcheck", "targets")
CHECKLIST_REASON = "checklist_required"
CHECKLIST_REPEAT_REASON = "checklist_repeat"
CHECKLIST_EMPTY_REASON = "checklist_empty"
CHECKLIST_ACTION_LINE = (
    "CHECKLIST followed by a numbered list of the open points (required before any other "
    "action; not counted as an action)."
)
CHECKLIST_INSTRUCTION = (
    "Before any other action, emit one CHECKLIST action: a numbered list of the points that the "
    "question and the provided input leave open and that the query must settle. Do not list "
    "points that the input already settles. CHECKLIST does not consume an action."
)
# 2026-11-16 (.3): the parenthetical examples after "must settle" were removed so that the instruction does not
# suggest a kind of point. Before: "... that the query must settle (for example what counts as one item, which
# records to include, how a value is computed, what to return). Do not list ..." Nothing else changed.
# .3: a CHECKLIST body ends at the first line that starts a harness action (the action-line rule of the one-action
# check below: line start, optional whitespace, the uppercase action name, a word boundary). Unlike that check the
# body is not passed through the SQL tokenizer first: it is prose, and an apostrophe ("county's") would open a
# string literal that hides the following lines. The cut-off remainder is recorded in the trace and not executed.
CHECKLIST_CUT_ACTIONS = (
    "ANSWER",
    "CANDIDATE",
    "PROBE",
    "EXECUTE",
    "CHECK",
    "RETRIEVE",
    "READ",
    "ASK",
    "DESCRIBE",
    "CHECKLIST",
)
CHECKLIST_CUT_RE = re.compile(r"(?m)^\s*(?:%s)\b" % "|".join(CHECKLIST_CUT_ACTIONS))
CHECKLIST_CUT_INSPECT_RE = re.compile(r"(?m)^\s*(?:VALUES\s+[^\s(]|ROWS\s+\S+\s+WHERE\b)")  # with VALUES/ROWS only
# .3: while no CHECKLIST has been accepted (Self-check only, non-final calls), the CHECKLIST action name is also
# recognised in any case and with punctuation attached right after it ("CHECKLIST:", "Checklist:", "CHECKLIST-",
# "checklist."); the action name is still the first whitespace-delimited token of the response. The accepted
# spelling, when it is not exactly CHECKLIST, is recorded on the checklist event (checklist_verb_text). No other
# action name changes, and after a CHECKLIST has been accepted only the exact name is recognised (as before).
CHECKLIST_VERB_RE = re.compile(r"CHECKLIST[:;.,\-–—]*", re.IGNORECASE)
GUIDANCE_HEADER = "Open points for this question (not settled by the input):"
GUIDANCE_NONE_LINE = "(none identified)"
GUIDANCE_FOLLOWUP = (
    "Use the available actions to check the points on this list that you need to settle before "
    "writing the query. The number of actions is limited, so decide which points to check first. "
    "You do not have to check every point."
)
# DESCRIBE (2026-11-16, agent_standard_v3). Neutral action lines: what each form returns, never when to use it.
# The caps are filled from describe.py constants by describe_action_lines(); the text is pinned in configs.
DESCRIBE_ACTION_LINES = (
    'DESCRIBE {{"table":"<table>","columns":["<column>", ...]}}: return the documentation provided with the '
    "benchmark for up to {max_columns} columns of a table in the given schema (for each column, whichever of "
    "column name, description, value description and data format is stored, with its source). One action.",
    'DESCRIBE {{"documents":true}}: list the documents provided with the benchmark for this database (document '
    "ID, title, section IDs and headings). One action.",
    'DESCRIBE {{"document":"<document ID>","section":"<section ID>"}}: return the text of one section of such a '
    'document, up to {page_chars} characters per call; add "offset":<number> to continue from the returned '
    "next_offset. "
    "One action.",
)
DESCRIBE_CHANNEL = "retrieve"  # budget channel (cap and cost) shared with the old RETRIEVE/READ


def describe_action_lines(max_columns, page_chars):
    """The DESCRIBE lines exactly as the agent sees them."""
    return [line.format(max_columns=max_columns, page_chars=page_chars) for line in DESCRIBE_ACTION_LINES]


INVESTIGATION_PHASE_SENTENCE = (
    "Investigation phase: at least {k} PROBE/ASK actions are required before a "
    "candidate or answer can be submitted ({done} done)."
)


@dataclass(frozen=True)
class StudyLimits:
    """Output-token caps per call, per episode, and reserved for finalization; all must be positive."""
    per_call_output_tokens: int = 8192
    episode_output_tokens: int = 32768
    finalization_output_tokens: int = 8192

    def __post_init__(self):
        if min(asdict(self).values()) <= 0:
            raise ValueError("study token limits must be positive")
        if self.finalization_output_tokens > min(self.per_call_output_tokens, self.episode_output_tokens):
            raise ValueError("finalization reserve exceeds a call/episode output cap")


def is_single_select(statements):
    """Exactly one statement whose first meaningful token is SELECT or WITH.

    ``get_type()`` returns UNKNOWN when a CTE is named with a keyword (``WITH local AS``,
    ``WITH last AS``), so the first token is checked instead (2026-11-12 fix). Writes stay
    rejected by the read-only guard (``core.db._read_only_query``) that runs after this."""
    if len(statements) != 1:
        return False
    if statements[0].get_type() == "SELECT":
        return True
    first = statements[0].token_first(skip_cm=True)
    return first is not None and first.normalized == "WITH"


def digest(value):
    """Return the SHA-256 hex digest of a string, or of a value's canonical JSON."""
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(value.encode()).hexdigest()


class StudyLLM:
    """Persist observable output and usage; cache also keys caps, repeat and turn.

    The provider's completion token count includes reasoning where exposed.
    Missing usage consumes the requested cap conservatively in the controller.
    """

    def __init__(self, model, cache_path, allow_api, config_sha, repeat_index=0, system=None):
        from core.prompts import AGENT_SYSTEM

        self.model, self.path, self.allow_api = model, Path(cache_path), allow_api
        self.scope, self.repeat_index = config_sha, repeat_index
        self.system = system or AGENT_SYSTEM
        self.last_usage = None
        self.last_cache_hit = False

    def __call__(self, prompt, *, max_output_tokens, turn_index):
        from core.llm import _generate, CacheMiss

        key = digest(
            {
                "version": VERSION,
                "model": self.model,
                "system": self.system,
                "prompt": prompt,
                "cap": max_output_tokens,
                "config": self.scope,
                "repeat": self.repeat_index,
                "turn": turn_index,
            }
        )
        cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.last_usage, self.last_cache_hit = None, key in cache
        if self.last_cache_hit:
            self.last_usage = cache[key]["usage"]
            return cache[key]["text"]
        if not self.allow_api:
            raise CacheMiss(key, self.model)
        text, self.last_usage = _generate(
            prompt, self.model, self.system, return_usage=True, max_output_tokens=max_output_tokens, max_retries=0
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Lock only the merge/write; provider calls for distinct episodes can overlap.
        with self.path.with_suffix(self.path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cache = json.loads(self.path.read_text()) if self.path.exists() else {}
            cache[key] = {"text": text, "usage": self.last_usage, "requested_max_output_tokens": max_output_tokens}
            C.atomic_write(self.path, cache)
        return text


def make_study_judge(model, cache_path, allow_api, config_sha):
    """Fixed environment mapper; log its cost separately from agent reasoning.

    A logical ASK requests one semantic item. Mapping may inspect multiple
    endpoints, but never returns their topics/labels or a newly invented answer.
    """
    from core.tools import ON_TOPIC_PROMPT, ON_TOPIC_SYSTEM

    llm = StudyLLM(model, cache_path, allow_api, config_sha + ":clarification-mapper", system=ON_TOPIC_SYSTEM)

    def judge(question, point, asked):
        prompt = ON_TOPIC_PROMPT.format(question=question, point=point, asked=asked)
        start = time.monotonic()
        judge.last_call = {
            "model": model,
            "prompt": prompt,
            "prompt_sha256": digest(prompt),
            "requested_max_output_tokens": 2048,
            "sdk_max_retries": 0,
        }
        try:
            answer = llm(prompt, max_output_tokens=2048, turn_index=0)
            judge.last_call.update(response_text=answer, usage=llm.last_usage, cache_hit=llm.last_cache_hit)
            return (answer or "").strip().upper().startswith("YES")
        except Exception as exc:
            judge.last_call.update(error=f"{type(exc).__name__}: {str(exc)[:300]}", usage=None)
            raise
        finally:
            judge.last_call["latency_ms"] = round((time.monotonic() - start) * 1000, 3)

    judge.last_call = None
    return judge


# ASK action line shown to the agent. The first line is the default;
# the specified line is used with --ask-answers specified (run.py).
ASK_ACTION_DEFAULT = (
    "ASK followed by one clarification question: request at most one fixed semantic item "
    "(one action). Unsupported or ambiguous questions receive no new definition."
)
ASK_ACTION_SPECIFIED = (
    "ASK followed by one clarification question: request clarification of query intent, "
    "business definitions, and result requirements (one action)."
)
# 2026-11-12: the same line with the per-episode ASK cap stated (run.py fills {cap} from the ASK
# budget, core/settings.py). Used with --ask-answers specified; the line above is kept for earlier runs.
ASK_ACTION_SPECIFIED_CAPPED = (
    "ASK followed by one clarification question: request clarification of query intent, "
    "business definitions, and result requirements (one action; at most {cap} ASK "
    "actions per episode)."
)


def render_guidance_block(items, forced=False):
    """Fixed block shown after the action list (guidance selfcheck after the CHECKLIST turn, targets from
    turn 0): header, numbered points, then the shared follow-up sentence (omitted in a finalization call)."""
    lines = [GUIDANCE_HEADER] + ([f"{n}. {q}" for n, q in enumerate(items, 1)] if items else [GUIDANCE_NONE_LINE])
    if not forced:
        lines.append(GUIDANCE_FOLLOWUP)
    return "\n".join(lines)


def split_checklist(payload, inspect=False):
    """(body, trailing): the CHECKLIST payload up to the first action line, and the rest from that line on
    (None when there is no action line). ``inspect`` adds the VALUES/ROWS line forms (--probe-tools sql+inspect)."""
    text = payload or ""
    starts = [
        m.start()
        for m in (CHECKLIST_CUT_RE.search(text), CHECKLIST_CUT_INSPECT_RE.search(text) if inspect else None)
        if m
    ]
    if not starts:
        return text, None
    cut = min(starts)
    return text[:cut].rstrip(), text[cut:].strip()


def parse_checklist(payload):
    """Items of a CHECKLIST payload. Numbered/bulleted lines start an item, other lines continue the previous
    one; without any numbering every nonempty line is an item. 'none' (or similar) is the empty list."""
    text = (payload or "").strip()
    if text.strip(" ().").lower() in ("none", "none identified", "n/a"):
        return []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    bullet = re.compile(r"(?:\d+\s*[.)]|[-*])\s+(.*)")
    items = []
    if any(bullet.fullmatch(ln) for ln in lines):
        for ln in lines:
            m = bullet.fullmatch(ln)
            if m:
                items.append(m.group(1).strip())
            elif items:
                items[-1] += " " + ln
            else:
                items.append(ln)
    else:
        items = lines
    return [i for i in items if i]


def instructions(
    dialect,
    channels,
    remaining_actions,
    remaining_calls,
    forced,
    variant="v1",
    investigation=None,
    guidelines=None,
    plan=None,
    ask_action=None,
    checklist_turn=False,
    guidance_items=None,
    describe_lines=None,
):
    """Per-turn header.  ``variant`` changes only the opening sentences of a
    non-final turn; a forced call (every Direct call and every finalization
    call) gets the v1 text under every variant.

    ``investigation`` = (k, done) marks a non-final turn of the investigation
    phase: ANSWER and CANDIDATE are not offered, one sentence states the rule,
    and ``guidelines`` (pre_guided) follow it, then ``plan`` (the rendered
    question-level investigation plan, --plan question).  A forced call ignores all three."""
    if variant not in C.INSTRUCTION_VARIANTS:
        raise ValueError(f"unknown instruction variant {variant!r}")
    phase = investigation is not None and not forced
    # (k, done, label) = PROBE-first / ASK-first: EXECUTE and CHECK are not listed during the phase either (.3).
    single_phase = phase and len(investigation) == 3
    actions = (
        []
        if phase
        else [
            'ANSWER followed by the complete SQL text (for example: ANSWER SELECT ...), or ANSWER {"candidate_id":"c1"}: submit the final answer. Write the SQL itself after the action name; do not write a placeholder or wrap it in tags.',
        ]
    )
    if not forced:
        actions += (
            []
            if phase
            else [
                'CANDIDATE {"sql":"...","parent_candidate_ids":[],"operation":"generate"}: register a complete answer WITHOUT executing it. Use operation revise/combine with actual parent IDs when applicable.',
            ]
        )
        if "probe" in channels:
            actions += [
                "PROBE followed by read-only SQL text: inspect DB values/relationships. Each read-only SQL statement costs one action.",
            ]
            actions += (
                []
                if single_phase
                else [
                    "EXECUTE followed by a candidate ID (for example: EXECUTE c1): execute a previously registered candidate; each statement costs one action.",
                    'CHECK {"candidate_id":"c1","sql":"..."}: check a candidate property; each statement costs one action.',
                ]
            )
        if "inspect" in channels:  # --probe-tools sql+inspect only
            actions += [
                "VALUES followed by table.column: list the distinct stored values of that column with counts (one action).",
                "ROWS followed by table WHERE condition SHOW columns: show rows matching a condition (one action).",
            ]
        if "describe" in channels:  # agent_standard_v3; absent (BEAVER, Direct) = study_v2 text
            actions += list(describe_lines)
        if "retrieve" in channels:
            actions += [
                "RETRIEVE followed by search terms: search the available shared database documentation for column meanings, stored-value conventions, and other database information (one action).",
                'READ followed by a document ID, or READ {"document_id":"...","offset":2000}: read a page of a returned document (one action per page). Use the returned next_offset to continue.',
            ]
        if "ask" in channels:
            actions += [ASK_ACTION_DEFAULT if ask_action is None else ask_action]
    if variant == "neutral" and not forced:
        lead = (
            f"Answer the whole request with one {dialect} query, submitted as the final action ANSWER. "
            "Before that you may use any of the actions below, or submit right away. "
            "Each turn, emit exactly one action, starting with its uppercase name. "
            "Do not emit private reasoning.\n"
        )
    else:
        lead = (
            f"Write a {dialect} query answering the whole request. Emit exactly one action, "
            "starting with its uppercase name. Do not emit private reasoning.\n"
        )
    if phase:
        # (k, done) for pre / pre_guided; (k, done, label) for a single-tool mode (label "PROBE" or "ASK").
        k, done = investigation[:2]
        if len(investigation) == 3:
            lead += INVESTIGATION_PHASE_SENTENCE.format(k=k, done=done).replace("PROBE/ASK", investigation[2]) + "\n"
        else:
            lead += (
                INVESTIGATION_PHASE_SENTENCE.format(k=k, done=done).replace("PROBE/ASK", "PROBE/VALUES/ROWS/ASK")
                if "inspect" in channels
                else INVESTIGATION_PHASE_SENTENCE.format(k=k, done=done)
            ) + "\n"
        if guidelines:
            lead += guidelines.rstrip("\n") + "\n"
        # --- investigation plan (phase headers only) ---
        if plan:
            lead += plan.rstrip("\n") + "\n"
    if checklist_turn and not forced:
        # guidance selfcheck, turn(s) before the CHECKLIST action: one line in the action list, one sentence.
        actions = [CHECKLIST_ACTION_LINE] + actions
        lead += CHECKLIST_INSTRUCTION + "\n"
    block = "" if guidance_items is None else "\n" + render_guidance_block(guidance_items, forced)
    return lead + "\n".join(
        actions
    ) + block + f"\nActions left: {remaining_actions}; LLM calls left including this one: {remaining_calls}. " "Invalid requests consume actions. Candidate registration and final submission consume LLM calls only. " + (
        "Finalization: submit ANSWER now; no new tool calls are available." if forced else ""
    )


def run_episode_v2(
    spec,
    llm,
    tools,
    *,
    dialect,
    budgets,
    model,
    arm,
    manifest_sha=None,
    config_sha=None,
    limits=None,
    repeat_index=0,
    instruction_variant="v1",
    investigation=None,
    plan_block=None,
    ask_action=None,
    guidance=None,
):
    """``tools["describe"]`` (opt-in, agent_standard_v3): DESCRIBE <json> is one action on the
    ``retrieve`` budget channel. It counts toward an investigation phase only under pre_lookup and pre_tool
    (pre_probe counts PROBE, pre_ask counts ASK, pre_lookup counts PROBE and DESCRIBE, pre_tool counts PROBE,
    DESCRIBE and ASK) and is rejected, like any other action, before a selfcheck CHECKLIST.

    ``investigation`` (opt-in) = {"mode": "pre"|"pre_guided", "pre_min_actions": k,
    "guidelines": rendered text (pre_guided) or None, "guideline_ids": [...]}.

    Until k PROBE/ASK tool results have been recorded, a non-final turn offers
    neither CANDIDATE nor ANSWER; one emitted anyway is rejected without an
    action charge (reason investigation_phase).  Forced finalization (budget
    or turn exhaustion) overrides the phase.  None or mode "none" leaves the
    episode, its prompts and its trace exactly as before.

    ``plan_block`` (opt-in, needs an investigation phase) is the rendered
    question-level plan, shown only in investigation-phase headers; the caller
    records the plan fields in the trace.  None changes nothing.

    ``guidance`` (opt-in, Agent arm; with an investigation phase only under pre_tool) = {"mode": "selfcheck"} or
    {"mode": "targets", "items": [question, ...]}.  selfcheck: the first non-final action must be one
    CHECKLIST (an LLM call, no action unit); anything else before it, and a second CHECKLIST, is rejected
    without an action charge.  The parsed list is shown from the next turn in a fixed block.  targets: the
    same block is filled from ``items`` from turn 0 and there is no CHECKLIST action.
    With pre_tool (2026-11-19) both apply unchanged: the phase covers every non-final turn from turn 0 (the
    CHECKLIST turn included, whose header carries both the phase sentence and the CHECKLIST instruction); the
    CHECKLIST is not a counted call and does not advance the phase; responses before the CHECKLIST are rejected
    as checklist_required first, after it ANSWER/CANDIDATE/EXECUTE/CHECK as investigation_phase until k counted
    calls. targets shows its block from turn 0 together with the phase.

    .3 (PROBE-first / ASK-first only; pre / pre_guided unchanged): during the phase EXECUTE and CHECK are not
    listed and one emitted anyway is rejected like ANSWER/CANDIDATE (no action unit, reason investigation_phase);
    a counted call advances the phase by one however many statements it holds (each statement still costs one
    action unit); the trace records investigation_required, investigation_done, investigation_satisfied,
    investigation_phase_end and investigation_phase_end_turn.

    .3 (selfcheck): the CHECKLIST body ends at the first action line (split_checklist). The remainder is not
    executed; the checklist event records it (checklist_trailing_text, checklist_trailing_action) and so does the
    trace (guidance_checklist_trailing_*). The next turn shows the parsed list in the fixed block exactly as after a
    CHECKLIST without a remainder (the checklist event itself never enters the observed-event history). A body
    that is empty after the cut is rejected as checklist_empty (no action unit). Until the list is accepted the
    action name is also recognised in any case and with attached trailing punctuation (CHECKLIST_VERB_RE), and
    every other response is rejected as checklist_required before the one-action and SQL parsing, so that no
    pre-checklist rejection costs an action unit."""
    limits = limits or StudyLimits()
    if guidance is not None and guidance.get("mode", "none") == "none":
        guidance = None
    guidance_mode = None if guidance is None else guidance.get("mode")
    if guidance is not None:
        if guidance_mode not in GUIDANCE_MODES[1:]:
            raise ValueError("guidance mode must be selfcheck or targets")
        if arm != "generic":
            raise ValueError("guidance applies to the Agent (generic) arm only")
        if investigation is not None and investigation.get("mode", "none") not in (
            ("none",) + GUIDANCE_INVESTIGATION_MODES
        ):
            raise ValueError("guidance is combined only with the pre_tool investigation phase")
        if guidance_mode == "targets":
            if not isinstance(guidance.get("items"), list) or not all(
                isinstance(q, str) and q.strip() for q in guidance["items"]
            ):
                raise ValueError("guidance targets need a list of nonempty question strings")
        elif guidance.get("items") is not None:
            raise ValueError("guidance selfcheck takes no items")
    checklist_done = False
    guidance_items = list(guidance["items"]) if guidance_mode == "targets" else None
    checklist_call = None
    checklist_trailing = None
    if investigation is not None and investigation.get("mode", "none") == "none":
        investigation = None
    if investigation is not None:
        mode, k = investigation.get("mode"), investigation.get("pre_min_actions")
        guide, guide_ids = investigation.get("guidelines"), list(investigation.get("guideline_ids") or [])
        if mode not in INVESTIGATION_MODES[1:] or type(k) is not int or k < 1:
            raise ValueError(
                "investigation needs mode pre/pre_guided/pre_probe/pre_ask/pre_lookup/pre_tool and a positive integer "
                "pre_min_actions"
            )
        if arm != "generic":
            raise ValueError("the investigation phase applies to the Agent (generic) arm only")
        if (mode == "pre_guided") != (isinstance(guide, str) and bool(guide.strip())):
            raise ValueError("investigation guidelines are required for pre_guided and forbidden for pre")
        if mode != "pre_guided" and guide_ids:
            raise ValueError("investigation guideline ids are recorded only for pre_guided")
        if mode in SINGLE_TOOL_INVESTIGATION:
            if INVESTIGATION_COUNTED[mode][0].lower() not in tools:
                raise ValueError(f"investigation {mode} needs the {INVESTIGATION_COUNTED[mode][0]} tool")
            if "inspect" in tools:
                raise ValueError(f"investigation {mode} is not defined with VALUES/ROWS tools")
    if plan_block is not None and (investigation is None or not isinstance(plan_block, str) or not plan_block.strip()):
        raise ValueError("an investigation plan block needs an investigation phase and nonempty text")
    inv_done = inv_rejections = 0
    inv_counted = None if investigation is None else INVESTIGATION_COUNTED[investigation["mode"]]
    inv_single = investigation is not None and investigation["mode"] in SINGLE_TOOL_INVESTIGATION
    # Name of the counted action(s) in prompts and rejection messages ("PROBE", "ASK", or for pre_lookup
    # "PROBE or DESCRIBE" when DESCRIBE is offered, else "PROBE"; for pre_tool "PROBE, DESCRIBE or ASK", without
    # DESCRIBE "PROBE or ASK"). Only the counted tools that are offered are named.
    inv_label = None
    if inv_single:
        offered = [
            a
            for a in inv_counted
            if (a != "DESCRIBE" or tools.get("describe") is not None) and (a != "ASK" or "ask" in tools)
        ]
        inv_label = offered[0] if len(offered) == 1 else ", ".join(offered[:-1]) + " or " + offered[-1]
    inv_end = inv_end_turn = None  # PROBE-first / ASK-first: how and when the phase ended
    if instruction_variant not in C.INSTRUCTION_VARIANTS:
        raise ValueError(f"unknown instruction variant {instruction_variant!r}")
    # Recorded only when not the default, so a v1 trace keeps its exact shape.
    variant_field = {} if instruction_variant == C.INSTRUCTION_VARIANT else {"instruction_variant": instruction_variant}
    if arm not in ("generic", "direct"):
        raise ValueError("study-v2 currently supports generic A and direct D only")
    if budgets.llm_turns < 1 or not float(budgets.action_units).is_integer():
        raise ValueError("study-v2 requires positive LLM budget and integral action budget")
    if any(budgets.cost_for(c) != 1 for c in C.CHANNELS):
        raise ValueError("study-v2 uses uniform logical-action costs")
    if arm == "direct" and (tools or budgets.action_units or budgets.llm_turns != 1):
        raise ValueError("Direct requires zero tools/actions and one LLM call")
    for tool in tools.values():
        tool.capture_raw = True
        tool.cache_revision = config_sha or VERSION

    started = time.monotonic()
    counts = {
        "probe": 0,
        "retrieve": 0,
        "ask": 0,
        "llm_turns": 0,
        "action_units": 0,
        "action_attempts": 0,
        "rejected": 0,
        "completion_tokens_observed": 0,
        "output_tokens_budget_charged": 0,
        "usage_missing_calls": 0,
    }
    events, calls, candidates = [], [], []
    by_id = {}
    active = final_id = final_sql = None
    termination = "llm_budget"
    first_limit = None
    error = None
    channels = tuple(tools)
    transcript = []
    describe = tools.get("describe")
    if describe is not None and "retrieve" in tools:
        raise ValueError("DESCRIBE replaces the RETRIEVE/READ document tools; offer one or the other")
    describe_lines = None if describe is None else describe_action_lines(describe.max_columns, describe.page_chars)

    def add(kind, payload=None, **fields):
        event = {
            "event_id": f"e{len(events) + 1}",
            "turn_index": counts["llm_turns"] - 1,
            "kind": kind,
            "payload": payload,
            **fields,
        }
        events.append(event)
        # Evaluation-only raw responses never enter the next model prompt.
        visible = {k: v for k, v in event.items() if k not in ("raw_payload", "tool_meta")}
        if kind != "checklist":  # the list is shown in the fixed guidance block instead
            transcript.append(visible)
        return event

    def charge(units=1):
        nonlocal first_limit
        counts["action_attempts"] += units
        actual = min(units, int(budgets.action_units) - counts["action_units"])
        counts["action_units"] += actual
        if actual and counts["action_units"] == budgets.action_units:
            first_limit = first_limit or "action_budget"
        return actual

    def reject(action, payload, reason, units=1, extra=None):
        charged = charge(units)
        counts["rejected"] += 1
        add("rejected", payload, action=action, error=reason, action_cost=charged, **(extra or {}))

    def register(obj, operation_default="generate"):
        nonlocal active
        if not isinstance(obj, dict) or not isinstance(obj.get("sql"), str) or not obj["sql"].strip():
            raise ValueError("candidate needs nonempty sql")
        sql = obj["sql"].strip()
        if sql.startswith("```"):
            match = re.fullmatch(r"```(?:sql)?\s*\n(.*?)\n```", sql, re.DOTALL | re.IGNORECASE)
            if not match:
                raise ValueError("candidate fence must contain the entire SQL payload")
            sql = match.group(1).strip()
        statements = sqlparse.parse(sql)
        # This profile deliberately covers single-query answers. Session/bundle
        # workflows need a separate adapter and evaluation artifact contract.
        if not is_single_select(statements):
            raise ValueError("candidate must contain exactly one SELECT/WITH answer query")
        from core.db import _read_only_query

        safe, reason = _read_only_query(sql)
        if not safe:
            raise ValueError(f"candidate read-only guard: {reason}")
        sql = clean_sql(sql)
        if not sql:
            raise ValueError("candidate SQL is empty after normalization")
        parents = obj.get("parent_candidate_ids", [])
        if not isinstance(parents, list) or any(not isinstance(p, str) or p not in by_id for p in parents):
            raise ValueError("parents must refer to already registered candidate IDs")
        if len(set(parents)) != len(parents):
            raise ValueError("duplicate candidate parent")
        operation = obj.get("operation", operation_default)
        if operation not in ("generate", "revise", "combine"):
            raise ValueError("invalid candidate operation")
        if (
            (operation == "generate" and parents)
            or (operation == "revise" and len(parents) != 1)
            or (operation == "combine" and len(parents) < 2)
        ):
            raise ValueError("operation does not match declared parents")
        baseline = obj.get("base_candidate_id")
        if baseline is not None and baseline not in parents:
            raise ValueError("base_candidate_id must be a declared parent")
        candidate = {
            "candidate_id": f"c{len(candidates) + 1}",
            "sql": sql,
            "parent_candidate_ids": parents,
            "operation": operation,
            "base_candidate_id": baseline,
            "branch_id": obj.get("branch_id", "main"),
            "source_state_id": f"state:{counts['llm_turns'] - 1}",
            "registered_before_event": f"e{len(events) + 1}",
        }
        candidates.append(candidate)
        by_id[candidate["candidate_id"]] = candidate
        active = candidate["candidate_id"]
        add("candidate_registered", candidate, sql_role="candidate", action_cost=0)
        return active

    for turn in range(budgets.llm_turns):
        remaining = int(budgets.action_units) - counts["action_units"]
        output_left = limits.episode_output_tokens - counts["output_tokens_budget_charged"]
        if output_left <= 0:
            termination = "output_budget"
            first_limit = first_limit or "output_budget"
            break
        reason = (
            "direct"
            if arm == "direct"
            else (
                "llm_budget"
                if turn == budgets.llm_turns - 1
                else (
                    "action_budget"
                    if remaining == 0
                    else "output_budget" if output_left <= limits.finalization_output_tokens else None
                )
            )
        )
        forced = reason is not None
        if forced and reason != "direct":
            first_limit = first_limit or reason
        cap = min(
            limits.per_call_output_tokens, output_left if forced else output_left - limits.finalization_output_tokens
        )
        phase = investigation is not None and inv_done < investigation["pre_min_actions"] and not forced
        if inv_single and inv_end is None and forced:
            # The phase was not satisfied when the final call came; finalization overrides it.
            inv_end = "budget_exhausted" if reason == "action_budget" else "forced_finalization"
            inv_end_turn = turn
        ck_phase = guidance_mode == "selfcheck" and not checklist_done and not forced
        header = instructions(
            dialect,
            channels,
            remaining,
            budgets.llm_turns - turn,
            forced,
            variant=instruction_variant,
            investigation=(
                (
                    (investigation["pre_min_actions"], inv_done, inv_label)
                    if inv_single
                    else (investigation["pre_min_actions"], inv_done)
                )
                if phase
                else None
            ),
            guidelines=investigation["guidelines"] if phase else None,
            plan=plan_block if phase else None,
            ask_action=ask_action,
            **({} if describe is None else {"describe_lines": describe_lines}),
            **({} if guidance is None else {"checklist_turn": ck_phase, "guidance_items": guidance_items}),
        )
        initial = spec.seed_prompt + "\n" + (spec.hint or "") + "\n" + header
        if turn == 0:
            base = spec.standard_seed_prompt if spec.standard_seed_prompt is not None else spec.seed_prompt
            assert_no_forbidden(base + "\n" + (spec.hint or "") + "\n" + header, spec.forbidden)
            assert_no_evaluation_payload(initial, spec.evaluation_only_forbidden)
        prompt = (
            initial + "\nObserved events (complete, no summarization):\n" + json.dumps(transcript, ensure_ascii=False)
        )
        call = {
            "turn_index": turn,
            "prompt": prompt,
            "prompt_sha256": digest(prompt),
            "context_policy": "full_observed_event_history",
            "context_event_ids": [e["event_id"] for e in transcript],
            "requested_max_output_tokens": cap,
            "finalization": forced,
            "finalization_reason": reason,
            "response_text": None,
            "usage": None,
            **variant_field,
            **({} if investigation is None else {"investigation_phase": phase}),
            **({} if guidance is None else {"checklist_required": ck_phase, "checklist_turn": False}),
        }
        calls.append(call)
        counts["llm_turns"] += 1
        call_start = time.monotonic()
        try:
            if isinstance(llm, MockLLM):
                text = llm(prompt)
                usage = getattr(llm, "last_usage", None) or {
                    "completion_tokens": 0,
                    "reasoning_tokens": None,
                    "simulated": True,
                }
            else:
                text = llm(prompt, max_output_tokens=cap, turn_index=turn)
                usage = getattr(llm, "last_usage", None)
        except Exception as exc:
            # No hidden retries. Usage for a failed provider request is unknown;
            # reserve its full allowance rather than claim a zero-cost failure.
            call.update(
                error=f"{type(exc).__name__}: {str(exc)[:300]}",
                latency_ms=round((time.monotonic() - call_start) * 1000, 3),
            )
            counts["usage_missing_calls"] += 1
            counts["output_tokens_budget_charged"] += cap
            error, termination = call["error"], "provider_error"
            break
        call.update(
            response_text=text,
            usage=usage,
            cache_hit=bool(getattr(llm, "last_cache_hit", False)),
            latency_ms=0.0 if isinstance(llm, MockLLM) else round((time.monotonic() - call_start) * 1000, 3),
        )
        observed = (usage or {}).get("completion_tokens")
        if isinstance(observed, int) and observed >= 0:
            counts["completion_tokens_observed"] += observed
            counts["output_tokens_budget_charged"] += observed
            if observed > cap:
                call["provider_cap_overshoot_tokens"] = observed - cap
                termination, error = "provider_cap_violation", PROVIDER_CAP_VIOLATION_ERROR
                break
        else:
            counts["usage_missing_calls"] += 1
            counts["output_tokens_budget_charged"] += cap
        if (
            limits.episode_output_tokens - counts["output_tokens_budget_charged"] <= limits.finalization_output_tokens
            and not forced
        ):
            first_limit = first_limit or "output_budget"
        if not isinstance(text, str):
            text = ""
        verb, _, payload = text.strip().partition(" ")
        verb, payload = verb.strip(), payload.strip()
        # A newline may delimit an action just as a space does.
        parts = text.strip().split(None, 1)
        verb, payload = (parts[0], parts[1]) if len(parts) == 2 else (verb, payload)
        # .3: the tolerant CHECKLIST spelling applies only before the list is accepted (ck_phase).
        ck_verb = verb == "CHECKLIST" or (ck_phase and CHECKLIST_VERB_RE.fullmatch(verb) is not None)
        try:
            if guidance_mode == "selfcheck" and ck_verb and not forced:
                # Neither outcome costs an action unit; the LLM call is spent either way.
                # .3: the list ends at the first action line; the remainder is recorded, never executed.
                body, trailing = split_checklist(payload, "inspect" in tools)
                items = parse_checklist(body)
                if checklist_done:
                    reject(
                        verb,
                        payload,
                        "a CHECKLIST was already emitted",
                        units=0,
                        extra={"reason": CHECKLIST_REPEAT_REASON},
                    )
                elif not body.strip():
                    reject(
                        verb,
                        payload,
                        "CHECKLIST needs a numbered list",
                        units=0,
                        extra={"reason": CHECKLIST_EMPTY_REASON},
                    )
                else:
                    checklist_done, guidance_items, checklist_call = True, items, turn
                    checklist_trailing = trailing
                    call["checklist_turn"] = True
                    add(
                        "checklist",
                        {"text": body, "items": items},
                        action="CHECKLIST",
                        action_cost=0,
                        checklist_trailing_text=trailing,
                        checklist_trailing_action=trailing is not None,
                        **({} if verb == "CHECKLIST" else {"checklist_verb_text": verb}),
                    )
                continue
            if ck_phase:
                # .3: checked before the one-action and SQL parsing below, so that nothing emitted before the
                # list (several actions, unparsable text) costs an action unit; the list is free by design.
                reject(
                    verb,
                    payload,
                    "a CHECKLIST action is required before any other action",
                    units=0,
                    extra={"reason": CHECKLIST_REASON},
                )
                continue
            # Ignore quoted strings/comments while rejecting additional action
            # headers hidden after the first action (including after a fence).
            unquoted = "".join(
                (
                    t.value
                    if t.ttype not in sqlparse.tokens.Literal.String and t.ttype not in sqlparse.tokens.Comment
                    else " "
                )
                for statement in sqlparse.parse(payload)
                for t in statement.flatten()
            )
            if re.search(r"(?m)^\s*(?:ANSWER|CANDIDATE|PROBE|EXECUTE|CHECK|RETRIEVE|READ|ASK)\b", unquoted):
                raise ValueError("emit exactly one action per response")
            if describe is not None and re.search(r"(?m)^\s*DESCRIBE\b", unquoted):
                raise ValueError("emit exactly one action per response")
            if "inspect" in tools and re.search(r"(?m)^\s*(?:VALUES\s+[^\s(]|ROWS\s+\S+\s+WHERE\b)", unquoted):
                raise ValueError("emit exactly one action per response")
            if phase and verb in ("ANSWER", "CANDIDATE"):
                # The rule itself never costs an action unit; the LLM call is still spent.
                inv_rejections += 1
                reject(
                    verb,
                    payload,
                    (
                        "investigation phase: at least %d PROBE/ASK actions are required "
                        "before CANDIDATE or ANSWER (%d done)" % (investigation["pre_min_actions"], inv_done)
                    ).replace("PROBE/ASK", inv_label if inv_single else "PROBE/ASK"),
                    units=0,
                    extra={"reason": INVESTIGATION_PHASE_REASON},
                )
                continue
            if phase and inv_single and verb in PHASE_HIDDEN_CANDIDATE_TOOLS:
                # .3: no candidate can exist during the phase; rejected like ANSWER/CANDIDATE, no action unit.
                inv_rejections += 1
                reject(
                    verb,
                    payload,
                    "investigation phase: at least %d %s actions are required before EXECUTE or "
                    "CHECK (%d done)" % (investigation["pre_min_actions"], inv_label, inv_done),
                    units=0,
                    extra={"reason": INVESTIGATION_PHASE_REASON},
                )
                continue
            if verb == "ANSWER" and payload:
                if payload.startswith("{"):
                    obj = json.loads(payload)
                    if not isinstance(obj, dict):
                        raise ValueError("ANSWER JSON must be an object")
                    if "candidate_id" in obj:
                        if set(obj) != {"candidate_id"}:
                            raise ValueError("candidate_id submission cannot also supply SQL or lineage")
                        selected = obj["candidate_id"]
                        if not isinstance(selected, str) or selected not in by_id:
                            raise ValueError("unknown final candidate ID")
                        final_id = selected
                    else:
                        final_id = register(obj)
                else:
                    final_id = register({"sql": payload})
                final_sql = by_id[final_id]["sql"]
                active = final_id
                add("final_submitted", {"candidate_id": final_id, "sql": final_sql}, sql_role="final", action_cost=0)
                termination = "answer"
                break
            if forced:
                reject(verb, payload, "only ANSWER is allowed during finalization", units=0)
                termination = "invalid_finalization"
                break
            if verb == "CANDIDATE":
                register(json.loads(payload))
                continue
            role, candidate_id = "probe", None
            # A fence around the whole payload is formatting; strip it before the
            # statement split and the read-only guard (all conditions).
            sql = strip_sql_fence(payload) if verb == "PROBE" else payload
            channel = {
                "PROBE": "probe",
                "EXECUTE": "probe",
                "CHECK": "probe",
                "RETRIEVE": "retrieve",
                "READ": "retrieve",
                "ASK": "ask",
            }.get(verb)
            inspect = verb in INSPECT_ACTIONS and "inspect" in tools  # probe-channel actions, own tool
            channel = "probe" if inspect else channel
            describing = verb == "DESCRIBE" and describe is not None
            if describing:
                channel = DESCRIBE_CHANNEL
            if (channel not in tools and not describing) or not payload:
                reject(verb, payload, "unrecognized/unavailable action or empty payload")
                continue
            if verb == "EXECUTE":
                candidate_id, role = strip_sql_fence(payload), "candidate"
                sql = by_id[candidate_id]["sql"]
            elif verb == "CHECK":
                obj = json.loads(strip_sql_fence(payload))
                candidate_id, role = obj["candidate_id"], "check"
                if candidate_id not in by_id:
                    raise ValueError("unknown check candidate ID")
                sql = obj["sql"]
                if not isinstance(sql, str):
                    raise ValueError("check sql must be a string")
                sql = strip_sql_fence(sql)
            requests = [payload] if inspect else sqlparse.split(sql) if channel == "probe" else [payload]
            if not requests:
                reject(verb, payload, "no SQL statements")
                continue
            counted_call = False
            for request_index, request in enumerate(requests):
                if counts["action_units"] >= budgets.action_units:
                    add("batch_limited", {"unexecuted_statements": len(requests) - request_index}, action_cost=0)
                    break
                if counts[channel] >= budgets.limit_for(channel):
                    reject(verb, request, f"{channel} cap exhausted")
                    continue
                cost = charge()
                counts[channel] += 1
                tool = describe if describing else tools["inspect" if inspect else channel]
                t0 = time.monotonic()
                try:
                    if verb == "READ":
                        read = json.loads(request) if request.startswith("{") else {"document_id": request}
                        if not isinstance(read, dict) or set(read) - {"document_id", "offset"}:
                            raise ValueError("READ requires document_id and optional offset")
                        cid, offset = read["document_id"], read.get("offset", 0)
                        if not isinstance(cid, str) or type(offset) is not int or offset < 0:
                            raise ValueError("invalid READ document_id/offset")
                        doc = tool.by_cid.get(cid)
                        if doc is None:
                            result = ToolResult(None, error="unknown document ID")
                        else:
                            raw_text = doc.get("text", "")
                            if offset > len(raw_text):
                                raise ValueError("READ offset beyond document end")
                            end = min(offset + tool.max_chars, len(raw_text))
                            more = end < len(raw_text)
                            rendered = f"[{cid}] {doc.get('title', '')}\n" + raw_text[offset:end]
                            rendered += f"\n[offset={offset}; end={end}; next_offset={end if more else 'none'}]"
                            result = ToolResult(
                                rendered,
                                meta={
                                    "raw_payload": {
                                        "cid": cid,
                                        "title": doc.get("title", ""),
                                        "text": doc.get("text", ""),
                                    },
                                    "offset": offset,
                                    "end": end,
                                    "next_offset": end if more else None,
                                    "characters_truncated": offset > 0 or more,
                                    "render_max_chars": tool.max_chars,
                                },
                            )
                    elif inspect:
                        result = tool.invoke(verb + " " + request)
                    else:
                        result = tool.invoke(request)
                except Exception as exc:
                    result = ToolResult(None, error=f"{type(exc).__name__}: {str(exc)[:300]}")
                meta = dict(result.meta)
                raw = meta.pop("raw_payload", {"output": result.output, "error": result.error})
                add(
                    "tool_result",
                    request,
                    action=verb,
                    channel=channel,
                    sql_role=role if channel == "probe" else None,
                    candidate_id=candidate_id,
                    action_cost=cost,
                    raw_payload=raw,
                    raw_payload_sha256=digest(raw),
                    model_visible_output=result.output,
                    model_visible_sha256=digest({"output": result.output, "error": result.error}),
                    error=result.error,
                    tool_meta=meta,
                    tool_latency_ms=0.0 if isinstance(llm, MockLLM) else round((time.monotonic() - t0) * 1000, 3),
                )
                if investigation is not None and not inv_single and (verb in inv_counted or inspect):
                    inv_done += 1  # pre / pre_guided: per executed statement, as before
                elif inv_single and phase and verb in inv_counted:
                    counted_call = True  # PROBE-first / ASK-first (.3): once per call, below
            if counted_call:
                inv_done += 1
                if inv_done >= investigation["pre_min_actions"]:
                    inv_end, inv_end_turn = "satisfied", turn
        except (ValueError, KeyError, TypeError, sqlparse.exceptions.SQLParseError) as exc:
            # SQLParseError: sqlparse's token/depth limits on a runaway response (2026-11-12 fix).
            reject(verb, payload, str(exc), units=0 if forced or ck_phase else 1)  # .3: ck_phase never charges
            if forced:
                termination = "invalid_finalization"
                break

    for event in events:
        if event.get("sql_role") == "probe":
            # Exact matches are auditable flags, never retroactive registration.
            event["possible_answer_probe"] = any(clean_sql(event["payload"]) == c["sql"] for c in candidates)
            event["candidate_role_review"] = (
                "exact_registered_sql_match" if event["possible_answer_probe"] else "unassessed"
            )
    q0 = q0_fields(events)
    trace = {
        "schema_version": VERSION,
        "item": spec.item,
        "arm": arm,
        "model": model,
        "seed_prompt_sha": spec.seed_prompt_sha,
        "manifest_sha": manifest_sha,
        "config_sha": config_sha,
        "repeat_index": repeat_index,
        **variant_field,
        "execution_scope": "single_read_only_SQL_answer; no session/artifact workflows",
        "capabilities": {
            "db_query_and_schema": "probe" in tools,
            "candidate_execute_and_check": "probe" in tools,
            "document_search_and_paginated_read": "retrieve" in tools,
            "fixed_clarification": "ask" in tools,
        },
        "transport_retry_policy": {"agent_generation_sdk_max_retries": 0, "controller_retries": 0},
        "events": events,
        "llm_calls": calls,
        "candidates": candidates,
        "active_candidate_id": active,
        "final_candidate_id": final_id,
        "final_sql": final_sql,
        "counts": counts,
        "terminated_by": termination,
        "first_limit_reached": first_limit,
        "error": error,
        "ts": now(),
        "limits": asdict(limits),
        "budgets": asdict(budgets),
        "output_accounting": "completion includes reasoning where provider reports it; missing usage charged at requested cap",
        "reasoning_tokens": (
            sum((c.get("usage") or {}).get("reasoning_tokens", 0) for c in calls)
            if calls and all(isinstance((c.get("usage") or {}).get("reasoning_tokens"), int) for c in calls)
            else None
        ),
        "episode_wall_ms": 0.0 if isinstance(llm, MockLLM) else round((time.monotonic() - started) * 1000, 3),
        "q0": q0,
    }
    if "inspect" in tools:
        # --probe-tools sql+inspect only, so a default trace keeps its exact shape.
        trace["inspect_actions"] = inspect_action_count(events)
    if describe is not None:
        # DESCRIBE offered only, so a BEAVER / Direct trace keeps the study_v2 shape.
        trace["capabilities"]["benchmark_documentation_lookup"] = True
        trace.update(
            describe_calls=describe_call_count(events),
            describe_response_chars=sum(
                len(e.get("model_visible_output") or e.get("error") or "")
                for e in events
                if e.get("kind") == "tool_result" and e.get("action") == "DESCRIBE"
            ),
            describe_action_lines=describe_lines,
            describe_action_lines_sha256=digest("\n".join(describe_lines)),
        )
    if guidance is not None:
        trace.update(
            guidance_mode=guidance_mode,
            guidance_items=guidance_items,
            guidance_checklist_turn=checklist_call,
            guidance_checklist_rejections=sum(
                1
                for e in events
                if e.get("reason") in (CHECKLIST_REASON, CHECKLIST_REPEAT_REASON, CHECKLIST_EMPTY_REASON)
            ),
            guidance_header_sha256=digest(GUIDANCE_HEADER),
            guidance_followup_sha256=digest(GUIDANCE_FOLLOWUP),
        )
        if guidance_mode == "selfcheck":
            trace["guidance_checklist_instruction_sha256"] = digest(CHECKLIST_INSTRUCTION)
            # .3: the remainder cut from the accepted CHECKLIST (None without one); never executed or shown.
            trace.update(
                guidance_checklist_trailing_text=checklist_trailing,
                guidance_checklist_trailing_action=checklist_trailing is not None,
            )
    if investigation is not None:
        guide = investigation["guidelines"]
        trace.update(
            investigation_mode=investigation["mode"],
            investigation_pre_min_actions=investigation["pre_min_actions"],
            investigation_actions_before_first_candidate=investigation_actions_before_first_candidate(
                events, inv_counted if inv_single else None
            ),
            investigation_rejections=inv_rejections,
            investigation_guideline_ids=list(investigation.get("guideline_ids") or []),
            investigation_guidelines_sha256=digest(guide) if guide else None,
        )
        if inv_single:
            # pre_probe / pre_ask only, so pre / pre_guided traces keep their shape.
            trace["investigation_counted_actions"] = list(inv_counted)
            # .3 compliance record: counted calls made during the phase (at most k), whether k was reached,
            # and how/when the phase ended (INVESTIGATION_PHASE_ENDS).
            trace.update(
                investigation_required=investigation["pre_min_actions"],
                investigation_done=inv_done,
                investigation_satisfied=inv_done >= investigation["pre_min_actions"],
                investigation_phase_end=inv_end or "terminated",
                investigation_phase_end_turn=inv_end_turn,
            )
    return trace


def q0_fields(events):
    """Mark every tool_result event with before_q0 (in place) and return the trace's q0 block."""
    first = next((i for i, e in enumerate(events) if e.get("kind") == "candidate_registered"), None)
    for i, event in enumerate(events):
        if event.get("kind") == "tool_result":
            event["before_q0"] = first is None or i < first
    tools = [e for e in events if e.get("kind") == "tool_result"]
    return {
        "rule": Q0_RULE,
        "event_id": None if first is None else events[first]["event_id"],
        "turn_index": None if first is None else events[first]["turn_index"],
        "candidate_id": None if first is None else (events[first].get("payload") or {}).get("candidate_id"),
        "tool_results_before_q0": sum(1 for e in tools if e["before_q0"]),
        "tool_results_after_q0": sum(1 for e in tools if not e["before_q0"]),
    }


def q0_errors(trace):
    """The recorded q0 block and before_q0 flags agree with the event order."""
    events = trace.get("events", [])
    marked = [e.get("before_q0") for e in events if e.get("kind") == "tool_result"]
    copy = [dict(e) for e in events]
    expected = q0_fields(copy)
    if trace.get("q0") != expected or marked != [e["before_q0"] for e in copy if e.get("kind") == "tool_result"]:
        return ["q0 block or before_q0 flags disagree with the event order"]
    return []


def investigation_actions_before_first_candidate(events, actions=None):
    """PROBE/ASK (and VALUES/ROWS) tool results recorded before the first candidate registration.
    ``actions`` (pre_probe / pre_ask) restricts the count to those action names."""
    n = 0
    for event in events:
        if event.get("kind") == "candidate_registered":
            break
        if event.get("kind") != "tool_result":
            continue
        if (
            event.get("action") in actions
            if actions is not None
            else (event.get("action") in INVESTIGATION_ACTIONS or event.get("action") in INSPECT_ACTIONS)
        ):
            n += 1
    return n


def describe_call_count(events):
    """Executed DESCRIBE tool results (each one action on the retrieve channel)."""
    return sum(1 for e in events if e.get("kind") == "tool_result" and e.get("action") == "DESCRIBE")


def describe_errors(trace):
    """Invariants of a trace with DESCRIBE offered."""
    errors = []
    events = trace.get("events", [])
    if describe_call_count(events) != trace.get("describe_calls"):
        errors.append("describe call count mismatch")
    for e in events:
        if e.get("kind") == "tool_result" and e.get("action") == "DESCRIBE":
            if (e.get("channel"), e.get("action_cost")) != (DESCRIBE_CHANNEL, 1):
                errors.append("DESCRIBE event must be a retrieve-channel action costing one unit")
            if e.get("error") is None and not isinstance((e.get("tool_meta") or {}).get("passages"), list):
                errors.append("DESCRIBE event lacks its passage flags")
    if trace.get("counts", {}).get("retrieve", 0) != sum(
        1 for e in events if e.get("kind") == "tool_result" and e.get("channel") == "retrieve"
    ):
        errors.append("retrieve channel count mismatch")
    return errors


def inspect_action_count(events):
    """Executed VALUES/ROWS tool results (each one action on the probe channel)."""
    return sum(1 for e in events if e.get("kind") == "tool_result" and e.get("action") in INSPECT_ACTIONS)


def inspect_errors(trace):
    """Invariants of a --probe-tools sql+inspect trace."""
    errors = []
    events = trace.get("events", [])
    if inspect_action_count(events) != trace.get("inspect_actions"):
        errors.append("inspect action count mismatch")
    for e in events:
        if e.get("kind") == "tool_result" and e.get("action") in INSPECT_ACTIONS:
            meta = e.get("tool_meta") or {}
            if (e.get("channel"), e.get("sql_role"), e.get("action_cost")) != ("probe", "probe", 1):
                errors.append("inspect event must be a probe-channel action costing one unit")
            if type(meta.get("internal_statements")) is not int or meta.get("internal_statements") != len(
                meta.get("executed_sql") or []
            ):
                errors.append("inspect event lacks executed_sql/internal_statements")
    return errors


def provider_cap_overshoot(trace):
    """Recorded overshoot of a final provider-cap-violating call, else 0."""
    calls = trace.get("llm_calls") or []
    if trace.get("terminated_by") != "provider_cap_violation" or not calls:
        return 0
    last = calls[-1]
    observed = (last.get("usage") or {}).get("completion_tokens")
    cap = last.get("requested_max_output_tokens")
    overshoot = last.get("provider_cap_overshoot_tokens")
    if not all(type(v) is int for v in (observed, cap, overshoot)) or observed <= cap:
        return 0
    return overshoot if overshoot == observed - cap else 0


def validate_study_trace(trace):
    """Check a trace's accounting and caps against its budgets; return a list of error messages."""
    errors = []
    counts, budgets = trace.get("counts", {}), trace.get("budgets", {})
    if counts.get("action_units", 0) != sum(e.get("action_cost", 0) for e in trace.get("events", [])):
        errors.append("action accounting mismatch")
    if counts.get("action_units", 0) > budgets.get("action_units", 0):
        errors.append("action cap exceeded")
    if counts.get("llm_turns", 0) != len(trace.get("llm_calls", [])):
        errors.append("LLM call accounting mismatch")
    if counts.get("llm_turns", 0) > budgets.get("llm_turns", 0):
        errors.append("LLM cap exceeded")
    if (
        counts.get("output_tokens_budget_charged", 0) - provider_cap_overshoot(trace)
        > trace["limits"]["episode_output_tokens"]
    ):
        errors.append("output cap exceeded")
    if trace.get("terminated_by") == "provider_cap_violation" and trace.get("final_sql") is not None:
        errors.append("provider cap violation with final SQL")
    for channel in C.CHANNELS:
        if counts.get(channel, 0) > budgets.get(channel, 0):
            errors.append(f"{channel} cap exceeded")
    candidates = {c["candidate_id"]: c for c in trace.get("candidates", [])}
    if len(candidates) != len(trace.get("candidates", [])):
        errors.append("duplicate candidate ID")
    if trace.get("terminated_by") == "answer" and not trace.get("final_sql"):
        errors.append("answer termination without final SQL")
    if trace.get("final_sql") is not None:
        cid = trace.get("final_candidate_id")
        if cid not in candidates or candidates[cid]["sql"] != trace["final_sql"]:
            errors.append("final SQL is absent from candidate pool")
    registered = set()
    for event in trace.get("events", []):
        if event.get("kind") == "candidate_registered":
            obj = event.get("payload") or {}
            cid = obj.get("candidate_id")
            if cid not in candidates or obj != candidates[cid]:
                errors.append("candidate registration/pool mismatch")
            if any(p not in registered for p in obj.get("parent_candidate_ids", [])):
                errors.append("candidate parent not registered before child")
            if cid in registered:
                errors.append("duplicate candidate registration")
            registered.add(cid)
        if event.get("candidate_id") is not None and event["candidate_id"] not in registered:
            errors.append("candidate used before registration")
        if (
            event.get("kind") == "final_submitted"
            and (event.get("payload") or {}).get("candidate_id") not in registered
        ):
            errors.append("final candidate used before registration")
        if event.get("kind") == "tool_result":
            if digest(event["raw_payload"]) != event["raw_payload_sha256"]:
                errors.append("raw payload hash mismatch")
            if (
                digest({"output": event["model_visible_output"], "error": event.get("error")})
                != event["model_visible_sha256"]
            ):
                errors.append("model-visible payload hash mismatch")
    if registered != set(candidates):
        errors.append("candidate pool contains unregistered IDs")
    if "inspect_actions" in trace:
        errors += inspect_errors(trace)
    if "describe_calls" in trace:
        errors += describe_errors(trace)
    if "investigation_mode" in trace:
        errors += investigation_errors(trace)
    if "guidance_mode" in trace:
        errors += guidance_errors(trace)
    if "q0" in trace:
        errors += q0_errors(trace)
    return errors


def guidance_errors(trace):
    """Invariants of a guidance (selfcheck / targets) trace."""
    errors = []
    events, calls = trace.get("events", []), trace.get("llm_calls", [])
    mode = trace.get("guidance_mode")
    if mode not in GUIDANCE_MODES[1:]:
        return ["invalid guidance mode"]
    checklists = [i for i, e in enumerate(events) if e.get("kind") == "checklist"]
    marked = [i for i, c in enumerate(calls) if c.get("checklist_turn")]
    if mode == "targets":
        if checklists or marked or trace.get("guidance_checklist_turn") is not None:
            errors.append("targets guidance must not contain a CHECKLIST")
        return errors
    if len(checklists) > 1 or len(marked) != len(checklists):
        errors.append("checklist event / call marker mismatch")
    if checklists:
        first = checklists[0]
        if events[first].get("action_cost") != 0:
            errors.append("checklist charged an action")
        if any(e.get("kind") in ("tool_result", "candidate_registered") for e in events[:first]):
            errors.append("action or candidate before the checklist")
        if (
            not marked
            or trace.get("guidance_checklist_turn") != marked[0]
            or trace.get("guidance_items") != (events[first].get("payload") or {}).get("items")
        ):
            errors.append("checklist turn/items not recorded")
        if "checklist_trailing_action" in events[first]:
            errors += checklist_cut_errors(trace, events[first], calls[marked[0]] if marked else {})
        if "checklist_verb_text" in events[first]:
            spelled = events[first]["checklist_verb_text"]
            parts = ((calls[marked[0]] if marked else {}).get("response_text") or "").split(None, 1)
            if (
                not isinstance(spelled, str)
                or spelled == "CHECKLIST"
                or not CHECKLIST_VERB_RE.fullmatch(spelled)
                or not parts
                or parts[0] != spelled
            ):
                errors.append("checklist spelling not recorded as emitted")
    elif trace.get("guidance_checklist_turn") is not None:
        errors.append("checklist turn recorded without a checklist event")
    if "guidance_checklist_trailing_action" in trace:
        # .3 traces: nothing rejected before the list is accepted costs an action unit.
        before = {i for i, c in enumerate(calls) if c.get("checklist_required") and not c.get("finalization")}
        if any(
            e.get("kind") == "rejected" and e.get("turn_index") in before and e.get("action_cost") != 0 for e in events
        ):
            errors.append("pre-checklist rejection charged an action")
    if (
        "guidance_checklist_trailing_action" in trace
        and not checklists
        and (trace["guidance_checklist_trailing_action"] or trace.get("guidance_checklist_trailing_text") is not None)
    ):
        errors.append("checklist remainder recorded without a checklist event")
    return errors


def checklist_cut_errors(trace, event, call):
    """.3 traces: the recorded body/remainder are the split of the CHECKLIST response, the items are the parse
    of the body, no item holds an action line, and the trace-level copy agrees."""
    errors = []
    payload = event.get("payload") or {}
    body, trailing = payload.get("text"), event.get("checklist_trailing_text")
    parts = (call.get("response_text") or "").strip().split(None, 1)
    raw = parts[1].strip() if len(parts) == 2 else ""
    inspect = "inspect_actions" in trace
    if split_checklist(raw, inspect) != (body, trailing):
        errors.append("checklist body/remainder disagree with the CHECKLIST response")
    if event.get("checklist_trailing_action") is not (trailing is not None):
        errors.append("checklist remainder flag disagrees with the remainder")
    if payload.get("items") != parse_checklist(body or ""):
        errors.append("checklist items are not the parse of the checklist body")
    if (
        any(split_checklist(i, inspect)[1] is not None for i in payload.get("items") or [])
        or split_checklist(body or "", inspect)[1] is not None
    ):
        errors.append("checklist item contains an action line")
    if (trace.get("guidance_checklist_trailing_text"), trace.get("guidance_checklist_trailing_action")) != (
        trailing,
        trailing is not None,
    ):
        errors.append("trace checklist remainder disagrees with the checklist event")
    return errors


def investigation_errors(trace):
    """Phase invariants of an investigation (pre / pre_guided) trace."""
    errors = []
    events, calls = trace.get("events", []), trace.get("llm_calls", [])
    k = trace.get("investigation_pre_min_actions")
    if trace.get("investigation_mode") not in INVESTIGATION_MODES[1:] or type(k) is not int or k < 1:
        return ["invalid investigation mode or pre_min_actions"]
    phase_rejections = [e for e in events if e.get("reason") == INVESTIGATION_PHASE_REASON]
    if len(phase_rejections) != trace.get("investigation_rejections"):
        errors.append("investigation rejection count mismatch")
    if any(e.get("kind") != "rejected" or e.get("action_cost") != 0 for e in phase_rejections):
        errors.append("investigation-phase rejection charged an action")
    mode = trace.get("investigation_mode")
    counted = INVESTIGATION_COUNTED[mode] if mode in SINGLE_TOOL_INVESTIGATION else None
    if (counted is not None) != ("investigation_counted_actions" in trace) or (
        counted is not None and list(counted) != trace.get("investigation_counted_actions")
    ):
        errors.append("investigation counted actions missing or wrong for the mode")
    if investigation_actions_before_first_candidate(events, counted) != trace.get(
        "investigation_actions_before_first_candidate"
    ):
        errors.append("investigation action count mismatch")
    first = next((e for e in events if e.get("kind") == "candidate_registered"), None)
    if first is not None and trace.get("investigation_actions_before_first_candidate", 0) < k:
        turn = first.get("turn_index")
        if not (isinstance(turn, int) and 0 <= turn < len(calls) and calls[turn].get("finalization")):
            errors.append("candidate registered during the investigation phase")
    if (trace.get("investigation_mode") != "pre_guided") != (trace.get("investigation_guidelines_sha256") is None):
        errors.append("investigation guidelines recorded for the wrong mode")
    if counted is not None and "investigation_required" in trace:
        errors += investigation_compliance_errors(trace, counted)
    return errors


def investigation_compliance(events, calls, k, counted):
    """Recompute the .3 compliance record of a PROBE-first / ASK-first episode from its events and calls:
    (done, satisfied, phase_end, phase_end_turn). A phase turn is a call with investigation_phase true; it is
    counted when at least one tool_result of a counted action carries its turn index (once per call)."""
    phase_turns = [i for i, c in enumerate(calls) if c.get("investigation_phase")]
    counted_turns = sorted(
        {
            e.get("turn_index")
            for e in events
            if e.get("kind") == "tool_result" and e.get("action") in counted and e.get("turn_index") in phase_turns
        }
    )
    done = len(counted_turns)
    if done >= k:
        return done, True, "satisfied", counted_turns[k - 1]
    forced = next((i for i, c in enumerate(calls) if c.get("finalization")), None)
    if forced is None:
        return done, False, "terminated", None
    end = "budget_exhausted" if calls[forced].get("finalization_reason") == "action_budget" else "forced_finalization"
    return done, False, end, forced


def investigation_compliance_errors(trace, counted):
    """.3 PROBE-first / ASK-first invariants: the compliance record matches the events, the phase flags follow
    it, and no candidate, EXECUTE or CHECK result occurs inside the phase."""
    errors = []
    events, calls = trace.get("events", []), trace.get("llm_calls", [])
    k = trace.get("investigation_required")
    if k != trace.get("investigation_pre_min_actions"):
        return ["investigation_required differs from pre_min_actions"]
    done, satisfied, end, end_turn = investigation_compliance(events, calls, k, counted)
    recorded = tuple(
        trace.get(f)
        for f in (
            "investigation_done",
            "investigation_satisfied",
            "investigation_phase_end",
            "investigation_phase_end_turn",
        )
    )
    if recorded != (done, satisfied, end, end_turn):
        errors.append("investigation compliance record disagrees with the events")
    if trace.get("investigation_phase_end") not in INVESTIGATION_PHASE_ENDS:
        errors.append("invalid investigation phase end")
    # The phase covers every non-final call up to and including the satisfying one.
    for i, c in enumerate(calls):
        expected = (not c.get("finalization")) and (i <= end_turn if satisfied else (end_turn is None or i < end_turn))
        if bool(c.get("investigation_phase")) != expected:
            errors.append("investigation phase flag disagrees with the compliance record")
            break
    phase_turns = {i for i, c in enumerate(calls) if c.get("investigation_phase")}
    for e in events:
        if e.get("turn_index") not in phase_turns:
            continue
        if e.get("kind") == "candidate_registered":
            errors.append("candidate registered during the investigation phase")
        if e.get("kind") == "tool_result" and e.get("action") in PHASE_HIDDEN_CANDIDATE_TOOLS:
            errors.append("EXECUTE/CHECK executed during the investigation phase")
    return errors
