#!/usr/bin/env python3
"""System prompt, action grammar, routing hint, and frozen scaffolds.

Discipline: acquisition arms share ONE tool instruction block;
``audit_routed`` and ``oracle_routed`` add one hint paragraph,
generated mechanically from the item's bundle
entry *class labels* -- channel kinds only, never the number of propositions and
never their content (§1).  ``notice_routed`` adds one CONSTANT paragraph
(:data:`NOTICE_HINT`) that says only that the input is incomplete.
"""
from __future__ import annotations

# Fixed channel order everywhere a hint or a transcript is rendered.
CHANNEL_ORDER = ("probe", "retrieve", "ask")

AGENT_SYSTEM = (
    "You are a data analyst. You answer a question with one SQL query, and you "
    "may gather information first using the actions you are given. You emit "
    "exactly one action per turn and nothing else."
)

ACTION_LINES = {
    "probe": ("PROBE <sql>       run one read-only {dialect} query against the " "database and see its result"),
    "retrieve": (
        "RETRIEVE <query>  search the organization's semantic " "documentation and see the top {top_k} entries"
    ),
    "ask": ("ASK <question>    ask the user one clarifying question about their " "request"),
}
ANSWER_LINE = "ANSWER <sql>      give the final {dialect} query; this ends the " "episode"

ACTION_BLOCK = """\
You may take these actions, one per turn:

{action_lines}

Format rules (strict):
- Your entire reply is one action. The action word is the first token of the reply.
- No commentary before or after the action. No markdown fences.
- Everything after the action word is that action's payload.

{budget_paragraph}

Remaining information-acquisition budget: {remaining_units:g} units.

Finish with ANSWER. The final query must answer the question on its own.\
"""

# The three wordings that have run, kept verbatim as the frozen reference.
# ``budget_paragraph`` below COMPOSES the paragraph from the offered channels
# and reproduces each of these byte-for-byte; the tests assert that.
#
# Every channel offered.  Costs and per-channel caps are both stated.
BUDGET_PARAGRAPH = """\
Action costs: PROBE {probe_cost:g} unit, RETRIEVE {retrieve_cost:g} unit, and \
ASK {ask_cost:g} units. The shared information-acquisition budget starts at \
{action_units:g} units. Per-action safety limits are PROBE at most {probe}, \
RETRIEVE at most {retrieve}, and ASK at most {ask}; the episode has at most \
{llm_turns} turns. ANSWER is mandatory and does not consume acquisition units. \
A rejected or over-budget action still consumes a turn.\
"""

# Execution-only (``repair_only``) arm: RETRIEVE and ASK are not offered at all,
# so the paragraph must not name them.  Advertising an action with a limit of
# zero told the model about a channel it could only ever be rejected for, which
# is a different stimulus from not having the channel.
PROBE_ONLY_BUDGET_PARAGRAPH = """\
Action cost: PROBE {probe_cost:g} unit. The shared information-acquisition \
budget starts at {action_units:g} units. The per-action safety limit is PROBE \
at most {probe}; the episode has at most {llm_turns} turns. ANSWER is mandatory \
and does not consume acquisition units. A rejected or over-budget action still \
consumes a turn.\
"""

# The paragraph is assembled from these per-channel clauses so that it can only
# ever name actions the episode actually has.  The unit words are per channel,
# exactly as the two frozen paragraphs above spell them.
COST_CLAUSE = {
    "probe": "PROBE {probe_cost:g} unit",
    "retrieve": "RETRIEVE {retrieve_cost:g} unit",
    "ask": "ASK {ask_cost:g} units",
}
LIMIT_CLAUSE = {
    "probe": "PROBE at most {probe}",
    "retrieve": "RETRIEVE at most {retrieve}",
    "ask": "ASK at most {ask}",
}
BUDGET_HEAD = "The shared information-acquisition budget starts at {action_units:g} units."
BUDGET_TAIL = (
    "the episode has at most {llm_turns} turns. ANSWER is mandatory "
    "and does not consume acquisition units. A rejected or "
    "over-budget action still consumes a turn."
)


def budget_paragraph(offered: tuple[str, ...] | list[str]) -> str:
    """The budget/cost paragraph for exactly the offered acquisition channels.

    Composed rather than looked up, so a condition that withholds a channel --
    ``repair_only`` (PROBE only) or ``--catalog-mode absent`` (no RETRIEVE) --
    cannot end up with a paragraph that still names its cost and its safety
    limit.  Naming an action the episode does not have is the same mistake as
    listing it with a limit of zero.

    The two wordings that already ran are reproduced BYTE-FOR-BYTE
    (:data:`BUDGET_PARAGRAPH`, :data:`PROBE_ONLY_BUDGET_PARAGRAPH`).
    """
    channels = [c for c in CHANNEL_ORDER if c in set(offered)]
    if not channels:
        raise ValueError("an episode must offer at least one acquisition channel")
    costs = _join([COST_CLAUSE[c] for c in channels])
    limits = [LIMIT_CLAUSE[c] for c in channels]
    if len(channels) == 1:
        head = f"Action cost: {costs}."
        limit_sentence = f"The per-action safety limit is {limits[0]}"
    else:
        head = f"Action costs: {costs}."
        limit_sentence = f"Per-action safety limits are {_join(limits)}"
    # concatenated, never ``.format``ed: the {probe}/{action_units:g}/... fields
    # must survive for the caller to fill in
    return f"{head} {BUDGET_HEAD} {limit_sentence}; {BUDGET_TAIL}"


HINT_TEMPLATE = (
    "Diagnostic note: determining the intended computation for this " "question requires {required}.{not_required}"
)

# ``notice_routed`` (paper: notice-only).  One sentence, byte-identical for
# every item: it says that something is missing but not which kind of source
# holds it, so it carries no per-item information -- no channel phrase, no
# count, no content.  It is the control for the channel information in
# HINT_TEMPLATE; do not derive it from, or edit it alongside, that template.
NOTICE_HINT = (
    "Diagnostic note: the input does not contain all the information "
    "needed to determine the intended computation for this question."
)

PARSE_RETRY_NOTICE = (
    "Your last reply was not a single valid action. Reply with "
    "exactly one action, starting with PROBE, RETRIEVE, ASK or "
    "ANSWER as the first token."
)

FORCED_ANSWER_NOTICE = (
    "The turn budget is exhausted. Reply with ANSWER followed " "by your final {dialect} query, and nothing else."
)

ACTIONS_EXHAUSTED_NOTICE = (
    "Every action budget for this episode is spent. Reply "
    "with ANSWER followed by your final {dialect} query, "
    "and nothing else."
)

BUDGET_REJECTION = (
    "Rejected: the {channel} budget for this episode ({budget}) is " "already spent. Choose a different action."
)

SHARED_BUDGET_REJECTION = (
    "Rejected: {channel} costs {cost:g} units, but only "
    "{remaining:g} acquisition units remain. Choose a "
    "different action or ANSWER."
)

TRANSCRIPT_HEADER = "# Actions so far"
NEXT_ACTION_HEADER = "# Your next action"


def _join(phrases: list[str]) -> str:
    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]} and {phrases[1]}"
    return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


def direct_action_block(dialect: str, *, native: bool = False) -> str:
    """One generation, the same ANSWER submission format, no acquisition."""
    instruction = (
        "Call ANSWER with your final query."
        if native
        else "Reply with ANSWER followed by your final query. " "No commentary or markdown fences."
    )
    return (
        f"Generate one final {dialect} query using the supplied input. "
        f"The query must answer the question on its own. {instruction}"
    )


def action_block(
    dialect: str,
    budgets,
    top_k: int,
    remaining_units: float | None = None,
    channels: tuple[str, ...] | list[str] | None = None,
) -> str:
    """The tool instruction block.

    ``channels`` is the set of acquisition actions this arm actually offers; the
    default is all three.  An action that is not offered is omitted entirely --
    it is not listed with a limit of zero."""
    offered = tuple(c for c in CHANNEL_ORDER if c in (CHANNEL_ORDER if channels is None else set(channels)))
    remaining = budgets.action_units if remaining_units is None else remaining_units
    fields = dict(
        dialect=dialect,
        top_k=top_k,
        probe=budgets.probe,
        retrieve=budgets.retrieve,
        ask=budgets.ask,
        llm_turns=budgets.llm_turns,
        action_units=budgets.action_units,
        probe_cost=budgets.probe_cost,
        retrieve_cost=budgets.retrieve_cost,
        ask_cost=budgets.ask_cost,
        remaining_units=remaining,
    )
    lines = [ACTION_LINES[c].format(**fields) for c in offered]
    lines.append(ANSWER_LINE.format(**fields))
    paragraph = budget_paragraph(offered)
    return ACTION_BLOCK.format(action_lines="\n".join(lines), budget_paragraph=paragraph.format(**fields), **fields)


def render_step(step: dict) -> str:
    """One transcript entry.  Tool outputs are echoed verbatim (already capped)."""
    head = f"[{step['i']}] {step['action'].upper()} {step.get('input', '')}".rstrip()
    if step.get("error"):
        body = f"-> error: {step['error']}"
    else:
        body = "-> " + (step.get("output") or "")
    return f"{head}\n{body}"


def build_turn_prompt(
    seed: str, hint: str | None, action_instructions: str, steps: list[dict], notice: str | None = None
) -> str:
    """Assemble the user-side prompt for one turn.

    Order is fixed: seed (question + schema + mapping, byte-identical to the
    Standard segment) -> arm hint -> tool instructions -> transcript -> notice.
    """
    parts = [seed.rstrip()]
    if hint:
        parts.append(hint.strip())
    parts.append(action_instructions.strip())
    if steps:
        parts.append(TRANSCRIPT_HEADER + "\n" + "\n\n".join(render_step(s) for s in steps))
    if notice:
        parts.append(notice.strip())
    parts.append(NEXT_ACTION_HEADER)
    return "\n\n".join(parts) + "\n"
