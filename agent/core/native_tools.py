#!/usr/bin/env python3
"""The same actions, expressed as provider function schemas (the ``native`` tool protocol; every paper run
used the ``text`` protocol).  The ``text`` protocol describes PROBE /
RETRIEVE / ASK / ANSWER inside the prompt (core.prompts.action_block)
and parses ``ACTION payload`` out of the reply; the ``native`` protocol hands
the *same four actions, with the same information*, to the provider's
function-calling API and reads the tool call back.

Everything else about an episode is deliberately identical: the seed prompt,
the routing/scaffold hint, the per-turn transcript, the remaining-budget line,
the budgets, the forced-answer and exhaustion rules, and the trace schema.  The
only two differences are:

1. the action list and its format rules become tool schemas -- the native
   action block keeps the task line, the budget/cost paragraph (verbatim, the
   same constant the text block uses) and the remaining-units line, and drops
   only the "Format rules (strict)" paragraph, which has no meaning when the
   reply is a structured tool call;
2. the reply is a tool call rather than an ``ACTION payload`` line.

Schema identity: :data:`TOOL_SCHEMA_SHA` digests the *unformatted* templates
below, so it is a property of this file alone -- it does not move when the
dialect, the budgets or the remaining units change from item to item (Spider
2.0-Lite mixes BigQuery and SQLite within one campaign).  The per-call cache
key in ``core.llm`` digests the *formatted* schemas actually sent, which is
the stricter thing to key a completion on.
"""
from __future__ import annotations

import hashlib
import json

from . import prompts as P

#: Action -> the single argument that carries its payload.  The text protocol's
#: "everything after the action word is that action's payload" rule, restated
#: as a one-property object schema.
PAYLOAD_KEY = {"PROBE": "sql", "RETRIEVE": "query", "ASK": "question", "ANSWER": "sql"}

#: Fixed order, matching prompts.CHANNEL_ORDER with ANSWER last.
TOOL_ORDER = ("PROBE", "RETRIEVE", "ASK", "ANSWER")

# The descriptions carry exactly the information the text action lines and the
# budget paragraph carry: what the action does, what it returns, what it costs
# and how many times it may be used.  Kept as format templates so the schema
# digest is independent of the workload.
TOOL_TEMPLATES: dict[str, dict] = {
    "PROBE": {
        "description": (
            "Run one read-only {dialect} query against the database "
            "and see its result; at most {max_rows} rows are "
            "returned. Costs {probe_cost:g} unit of the shared "
            "information-acquisition budget; at most {probe} PROBE "
            "actions in this episode."
        ),
        "payload_description": ("One read-only {dialect} query. It must not " "modify the database."),
    },
    "RETRIEVE": {
        "description": (
            "Search the organization's semantic documentation and "
            "see the top {top_k} entries. Costs {retrieve_cost:g} "
            "unit of the shared information-acquisition budget; at "
            "most {retrieve} RETRIEVE actions in this episode."
        ),
        "payload_description": "Search terms for the semantic documentation.",
    },
    "ASK": {
        "description": (
            "Ask the user one clarifying question about their "
            "request. Costs {ask_cost:g} units of the shared "
            "information-acquisition budget; at most {ask} ASK "
            "actions in this episode."
        ),
        "payload_description": "One clarifying question for the user.",
    },
    "ANSWER": {
        "description": (
            "Give the final {dialect} query; this ends the episode. "
            "ANSWER is mandatory and does not consume acquisition "
            "units."
        ),
        "payload_description": ("The final {dialect} query. It must answer the " "question on its own."),
    },
}

# The native action block.  Same three moving parts as the text block minus the
# format rules: the task line, the budget/cost paragraph (the one
# P.budget_paragraph picks for the offered set, verbatim) and the
# remaining-units line.
NATIVE_ACTION_BLOCK = """\
You take exactly one action per turn by calling one of the tools you are given.

{budget_paragraph}

Remaining information-acquisition budget: {remaining_units:g} units.

Finish with ANSWER. The final query must answer the question on its own.\
"""


def _schema_sha() -> str:
    payload = json.dumps(
        {
            "version": "native-tools/v1",
            "order": list(TOOL_ORDER),
            "payload_key": PAYLOAD_KEY,
            "templates": TOOL_TEMPLATES,
            "action_block": NATIVE_ACTION_BLOCK,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


#: Digest of this module's schema templates; folded into ``config_sha`` when
#: the tool protocol is ``native``.
TOOL_SCHEMA_SHA = _schema_sha()


def offered_tools(channels=None) -> tuple[str, ...]:
    """Tool names for the acquisition channels this arm offers, plus ANSWER.

    An action that is not offered is omitted entirely, never exposed with a
    limit of zero -- the same rule ``prompts.action_block`` follows, so the
    ``repair_only`` arm sees PROBE and ANSWER and nothing else.
    """
    allowed = P.CHANNEL_ORDER if channels is None else set(channels)
    names = [c.upper() for c in P.CHANNEL_ORDER if c in allowed]
    names.append("ANSWER")
    return tuple(names)


def tool_specs(
    dialect: str, budgets, top_k: int, channels=None, max_rows: int = 20, names: tuple[str, ...] | None = None
) -> list[dict]:
    """Provider-neutral schema list for the offered actions.

    ``names`` overrides the channel-derived selection; the forced-answer turn
    passes ``("ANSWER",)`` so that ANSWER is the only function on the wire.
    """
    fields = dict(
        dialect=dialect,
        top_k=top_k,
        max_rows=max_rows,
        probe=budgets.probe,
        retrieve=budgets.retrieve,
        ask=budgets.ask,
        llm_turns=budgets.llm_turns,
        action_units=budgets.action_units,
        probe_cost=budgets.probe_cost,
        retrieve_cost=budgets.retrieve_cost,
        ask_cost=budgets.ask_cost,
    )
    selected = offered_tools(channels) if names is None else tuple(names)
    specs = []
    for name in TOOL_ORDER:
        if name not in selected:
            continue
        tpl = TOOL_TEMPLATES[name]
        key = PAYLOAD_KEY[name]
        specs.append(
            {
                "name": name,
                "description": tpl["description"].format(**fields),
                "parameters": {
                    "type": "object",
                    "properties": {
                        key: {"type": "string", "description": tpl["payload_description"].format(**fields)},
                    },
                    "required": [key],
                    "additionalProperties": False,
                },
            }
        )
    return specs


def native_action_block(dialect: str, budgets, top_k: int, remaining_units: float | None = None, channels=None) -> str:
    """The native protocol's prompt-side block (no format rules)."""
    offered = tuple(c for c in P.CHANNEL_ORDER if c in (P.CHANNEL_ORDER if channels is None else set(channels)))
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
    paragraph = P.budget_paragraph(offered)
    return NATIVE_ACTION_BLOCK.format(budget_paragraph=paragraph.format(**fields), **fields)


def read_tool_call(reply: dict) -> tuple[tuple[str, str] | None, str]:
    """``(action, payload)`` from a ``core.llm.call_llm_tools`` result.

    Returns ``(None, reason)`` when the reply is not exactly one well-formed
    call -- no call, more than one call, an unknown function, or a missing /
    non-string payload argument.  The episode loop treats every one of those
    the same way it treats an unparsable text reply.
    """
    n = reply.get("n_tool_calls") or 0
    if n == 0:
        return None, "no tool call: expected exactly one action"
    if n > 1:
        return None, f"{n} tool calls: expected exactly one action"
    name = reply.get("tool_name")
    if name not in PAYLOAD_KEY:
        return None, f"unknown tool {name!r}"
    args = reply.get("arguments")
    if not isinstance(args, dict):
        return None, f"tool {name} arguments were not a JSON object"
    payload = args.get(PAYLOAD_KEY[name])
    if not isinstance(payload, str) or not payload.strip():
        return None, f"tool {name} is missing a non-empty {PAYLOAD_KEY[name]!r}"
    return (name, payload.strip()), ""
