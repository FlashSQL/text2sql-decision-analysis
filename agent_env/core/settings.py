#!/usr/bin/env python3
"""Shared settings of the agent harness: budgets, rendering caps, the neutral ASK reply, small helpers
(hashes, atomic writes, the .env loader, the seed of the first prompt).

Nothing here touches the network, a database or an LLM.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# What the simulated user says when an ASK matches no decision of the question.  One sentence for every
# benchmark, so "the agent asked and got nothing" means the same thing everywhere.
NEUTRAL_ASK_REPLY = "I'm not sure. Please use the usual convention."

# Provider list prices, USD per million tokens, used only by the cost guard of the refinement harness.
# PLACEHOLDERS: check the providers' price pages before relying on them.  A model that is not in this table
# makes the ledger record ``"usd": null`` (never 0).
MODEL_PRICES_USD_PER_MTOK: dict[str, dict[str, float]] = {
    "gpt-4o-2024-08-06": {"prompt": 2.50, "completion": 10.00},
    "gpt-5.5": {"prompt": 1.25, "completion": 10.00},
    "claude-sonnet-5": {"prompt": 3.00, "completion": 15.00},
    "deepseek-v4-pro": {"prompt": 0.28, "completion": 0.42},
}

# Aliases used in run/ledger rows for the same priced model.
MODEL_PRICE_ALIASES = {
    "gpt-4o": "gpt-4o-2024-08-06",
    "gpt-5.5-2026-04-23": "gpt-5.5",
}


def model_prices(model: str) -> dict[str, float] | None:
    """Prices for ``model``, or None when it is not in the table."""
    key = MODEL_PRICE_ALIASES.get(model, model)
    return MODEL_PRICES_USD_PER_MTOK.get(key)


DATASETS = ("beaver", "bird", "spider2")
CHANNELS = ("probe", "retrieve", "ask")  # budget channels: PROBE / EXECUTE, DESCRIBE, ASK

# How the actions reach the model.  ``text`` (every paper run): the actions are described in the prompt and
# ``ACTION payload`` is parsed back.  ``native`` hands the same actions over as provider function schemas
# (core/native_tools.py).
TOOL_PROTOCOLS = ("text", "native")

# Wording of the per-turn instruction header (core/base_loop.py ``instructions``).  ``v1`` is the wording of
# every paper run.
INSTRUCTION_VARIANT = "v1"
INSTRUCTION_VARIANTS = ("v1", "neutral")

# The Standard prompts end with the SQL-writing instruction; the first message of an agent episode is
# everything before that line (question, notes, schema, column correspondences).  Markers per benchmark:
SEED_MARKERS = {
    "beaver": "\n\nWrite ONE SQL query",
    "bird": "\n\nReturn only the SQL.",
    "spider2": "\n\nReturn only the SQL.",
}

# Order matters only for the benchmark-less fallback below: BEAVER's tail is
# "Write ONE SQL query (MySQL) answering the question. Return only the SQL.",
# so its own marker has to be tried first.
_SEED_MARKER_ORDER = ("\n\nWrite ONE SQL query", "\n\nReturn only the SQL.")

# Last-resort fallback for prompts that carry no known marker at all.
SEED_TAIL_RE = re.compile(r"\n*Write ONE SQL query \([^)]*\)[^\n]*\n*\Z")


# ------------------------------------------------------------------ primitives


def now() -> str:
    """Return the current UTC time as an ISO-8601 string to the second."""
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha(text: str) -> str:
    """16-hex digest of a text (recorded prompt and seed hashes)."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def atomic_write(path: str | os.PathLike, obj: object) -> None:
    """Atomic write: pid+thread scoped tmp file, then replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(path)


def load_env() -> None:
    """Populate os.environ from agent_env/.env (KEY=value lines); variables already set win."""
    env = REPO / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        m = re.match(r'^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*["\']?([^"\']*)', line)
        if m and m.group(1) not in os.environ:
            os.environ[m.group(1)] = m.group(2).strip()


def seed_from_standard_prompt(prompt: str, dataset: str | None = None) -> str:
    """Standard prompt minus its trailing SQL-writing instruction.

    ``dataset`` selects the workload's marker (see :data:`SEED_MARKERS`).  The
    returned seed is always a byte-exact prefix of ``prompt``: the agent's
    question + schema + column-mapping block is the Standard block verbatim,
    which is what the paper promises.

    ``dataset=None`` is the workload-less fallback used by synthetic fixtures:
    whichever known marker occurs exactly once wins, and a prompt with none of
    them falls back to the superseded BEAVER-only regex.
    """
    markers = [SEED_MARKERS[dataset]] if dataset is not None else list(_SEED_MARKER_ORDER)
    if dataset is not None and dataset not in SEED_MARKERS:
        raise ValueError(f"no seed marker for dataset {dataset!r}")
    for marker in markers:
        n = prompt.count(marker)
        if n == 1:
            return prompt.split(marker, 1)[0].rstrip() + "\n"
        if n > 1 and dataset is not None:
            raise ValueError(
                f"{dataset}: Standard prompt contains {n} copies of the "
                f"instruction marker {marker!r}; expected exactly one"
            )
    if dataset is not None:
        raise ValueError(
            f"{dataset}: Standard prompt does not end with the expected "
            f"instruction marker {SEED_MARKERS[dataset]!r}"
        )
    return SEED_TAIL_RE.sub("", prompt).rstrip() + "\n"


# ------------------------------------------------------------------- dataclasses


@dataclass(frozen=True)
class Budgets:
    """Per-episode budgets (part of ``config_sha``); the paper's values come from ``study_v2_arm_budgets``.

    The per-channel limits are safety caps. ``action_units`` is the primary
    cross-tool interaction budget; the three costs make unlike actions
    comparable without using the hidden number of audited decisions.
    """

    probe: int = 6
    retrieve: int = 3
    ask: int = 2
    llm_turns: int = 12
    action_units: float = 8.0
    probe_cost: float = 1.0
    retrieve_cost: float = 1.0
    ask_cost: float = 2.0

    def __post_init__(self) -> None:
        if any(
            v < 0
            for v in (
                self.probe,
                self.retrieve,
                self.ask,
                self.llm_turns,
                self.action_units,
                self.probe_cost,
                self.retrieve_cost,
                self.ask_cost,
            )
        ):
            raise ValueError("action and turn budgets must be non-negative")
        if any(v == 0 for v in (self.probe_cost, self.retrieve_cost, self.ask_cost)):
            raise ValueError("enabled action costs must be positive")

    def limit_for(self, channel: str) -> int:
        return {"probe": self.probe, "retrieve": self.retrieve, "ask": self.ask}[channel]

    def cost_for(self, channel: str) -> float:
        return {"probe": self.probe_cost, "retrieve": self.retrieve_cost, "ask": self.ask_cost}[channel]


def endpoint_covers(record: dict | None) -> list:
    """Every requirement id one clarification endpoint answers for.

    A record may carry ``covers``: two audited requirements of the SAME decision can be one
    question with one answer -- e.g. a rule stated once for the word a row must
    contain and for the words that rule it out.  Authoring two endpoints there
    would make the matcher ``ambiguous`` for the one question a person would
    actually ask, and would then credit neither requirement.

    The primary id (``pid``, falling back to ``requirement_id``) always comes
    first; records without ``covers`` behave exactly as before.
    """
    if not record:
        return []
    covers = [c for c in (record.get("covers") or []) if c is not None]
    # primary first, then the id spelling a pre-v3 file keeps beside an int pid
    for own in (record.get("requirement_id"), record.get("pid")):
        if own is not None and own not in covers:
            covers.insert(0, own)
    return covers


# Budgets of the standard_resample control: no tools, one turn, nothing to
# spend.  Named here so the script, the scorer and the ledger agree.
STANDARD_RESAMPLE_BUDGETS_KW = dict(probe=0, retrieve=0, ask=0, llm_turns=1, action_units=0.0)


def arm_default_budgets(arm: str) -> "Budgets":
    """The budgets an arm runs with when no CLI override is given.

    Downstream stages (scoring, judging, the ledger) rebuild the config to find
    an arm's paths, so they must agree with the runner about its budgets or
    ``condition_id`` -- which is part of every path -- comes out different."""
    if arm == "repair_only":
        return Budgets(retrieve=0, ask=0)
    if arm in ("standard_resample", "direct"):
        return Budgets(**STANDARD_RESAMPLE_BUDGETS_KW)
    return Budgets()


def study_v2_arm_budgets(
    arm: str,
    *,
    probe: int | None = None,
    retrieve: int | None = None,
    ask: int | None = None,
    turns: int | None = None,
    action: float | None = None,
) -> "Budgets":
    """The budgets a study-v2 run of ``arm`` (direct or generic) carries.

    The paper's agent runs use ``generic`` with ``action`` = the tool-call budget (5, 10 or 20)."""
    if arm == "direct":
        return Budgets(**{**asdict(arm_default_budgets("direct")), "ask_cost": 1})
    cap = action if action is not None else 10
    return Budgets(
        probe=probe if probe is not None else int(cap),
        retrieve=retrieve if retrieve is not None else int(cap),
        ask=ask if ask is not None else 3,
        llm_turns=turns if turns is not None else 24,
        action_units=cap,
        probe_cost=1,
        retrieve_cost=1,
        ask_cost=1,
    )
