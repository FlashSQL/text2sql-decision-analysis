"""Refinement harness (Section 6): paths, caps, arms, and the output-path guard.

Every path this harness writes is checked by ``assert_inside`` against agent_env/refinement/.
No module here makes a model call, a network call or a BigQuery query.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

HARNESS = Path(__file__).resolve().parent  # refinement/ (the only writable folder)
REPO = HARNESS.parent  # agent_env/
if str(REPO) not in sys.path:  # core.* and agent.* are imported from agent_env/
    sys.path.insert(1, str(REPO))

ROOT = REPO.parent  # repository root (data/, annotations/, sec4_acquisition/)
CHECKPOINTS = HARNESS / "checkpoints.jsonl"  # written by extract_checkpoints.py
DATA = ROOT / "data"
DECISIONS = ROOT / "annotations/decisions.jsonl.gz"
# Section 4 judge labels: was each decision acquired before Q0 in the Default runs of the paper?
ACQUISITION = ROOT / "sec4_acquisition/judgments/acquisition.jsonl.gz"
QUESTIONS = REPO / "agent/questions"

ENVS = {"released": DATA}  # label -> folder with specified_inputs/, target_lists.json, ask_answers.jsonl.gz
DEFAULT_ENV = "released"
# model id -> short key used in checkpoint ids and the information state
MODEL_KEYS = {
    "gpt-4o-2024-08-06": "4o",
    "gpt-5.5-2026-04-23": "gpt55",
    "claude-sonnet-5": "sonnet5",
    "deepseek-v4-pro": "deepseek4",
}

# Output caps of the review calls (--caps), the same for every arm.  "v3" = the caps of the Default runs that produced
# Q0 (the paper's setting); "old" = smaller caps.
CAPS = {
    "v3": {"per_call_output_tokens": 16384, "episode_output_tokens": 65536, "finalization_output_tokens": 16384},
    "old": {"per_call_output_tokens": 8192, "episode_output_tokens": 24576, "finalization_output_tokens": 8192},
}
DEFAULT_CAPS = "v3"

MODELS = ("4o", "gpt55", "sonnet5", "deepseek4")
BENCHES = ("beaver", "bird", "spider2")
ARMS = ("S", "E", "ED", "EDQ", "EDN", "EF")  # default of --arms
EXTRA_ARMS = ("EDT", "TG")  # selectable with --arms, not in the default
ALL_ARMS = ARMS + EXTRA_ARMS
PAPER_NAMES = {
    "S": "general re-review",
    "E": "EX-based error feedback",
    "ED": "+ decisions to re-examine",
    "EDQ": "+ user clarification",
    "EDN": "placebo (neutral answers)",
    "EF": "explanation given directly",
    "EDT": "+ Targeted explanation",
    "TG": "Type-guided review",
}
QUESTION_ARMS = ("EDQ", "EDN")
DESIGNATED_ARMS = ("ED", "EDQ", "EDN")
TARGETED_ARMS = ("EDT",)  # ED block + the Specified statements of the listed (designated) decisions only
DESIGNATED_LIST_ARMS = DESIGNATED_ARMS + TARGETED_ARMS  # every arm that shows the designated list
QUESTION_MAX = 3  # up to three forced question turns (EDQ, EDN), inside the call cap
CALL_CAP = 10  # at most 10 model calls per review episode, every arm
ACTION_UNITS = 2  # DB action budget (PROBE / EXECUTE / CHECK statements), every arm
QUESTION_LLM_TURNS = CALL_CAP  # question turns are counted inside the same cap
MYSQL_MODES = ("off", "live")
BIGQUERY_MODES = ("off", "on")  # "on" only works when a backend named "bigquery" is registered (refinement/bigquery_backend.py)

# Execution-result preview shown in the repair turn (display only; never changes the SQL; EX scoring uses full results).
# It differs from the rendering the agent saw while generating Q0 (values and a row-count line, no column names).
PREVIEW = {"max_rows": 20, "cell_max_chars": 200, "max_chars": 2000, "count_cap": 100_000}

# USD per million tokens, used only for the --cost-cap-usd guard of live runs.  These are placeholders, not
# provider-confirmed prices: check current prices before relying on the cap.
PRICES = {
    "gpt-4o-2024-08-06": {"prompt": 2.50, "completion": 10.00},
    "gpt-5.5-2026-04-23": {"prompt": 1.25, "completion": 10.00},
    "claude-sonnet-5": {"prompt": 3.00, "completion": 15.00},
    "deepseek-v4-pro": {"prompt": 0.28, "completion": 0.42},
    "gpt-5-mini-2025-08-07": {"prompt": 0.25, "completion": 2.00},
}
PRICES_STATUS = "placeholders; check current provider prices"
ANSWERER_MODEL = "gpt-5-mini-2025-08-07"
REQUEST_TIMEOUT_S = 120.0  # per provider request (live only)
REQUEST_RETRIES = 2  # bounded retries per model call (live only)
PER_MODEL_CONCURRENCY = 8


def sha_text(s: str) -> str:
    """Return the SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha_json(obj) -> str:
    """Return the SHA-256 hex digest of an object's canonical JSON form."""
    return sha_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str))


class OutsideWritableFolder(ValueError):
    """Raised when a write target lies outside the allowed folder."""
    pass


def assert_inside(path) -> Path:
    """Every write target must resolve inside agent_env/refinement/."""
    p = Path(path).resolve()
    if p != HARNESS and HARNESS not in p.parents:
        raise OutsideWritableFolder(f"refusing to write outside {HARNESS}: {p}")
    return p


@dataclass(frozen=True)
class HarnessConfig:
    """Run configuration: environment, caps, prompt switches, backends, output folder and arms."""
    env: str = DEFAULT_ENV  # revision the repair-turn texts come from (ASK answers, Specified, target list)
    caps: str = DEFAULT_CAPS
    include_e_sentence: bool = True  # one-line switch: False gives S/ED/EDQ/EDN/EF blocks without the E sentence
    include_checklist: bool = True  # --no-checklist: False replaces the Checklist part of the common review
    # instruction (every arm) by prompt_blocks.NO_CHECKLIST_LINE
    q0_id_answer: bool = True  # --no-q0-id-answer: False = Q0 cannot be kept by naming its candidate ID
    # (prompt_blocks.Q0_* strings, review_loop.run_review); S/TG/E/ED/EF/EDT only
    designated_text_source: str = "target_list"  # designated decisions are shown by their target-list question
    missing_target_text: str = "drop"  # a designated decision without a target-list question is dropped
    answerer_knowledge: str = (
        "specified"  # EDQ answerer sees: "specified" (the item's Specified statements) | "ask_answers"
    )
    mysql: str = "off"  # "off" (BEAVER skipped) | "live" (read-only local MySQL, 30 s cap)
    bigquery: str = "off"  # "off" | "on" (needs the "bigquery" backend of the plug-in bigquery_backend.py)
    out_dir: str = str(HARNESS / "runs" / "default")
    db_cache_dir: str = str(HARNESS / "dbcache")
    arms: tuple = ARMS

    def __post_init__(self):
        if self.env not in ENVS:
            raise ValueError(f"unknown env {self.env!r}")
        if self.caps not in CAPS:
            raise ValueError(f"unknown caps {self.caps!r}")
        if self.designated_text_source != "target_list":
            raise ValueError(self.designated_text_source)
        if self.missing_target_text != "drop":
            raise ValueError(self.missing_target_text)
        if self.answerer_knowledge not in ("specified", "ask_answers"):
            raise ValueError(self.answerer_knowledge)
        if self.mysql not in MYSQL_MODES:
            raise ValueError(self.mysql)
        if self.bigquery not in BIGQUERY_MODES:
            raise ValueError(self.bigquery)
        if not isinstance(self.include_checklist, bool) or not isinstance(self.include_e_sentence, bool):
            raise ValueError("include_checklist / include_e_sentence must be bool")
        if not isinstance(self.q0_id_answer, bool):
            raise ValueError("q0_id_answer must be bool")
        if not self.q0_id_answer and any(a in QUESTION_ARMS for a in self.arms):
            raise ValueError("--no-q0-id-answer is implemented for the run_review arms only (no question arms)")
        bad = [a for a in self.arms if a not in ALL_ARMS]
        if bad:
            raise ValueError(f"unknown arms {bad}")
        assert_inside(self.out_dir)
        assert_inside(self.db_cache_dir)

    def as_dict(self):
        d = asdict(self)
        d["arms"] = list(self.arms)
        d["caps_values"] = CAPS[self.caps]
        d["call_cap"], d["action_units"], d["question_max"] = CALL_CAP, ACTION_UNITS, QUESTION_MAX
        d["result_preview"] = dict(
            PREVIEW,
            differs_from_q0_time_rendering=True,
            q0_time_rendering="values and a row-count line, no column names (core.tools render_rows)",
        )
        d["env_path"] = str(ENVS[self.env].relative_to(ROOT))
        return d
