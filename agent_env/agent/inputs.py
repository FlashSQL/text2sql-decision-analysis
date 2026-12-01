"""Inputs of the agent runs, read from the released files in ``../data/`` and ``../annotations/``.

Paths are relative to the repository root (the folder that holds ``agent_env/``, ``data/`` and
``annotations/``). Only the questions of the analysis set have inputs.

  data/standard_inputs/<benchmark>.json    Standard input per question ({"items": {id: {"prompt", ...}}})
  data/specified_inputs/<benchmark>.json   Specified input per question ({"items": [{"item_id", "prompt", ...}]})
  data/ask_answers.jsonl.gz                simulated-user answer per decision
  data/target_lists.json                   Target list condition: decisions to check per question
  data/describe_store/<benchmark>.json     documentation behind DESCRIBE (BIRD and Spider 2.0-Lite)
  annotations/decisions.jsonl.gz           decisions per question (the ASK points are their questions)
  questions/<benchmark>.json (next to this file)  database, backend and BigQuery table scope per question
"""

from __future__ import annotations

import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent  # agent_env/
ROOT = REPO.parent  # repository root
DATA = ROOT / "data"
ANNOTATIONS = ROOT / "annotations"
QUESTIONS = HERE / "questions"
DATASETS = ("beaver", "bird", "spider2")
SEPARATOR = "\n\nAdditional information:\n"


def rel(path):
    """Return ``path`` relative to the repository root as a POSIX string (absolute if outside it)."""
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def sha256_file(path):
    """SHA-256 of a file (recorded in run configs; never checked)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _read(path):
    if not path.is_file():
        raise FileNotFoundError(f"input file not found: {rel(path)}")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def questions(dataset):
    """{"neutral_reply", "items": {id: {"db_id", "backend", "question", ...}}} of one benchmark."""
    return _read(QUESTIONS / f"{dataset}.json")


@lru_cache(maxsize=None)
def standard_prompts(dataset):
    """{item: Standard prompt}."""
    return {i: r["prompt"] for i, r in _read(DATA / "standard_inputs" / f"{dataset}.json")["items"].items()}


@lru_cache(maxsize=None)
def specified_prompts(dataset):
    """{item: Specified prompt} (the Standard prompt plus an Additional information block)."""
    out = {}
    for r in _read(DATA / "specified_inputs" / f"{dataset}.json")["items"]:
        out[r["item_id"]] = r["prompt"]
    return out


@lru_cache(maxsize=None)
def decisions(dataset):
    """{item: annotation row} for the analysis-set questions of one benchmark."""
    path = ANNOTATIONS / "decisions.jsonl.gz"
    if not path.is_file():
        raise FileNotFoundError(f"input file not found: {rel(path)}")
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["benchmark"] == dataset and row.get("in_analysis_set"):
                out[row["item_id"]] = row
    return out


@lru_cache(maxsize=None)
def ask_answers():
    """{decision_id: row} of data/ask_answers.jsonl.gz."""
    path = DATA / "ask_answers.jsonl.gz"
    if not path.is_file():
        raise FileNotFoundError(f"input file not found: {rel(path)}")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["decision_id"]: r for r in rows}


def target_lists_path():
    return DATA / "target_lists.json"


@lru_cache(maxsize=None)
def target_lists():
    """{item: [{"decision_id", "question"}, ...]}."""
    return _read(target_lists_path())


def describe_store_path(dataset):
    """Path of the DESCRIBE store, or None for a benchmark without documentation (BEAVER)."""
    path = DATA / "describe_store" / f"{dataset}.json"
    return path if dataset != "beaver" else None


def info():
    """Config block naming the input files of a run (recorded only)."""
    return {
        "standard_inputs": rel(DATA / "standard_inputs"),
        "specified_inputs": rel(DATA / "specified_inputs"),
        "decisions": rel(ANNOTATIONS / "decisions.jsonl.gz"),
        "ask_answers": rel(DATA / "ask_answers.jsonl.gz"),
        "target_lists": rel(target_lists_path()),
        "describe_store": rel(DATA / "describe_store"),
        "questions": rel(QUESTIONS),
    }


def seeds(dataset):
    """{item: {"seed", "seed_sha", "input_prompt", "standard_prompt_sha"}}: the Standard prompt without its final
    SQL-writing instruction is the first part of the agent's first message."""
    from core import settings as C

    out = {}
    for item, prompt in standard_prompts(dataset).items():
        seed = C.seed_from_standard_prompt(prompt, dataset)
        out[item] = {"seed": seed, "seed_sha": C.sha(seed), "input_prompt": prompt, "standard_prompt_sha": C.sha(prompt)}
    return out
