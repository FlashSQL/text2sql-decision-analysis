"""Input loaders for the refinement harness.  Read-only, no model call, no DB query.

Information state (``load_info_state``): (model key, item) -> {decision_id: {group, available, type, family}} with
group = given (determined by the Standard input), acquired or not_acquired (before Q0).  By default it is built from
annotations/decisions.jsonl.gz and the Section 4 judge labels of the paper's Default runs
(results/judgments/acquisition/acquisition.jsonl.gz); ``--info-state`` names a JSON-lines file with the same rows
(model_key, item, decision_id, group) for other Q0 runs.  The designated decisions of Targeted, Informed and
Clarification are the not_acquired ones.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import defaultdict

import settings as CFG

INFO_MARKER = "\n\nAdditional information:\n"
INFO_FIELDS = ("group", "available", "type", "family")  # the only fields the designated selection may see


def jl(path):
    """Read a JSON-lines file (optionally gzipped) and return its records."""
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def norm_sql(s):
    """Whitespace collapsed, trailing ';' dropped, lower case."""
    return re.sub(r"\s+", " ", (s or "").strip().rstrip(";")).lower()


# ----------------------------------------------------------------------------- checkpoints


def load_checkpoints(path=CFG.CHECKPOINTS):
    """Return the Q0 checkpoint records."""
    return jl(path)


def read_captured_prompt(cp):
    """The Q0 call's prompt, re-read from the source trace."""
    t = json.loads((CFG.REPO / cp["source_trace"]).read_bytes())
    call = next((c for c in t.get("llm_calls") or [] if c.get("turn_index") == cp["q0_turn_index"]), None)
    prompt = (call or {}).get("prompt")
    if not isinstance(prompt, str):
        raise ValueError(f"{cp['checkpoint_id']}: Q0 call prompt missing in trace")
    return prompt


def loop_cp(cp, captured_prompt):
    """checkpoint row -> the dict review_loop expects (cutoff, captured_q0_prompt, q0_event, ...)."""
    d = dict(cp)
    d["cutoff"] = cp["q0_cutoff"]
    d["captured_q0_prompt"] = captured_prompt
    d["question_id"] = cp["item"]
    return d


# ----------------------------------------------------------------------------- information state at Q0

FAMILY_SHORT = {"Answer Specification": "AS", "Data Grounding": "DG"}


def _decisions():
    out = {}
    for rec in jl(CFG.DECISIONS):
        if rec.get("in_analysis_set"):
            out[rec["item_id"]] = rec
    return out


def info_state_rows(acquisition=CFG.ACQUISITION, decisions=None):
    """Rows (model_key, item, decision_id, group, available, type, family) for the paper's Default runs:
    given = the Standard input determines the decision; otherwise acquired / not_acquired from the Section 4 judge."""
    decisions = decisions if decisions is not None else _decisions()
    acquired = {}
    for r in jl(acquisition):
        if r["condition"] == "Default":
            acquired[(CFG.MODEL_KEYS.get(r["model"], r["model"]), r["decision_id"])] = bool(r["acquired"])
    models = sorted({m for m, _ in acquired})
    rows = []
    for item, rec in decisions.items():
        for d in rec["decisions"]:
            for m in models:
                if d["standard_input"] == "sufficient":
                    group = "given"
                elif (m, d["decision_id"]) in acquired:
                    group = "acquired" if acquired[(m, d["decision_id"])] else "not_acquired"
                else:
                    continue
                rows.append(
                    {
                        "model_key": m,
                        "item": item,
                        "decision_id": d["decision_id"],
                        "group": group,
                        "available": group != "not_acquired",
                        "type": d["type"],
                        "family": FAMILY_SHORT.get(d["family"], d["family"]),
                    }
                )
    return rows


def load_info_state(path=None, rows=None):
    """(model_key, item) -> {decision_id: {group, available, type, family}}.  No label field is read."""
    if rows is None:
        rows = jl(path) if path else info_state_rows()
    out = defaultdict(dict)
    for r in rows:
        key = r.get("model_key", r.get("model"))
        out[(key, r["item"])][r["decision_id"]] = {k: r.get(k) for k in INFO_FIELDS}
    return dict(out)


def designated_decisions(info_for_cp, order=None):
    """ED/EDQ/EDN designated decisions of one checkpoint: group == not_acquired (criterion not acquired before Q0).
    Reads only the information state.  ``order``: optional list of decision ids fixing the display order."""
    ids = [d for d, s in info_for_cp.items() if s.get("group") == "not_acquired"]
    rank = {d: i for i, d in enumerate(order or [])}
    return sorted(ids, key=lambda d: (rank.get(d, len(rank)), d))


# ----------------------------------------------------------------------------- revision texts


def specified_text(prompt):
    """Return the Additional information part of a Specified prompt, or None if absent."""
    if not isinstance(prompt, str) or prompt.count(INFO_MARKER) != 1:
        return None
    return "Additional information:\n" + prompt.split(INFO_MARKER, 1)[1]


def specified_statements(text):
    """Numbered statement lines of a Specified text -> [statement without its number]."""
    out = []
    for line in (text or "").splitlines():
        m = re.match(r"^\s*(\d+)\.\s+(.*\S)\s*$", line)
        if m:
            out.append(m.group(2))
    return out


def load_revision(env=CFG.DEFAULT_ENV):
    """Specified texts, target lists and ASK answers (with each decision's Specified statement) of the released data."""
    folder = CFG.ENVS[env]
    spec = {}
    for b in CFG.BENCHES:
        d = json.loads((folder / "specified_inputs" / f"{b}.json").read_text())
        for it in d["items"]:
            prompt = it.get("prompt")
            std_ok = None
            if isinstance(prompt, str) and prompt.count(INFO_MARKER) == 1:
                std_ok = CFG.sha_text(prompt.split(INFO_MARKER, 1)[0]) == it.get("standard_prompt_sha256")
            spec[it["item_id"]] = {
                "text": specified_text(prompt),
                "standard_prompt_sha256": it.get("standard_prompt_sha256"),
                "standard_prefix_sha_ok": std_ok,
                "differs_from_note": it.get("differs_from_note"),
            }
    targets = {
        k: [(d["decision_id"], d["question"]) for d in v]
        for k, v in json.loads((folder / "target_lists.json").read_text()).items()
    }
    statements = {d["decision_id"]: d.get("specified_statement") for rec in _decisions().values() for d in rec["decisions"]}
    ask = {
        r["decision_id"]: {
            "ask_answer": r.get("ask_answer"),
            "specified_statement": statements.get(r["decision_id"]),
            "status": None,
            "item_id": r.get("item_id"),
        }
        for r in jl(folder / "ask_answers.jsonl.gz")
    }
    return {"env": env, "folder": str(folder.relative_to(CFG.ROOT)), "specified": spec, "targets": targets, "ask": ask}


def decision_order():
    """item -> decision ids in annotation order (the display order of designated decisions)."""
    return {item: [d["decision_id"] for d in rec["decisions"]] for item, rec in _decisions().items()}


def designated_texts(item, ids, revision):
    """-> (questions [(decision_id, text, text_source)], dropped [(decision_id, reason)]): the target-list question of
    each designated decision; a decision without one is dropped."""
    tl = dict(revision["targets"].get(item, []))
    out, dropped = [], []
    for d in ids:
        t = tl.get(d)
        if t:
            out.append((d, t, f"{revision['env']}:target_lists"))
        else:
            dropped.append((d, "not_in_target_list"))
    return out, dropped


def _ws(s):
    return " ".join(str(s).split())


def targeted_statements(item, ids, revision):
    """EDT: designated decision ids -> their Specified statements, in the same order.

    Source: annotations/decisions.jsonl.gz ``decisions[].specified_statement`` (one per decision), the statements that
    data/specified_inputs/<benchmark>.json lists for the item.  Each statement is checked here against the item's
    Specified text.
    -> (statements [(decision_id, statement)], missing [(decision_id, reason)]).  The caller skips the checkpoint for EDT
    when ``missing`` is non-empty (no partial block)."""
    sp = (revision["specified"].get(item) or {}).get("text")
    in_text = {_ws(s) for s in specified_statements(sp)}
    out, missing = [], []
    for d in ids:
        r = revision["ask"].get(d)
        if r is None:
            missing.append((d, "decision_not_in_ask_answers"))
        elif r.get("item_id") != item:
            missing.append((d, "decision_of_another_item"))
        elif not r.get("specified_statement") or not str(r["specified_statement"]).strip():
            missing.append((d, "no_specified_statement"))
        elif _ws(r["specified_statement"]) not in in_text:
            missing.append((d, "statement_not_in_item_specified_text"))
        else:
            out.append((d, r["specified_statement"]))
    return out, missing


def answerer_statements(item, revision, knowledge, item_decision_ids):
    """Statements the EDQ answerer may use: the item's Specified text or a numbered list of its ASK answers."""
    if knowledge == "specified":
        sp = revision["specified"].get(item) or {}
        return sp.get("text")
    answers = [
        revision["ask"][d]["ask_answer"]
        for d in item_decision_ids
        if d in revision["ask"] and revision["ask"][d].get("ask_answer")
    ]
    return ("\n".join(f"{i}. {a}" for i, a in enumerate(answers, 1))) if answers else None


def load_resources():
    """Per-benchmark question files (database, backend, BigQuery scope, neutral reply)."""
    return {b: json.loads((CFG.QUESTIONS / f"{b}.json").read_text()) for b in CFG.BENCHES}


def sqlite_path(dataset, rec):
    """Local SQLite file of a question (BIRD, Spider 2.0-Lite local)."""
    from core import local_config as LC

    if dataset == "bird":
        return LC.bird_root() / "dev_databases" / rec["db_id"] / f"{rec['db_id']}.sqlite"
    return LC.spider2_localdb_dir() / rec["sqlite_file"]
