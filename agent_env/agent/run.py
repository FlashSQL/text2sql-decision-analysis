#!/usr/bin/env python3
"""Run agent episodes for one benchmark and one condition of the paper (Sections 4 and 5).

Each episode is the ReAct loop of agent_loop.py with PROBE, DESCRIBE (BIRD and Spider 2.0-Lite), ASK and
EXECUTE. Inputs come from the released files (inputs.py). Conditions (--condition):

  default        Standard input, no forced first step
  tool-first     at least --pre-min-actions PROBE, DESCRIBE or ASK calls before a candidate or answer
  lookup-first   the same with PROBE and DESCRIBE calls
  ask-first      the same with ASK calls
  self-check     tool-first, and the agent first writes its own list of open points (CHECKLIST)
  target-list    tool-first, and the decisions to check (data/target_lists.json) are shown
  specified      Specified input (data/specified_inputs/)

Traces go to agent_env/runs/<run-id>/traces/<item>.json. A rerun with the same run id and settings
resumes: finished traces are kept and cached model responses are replayed. --dry-run replaces the
model and the simulated user with a scripted mock (no API call); BigQuery is never queried in a dry run.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from core import settings as C  # noqa: E402
from core.episode import EpisodeSpec, MockLLM  # noqa: E402
from core.tools import NullExecutor, ProbeTool, ToolCache  # noqa: E402
from agent.agent_loop import (  # noqa: E402
    StudyLimits,
    StudyLLM,
    digest,
    run_episode_v2,
    validate_study_trace,
)
from agent import simulated_user as AA  # noqa: E402
from agent import describe as DS  # noqa: E402
from agent import inputs as IN  # noqa: E402
from agent import agent_loop as SV  # noqa: E402

RUNS = REPO / "runs"
BACKENDS = ("sqlite", "mysql", "bigquery")
DIALECTS = {"sqlite": "SQLite", "mysql": "MySQL", "bigquery": "BigQuery"}
BIGQUERY_PER_QUERY_BYTES = 6_000_000_000
BIGQUERY_CAMPAIGN_BYTES = 500_000_000_000
SPECIFIED_SEPARATOR = "\n\nAdditional information:\n"
# Paper condition -> (investigation mode, guidance mode, input condition). Every forced first step needs
# --pre-min-actions calls (2 in the paper).
CONDITIONS = {
    "default": ("none", "none", "Standard"),
    "tool-first": ("pre_tool", "none", "Standard"),
    "lookup-first": ("pre_lookup", "none", "Standard"),
    "ask-first": ("pre_ask", "none", "Standard"),
    "self-check": ("pre_tool", "selfcheck", "Standard"),
    "target-list": ("pre_tool", "targets", "Standard"),
    "specified": ("none", "none", "Specified"),
}
# Simulated-user settings of every paper run (see ask_answers.py).
ASK_SCOPE, ASK_MIXED, ASK_MATCHER, ASK_MATCHER_INPUT, ASK_RULE = "has-text", "statement", "split", "question", "select"


def output_caps(model):
    """Per-call and per-episode output token caps of the paper runs: DeepSeek-V4 Pro 32,768 / 131,072, others
    16,384 / 65,536."""
    return (32768, 131072) if model.startswith("deepseek") else (16384, 65536)


class ReadOnlySQLite:
    """Enforce read-only connections and a real per-statement timeout."""

    def __init__(self, path, timeout=120):
        self.path, self.timeout = Path(path).resolve(), timeout

    def execute_capped(self, sql, max_rows):
        conn = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        conn.execute("PRAGMA query_only = ON")
        timer = threading.Timer(self.timeout, conn.interrupt)
        try:
            timer.start()
            return [tuple(r) for r in conn.execute(sql).fetchmany(max_rows + 1)], None
        except Exception as exc:
            return None, str(exc)[:200]
        finally:
            timer.cancel()
            conn.close()


class Bounded:
    """Bound simultaneous executions across all episodes in this process."""

    def __init__(self, executor, semaphore):
        self.executor, self.semaphore = executor, semaphore

    @property
    def last_meta(self):
        return getattr(self.executor, "last_meta", {})

    def execute_capped(self, sql, max_rows):
        with self.semaphore:
            return self.executor.execute_capped(sql, max_rows)


def sqlite_path(dataset, rec):
    """Local SQLite file of a question (BIRD and the Spider 2.0-Lite local questions)."""
    from core import local_config as LC

    if dataset == "bird":
        return LC.bird_root() / "dev_databases" / rec["db_id"] / f"{rec['db_id']}.sqlite"
    return LC.spider2_localdb_dir() / rec["sqlite_file"]


def save(path, obj):
    """Write ``obj`` as indented JSON to ``path`` atomically via a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def specified_seed(standard_seed, prompt, standard_prompt):
    """Standard seed plus the Specified prompt's Additional information block."""
    if not prompt.startswith(standard_prompt + SPECIFIED_SEPARATOR):
        raise ValueError("Specified prompt does not extend the Standard prompt")
    block = prompt[len(standard_prompt + SPECIFIED_SEPARATOR) :]
    return standard_seed.rstrip("\n") + SPECIFIED_SEPARATOR + block.rstrip() + "\n"


def load_describe(dataset):
    """(store document, config block) when DESCRIBE is offered (BIRD, Spider 2.0-Lite), else (None, None)."""
    path = IN.describe_store_path(dataset)
    if path is None:
        return None, None
    store, sha = DS.load_store(path, dataset)
    lines = SV.describe_action_lines(DS.MAX_COLUMNS, DS.SECTION_PAGE_CHARS)
    info = {
        "store_path": IN.rel(path),
        "store_sha256": sha,
        "store_version": store["version"],
        "databases": len(store["databases"]),
        "max_columns": DS.MAX_COLUMNS,
        "column_cap_chars": DS.COLUMN_CAP,
        "call_cap_chars": DS.CALL_CAP,
        "section_page_chars": DS.SECTION_PAGE_CHARS,
        "budget_channel": SV.DESCRIBE_CHANNEL,
        "action_cost": 1,
        "resolution": "item Standard schema only (describe.parse_schema)",
        "action_lines": lines,
    }
    return store, info


def load_target_lists(items):
    """Target list condition: {item: [question, ...]} (only the questions are shown to the agent)."""
    doc = IN.target_lists()
    missing = [i for i in items if i not in doc]
    if missing:
        raise ValueError("data/target_lists.json lacks %d selected question(s), e.g. %s" % (len(missing), missing[:5]))
    return {item: [e["question"].strip() for e in doc[item]] for item in items}


def usage_from_trace(trace):
    """Sum token usage over a trace's LLM calls, adding checklist and DESCRIBE totals."""
    records = [c.get("usage") for c in trace.get("llm_calls", [])]
    records = [u for u in records if isinstance(u, dict)]
    totals = {
        k: sum(u.get(k) or 0 for u in records) for k in ("prompt_tokens", "completion_tokens", "cached_prompt_tokens")
    }
    if trace.get("guidance_mode") == "selfcheck":
        chk = [(c.get("usage") or {}) for c in trace.get("llm_calls", []) if c.get("checklist_turn")]
        totals.update(
            {"checklist_" + k: sum(u.get(k) or 0 for u in chk) for k in ("prompt_tokens", "completion_tokens")},
            checklist_calls=len(chk),
        )
    if "describe_calls" in trace:
        totals.update(describe_calls=trace["describe_calls"], describe_response_chars=trace["describe_response_chars"])
    return totals


def main(argv=None):
    """Parse arguments, run the selected episodes, and write traces and a summary; return 1 on any error."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=IN.DATASETS, required=True)
    ap.add_argument("--condition", choices=sorted(CONDITIONS), default="default")
    ap.add_argument("--model", required=True, help="e.g. gpt-4o-2024-08-06, gpt-5.5-2026-04-23, claude-sonnet-5")
    ap.add_argument("--ask-model", default="gpt-5-mini-2025-08-07", help="Model behind the simulated user")
    ap.add_argument("--run-id", required=True, help="Output folder name under agent_env/runs/")
    selection = ap.add_mutually_exclusive_group(required=True)
    selection.add_argument("--items", nargs="+", help="Question ids, e.g. bird:0 bird:1")
    selection.add_argument("--all", action="store_true", help="Every analysis-set question of the benchmark")
    ap.add_argument("--budget", type=int, choices=(5, 10, 20), default=10, help="Tool calls per episode (default 10)")
    ap.add_argument("--pre-min-actions", type=int, default=2, help="Forced first-step calls (default 2)")
    ap.add_argument(
        "--backends",
        default=",".join(BACKENDS),
        help="Comma-separated backends to run (default: all); questions on other backends are skipped with --all",
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--mysql-concurrency", type=int, default=6)
    ap.add_argument("--bigquery-concurrency", type=int, default=8)
    ap.add_argument("--repeat-index", type=int, default=0)
    ap.add_argument("--per-call-output-tokens", type=int, help="Default: the paper's cap for the model")
    ap.add_argument("--episode-output-tokens", type=int, help="Default: the paper's cap for the model")
    ap.add_argument("--dry-run", action="store_true", help="Scripted mock model and user; no API call")
    a = ap.parse_args(argv)

    investigation_mode, guidance_mode, input_condition = CONDITIONS[a.condition]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", a.run_id):
        ap.error("--run-id must contain only letters, numbers, underscore, or hyphen")
    if a.workers < 1 or a.repeat_index < 0 or a.mysql_concurrency < 1 or a.bigquery_concurrency < 1:
        ap.error("Invalid concurrency or repeat index")
    if investigation_mode != "none" and not 1 <= a.pre_min_actions <= a.budget:
        ap.error("--pre-min-actions must be between 1 and the budget")
    backends = sorted(set(a.backends.split(",")))
    if not backends or not set(backends) <= set(BACKENDS):
        ap.error("--backends must be a comma-separated subset of " + ",".join(BACKENDS))
    default_caps = output_caps(a.model)
    per_call = a.per_call_output_tokens or default_caps[0]
    episode_cap = a.episode_output_tokens or default_caps[1]
    try:
        limits = StudyLimits(
            per_call_output_tokens=per_call, episode_output_tokens=episode_cap, finalization_output_tokens=per_call
        )
    except ValueError as exc:
        ap.error(str(exc))

    questions = IN.questions(a.dataset)
    records = questions["items"]
    seeds = IN.seeds(a.dataset)
    specified = IN.specified_prompts(a.dataset) if input_condition == "Specified" else None
    pool = sorted(records if specified is None else (i for i in records if i in specified))
    if a.items:
        items = a.items
        unknown = [i for i in items if i not in records]
        if unknown:
            ap.error("Not analysis-set questions of %s: %s" % (a.dataset, unknown))
        if specified is not None and any(i not in specified for i in items):
            ap.error("Questions without a Specified input: %s" % [i for i in items if i not in specified])
        if any(records[i]["backend"] not in backends for i in items):
            ap.error("Selected questions need a backend outside --backends")
    else:
        items = [i for i in pool if records[i]["backend"] in backends]
    if not items or len(items) != len(set(items)):
        ap.error("Select a nonempty set of unique question ids")
    sqlite_files = {sqlite_path(a.dataset, records[i]) for i in items if records[i]["backend"] == "sqlite"}
    missing_db = sorted(str(p) for p in sqlite_files if not p.is_file())
    if missing_db:
        ap.error("SQLite database not found (see agent_env/README.md): %s" % missing_db[:3])
    uses_bigquery = any(records[i]["backend"] == "bigquery" for i in items)

    budgets = C.study_v2_arm_budgets("generic", action=a.budget)
    if investigation_mode == "pre_ask" and a.pre_min_actions > budgets.ask:
        ap.error("ask-first needs --pre-min-actions at most the ASK cap (%d)" % budgets.ask)
    target_lists = load_target_lists(items) if guidance_mode == "targets" else None
    describe_store, describe_info = load_describe(a.dataset)
    if describe_info is not None and budgets.retrieve < 1:
        # DESCRIBE shares the action budget on the retrieve channel.
        budgets = dataclasses.replace(budgets, retrieve=int(budgets.action_units))
    ask_endpoints = AA.build_endpoints(a.dataset)
    ask_description = SV.ASK_ACTION_SPECIFIED_CAPPED.format(cap=budgets.ask)

    config = {
        "dataset": a.dataset,
        "condition": a.condition,
        "input_condition": input_condition,
        "model": a.model,
        "ask_model": a.ask_model,
        "budgets": C.asdict(budgets),
        "limits": C.asdict(limits),
        "repeat_index": a.repeat_index,
        "dry_run": a.dry_run,
        "items": items,
        "backends": backends,
        "inputs": IN.info(),
        "tool_rows": 20,
        "tool_characters": 2000,
        "sql_timeout_seconds": 120,
        "generation_settings": {
            "temperature": ("provider_default" if a.model.startswith(("gpt-5", "claude-")) else 0),
            "reasoning": "provider_default",
            "sdk_retries": 0,
        },
        "ask": {
            "scope": AA.scope_info(ASK_SCOPE),
            "matching": dict(
                AA.matching_info(ASK_MIXED, ASK_MATCHER, ASK_MATCHER_INPUT), rule=ASK_RULE, rule_text=AA.RULE_TEXT[ASK_RULE]
            ),
            "agent_description": ask_description,
            "items_with_answers": len(ask_endpoints),
        },
    }
    if describe_info is not None:
        config["describe"] = describe_info
    if investigation_mode != "none":
        config["investigation"] = {"mode": investigation_mode, "pre_min_actions": a.pre_min_actions}
    if guidance_mode != "none":
        config["guidance"] = {"mode": guidance_mode}
    if uses_bigquery:
        config["bigquery_scan_limits"] = {
            "per_query_bytes": BIGQUERY_PER_QUERY_BYTES,
            "campaign_bytes": BIGQUERY_CAMPAIGN_BYTES,
        }
    if not a.dry_run:
        C.load_env()
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set (the simulated user is an OpenAI model)")
    config_sha = digest(config)
    out = RUNS / a.run_id
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Run configuration changed; choose a new --run-id")
    save(config_path, config)

    mysql_slots = threading.BoundedSemaphore(a.mysql_concurrency)
    bigquery_slots = threading.BoundedSemaphore(a.bigquery_concurrency)
    bigquery_budget = bigquery_cfg = None
    if uses_bigquery:
        from core.bigquery_probe import BigQueryProbeBudget

        # One scan budget is shared by every BigQuery episode in this process.
        bigquery_budget = BigQueryProbeBudget(
            per_query_bytes=BIGQUERY_PER_QUERY_BYTES, campaign_bytes=BIGQUERY_CAMPAIGN_BYTES
        )
        if not a.dry_run:
            from core.local_config import bigquery_config

            bigquery_cfg = bigquery_config()
            if bigquery_cfg is None:
                raise RuntimeError("BigQuery questions need GOOGLE_APPLICATION_CREDENTIALS and BIGQUERY_PROJECT")

    def make_executor(item, rec):
        backend = rec["backend"]
        if backend == "sqlite":
            return ReadOnlySQLite(sqlite_path(a.dataset, rec))
        if backend == "mysql":
            from core.datasets.beaver import DB_PARAMS
            from core.db import MySQLExecutor

            return Bounded(MySQLExecutor(**DB_PARAMS), mysql_slots)
        if a.dry_run:
            return NullExecutor("BigQuery probes are not executed in dry-run mode")
        from core.bigquery_probe import CostGatedBigQueryProbeExecutor

        return Bounded(
            CostGatedBigQueryProbeExecutor(
                bigquery_cfg, bigquery_budget, item, allowed_table_prefixes=tuple(rec["allowed_table_prefixes"])
            ),
            bigquery_slots,
        )

    def execute(item):
        target = out / "traces" / (item.replace(":", "__") + ".json")
        if target.exists():
            trace = json.loads(target.read_text())
            if trace.get("config_sha") != config_sha or validate_study_trace(trace):
                raise ValueError("Cannot resume changed or invalid trace: " + item)
            return item, trace
        return episode(item)

    def episode(item):
        iid = item.replace(":", "__")
        target = out / "traces" / (iid + ".json")
        rec, seed = records[item], seeds[item]
        cache = ToolCache(out / "cache" / (iid + ".tools.json"))
        tools = {
            "probe": ProbeTool(
                make_executor(item, rec),
                budgets.probe,
                cache,
                max_rows=20,
                max_chars=2000,
                cache_scope=config_sha + ":" + item,
            )
        }
        if describe_store is not None:
            # Lookups resolve only inside the question's Standard schema.
            tools["describe"] = DS.make_describe_tool(
                describe_store,
                describe_info["store_sha256"],
                item,
                rec["db_id"],
                seed["input_prompt"],
                budgets.retrieve,
                cache,
            )
        judge = (
            None
            if a.dry_run
            else AA.make_judge(ASK_MATCHER, a.ask_model, out / "cache" / (iid + ".mapper.json"), True, config_sha)
        )
        tools["ask"] = AA.SpecifiedAskTool(
            ask_endpoints.get(item, []),
            budgets.ask,
            cache,
            judge=judge,
            neutral_refusal=questions["neutral_reply"],
            question=rec["question"],
            item=item,
            gate_model=a.ask_model,
            scope=ASK_SCOPE,
            label="ask_answers.jsonl.gz",
            mixed=ASK_MIXED,
            matcher=ASK_MATCHER,
            matcher_input=ASK_MATCHER_INPUT,
            rule=ASK_RULE,
            selector=(
                (lambda p: "NONE")
                if a.dry_run
                else AA.make_selector(a.ask_model, out / "cache" / (iid + ".selector.json"), True, config_sha)
            ),
        )
        # Dry run only: the scripted mock model's responses.
        script = [
            "PROBE SELECT 1;",
            'CANDIDATE {"sql":"SELECT 1","parent_candidate_ids":[],"operation":"generate"}',
            "EXECUTE c1",
            'ANSWER {"candidate_id":"c1"}',
        ]
        investigation = None
        if investigation_mode != "none":
            investigation = {
                "mode": investigation_mode,
                "pre_min_actions": a.pre_min_actions,
                "guidelines": None,
                "guideline_ids": [],
            }
            # One ANSWER inside the phase (rejected, uncharged), then the counted calls.
            script[:1] = (
                ["ANSWER SELECT 1", "PROBE SELECT 1;"] + ["ASK What should the result contain?"] * a.pre_min_actions
                if investigation_mode == "pre_ask"
                else (
                    ["ANSWER SELECT 1", "ASK What should the result contain?"]
                    + ["PROBE SELECT 1;"] * max(a.pre_min_actions - 1, 0)
                    if investigation_mode == "pre_tool"
                    else ["ANSWER SELECT 1"] + ["PROBE SELECT 1;"] * a.pre_min_actions
                )
            )
        if guidance_mode == "selfcheck":
            # An early PROBE (rejected, uncharged), the CHECKLIST, a second CHECKLIST (rejected).
            script[:0] = [
                "PROBE SELECT 1;",
                "CHECKLIST 1. What counts as one item?\n2. Which records to include?",
                "CHECKLIST 1. again",
            ]
        if "describe" in tools:
            # Exercise the three DESCRIBE forms on the first schema table / column / section.
            schema = tools["describe"].schema
            table = next(iter(schema), "t")
            cols = (schema.get(table) or ["c"])[:2]
            docs = list(tools["describe"].documents.values())
            doc, sec = (
                (docs[0]["doc_id"], docs[0]["sections"][0]["section_id"])
                if docs and docs[0]["sections"]
                else ("no-document", "s1")
            )
            script[1:1] = [
                "DESCRIBE " + json.dumps({"table": table, "columns": cols}),
                'DESCRIBE {"documents": true}',
                "DESCRIBE " + json.dumps({"document": doc, "section": sec}),
            ]
        llm = (
            MockLLM(script)
            if a.dry_run
            else StudyLLM(a.model, out / "cache" / (iid + ".model.json"), True, config_sha, a.repeat_index)
        )
        if specified is None:
            spec = EpisodeSpec(item=item, seed_prompt=seed["seed"], seed_prompt_sha=seed["seed_sha"])
        else:
            seed_text = specified_seed(seed["seed"], specified[item], seed["input_prompt"])
            spec = EpisodeSpec(
                item=item, seed_prompt=seed_text, seed_prompt_sha=C.sha(seed_text), standard_seed_prompt=seed["seed"]
            )
        guidance = (
            None
            if guidance_mode == "none"
            else ({"mode": "selfcheck"} if guidance_mode == "selfcheck" else {"mode": "targets", "items": target_lists[item]})
        )
        trace = run_episode_v2(
            spec,
            llm,
            tools,
            dialect=DIALECTS[rec["backend"]],
            budgets=budgets,
            model=a.model,
            arm="generic",
            config_sha=config_sha,
            limits=limits,
            repeat_index=a.repeat_index,
            **({} if investigation is None else {"investigation": investigation}),
            **({} if guidance is None else {"guidance": guidance}),
            ask_action=ask_description,
        )
        trace.update(
            condition=a.condition,
            input_condition=input_condition,
            standard_prompt_sha256=hashlib.sha256(seed["input_prompt"].encode()).hexdigest(),
            initial_payload_hash=spec.seed_prompt_sha,
            offered_channels=list(tools),
            dry_run=a.dry_run,
            ask_answer_decision_ids=[ep["pid"] for ep in ask_endpoints.get(item, [])],
        )
        if "describe" in tools:
            trace.update(
                describe_db_in_store=rec["db_id"] in describe_store["databases"],
                describe_schema_tables=len(tools["describe"].schema),
                describe_db_documents=len(tools["describe"].documents),
            )
        if specified is not None:
            trace["specified_prompt_sha256"] = hashlib.sha256(specified[item].encode()).hexdigest()
        if rec["backend"] == "bigquery":
            trace["bigquery_probe_budget"] = dict(bigquery_budget.summary(), dry_run=a.dry_run)
        errors = validate_study_trace(trace)
        if errors:
            raise ValueError(item + ": " + "; ".join(errors))
        save(target, trace)
        return item, trace

    completed, errors = {}, {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as executor:
        futures = {executor.submit(execute, item): item for item in items}
        for future in concurrent.futures.as_completed(futures):
            item = futures[future]
            try:
                _, trace = future.result()
                completed[item] = {
                    "terminated_by": trace["terminated_by"],
                    "has_sql": bool(trace["final_sql"]),
                    "counts": trace["counts"],
                    "usage": usage_from_trace(trace),
                    "error": trace.get("error"),
                }
                if not trace["final_sql"] or trace.get("error"):
                    errors[item] = trace.get("error") or "No final SQL was submitted"
                print(
                    json.dumps(
                        {
                            "finished": len(completed),
                            "total": len(items),
                            "item": item,
                            "termination": trace["terminated_by"],
                            "has_sql": bool(trace["final_sql"]),
                        }
                    ),
                    flush=True,
                )
            except Exception as exc:
                errors[item] = type(exc).__name__ + ": " + str(exc)[:500]
                print(json.dumps({"item": item, "error": errors[item]}), flush=True)
            summary = {
                "config_sha": config_sha,
                "dry_run": a.dry_run,
                "expected": len(items),
                "completed": completed,
                "errors": errors,
            }
            if bigquery_budget is not None:
                summary["bigquery_probe_budget"] = dict(bigquery_budget.summary(), dry_run=a.dry_run)
            save(out / "summary.json", summary)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
