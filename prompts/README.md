# Prompts

Every prompt text that a model saw in the paper's experiments, as plain text. Files with several parts
separate them with `=== title ===` lines. Texts marked "recorded" are copied from the run traces of the
paper runs. The other texts are the constants in the code under `agent/`. Placeholders are in braces.
Paths in the File column are relative to `prompts/`, paths in the Code column to `agent/`. The judge
labels are in `results/judgments/` (the Judges table below gives which prompt produced which file).

## Agent (Sections 3.2, 4, 5)

| File | Paper | Code |
| --- | --- | --- |
| `agent/system_prompt.txt` | 3.2, system message of every agent call | `core/prompts.py` `AGENT_SYSTEM` |
| `agent/turn_layout.txt` | 2.1, 3.2: Standard input sections and how a turn is assembled | `runner/agent_loop.py` `instructions`, `run_episode_v2` |
| `agent/tools.txt` | 3.2: PROBE, DESCRIBE, ASK, EXECUTE (and ANSWER, CANDIDATE, CHECK), budget line | `agent_loop.py` `instructions`, `DESCRIBE_ACTION_LINES`, `ASK_ACTION_SPECIFIED_CAPPED` |
| `agent/examples/first_turn_default_*.txt` | 3.2: full first turn of a recorded Default run (GPT-5.5), one per benchmark | recorded Default runs of GPT-5.5 |
| `agent/conditions/tool_first.txt` | Table 5, Tool-first | `--condition tool-first` (`agent_loop.py`, investigation mode `pre_tool`) |
| `agent/conditions/lookup_first.txt` | Table 5, Lookup-first | `--condition lookup-first` (investigation mode `pre_lookup`) |
| `agent/conditions/ask_first.txt` | Table 5, Ask-first | `--condition ask-first` (investigation mode `pre_ask`) |
| `agent/conditions/self_check.txt` | Table 5, Self-check (with the Tool-first instruction) | `--condition self-check`; `agent_loop.py` `CHECKLIST_*`, `render_guidance_block` |
| `agent/conditions/target_list.txt` | Table 5, Target list (with the Tool-first instruction) | `--condition target-list`; list from `data/target_lists.json` |
| `agent/conditions/specified_input.txt` | 5, Specified input | `--condition specified`; `runner/run.py` `SPECIFIED_SEPARATOR` |
| `agent/refinement/review_instruction.txt` | 6: instruction common to every refinement condition | `refinement/prompt_blocks.py` `review_instruction(False)`; `refinement/review_loop.py` `build_context` |
| `agent/refinement/basic.txt` | 6, Basic condition (Section 6 setup) | arm `S` |
| `agent/refinement/type_guided.txt` | 6, Type-guided condition (Section 6 setup) | arm `TG`, `prompt_blocks.TG_*` |
| `agent/refinement/targeted.txt` | 6, Targeted condition (Section 6 setup) | arm `ED`, `prompt_blocks.ED_*` |
| `agent/refinement/informed.txt` | 6, Informed condition (Section 6 setup) | arm `EDT`, `prompt_blocks.EDT_*` |
| `agent/refinement/clarification.txt` | 6, Clarification condition (Section 6 setup) | arm `EDQ`, `prompt_blocks.QUESTION_*` |

## Simulated user (Sections 3.2, 4.3, 6)

| File | Paper | Code |
| --- | --- | --- |
| `simulated_user/ask_mapper_loose.txt` | 3.2 ASK: matches a request to a Data Grounding decision | `core/tools.py` `ON_TOPIC_*` |
| `simulated_user/ask_mapper_strict.txt` | 3.2 ASK: matches a request to an Answer Specification decision | `runner/simulated_user.py` `STRICT_*` |
| `simulated_user/ask_selector.txt` | 3.2 ASK: picks one decision when several match | `simulated_user.py` `SELECT_*` |
| `simulated_user/ask_replies.txt` | 3.2, 4.4: reply rule and fixed replies (refusal, redirect, too broad) | `simulated_user.py` `SpecifiedAskTool`; `core/settings.py` `NEUTRAL_ASK_REPLY` |
| `simulated_user/refinement_answerer.txt` | 6, Clarification: answers from the Specified statements | `prompt_blocks.ANSWERER_*`, `NEUTRAL_REPLY` |

The ASK answers themselves are pre-annotated (`data/ask_answers.jsonl.gz`); no model writes them.

## Judges (Sections 3.3–6)

The judge-calling code is not released; the prompts, models and settings are. Each judge reads one annotated
decision from `annotations/decisions.jsonl.gz` together with a run trace (the input and the tool responses
before Q0 for acquisition, the SQL query for implementation; the implementation judge never sees the gold
SQL). Each prompt file begins with where it was used and its model; the fields it is filled with are the
placeholders in braces. Paths in the Labels column are relative to `results/judgments/`.

| File | Paper | Model | Labels |
| --- | --- | --- | --- |
| `judges/acquisition_judge.txt` | 3.3 information availability and acquisition; Section 4; listed decisions of Section 6 | `gpt-5-mini-2025-08-07`, reasoning effort low, two passes | `acquisition/acquisition*.jsonl.gz`, `existing_systems/acquisition.jsonl.gz` |
| `judges/related_call_judge.txt` | 4.3, Table 6 and the Self-check numbers: which calls before Q0 relate to which decision | `gpt-5-mini-2025-08-07`, reasoning effort low (ASK links come from the simulated user's matcher records) | `acquisition/related_calls.jsonl.gz` |
| `judges/selfcheck_list_match.txt` | 4, Self-check: which open points the agent's own list raises | `gpt-5-mini-2025-08-07`, reasoning effort low | `acquisition/related_calls.jsonl.gz` |
| `judges/ask_audit_prompt.txt` | 4.4, Table 7: audit of clarification requests | `gpt-5.5-2026-04-23`, reasoning effort low, two passes | `acquisition/ask_audit.csv` |
| `judges/implementation_judge_v2_3.txt` | 3.3 SQL implementation; Section 5 (Q0); Section 6 (final query, corrections and breaks) | `gpt-5-mini-2025-08-07`, reasoning effort low | `generation/implementation.jsonl.gz`, `refinement/*decisions.jsonl.gz`, `existing_systems/implementation.jsonl.gz` |
| `judges/implementation_alternatives_merge.txt` | 3.3: which listed alternatives count as accepted (fills `{also_accepted}`) | `gpt-5-mini-2025-08-07`, reasoning effort low | as the implementation judge |
| `judges/refinement_clarification_delivery.txt` | 6, Clarification: whether the dialogue delivered the required choice | `gpt-5-mini-2025-08-07` | `refinement/clarification_delivery.csv` |
| `judges/implementation_differs_recheck.txt` | 3.3: re-examination of the 4,914 judgments labeled different | Claude Opus 5.5 (`claude-opus-5-5`), run as Claude Code subagents | `judge_validation/` |
| `judges/case_readers.txt` | 5.1–5.3, Tables 8 and 9: choice category, cross-model choice, Specified mismatch class, reasons for EX/implementation disagreement, output differences | LLM readers: Claude Opus 5.5 (`claude-opus-5-5`); the reasons for EX/implementation disagreement were read by Claude Sonnet 5.5 (`claude-sonnet-5-5`), whose guide was written in Korean and is given in English translation | `generation/*.csv` |
