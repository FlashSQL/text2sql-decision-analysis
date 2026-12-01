# Existing systems: Spider-Agent and ReFoRCE (Section 7.1, Table 14)

Section 7.1 runs two published agent systems with GPT-5.5 on the 115 Spider questions of the analysis set.
Upstream code and Docker images are not included, and there is no run script here: this file lists every
change we made to the two systems, and the patches and adapter scripts are available on request. Their runs
are in `results/outputs/existing_systems/`, their judge labels in `results/judgments/existing_systems/`, and `analysis/make_table14.py` computes Table 14 from them.

Prompts, step order, action parsing, stopping rules, voting and budgets are unchanged unless a row says so.

## Spider-Agent-Lite

Upstream: xlang-ai/Spider2, `methods/spider-agent-lite` (last agent-logic commit 2024-12-27).

| # | Change | Why |
| --- | --- | --- |
| P1 | `models.py`: GPT-5 branch sends `max_completion_tokens` and no `temperature`/`top_p`; retries only 429/5xx; optional SDK imports; usage log; dry-run guard | GPT-5 rejects `max_tokens` and non-default sampling, and upstream would retry forever |
| P2 | `agents.py`: stop after 5 failed LLM calls in one step | upstream retries without limit |
| P3 | `sql_template.py`: BigQuery credential read from an environment variable instead of a key file in `/workspace`; per-query `maximum_bytes_billed` | the agent can read `/workspace`; billing cap |
| P4 | `envs/`, `controllers/`: extra mounts; the workspace mount is found by destination | needed for P3 and the logs |
| P5 | `run.py`: output layout `<condition>/<instance_id>/`, per-episode logs, errors recorded per episode | one failed episode no longer stops the batch |
| P6 | **Clarification action** `ASK_USER(question=...)` (`action.py`, `agents.py`, new `ask_user.py`, `envs/spider_agent.py`), used only in the three request conditions. Our simulated user answers it, with the same answers and matcher as in Section 4, and a cap of 3 requests. Ask-first refuses answer-saving SQL and `Terminate` until 2 requests reach the user. One system-prompt sentence changes from "contains all the data needed" to "contains the data for your tasks. Requirements that the request leaves open can be clarified with ASK_USER." Each request episode is capped at 30 LLM calls | the public system has no way to ask the user |
| P7 | `run.py`, new `workspace_prune.py`: delete unchanged copies of the database files after each episode | disk only |

Adapter scripts (our code, not upstream):

- `prepare_tasks.py`: instruction = question + Standard input (+ the Specified block), in upstream's `{task}` slot.
- `prepare_ask_tasks.py`: the Available, Target list and Ask-first instructions (Table 14b).
- `refine_tasks.py`: **refinement stage** (Table 14c). Q0 = the Standard final SQL. The instruction adds Q0, its
  earlier tool events and its result, and then the Section 6 review text. Basic adds nothing more, Targeted adds
  the list of unresolved decisions, and Informed adds the list and each decision's requirement. The workspace gets
  `q0_result.csv`, and a run that ends without a new answer SQL keeps Q0.
- `export_final.py`: **SQL extractor**. It re-parses every step with upstream's parser and takes the final SQL
  as the last SQL that saved the submitted answer file. It also writes the event list used by the judges.
  Fixes: the observation of a step is read from the next step, as upstream stores it. The final SQL is the text
  the database received. Upstream pastes the SQL into a Python template, so escapes such as a literal `\n` become
  real newlines. Without this decoding, re-execution fails with a syntax error.
- `sitecustomize.py`: applies the BigQuery byte cap to scripts that the agent writes itself.

## ReFoRCE

Upstream: Snowflake-Labs/ReFoRCE, branch `o3`, commit `d2658991882f06fa0658bb7782ee9ea515fbb10b`.

| # | Change | Why |
| --- | --- | --- |
| P1 | `chat.py`: no explicit `temperature` when it equals 1.0 (the API default) | GPT-5 rejects explicit sampling values |
| P2 | `chat.py`: on an API error, remove the prompt appended before the failed call | otherwise the retry sends the prompt twice |
| P3 | `chat.py`: per-call usage log | cost accounting |
| P4 | `sql.py`: BigQuery credential path from an environment variable, `maximum_bytes_billed`, query log | billing cap |
| P5 | `agent.py`: record vote inputs | majority votes leave no record upstream |
| P6 | `run.py`: refuse the options that read gold files | no gold leakage |
| P7 | `run.py`, `sql.py`: name candidate threads by question | split logs per question |

Adapter scripts:

- `prepare_prompts.py`: puts our Standard (or Specified) input into ReFoRCE's knowledge slot. It also applies the
  **table-name case fix**. Upstream schema linking compares upper-cased table names with the lower-case names of
  its linked-table file, so no table ever matched and every prompt kept the full schema. We pass the linked names
  through the same normalization (`normalize_linked`). Linking still applies only to prompts over 200,000 bytes,
  as upstream.
- `export_final.py`: **SQL extractor**. It takes the voted SQL as the final SQL, and the first answer SQL of the
  winning candidate as Q0. It also writes the event list used by the judges.

ReFoRCE has no clarification action. Table 14 therefore reports only its implementation.
