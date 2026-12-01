# Agent environment (Section 3.2)

The code behind every agent run of the paper: the ReAct loop with PROBE, DESCRIBE, ASK and EXECUTE, the
conditions of Sections 4 and 5, the EX scorer, and the refinement harness of Section 6. It reads its inputs
from `../data/` and `../annotations/`; the prompt texts are collected, readable, in `../prompts/`.
The scripts in `../experiments/` call this code with the paper's settings. Run the commands below from this
folder (`agent/`).

| Path | Contents |
| --- | --- |
| `runner/` | Sections 4 and 5: `run.py` (runner), `agent_loop.py` (episode loop and turn prompts), `simulated_user.py` (ASK), `describe.py` (DESCRIBE), `inputs.py` (reads `../data/` and `../annotations/`), `questions/` (database, backend and BigQuery table scope of each question), `score.py` and `ex.py` (EX) |
| `core/` | Shared code: tools, prompts, LLM clients and response cache, database executors, EX metrics, benchmark loaders, local settings |
| `refinement/` | Section 6: `extract_checkpoints.py` (Q0 checkpoints), `run.py` (runner), `review_loop.py` (review loop), `prompt_blocks.py` (prompt texts), `score.py` (EX), `estimate.py` (cost projection of a mock run); `bigquery_backend.py` and `bigquery_score.py` are the optional BigQuery plug-ins |

Runs are written to `runs/<run-id>/` (one trace per question in `traces/`, model responses cached in `cache/`).
Rerunning a command with the same `--run-id` resumes it: finished traces are kept and cached model responses
are replayed.

## Benchmarks, databases and keys

Benchmark files (versions and links in `../data/README.md`) are looked up under `../benchmarks/` unless the
variables below are set.

| Benchmark | Put it at | Or set |
| --- | --- | --- |
| BIRD development set | `../benchmarks/bird/` (`dev.json`, `dev_databases/<db>/<db>.sqlite`) | `BIRD_ROOT` |
| BEAVER | `../benchmarks/beaver/dev_dw.json`; the DW database loaded into MySQL as `dw` | `BEAVER_DEV_FILE`, `BEAVER_MYSQL_HOST`, `BEAVER_MYSQL_USER`, `BEAVER_MYSQL_PASSWORD`, `BEAVER_MYSQL_DATABASE` (defaults `127.0.0.1`, `root`, empty, `dw`) |
| Spider 2.0-Lite | `../benchmarks/spider2-lite/` (`spider2-lite.jsonl`, `resource/`, `evaluation_suite/`); local databases in `resource/databases/spider2-localdb/` | `SPIDER2_LITE_ROOT`, `SPIDER2_LOCALDB_DIR` |

API keys are read from the environment or from `KEY=value` lines in `agent/.env` (shell variables win;
never commit the file).

| Variable | Used for |
| --- | --- |
| `OPENAI_API_KEY` | GPT-4o, GPT-5.5, and the simulated user (GPT-5 mini); needed by every live run |
| `ANTHROPIC_API_KEY` | Claude Sonnet 5 |
| `DEEPSEEK_API_KEY` | DeepSeek-V4 Pro (`https://api.deepseek.com`) |
| `GOOGLE_APPLICATION_CREDENTIALS`, `BIGQUERY_PROJECT` | Spider 2.0-Lite BigQuery questions (billed to your project) |

## Agent runs (Sections 4 and 5)

```bash
python3 -B runner/run.py --dataset bird --condition default --model gpt-4o-2024-08-06 --all --run-id 4o-bird-default-b10
# no API key: scripted mock model and simulated user; needs only the BIRD database of bird:0
python3 -B runner/run.py --dataset bird --model gpt-4o-2024-08-06 --items bird:0 --run-id smoke --dry-run
```

The first prompt of a dry-run episode (`runs/smoke/traces/bird__0.json`, `llm_calls[0].prompt`) is the prompt
the paper runs sent. BigQuery is never queried in a dry run.

| Paper condition | `--condition` |
| --- | --- |
| Default (budget 10; Figure 3 also `--budget 5` and `--budget 20`) | `default` |
| Tool-first | `tool-first` |
| Lookup-first | `lookup-first` |
| Ask-first | `ask-first` |
| Self-check | `self-check` |
| Target list | `target-list` |
| Specified (Section 5) | `specified` |

`--dataset` is `bird`, `beaver` or `spider2`; `--all` runs every analysis-set question of the benchmark
(`--items bird:0 bird:1` runs some). The forced first steps require `--pre-min-actions` calls (2, as in the
paper). Every condition uses a budget of 10 tool calls and at most 3 ASK; the simulated user is
`gpt-5-mini-2025-08-07` (`--ask-model`). For Spider 2.0-Lite, `--backends sqlite` runs only the local
questions; without it the BigQuery questions need the BigQuery variables above.

| Model | `--model` | Temperature | Output tokens per call / per episode |
| --- | --- | --- | --- |
| GPT-4o | `gpt-4o-2024-08-06` | 0 | 16,384 / 65,536 |
| GPT-5.5 | `gpt-5.5-2026-04-23` | provider default | 16,384 / 65,536 |
| Claude Sonnet 5 | `claude-sonnet-5` | provider default | 16,384 / 65,536 |
| DeepSeek-V4 Pro | `deepseek-v4-pro` | 0 | 32,768 / 131,072 |

The output limits are set from the model name (override with `--per-call-output-tokens` and
`--episode-output-tokens`). SDK retries are 0.

## Scoring (EX)

```bash
python3 -B runner/score.py --run-id 4o-bird-default-b10 --out scores/4o-bird-default-b10
```

Writes `per_item.csv` (EX per question) and `summary.json`. Rules (`runner/ex.py`): BIRD, same set of result
rows as the gold SQL; BEAVER, same multiset of rows on MySQL; Spider 2.0-Lite, the benchmark's
column-containment rule against its answer CSVs. Spider 2.0-Lite BigQuery predictions are executed only with
`--bigquery` (billed). For BigQuery questions the paper also accepted the results of re-executing the gold
SQL in July 2026 (`../data/spider2_bigquery_gold_results.json`, read by default). Gold queries that do not
finish in 120 seconds are reported as not scored (`reference_error`).

## Refinement harness (Section 6)

The harness starts from the initial query Q0 (first registered candidate) of a Default run with budget 10.

```bash
python3 -B refinement/extract_checkpoints.py --run-id 4o-bird-default-b10 --scores scores/4o-bird-default-b10/per_item.csv
REFINEMENT_ALLOW_LIVE=1 python3 -B refinement/run.py --arms S,TG,ED,EDT,EDQ --no-e-sentence --no-checklist \
   --mysql live --live --cost-cap-usd 20 --out refinement/runs/4o-bird
python3 -B refinement/score.py --rows refinement/runs/4o-bird/rows.jsonl --mysql
```

| Paper condition | Basic | Type-guided | Targeted | Informed | Clarification |
| --- | --- | --- | --- | --- | --- |
| Arm | `S` | `TG` | `ED` | `EDT` | `EDQ` |

Checkpoints are written to `refinement/checkpoints.jsonl`. Without `--live` a scripted mock model is used
(no API call). Every arm allows at most 10 model calls and 2 database actions. `--mysql live` is needed for
BEAVER. `--no-q0-id-answer` makes the model submit the full SQL text instead of selecting Q0 by its
identifier (the Section 6.3 variant, arm `EDT`). Spider 2.0-Lite BigQuery checkpoints are skipped unless
`--bigquery on` is given together with `REFINEMENT_ALLOW_BIGQUERY=1` and the byte caps `--bq-run-bytes` and
`--bq-hard-cap-bytes`. `--cost-cap-usd` uses placeholder prices (`refinement/settings.py`); check current
provider prices.

Targeted, Informed and Clarification show the decisions that were not acquired before Q0. By default these
come from `../annotations/decisions.jsonl.gz` (decisions the Standard input determines) and the Section 4
judge labels of the paper's Default runs (`../results/judgments/acquisition/acquisition.jsonl.gz`), keyed by
model (`4o`, `gpt55`, `sonnet5`, `deepseek4`) and question. They describe the paper's Q0s. For Q0s of your
own runs, judge which decisions were acquired (`../prompts/judges/acquisition_judge.txt`) and pass the
result with `--info-state FILE`: JSON lines with `model_key`, `item`, `decision_id` and `group` (`given`,
`acquired` or `not_acquired`); `model_key` is the short key above, or the model id for other models.
