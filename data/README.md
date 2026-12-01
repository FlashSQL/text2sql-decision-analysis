# data/

Inputs exactly as the agents saw them, restricted to the analysis set (1,328 questions: BIRD 1,160,
BEAVER 53, Spider 2.0-Lite 115). Benchmark databases and original question files are not included;
see "Benchmark files you download yourself" below.

## Files

| File | Contents |
| --- | --- |
| `analysis_set.json` | The 1,328 question ids of the analysis set, per benchmark. The 488 excluded questions (BIRD 374, BEAVER 68, Spider 2.0-Lite 46), with the exclusion criterion and reason for each, are in `annotations/gold_validation.csv`. |
| `standard_inputs/<benchmark>.json` | Standard input (Section 2.1) per question: `items[id].prompt` is the first user message (question, benchmark note/evidence, schema of the relevant tables, explicit question-phrase to column correspondences; no sample rows). |
| `specified_inputs/<benchmark>.json` | Specified input (Section 5): the Standard input followed by one natural-language statement per annotated decision. Four BIRD questions of the analysis set (listed in `items_without_specified_input`) have no Specified input and no Specified run. |
| `ask_answers.jsonl.gz` | Simulated-user (ASK) answer per annotated decision: `decision_id`, `item_id`, `benchmark`, `type`, `family`, `ask_answer` (`null` = nothing a user could say; the user then gives the fixed neutral reply). An ASK is matched to decisions by their `question` in `annotations/decisions.jsonl.gz`. This is the final answer set (used by the Specified runs of Section 5 and by the reruns described in the notes below). |
| `ask_answers_earlier.csv` | The Section 4 runs used two earlier answer sets. Each row is a decision whose answer in that set differs from `ask_answers.jsonl.gz` (`answer_set`, `used_by`, `ask_answer_in_run`). Every other decision had the same answer. |
| `target_lists.json` | Target list condition (Section 4): per question, the decisions to check (`decision_id`, `question`). The choices themselves are not shown. |
| `spider2_bigquery_gold_results.json` | Spider 2.0-Lite BigQuery: result of re-executing the benchmark's gold SQL in July 2026 for 51 BigQuery questions of the analysis set (`columns`, `rows`, `executed_at`). The EX scorer accepts a prediction that matches either the benchmark's answer file or this result. |
| `describe_store/<benchmark>.json` | Documentation store behind DESCRIBE: column descriptions, value descriptions and data formats from the benchmark metadata, plus Spider 2.0-Lite documents, with the source file of each entry (paths relative to the benchmark download). BEAVER provides no documentation, so it has no store. |

Notes.
- Five questions (BEAVER 9 and 120, BIRD 28, 39 and 1381) first had a few annotation phrases in Korean.
  They were translated, and every run whose agent, simulated user or judge saw such a phrase was rerun
  or rejudged; the files here are the English versions used by those reruns.
- In the earlier answer sets, `bird:39:new4` was a non-English sentence; `ask_answers_earlier.csv`
  gives its English text and says so in `note`.

## Benchmark files you download yourself

`agent/README.md` says where to put them for the agent code (by default under `benchmarks/` at the repository root).

| Benchmark | What to download | Version we used |
| --- | --- | --- |
| BIRD (development set) | `dev.zip` from https://bird-bench.github.io/ (direct link `https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip`): `dev.json`, `dev_tables.json`, `dev_databases/` (11 SQLite databases with `database_description/` CSV files) | 1,534 questions, the release that includes `dev_tied_append.json`; `dev.json` sha256 `630272f2b1c44d8cef2c3b246f623355cf0bbc1e832c81061df895530dfc2f06`, `dev_tables.json` sha256 `35e7f73f2bc3a3bc4def9466215f7617ff8b37e9b2837f03539a42c9e9c69d97` |
| BEAVER (`BEAVER-MAY-2025`, DW) | `dev_dw.json` and the DW database (MySQL dump, linked from the README) from https://github.com/peterbaile/beaver | All 121 DW development questions of the final state of that repository (archived read-only on 2026-05-20; the extended release moved to https://beaverbench.github.io/) |
| Spider 2.0-Lite | https://github.com/xlang-ai/Spider2, folder `spider2-lite/`: `spider2-lite.jsonl`, `resource/` (schemas, documents, local SQLite databases via `spider2-localdb`), `evaluation_suite/` (gold SQL and results) | Commit `01a4c67c1e3f6ab9032716b050a927abbb245f65` (2026-01-30); `spider2-lite.jsonl` sha256 `4ba48916576fbd60311a2478c6d4550b5d8cf3fcbc512457ea493b5941ca009d`. We use the 161 questions with public gold SQL (137 BigQuery, 24 SQLite). BigQuery questions need a Google Cloud project with access to BigQuery public data. |

## Licenses of the benchmark content in these files

The inputs contain benchmark question text, notes/evidence, table schemas and benchmark documentation
(no database rows other than values quoted in the benchmark's own questions, evidence or documents,
and the gold query results in `spider2_bigquery_gold_results.json`).
- BIRD: data under CC BY-SA 4.0 (benchmark website). Our BIRD-derived files are shared under the same license.
- BEAVER: the repository is under the MIT license; it states no separate data terms.
- Spider 2.0-Lite: the repository is under the MIT license; it states no separate data terms. Schemas
  and descriptions of BigQuery tables come from Google BigQuery public datasets, which have their own terms.
