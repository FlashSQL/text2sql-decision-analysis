# Released results

Everything the tables and figures are computed from, and the tables and figures themselves.
`analysis/make_all.sh` regenerates `tables/` and `figures/` from `outputs/`, `judgments/`, `../data/` and
`../annotations/`. Paths below are relative to `results/`.

| Folder | Contents |
| --- | --- |
| `outputs/` | One file per condition: Q0, final query, EX and tool-call counts of every agent run |
| `outputs/existing_systems/` | Spider-Agent and ReFoRCE runs of Section 7.1 (`spider_agent/`, `reforce/`) |
| `judgments/` | Judge labels, LLM readings and human checks, one folder per part of the paper (below) |
| `tables/` | Tables 1–14, the data of Figures 2–5 and the numbers quoted in the text |
| `figures/` | Figures 2–5 (PDF) |

## outputs/

Each line is one run of one model on one question of the analysis set.

| File | Paper | Runs |
| --- | --- | ---: |
| `default_b5.jsonl.gz` | Section 4, Figure 3: Default, budget 5 | 5,312 |
| `default_b10.jsonl.gz` | Section 4: Default, budget 10; Section 5: Standard | 5,312 |
| `default_b20.jsonl.gz` | Section 4, Figure 3: Default, budget 20 | 5,312 |
| `tool_first.jsonl.gz` | Section 4: Tool-first | 5,312 |
| `lookup_first.jsonl.gz` | Section 4: Lookup-first | 5,312 |
| `ask_first.jsonl.gz` | Section 4 (Tables 5–7): Ask-first | 5,312 |
| `self_check.jsonl.gz` | Section 4: Self-check | 5,312 |
| `target_list.jsonl.gz` | Section 4: Target list | 5,312 |
| `specified.jsonl.gz` | Section 5: Specified | 5,296 |
| `refinement_basic.jsonl.gz` | Section 6: Basic | 1,297 |
| `refinement_type_guided.jsonl.gz` | Section 6: Type-guided | 1,297 |
| `refinement_targeted.jsonl.gz` | Section 6: Targeted | 1,297 |
| `refinement_informed.jsonl.gz` | Section 6: Informed | 1,297 |
| `refinement_clarification.jsonl.gz` | Section 6: Clarification | 1,297 |
| `refinement_informed_text_submission.jsonl.gz` | Section 6.3: Informed with the full SQL text submitted (GPT-4o, SQLite and MySQL) | 243 |
| `existing_systems/<system>/<condition>.jsonl.gz` | Section 7.1, Table 14: Spider-Agent and ReFoRCE with GPT-5.5 on the 115 Spider questions | 115 each |

Fields (Sections 4 and 5): `model`, `condition`, `benchmark`, `item`, `run_id`, `q0_sql` (initial query Q0;
`null` if the run registered none), `final_sql` (submitted query; `null` if none), `ex` (execution accuracy
of the final query against the gold result), `executed` (final query ran without error),
`n_tool_calls` (PROBE, DESCRIBE, ASK and EXECUTE calls answered by the environment; rejected actions are
not counted), `n_tool_calls_before_q0`, `n_probe`, `n_describe`, `n_ask`, `n_execute`, `terminated_by`.
`n_execute` includes CHECK, a form of EXECUTE that runs a verification query against a registered
candidate (see `prompts/agent/tools.txt`); CHECK accounts for 84 calls over all Section 4 and 5 runs.

Fields (Section 6): `model`, `condition`, `benchmark`, `item`, `q0_run_id` (the Default run that produced
Q0), `q0_sql`, `final_sql`, `final_status`, `ex` (`null` = not scored), `n_model_calls`, `n_execute`
(database actions issued by the model), `n_ask` (clarification requests), `n_tool_calls` (sum of the two),
`terminated_by`.

Fields (Section 7.1): `system`, `condition`, `item`, `q0_sql`, `final_sql`, `prediction_status`, `ex`.

Runs whose agent or simulated user first saw an annotation phrase in Korean (BEAVER 9 and 120, BIRD 28
and 39) come from reruns with the English text: `run_id` names the rerun (`specfix*`, `askfix*`, `tlfix*`;
Section 6 Targeted, Informed and Clarification rows of BEAVER 9 and 120 keep the `q0_run_id` of their
Default run).

## judgments/

The judge prompts, models and settings are in `prompts/judges/` (see `prompts/README.md`).

| Folder | Paper | Files |
| --- | --- | --- |
| `benchmark/` | Section 2 | `expert_review.csv` (Section 2.2: two SQL experts review 96 sampled decisions), `checked_candidates.csv` (Section 2.5: decisions assigned to user clarification, checked against the data) |
| `judge_validation/` | Section 3.3 | `random_sample.csv` (100 judgments per task labeled by two SQL experts), `second_judge.csv` (second LLM judge on the implementation labels), `differs_recheck.csv` (expert review where the two judges disagree) |
| `acquisition/` | Section 4 | `acquisition.jsonl.gz` (acquisition judge, budget 10, all conditions), `acquisition_budgets.jsonl.gz` (budgets 5 and 20), `related_calls.jsonl.gz` (related-call judge; `listed` = Self-check list match), `ask_requests.csv`, `ask_audit.csv` and `ask_audit_plan.json` (Table 7), `episodes_u10.csv` and `episodes_budgets.csv` (tool calls per episode) |
| `generation/` | Section 5 | `implementation.jsonl.gz` (implementation judge), `queries.csv`, and the LLM readings of Sections 5.1–5.3; columns and label values in `generation/README.md` |
| `refinement/` | Section 6 | `refinement_runs.csv`, `refinement_decisions.jsonl.gz` (listed decisions), `available_as_decisions.jsonl.gz` (Table 13), `clarification_delivery.csv` and `clarification_judge_check.csv`, `break_inspection.csv` (authors' inspection), `text_submission_*` (Section 6.3); column meanings in the docstring of `analysis/make_refinement_tables.py` |
| `existing_systems/` | Section 7.1 | `acquisition.jsonl.gz`, `implementation.jsonl.gz`, `requests.csv`, `refinement_runs.csv` |

Each analysis script describes the columns it reads in its docstring.

## tables/ and figures/

| Paper | Script (`analysis/`) | Output |
| --- | --- | --- |
| Tables 1–3, Figure 2, Section 2 numbers | `make_benchmark_tables.py`, `plot_figure2.py` | `table1_input_coverage.csv`, `table2_analysis_sets.csv`, `table3_missing_sources.csv`, `figure2_data.json`, `benchmark_counts.json`, `figure2.pdf` |
| Section 3.3 judge validation | `make_judge_validation.py` | `judge_validation_counts.json` |
| Table 4, Figure 3 | `make_table4_figure3.py`, `plot_figure3.py` | `table4.csv`, `figure3_data.csv`, `figure3.pdf` |
| Table 5 | `make_table5.py` | `table5.csv` |
| Table 6, Section 4.3 numbers | `make_table6.py` | `table6.csv`, `selfcheck_numbers.json` |
| Table 7 | `make_table7a.py`, `make_table7b.py` | `table7a.csv`, `table7b.csv`, `audit_numbers.json` |
| Figure 4, Table 10, Section 5 numbers | `make_generation_tables.py`, `plot_figure4.py` | `figure4_data.csv`, `table10.csv`, `text_numbers.csv`, `figure4.pdf` |
| Tables 8–9 | `make_table8_table9.py` | `table8.csv`, `table9.csv`, `table8_table9_numbers.json` |
| Sections 5.2–5.3 case analyses | `make_case_readings.py` | `case_reading_numbers.json` |
| Tables 11–13, Figure 5, Section 6 numbers | `make_refinement_tables.py`, `plot_figure5.py` | `table11.csv`, `table12.csv`, `table13.csv`, `figure5_data.csv`, `refinement_counts.json`, `figure5.pdf` |
| Table 14, Section 7.1 numbers | `make_table14.py` | `table14.csv`, `table14_numbers.json` |
