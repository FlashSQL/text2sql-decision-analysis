# outputs/

One file per condition. Each line is one run of one model on one question of the analysis set.
`sec7_existing/outputs/` holds the Section 7.1 systems.

| File | Paper | Runs |
| --- | --- | ---: |
| `sec4_default_b5.jsonl.gz` | Section 4, Figure 3: Default, budget 5 | 5,312 |
| `sec4_default_b10.jsonl.gz` | Section 4: Default, budget 10; Section 5: Standard | 5,312 |
| `sec4_default_b20.jsonl.gz` | Section 4, Figure 3: Default, budget 20 | 5,312 |
| `sec4_tool_first.jsonl.gz` | Section 4: Tool-first | 5,312 |
| `sec4_lookup_first.jsonl.gz` | Section 4: Lookup-first | 5,312 |
| `sec4_ask_first.jsonl.gz` | Section 4 (Tables 5–7): Ask-first | 5,312 |
| `sec4_self_check.jsonl.gz` | Section 4: Self-check | 5,312 |
| `sec4_target_list.jsonl.gz` | Section 4: Target list | 5,312 |
| `sec5_specified.jsonl.gz` | Section 5: Specified | 5,296 |
| `sec6_basic.jsonl.gz` | Section 6: Basic | 1,297 |
| `sec6_type_guided.jsonl.gz` | Section 6: Type-guided | 1,297 |
| `sec6_targeted.jsonl.gz` | Section 6: Targeted | 1,297 |
| `sec6_informed.jsonl.gz` | Section 6: Informed | 1,297 |
| `sec6_clarification.jsonl.gz` | Section 6: Clarification | 1,297 |
| `sec6_informed_text_submission.jsonl.gz` | Section 6.3: Informed with the full SQL text submitted (GPT-4o, SQLite and MySQL) | 243 |

Fields (Sections 4 and 5): `model`, `condition`, `benchmark`, `item`, `run_id`, `q0_sql` (initial query Q0;
`null` if the run registered none), `final_sql` (submitted query; `null` if none), `ex` (execution accuracy
of the final query against the gold result), `executed` (final query ran without error),
`n_tool_calls` (PROBE, DESCRIBE, ASK and EXECUTE calls answered by the environment; rejected actions are
not counted), `n_tool_calls_before_q0`, `n_probe`, `n_describe`, `n_ask`, `n_execute`, `terminated_by`.
`n_execute` includes CHECK, a form of EXECUTE that runs a verification query against a registered
candidate (see `../prompts/agent/tools.txt`); CHECK accounts for 84 calls over all Section 4 and 5 runs.
Section 5 Standard is `sec4_default_b10`.

Fields (Section 6): `model`, `condition`, `benchmark`, `item`, `q0_run_id` (the Default run that produced
Q0), `q0_sql`, `final_sql`, `final_status`, `ex` (`null` = not scored), `n_model_calls`, `n_execute`
(database actions issued by the model), `n_ask` (clarification requests), `n_tool_calls` (sum of the two),
`terminated_by`.

Runs whose agent or simulated user first saw an annotation phrase in Korean (BEAVER 9 and 120, BIRD 28
and 39) come from the 2026-11-27 reruns with the English text: `run_id` names the rerun
(`specfix*`, `askfix*`, `tlfix*`; Section 6 Targeted, Informed and Clarification rows of BEAVER 9 and 120
keep the `q0_run_id` of their Default run).
