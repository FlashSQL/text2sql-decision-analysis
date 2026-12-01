# Section 5 judgments (`results/judgments/generation/`)

| File | Rows | Used for | How the labels were produced |
| --- | --- | --- | --- |
| `implementation.jsonl.gz` | one per (model, condition, question, decision) | Figure 4, Tables 8–9, Sections 5.1–5.3 | Implementation judge labels (Section 3.3; prompts in `prompts/judges/`); `info_state` is the decision's information state at Q0 under Standard (given, acquired or missing) |
| `queries.csv` | one per (model, condition, question) | Table 10, Section 5.3 | Eligibility, EX and execution status of Q0; `decision_ids` lists the evaluated decisions |
| `choice_category.csv` | 1,779 decisions | Table 8, Table 9 | LLM reader, Claude Opus 5.5, from the question, the decision and its alternatives (no model output, no judge label). `second_reading_category`: an independent second run of the same instruction on 150 decisions (137 agree). LLM reading without a separate human review |
| `cross_model_choice.csv` | 1,779 decisions | Table 9, Section 5.1 (3) | Rule on the Standard judge labels, plus an LLM reader (Claude Opus 5.5) that compared the four models' SQL for the 780 decisions with `read_by_llm = yes` (rule in `analysis/make_table8_table9.py`). `shared_incorrect_kind`: a second LLM reading (Claude Opus 5.5) of the 131 Extra-processing decisions where all four models make the same incorrect choice. LLM reading without a separate human review |
| `specified_mismatch_sample.csv` | 119 cases | Section 5.2 | `llm_error_class`: LLM reader, Claude Opus 5.5, from the Specified SQL, the decision and its stated requirement. `error_class`: the authors' class after reviewing each case; Section 5.2 reports these |
| `ex_pass_with_mismatch_sample.csv` | 181 sampled queries | Section 5.3 (1) | LLM reader, Claude Sonnet 5.5, from the question, the gold SQL, Q0 and its decision labels; for BIRD it could run the SQLite database read-only (`database_checked`). The `reason` labels are LLM readings without a separate human review |
| `ex_fail_all_implemented.csv` | 165 Specified queries | Section 5.3 (3) | `reason`: same reader as the previous row (Claude Sonnet 5.5). `output_difference`, `format_stated_in_input`: LLM reader, Claude Opus 5.5, for the 113 `output_presentation` cases, from the question, both SQL queries and the output decisions. LLM reading without a separate human review |

The reader instructions are in `prompts/judges/section5_case_readers.txt`. Label values were
renamed to the paper's terms when the files were written; the original reader value is given in
brackets below.

**choice_category.csv.** `category`: `direct_reading` [direct], `extra_processing` [extra],
`multiple_interpretations` [parallel]. The 1,779 decisions are those for which all four models have a
Standard record with `info_state = missing` and a label of implemented or mismatch.

**cross_model_choice.csv.** `models_implemented`: how many of the four Standard Q0 queries are judged to
implement the annotated choice (recomputed from `implementation.jsonl.gz`). For decisions with 0, and for
decisions with 4 whose annotation lists accepted alternatives, the reader labelled each model's choice and
whether the four agree (`reader_agreement`: all4_same, 3_same, 2_2_or_split, undeterminable);
`reader_models_unclear` counts models whose choice cannot be read from the SQL (for example, a hard-coded
answer); `reader_models_disagree_with_judge` counts models where the reader's reading differs from the judge
label (used only for the sensitivity numbers); `reader_models_other_accepted_choice` counts models that take
an accepted alternative that differs in meaning from the annotated choice. `cross_model_choice`:
`same_choice`, `different_choices`, `not_identified` (excluded from Table 9). `shared_incorrect_kind`:
`omits_operation` [omitted], `different_operation`, `adds_operation` [added_operation], `other`.

**specified_mismatch_sample.csv.** Population: the 492 (model, decision) pairs of Figure 4's Missing/Stated
comparison that are still mismatched under Specified; 119 sampled in proportion to model × benchmark.
`error_class` (authors) and `llm_error_class` (LLM reader) use the classes below; the authors also use `requirement_met` (the SQL implements the requirement), `specified_statement_inconsistent` and `undecided`. Classes: `operation_omitted_or_changed` [selection: the required operation or expression is absent or
a different one is used], `operation_on_wrong_rows_or_groups` [composition: the required operation is present
but applied to the wrong rows, relation or grouping], `mixed`, `other_mismatch` [other; `other_subtype` gives
the reader's subtype], `judgment_or_annotation_issue` [judgment_issue: the SQL does implement the requirement,
the annotation looks faulty, or the SQL does not show it]. `flagged_for_second_reading`: the LLM reader asked for a
second reading.

**ex_pass_with_mismatch_sample.csv.** A sample stratified by benchmark × model (seed 20261118) of the queries
that had at least one mismatch and passed EX under an earlier version of the judge labels; with the released
labels some of them no longer have a mismatch, and two belong to a question that was later excluded from the
analysis set (`in_analysis_set = false`, no row in `queries.csv`). `reason`: `same_result_on_data`
[no_effect_on_data], `scorer_accepts_difference` [scorer_tolerance], `annotation_conflict`
[annotation_issue], `judge_error` [false_mismatch: the query does implement the annotated choice], `unclear`.

**ex_fail_all_implemented.csv.** Every Specified query that had all evaluated decisions implemented and
failed EX under an earlier version of the judge labels and was read; with the released labels 150 of them are
still in that group and execute. `reason`: `output_presentation` [shape_only: same values, different layout,
column order, rounding or notation], `outside_annotated_decisions` [outside_decisions],
`gold_or_scorer_issue` [gold_or_scorer], `missed_violation`, `unclear`. `output_difference`: column_order,
value_format, different_columns, extra_columns, row_granularity (reader values).
`format_stated_in_input`: `no` (neither the question nor a stated requirement settles the form), `yes` (one
does and the model deviates), `model_follows_stated_form` [model_follows_spec].
