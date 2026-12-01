# Where Do Text-to-SQL Agent Systems Fail?

Data, labels and code for the PVLDB paper *Where Do Text-to-SQL Agent Systems Fail? An Empirical
Analysis [Experiment, Analysis & Benchmark]*.

The paper annotates 7,816 decisions in 1,328 questions of BIRD, BEAVER and Spider 2.0-Lite and
follows them through information acquisition (Section 4), SQL generation (Section 5) and
refinement (Section 6) in four LLMs.

## Quick start

**Recompute every table and figure.** No API keys and no databases. Needs Python 3 with
matplotlib. Figure 3 also needs gnuplot.

```bash
./reproduce_tables.sh
```

**Run the agent on a question.** Needs the benchmark files (download links in `data/README.md`) and,
for a live run, a model API key. Setup and the command for every condition of the paper are in
[`agent_env/README.md`](agent_env/README.md).

```bash
cd agent_env
# Default condition of the paper: GPT-4o, budget of 10 tool calls, one BIRD question
python3 -B agent/run.py --dataset bird --condition default --model gpt-4o-2024-08-06 --items bird:0 --run-id demo
# Without an API key: the same episode with a scripted mock model (the prompts are those of the paper runs)
python3 -B agent/run.py --dataset bird --condition default --model gpt-4o-2024-08-06 --items bird:0 --run-id demo-dry --dry-run
```

## What is here

| Folder | Contents |
| --- | --- |
| `annotations/` | Decision annotations (`decisions.jsonl.gz`), the rules for the eight decision types, and the gold SQL check of all 1,816 questions with the reason for each of the 488 exclusions (`gold_validation.csv`) |
| `data/` | The analysis set, Standard and Specified inputs, simulated-user answers, Target lists and the documentation behind DESCRIBE. Benchmark versions and download links are in `data/README.md` |
| `agent_env/` | The agent environment of Section 3.2 (PROBE, DESCRIBE, ASK, EXECUTE), the conditions of Sections 4–6 and the EX scorers. It reads its inputs from `data/` and `annotations/` |
| `prompts/` | Every prompt a model saw: agent, simulated user and judges |
| `outputs/` | The initial query Q0, the final query, EX and tool-call counts of every run |
| `sec2_benchmark/` … `sec7_existing/` | Per section: judge labels and human checks (`judgments/`), the scripts that compute the tables and figures (`scripts/`), and their outputs (`tables/`, `figures/`) |

In `decisions.jsonl.gz`, a decision counts as determined by Standard only when `standard_input`
is `sufficient`. `in_analysis_set` marks the 1,328 questions used in the paper.

## Tables and figures

| Paper | Script | Output folder |
| --- | --- | --- |
| Tables 1–3, Figure 2, Section 2 numbers | `sec2_benchmark/scripts/make_sec2.py`, `plot_figure2.py` | `sec2_benchmark/` |
| Section 3.3 judge validation | `sec3_setup/scripts/make_sec3.py` | `sec3_setup/` |
| Table 4, Figure 3 | `sec4_acquisition/scripts/make_table4_figure3.py`, `plot_figure3.py` | `sec4_acquisition/` |
| Table 5 | `sec4_acquisition/scripts/make_table5.py` | `sec4_acquisition/` |
| Table 6, Section 4.3 numbers | `sec4_acquisition/scripts/make_table6.py` | `sec4_acquisition/` |
| Table 7 | `sec4_acquisition/scripts/make_table7a.py`, `make_table7b.py` | `sec4_acquisition/` |
| Figure 4, Table 10, Section 5 numbers | `sec5_generation/scripts/make_sec5.py`, `plot_figure4.py` | `sec5_generation/` |
| Tables 8–9 | `sec5_generation/scripts/make_table8_table9.py` | `sec5_generation/` |
| Sections 5.2–5.3 case analyses | `sec5_generation/scripts/make_sec5_case_readings.py` | `sec5_generation/` |
| Tables 11–13, Figure 5, Section 6 numbers | `sec6_refinement/scripts/make_sec6.py`, `plot_figure5.py` | `sec6_refinement/` |
| Table 14, Section 7.1 numbers | `sec7_existing/scripts/make_table14.py` | `sec7_existing/` |

Each script reads only files in this repository and writes to the `tables/` or `figures/` folder
of its section.

## Not included

- **Benchmark databases and question files.** They are not ours to redistribute. `data/README.md`
  gives the download links and the versions we used.
- **Full run traces** (every prompt, tool call and tool response of each run, about 3 GB).
  Available on request.
- **The scripts that called the judges.** The judge prompts, models and settings are in
  `prompts/`, and the labels are in the `judgments/` folder of each section.

## License

Code is released under the MIT License (`LICENSE`). Data is released under CC BY-SA 4.0
(`LICENSE-DATA`), because it includes text derived from BIRD, BEAVER and Spider 2.0-Lite.
