#!/usr/bin/env bash
# Regenerate every table and figure of the paper from the released files in results/, data/ and annotations/.
# No API keys, databases or network. Needs Python 3 with matplotlib; Figure 3 also needs gnuplot.
# Writes results/tables/ and results/figures/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="python3 -B"

# Section 2: Tables 1-3, Figure 2
$PY analysis/make_benchmark_tables.py > /dev/null
$PY analysis/plot_figure2.py
# Section 3.3: judge validation numbers
$PY analysis/make_judge_validation.py > /dev/null
# Section 4: Tables 4-7, Figure 3
$PY analysis/make_table4_figure3.py > /dev/null
$PY analysis/make_table5.py > /dev/null
$PY analysis/make_table6.py > /dev/null
$PY analysis/make_table7b.py > /dev/null
$PY analysis/make_table7a.py > /dev/null
if command -v gnuplot > /dev/null; then
  $PY analysis/plot_figure3.py
else
  echo "gnuplot not found: skipping the Figure 3 plot (its data is in results/tables/figure3_data.csv)"
fi
# Section 5: Tables 8-10, Figure 4
$PY analysis/make_generation_tables.py > /dev/null
$PY analysis/make_table8_table9.py > /dev/null
$PY analysis/make_case_readings.py > /dev/null
$PY analysis/plot_figure4.py
# Section 6: Tables 11-13, Figure 5
$PY analysis/make_refinement_tables.py > /dev/null
$PY analysis/plot_figure5.py
# Section 7.1: Table 14
$PY analysis/make_table14.py > /dev/null
echo "All tables and figures regenerated in results/tables/ and results/figures/."
