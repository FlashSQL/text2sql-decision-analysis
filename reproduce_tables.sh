#!/usr/bin/env bash
# Regenerate every table and figure of the paper from the released files.
# No API keys, databases or network. Needs Python 3 with matplotlib; Figure 3 also needs gnuplot.
set -euo pipefail
cd "$(dirname "$0")"

python sec2_benchmark/scripts/make_sec2.py > /dev/null
python sec2_benchmark/scripts/plot_figure2.py
python sec3_setup/scripts/make_sec3.py > /dev/null
python sec4_acquisition/scripts/make_table4_figure3.py > /dev/null
python sec4_acquisition/scripts/make_table5.py > /dev/null
python sec4_acquisition/scripts/make_table6.py > /dev/null
python sec4_acquisition/scripts/make_table7b.py > /dev/null
if [ -f sec4_acquisition/scripts/make_table7a.py ]; then
  python sec4_acquisition/scripts/make_table7a.py > /dev/null
fi
if command -v gnuplot > /dev/null; then
  python sec4_acquisition/scripts/plot_figure3.py
else
  echo "gnuplot not found: skipping the Figure 3 plot (data is in sec4_acquisition/tables/figure3_data.csv)"
fi
python sec5_generation/scripts/make_sec5.py > /dev/null
python sec5_generation/scripts/make_table8_table9.py > /dev/null
python sec5_generation/scripts/make_sec5_case_readings.py > /dev/null
python sec5_generation/scripts/plot_figure4.py
python sec6_refinement/scripts/make_sec6.py > /dev/null
python sec6_refinement/scripts/plot_figure5.py
python sec7_existing/scripts/make_table14.py > /dev/null
echo "All tables and figures regenerated."
