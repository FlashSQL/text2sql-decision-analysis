#!/usr/bin/env bash
# Section 4 Default condition: Standard input, no forced first step, budget of 10 tool calls.
# The same runs are the Standard condition of Section 5 and give the initial queries Q0 of Section 6.
# Feeds Tables 4-6, 8-10 and 14 and Figures 3 and 4 (budget 10), and Figure 3 (budgets 5 and 20).
#
#   experiments/run_default.sh                      4 models x 3 benchmarks, budget 10
#   experiments/run_default.sh --budgets "5 10 20"  the three budgets of Figure 3
#   experiments/run_default.sh --models 4o --datasets bird --items "bird:0 bird:1" --dry-run
source "$(dirname "$0")/lib.sh"
BUDGETS="10"
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --budgets) BUDGETS="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
parse_args ${ARGS[@]+"${ARGS[@]}"}
for b in $BUDGETS; do run_agent default "$b"; done
