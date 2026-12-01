#!/usr/bin/env bash
# Section 4 acquisition conditions, budget of 10 tool calls (Tables 5-7):
#   tool-first    at least 2 PROBE, DESCRIBE or ASK calls before a candidate or answer
#   lookup-first  the same with PROBE and DESCRIBE calls
#   ask-first     the same with ASK calls
#   self-check    tool-first, and the agent first lists its own open points
#   target-list   tool-first, and the decisions to check (data/target_lists.json) are shown
#
#   experiments/run_conditions.sh                                 all five conditions, 4 models x 3 benchmarks
#   experiments/run_conditions.sh --conditions "ask-first self-check"
source "$(dirname "$0")/lib.sh"
CONDITIONS="tool-first lookup-first ask-first self-check target-list"
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --conditions) CONDITIONS="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
parse_args ${ARGS[@]+"${ARGS[@]}"}
for c in $CONDITIONS; do run_agent "$c" 10; done
