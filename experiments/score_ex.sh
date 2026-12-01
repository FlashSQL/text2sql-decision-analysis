#!/usr/bin/env bash
# Execution accuracy (EX) of agent runs: writes agent/scores/<run id>/per_item.csv and summary.json.
# Rules: BIRD, same set of rows as the gold SQL; BEAVER, same multiset of rows on MySQL; Spider 2.0-Lite,
# the benchmark's column-containment rule. Spider 2.0-Lite BigQuery predictions are executed only with
# --bigquery (billed to your project); without it they are not scored.
#
#   experiments/score_ex.sh                         every run under agent/runs/
#   experiments/score_ex.sh 4o-bird-default-b10     some runs
#   experiments/score_ex.sh --bigquery 4o-spider2-default-b10
set -euo pipefail
AGENT="$(cd "$(dirname "$0")/../agent" && pwd)"
OPTS=()
RUNS=()
for a in "$@"; do
  case "$a" in
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    --*) OPTS+=("$a") ;;
    *) RUNS+=("$a") ;;
  esac
done
cd "$AGENT"
if [ ${#RUNS[@]} -eq 0 ]; then
  for d in runs/*/; do [ -f "$d/config.json" ] && RUNS+=("$(basename "$d")"); done
fi
for r in ${RUNS[@]+"${RUNS[@]}"}; do
  python3 -B runner/score.py --run-id "$r" --out "scores/$r" ${OPTS[@]+"${OPTS[@]}"}
done
