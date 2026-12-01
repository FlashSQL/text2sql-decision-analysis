# Shared option handling for the experiment scripts (sourced, not run).
#
# Options of every run script:
#   --models "4o gpt55 sonnet5 deepseek4"   models: 4o, gpt55, sonnet5, deepseek4 (default: all four)
#   --datasets "bird beaver spider2"        benchmarks to run (default: all three)
#   --items "bird:0 beaver:1"               only these questions (default: the whole analysis set)
#   --dry-run                               scripted mock model and simulated user, no API call
# Any other option is passed on to the agent runner (for example --backends sqlite or --workers 4).
#
# Run ids are <model key>-<dataset>-<condition>-b<budget>, with the suffix -dry for dry runs.
# Traces are written to agent/runs/<run id>/ and EX scores to agent/scores/<run id>/.

set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AGENT="$REPO/agent"
PY="python3 -B"

model_id() {
  case "$1" in
    4o) echo gpt-4o-2024-08-06 ;;
    gpt55) echo gpt-5.5-2026-04-23 ;;
    sonnet5) echo claude-sonnet-5 ;;
    deepseek4) echo deepseek-v4-pro ;;
    *) echo "unknown model key: $1 (use 4o, gpt55, sonnet5 or deepseek4)" >&2; return 1 ;;
  esac
}

MODELS="4o gpt55 sonnet5 deepseek4"
DATASETS="bird beaver spider2"
ITEMS=""
DRY=""
SUFFIX=""
EXTRA=()

# Print the header comment of the calling script and of this file.
usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
  echo
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"
}

parse_args() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --models) MODELS="$2"; shift 2 ;;
      --datasets) DATASETS="$2"; shift 2 ;;
      --items) ITEMS="$2"; shift 2 ;;
      --dry-run) DRY="--dry-run"; SUFFIX="-dry"; shift ;;
      -h|--help) usage; exit 0 ;;
      *) EXTRA+=("$1"); shift ;;
    esac
  done
}

# Question selection for one dataset: --items restricted to that dataset, or --all.
selection() {
  local ds="$1" sel="" i
  if [ -z "$ITEMS" ]; then echo "--all"; return; fi
  for i in $ITEMS; do
    case "$i" in "$ds":*) sel="$sel $i" ;; esac
  done
  [ -n "$sel" ] && echo "--items$sel"
  return 0
}

# run_agent <condition> <budget>: one run per model x dataset.
run_agent() {
  local cond="$1" budget="$2" m ds sel rid
  for m in $MODELS; do
    for ds in $DATASETS; do
      sel="$(selection "$ds")"
      [ -z "$sel" ] && continue
      rid="$m-$ds-$cond-b$budget$SUFFIX"
      echo "== $rid"
      # shellcheck disable=SC2086
      (cd "$AGENT" && $PY runner/run.py --dataset "$ds" --condition "$cond" --model "$(model_id "$m")" \
        --budget "$budget" --run-id "$rid" $sel $DRY ${EXTRA[@]+"${EXTRA[@]}"})
    done
  done
}
