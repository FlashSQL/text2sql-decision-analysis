#!/usr/bin/env bash
# Section 6 refinement (Tables 11-13, Figure 5). Starts from the initial query Q0 of the Default runs with
# budget 10 (run experiments/run_default.sh first, with the same --models, --datasets and --dry-run):
#   1. EX of the Default runs (agent/scores/q0-<name>/)
#   2. Q0 checkpoints (agent/refinement/checkpoints-<name>.jsonl)
#   3. one refinement pass per Q0 and condition: Basic (arm S), Type-guided (TG), Targeted (ED),
#      Informed (EDT), Clarification (EDQ); at most 10 model calls and 2 database actions each
#   4. EX of the refined queries (ex_scores.jsonl next to rows.jsonl in agent/refinement/runs/<name>/;
#      <name> is conditions, or text-submission)
# --text-submission runs the Section 6.3 variant instead: Informed (EDT) where the model must submit the
# full SQL text rather than select Q0 by its identifier (GPT-4o in the paper).
#
# Without --dry-run the model calls are real: export REFINEMENT_ALLOW_LIVE=1 and pass --cost-cap-usd N
# (the cap uses the placeholder prices in agent/refinement/settings.py; check current provider prices).
# Spider 2.0-Lite BigQuery checkpoints are skipped (see agent/README.md for the BigQuery options).
#
#   experiments/run_refinement.sh --dry-run
#   REFINEMENT_ALLOW_LIVE=1 experiments/run_refinement.sh --models 4o --datasets bird --cost-cap-usd 20
source "$(dirname "$0")/lib.sh"
ARMS="S,TG,ED,EDT,EDQ"
NAME="conditions"
FLAGS=(--no-e-sentence --no-checklist)
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --text-submission) ARMS="EDT"; NAME="text-submission"; FLAGS+=(--no-q0-id-answer); shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
parse_args ${ARGS[@]+"${ARGS[@]}"}
cd "$AGENT"

RUN_IDS=()
for m in $MODELS; do
  for ds in $DATASETS; do
    rid="$m-$ds-default-b10$SUFFIX"
    [ -f "runs/$rid/config.json" ] || { echo "missing Default run $rid: run experiments/run_default.sh first" >&2; exit 1; }
    RUN_IDS+=(--run-id "$rid")
  done
done
MYSQL=()
case " $DATASETS " in *" beaver "*) MYSQL=(--mysql) ;; esac
LIVE=()
if [ -z "$DRY" ]; then
  [ "${REFINEMENT_ALLOW_LIVE:-}" = 1 ] || { echo "live run: export REFINEMENT_ALLOW_LIVE=1 (or use --dry-run)" >&2; exit 1; }
  LIVE=(--live)
fi

$PY runner/score.py "${RUN_IDS[@]}" --out "scores/q0-$NAME$SUFFIX"
$PY refinement/extract_checkpoints.py "${RUN_IDS[@]}" --scores "scores/q0-$NAME$SUFFIX/per_item.csv" \
  --out "refinement/checkpoints-$NAME$SUFFIX.jsonl"
OUT="refinement/runs/$NAME$SUFFIX"
$PY refinement/run.py --checkpoints "refinement/checkpoints-$NAME$SUFFIX.jsonl" --arms "$ARMS" "${FLAGS[@]}" \
  ${MYSQL[@]+--mysql live} ${LIVE[@]+"${LIVE[@]}"} --out "$OUT" ${EXTRA[@]+"${EXTRA[@]}"}
$PY refinement/score.py --rows "$OUT/rows.jsonl" ${MYSQL[@]+"${MYSQL[@]}"}
