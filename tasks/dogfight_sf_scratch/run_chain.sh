#!/usr/bin/env bash
# Run the v2 scratch chain (TEAM_ENGAGEMENT.md Stage 1.1 -> 1.4) back to back with Sample Factory.
# Each stage warm-starts from the previous stage's <train_dir>/<stage>/final_policy.pt (static
# paths in the YAMLs), so --run-name is the bare config name.
#
#   NUM_WORKERS=64 LEARNER_THREADS=32 tasks/dogfight_sf_scratch/run_chain.sh            # all stages
#   tasks/dogfight_sf_scratch/run_chain.sh stage1_3_league                              # resume from a stage
#
# ASYNC=--async-rl (default --no-async-rl) trades SB3-like on-policy data for throughput.
# NUM_WORKERS must divide num_vec_envs (256) and give an even envs-per-worker count.
set -euo pipefail
cd "$(dirname "$0")/../.."

STAGES=(stage1_1_straight stage1_2_mixed stage1_3_league stage1_4_stage4)
FIRST="${1:-${STAGES[0]}}"
PY="${PY:-.venv-sf/bin/python}"
TRAIN_DIR="${TRAIN_DIR:-tasks/dogfight_sf_scratch/train_dir}"

started=0
for stage in "${STAGES[@]}"; do
  [[ "$stage" == "$FIRST" ]] && started=1
  (( started )) || continue
  echo "=== $stage ($(date))"
  "$PY" -m tasks.dogfight_sf_scratch.train "$stage" \
    --run-name "$stage" --train-dir "$TRAIN_DIR" \
    --num-workers "${NUM_WORKERS:-32}" \
    --learner-threads "${LEARNER_THREADS:-16}" \
    --inference-threads "${INFERENCE_THREADS:-4}" \
    "${ASYNC:---no-async-rl}"
  [[ -f "$TRAIN_DIR/$stage/final_policy.pt" ]] || { echo "no final_policy.pt after $stage" >&2; exit 1; }
done
