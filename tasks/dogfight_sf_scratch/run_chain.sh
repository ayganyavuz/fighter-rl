#!/usr/bin/env bash
# Run the v2 scratch chain (TEAM_ENGAGEMENT.md Stage 1.1 -> 1.2 -> 1.4; 1.3 is skipped) back to back with Sample Factory.
# Each stage warm-starts from the previous stage's <train_dir>/<stage>/final_policy.pt (static
# paths in the YAMLs), so --run-name is the bare config name.
#
#   NUM_WORKERS=64 LEARNER_THREADS=32 tasks/dogfight_sf_scratch/run_chain.sh            # all stages
#   tasks/dogfight_sf_scratch/run_chain.sh stage1_3_league                              # resume from a stage
#
# ASYNC=--async-rl (default --no-async-rl) trades SB3-like on-policy data for throughput.
# WANDB=1 logs training curves + the scripted-bot evaluations (every EVAL_EVERY env steps, default
# 50M, plus one at the end of each stage) to Weights & Biases; needs `wandb login`. EVAL_PROCS /
# EVAL_EPISODES set the evaluation's CPU use and size (episodes per bot x initial-condition cell).
# NUM_WORKERS must divide num_vec_envs (256) and give an even envs-per-worker count.
set -euo pipefail
cd "$(dirname "$0")/../.."

STAGES=(stage1_1_straight stage1_2_mixed stage1_4_stage4)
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
    --eval-every-steps "${EVAL_EVERY:-50000000}" \
    --eval-episodes "${EVAL_EPISODES:-10}" \
    --eval-procs "${EVAL_PROCS:-8}" \
    $([[ "${WANDB:-0}" == "1" ]] && echo --wandb || echo --no-wandb) \
    "${ASYNC:---no-async-rl}"
  [[ -f "$TRAIN_DIR/$stage/final_policy.pt" ]] || { echo "no final_policy.pt after $stage" >&2; exit 1; }
done
