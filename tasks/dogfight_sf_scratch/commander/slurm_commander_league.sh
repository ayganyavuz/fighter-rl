#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 128
#SBATCH -o league_%x-%j.out
#SBATCH -e league_%x-%j.err
# Exp 31: controlled commander league training on UHEM (TR / DETR / GNN, multi-seed).
#
# Launch all 3 architectures (seed 0) in parallel:
#   for cfg in exp31_league_tr exp31_league_detr exp31_league_gnn; do
#     sbatch -J "${cfg}_s0" -t 16:00:00 --export=ALL,CONFIG=$cfg,SEED=0,REPO=$HOME/fighter-rl-exp31 \
#       $HOME/fighter-rl-exp31/tasks/dogfight_sf_scratch/commander/slurm_commander_league.sh
#   done
#
# Launch 3 seeds per architecture (9 jobs total):
#   for cfg in exp31_league_tr exp31_league_detr exp31_league_gnn; do
#     for s in 0 1 2; do
#       sbatch -J "${cfg}_s${s}" -t 16:00:00 --export=ALL,CONFIG=$cfg,SEED=$s,REPO=$HOME/fighter-rl-exp31 \
#         $HOME/fighter-rl-exp31/tasks/dogfight_sf_scratch/commander/slurm_commander_league.sh
#     done
#   done
set -euo pipefail

source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl}"
export PYTHONPATH=. WANDB_MODE=offline OMP_NUM_THREADS=1

SEED="${SEED:-0}"
RUN_NAME="${RUN_NAME:-${CONFIG}_s${SEED}}"
echo "config=$CONFIG seed=$SEED run=$RUN_NAME commit=$(git log --oneline -1) host=$(hostname) start=$(date)"
python -u -m tasks.dogfight_sf_scratch.commander.train "$CONFIG" \
  --run-name "$RUN_NAME" --seed "$SEED" \
  --num-workers "${NUM_WORKERS:-128}" \
  --learner-threads "${LEARNER_THREADS:-32}" \
  --inference-threads "${INFERENCE_THREADS:-4}"
echo "end=$(date)"
