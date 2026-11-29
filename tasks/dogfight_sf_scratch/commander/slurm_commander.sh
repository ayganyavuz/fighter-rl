#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 128
#SBATCH -o commander_%x-%j.out
#SBATCH -e commander_%x-%j.err
# Exp 26: one commander training run on UHEM. CONFIG = a commander/configs/<name>.yaml name.
#   sbatch -J exp26_transformer -t 16:00:00 --export=ALL,CONFIG=exp26_transformer,REPO=$HOME/fighter-rl-exp26 \
#       tasks/dogfight_sf_scratch/commander/slurm_commander.sh
source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl-exp26}"
export PYTHONPATH=. WANDB_MODE=offline OMP_NUM_THREADS=1
echo "config=$CONFIG host=$(hostname) start=$(date)"
python -u -m tasks.dogfight_sf_scratch.commander.train "$CONFIG" --run-name "$CONFIG" \
  --num-workers "${NUM_WORKERS:-128}" --learner-threads "${LEARNER_THREADS:-32}" --inference-threads 4
echo "end=$(date)"
