#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 100
#SBATCH -o follow_%x-%j.out
#SBATCH -e follow_%x-%j.err
# Waypoint-following PPO (trajs/train_follow.py) on UHEM, as tasks/dogfight_sf_scratch/slurm_stage.sh does the
# dogfight stages. CONFIG (default trajs/configs/follow_v1.yaml) and RUN_NAME (default the config's stem):
#   sbatch -J follow_v1 -t 02:00:00 --export=ALL,CONFIG=trajs/configs/follow_v1.yaml trajs/slurm_follow.sh
# NUM_WORKERS (default 64) must divide num_vec_envs (256) into an even count per worker: 64 or 128.
source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl-v2}"
export PYTHONPATH=.
CONFIG="${CONFIG:-trajs/configs/follow_v1.yaml}"
RUN_NAME="${RUN_NAME:-$(basename "$CONFIG" .yaml)}"
echo "commit: $(git log --oneline -1) config=$CONFIG run=$RUN_NAME"
python -u -m trajs.train_follow "$CONFIG" --run-name "$RUN_NAME" --train-dir trajs/train_dir \
  --num-workers "${NUM_WORKERS:-64}" --no-async-rl --learner-threads 32 --inference-threads 4
