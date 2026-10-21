#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 100
#SBATCH -o chain_%x-%j.out
#SBATCH -e chain_%x-%j.err
# One stage of the v2 scratch chain on UHEM (cpu2dq). The run dir is the bare stage name, so the
# next stage's init_from_checkpoint (<train_dir>/<stage>/final_policy.pt) is static. Submit the
# chain with dependencies (time limits are per stage):
#   j1=$(sbatch --parsable -J stage1_1_straight -t 03:30:00 --export=ALL,STAGE=stage1_1_straight slurm_stage.sh)
#   j2=$(sbatch --parsable -J stage1_2_mixed -t 03:30:00 --dependency=afterok:$j1 --export=ALL,STAGE=stage1_2_mixed slurm_stage.sh)
#   sbatch -J stage1_4_stage4 -t 06:00:00 --dependency=afterok:$j2 --export=ALL,STAGE=stage1_4_stage4 slurm_stage.sh
# NUM_WORKERS (default 64) must divide num_vec_envs (256) into an even count per worker: 64 or 128.
# wandb runs offline (no login on the cluster): `wandb sync <run_dir>/wandb/offline-run-*` later.
source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl-v2}"
export WANDB_MODE=offline
export PYTHONPATH=.
echo "commit: $(git log --oneline -1) stage=$STAGE"
python -u -m tasks.dogfight_sf_scratch.train "$STAGE" \
  --run-name "$STAGE" --train-dir tasks/dogfight_sf_scratch/train_dir \
  --num-workers "${NUM_WORKERS:-64}" --no-async-rl --learner-threads 32 --inference-threads 4 \
  --wandb --eval-procs 16
