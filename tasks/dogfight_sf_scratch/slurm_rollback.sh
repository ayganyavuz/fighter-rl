#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 100
#SBATCH -o rollback_%x-%j.out
#SBATCH -e rollback_%x-%j.err
# Exp 24.8: sliced league training with rollbacks (rollback_runner.py, ROLLBACK_DESIGN.md). One job runs the controller: per 5M-step
# slice it starts train.py, evaluates the snapshot on all cores and decides (continue / rollback / forced continuation). The state
# file <train_dir>/<run>/rollback/state.json is written after every step of the loop, so the job can be killed or hit its time
# limit and submitted again with the same arguments: it continues. BUDGET_S (default 28000, a bit under -t 08:00:00) makes it leave
# with exit code 3 before a slice that would not fit; submit it again then.
#   export REPO=$HOME/fighter-rl CONDA_ROOT=$HOME/miniconda3 && mkdir -p ~/logs && cd ~/logs
#   sbatch -J exp24_8 -t 08:00:00 --export=ALL,STAGE=exp24_8_stage1_4_rollback $REPO/tasks/dogfight_sf_scratch/slurm_rollback.sh
# A smoke test first (3 slices; a tiny total_timesteps config is not needed: stop the job after the third "[rollback]" line,
# then submit it again to see it continue): check rollback/log.jsonl and that the second start prints "resume: ... pool members".
source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl-v2}"
export WANDB_MODE=offline
export PYTHONPATH=.
echo "commit: $(git log --oneline -1) stage=$STAGE"
python -u -m tasks.dogfight_sf_scratch.rollback_runner "$STAGE" \
  --run-name "$STAGE" --train-dir tasks/dogfight_sf_scratch/train_dir \
  --num-workers "${NUM_WORKERS:-64}" --learner-threads 32 --inference-threads 4 \
  --seed "${SEED:-0}" --gate-procs "${GATE_PROCS:-16}" --eval-procs "${EVAL_PROCS:-100}" --budget-s "${BUDGET_S:-28000}"
