#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 100
#SBATCH -o team_rollback_%x-%j.out
#SBATCH -e team_rollback_%x-%j.err
# Exp 29: the team curriculum with rollbacks (team_rollback_runner.py, TEAM_CHANGES_EXP28.md section 9). One job runs all four
# stages; state in <train_dir>/$CURRICULUM/state.json, so a killed job continues when submitted again. Exit code 3: the next
# slice did not fit BUDGET_S, submit again.
#   export REPO=/ari/users/mgokcay/fighter-rl CONDA_ROOT=$HOME/miniconda3 && cd ~/logs
#   sbatch -A dpotgm -J exp29_team -t 08:00:00 $REPO/tasks/dogfight_sf_scratch/slurm_team_rollback.sh
# Exp 30 (TEAM_CHANGES_EXP28.md section 10; three stages, two start sets):
#   sbatch -A dpotgm -J exp30_team -t 12:00:00 --export=ALL,CURRICULUM=exp30_team,STAGES="exp30_team_t1 exp30_team_t2 exp30_team_t3",BUDGET_S=42000 \
#     $REPO/tasks/dogfight_sf_scratch/slurm_team_rollback.sh
source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl}"
export WANDB_MODE=offline
export PYTHONPATH=.
STAGES="${STAGES:-exp29_team_t1 exp29_team_t2 exp29_team_t3 exp29_team_t4}"
echo "commit: $(git log --oneline -1) curriculum=${CURRICULUM:-exp29_team} stages=$STAGES"
python -u -m tasks.dogfight_sf_scratch.team_rollback_runner $STAGES \
  --curriculum "${CURRICULUM:-exp29_team}" --train-dir tasks/dogfight_sf_scratch/train_dir \
  --num-workers "${NUM_WORKERS:-64}" --learner-threads 32 --inference-threads 4 \
  --seed "${SEED:-0}" --gate-procs "${GATE_PROCS:-16}" --eval-procs "${EVAL_PROCS:-100}" --budget-s "${BUDGET_S:-28000}"
