#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 120
#SBATCH -o eval_%x-%j.out
#SBATCH -e eval_%x-%j.err
# Exp 24.9: every 5M snapshot of the six arms against Han et al.'s decision tree and AMLB (external_eval.py). No training.
# ~57,000 episodes (Han 39,040 + AMLB 18,300). Finished cells are skipped: submit it again if it hits the time limit.
#   export REPO=$HOME/fighter-rl CONDA_ROOT=$HOME/miniconda3 && mkdir -p ~/logs && cd ~/logs
#   sbatch -J x5_ext -t 06:00:00 --export=ALL $REPO/tasks/dogfight_sf_scratch/slurm_eval_external.sh
source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl}"
export PYTHONPATH=.
W="${WORKERS:-120}"
S=tasks/dogfight_sf_scratch
R=$S/eval_results/x5
mkdir -p $R
echo "commit: $(git log --oneline -1) workers=$W"
python -u -m tasks.dogfight_sf_scratch.external_eval spec --out $R || exit 1
for name in han aml; do
  echo "=== $name ($(date))"
  python -u -m tasks.dogfight_sf_scratch.eval_han run --spec $R/exp24_9_$name.json --out $R/exp24_9_$name.jsonl --workers "$W" || { echo "FAILED: $name"; exit 1; }
  python -u -m tasks.dogfight_sf_scratch.external_eval table --results $R/exp24_9_$name.jsonl --out $R/exp24_9_$name.md || { echo "FAILED: table $name"; exit 1; }
done
echo "done ($(date))"
