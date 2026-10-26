#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 120
#SBATCH -o eval_%x-%j.out
#SBATCH -e eval_%x-%j.err
# Exp 23.2 evaluation: the Exp 23 / 23.1 grid protocol (Han tree with the opponent lock off, 300 s with the 180 s outcome
# recorded, noise levels clean / 1/2 / 1x / 2x; the lock-on 180 s bridge; the han_code subset; the six scripted bots) for the
# Exp 23.2 run (weighted opponent sampling, no admission bars, pursuit bots): its 30M / 50M / 60M snapshots and the final.
# Same seeds as Exp 23 / 23.1, so the rows of those runs (eval_results/han/exp23*_*.jsonl, exp23*_bots_noise.json) compare directly.
# Every step resumes where it stopped (finished cells are skipped).
#   export REPO=$HOME/fighter-rl CONDA_ROOT=$HOME/miniconda3 && mkdir -p ~/logs && cd ~/logs
#   sbatch -J exp23_2_eval -t 02:00:00 --export=ALL $REPO/tasks/dogfight_sf_scratch/slurm_eval_exp23_2.sh
source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl}"
export PYTHONPATH=.
W="${WORKERS:-120}"
S=tasks/dogfight_sf_scratch
R=$S/eval_results
N=$S/train_dir
echo "commit: $(git log --oneline -1) workers=$W"

for spec in exp23_2_han_v2_noise exp23_2_han_v2_lockon_180 exp23_2_han_code_noise; do
  echo "=== han: $spec ($(date))"
  python -u -m tasks.dogfight_sf_scratch.eval_han run --spec $S/eval_specs/$spec.json \
    --out $R/han/$spec.jsonl --workers "$W" || echo "FAILED: $spec"
done

echo "=== scripted bots ($(date))"
python -u -m tasks.dogfight_sf_scratch.eval_matchups --config exp21_stage1_4_stage4 \
  --targets E22-W@30=$N/exp23_2_stage5_e22_weighted/opponent_pool/snap_000030408704.pt \
  E22-W@50=$N/exp23_2_stage5_e22_weighted/opponent_pool/snap_000050331648.pt \
  E22-W@60=$N/exp23_2_stage5_e22_weighted/opponent_pool/snap_000060293120.pt \
  E22-W@100=$N/exp23_2_stage5_e22_weighted/final_policy.pt \
  --bots --episodes 25 --procs "$W" --seed 20261017 --paired \
  --noise-levels clean eval_half eval_train eval_x2 \
  --opp-lock-deg 0 --collision-radius-ft 50 --episode-time-s 300 --snapshot-s 180 \
  --out $R/exp23_2_bots_noise.json || echo "FAILED: bots"
echo "done ($(date))"
