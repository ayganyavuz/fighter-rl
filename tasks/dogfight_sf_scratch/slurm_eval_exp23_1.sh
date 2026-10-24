#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 120
#SBATCH -o eval_%x-%j.out
#SBATCH -e eval_%x-%j.err
# Exp 23.1 evaluation: the Exp 23 grid protocol (Han tree with the opponent lock off, 300 s with the 180 s outcome recorded,
# noise levels clean / 1/2 / 1x / 2x; the lock-on 180 s bridge; the han_code subset; the six scripted bots) for the E22
# line: the clean base E22@100, the Exp 23 noise snapshots (E22-N@50, @100) and the Exp 23.1 gate + timeout-penalty run
# (E22-G@30, @50, @100). The seeds are the Exp 23 ones, so the base and E22-N rows must reproduce the Exp 23 numbers.
# Every step resumes where it stopped (finished cells are skipped).
#   export REPO=$HOME/fighter-rl CONDA_ROOT=$HOME/miniconda3 && mkdir -p ~/logs && cd ~/logs
#   sbatch -J exp23_1_eval -t 02:00:00 --export=ALL $REPO/tasks/dogfight_sf_scratch/slurm_eval_exp23_1.sh
source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl}"
export PYTHONPATH=.
W="${WORKERS:-120}"
S=tasks/dogfight_sf_scratch
R=$S/eval_results
T=$S/eval_pool/targets
N=$S/train_dir
echo "commit: $(git log --oneline -1) workers=$W"

for spec in exp23_1_han_v2_noise exp23_1_han_v2_lockon_180 exp23_1_han_code_noise; do
  echo "=== han: $spec ($(date))"
  python -u -m tasks.dogfight_sf_scratch.eval_han run --spec $S/eval_specs/$spec.json \
    --out $R/han/$spec.jsonl --workers "$W" || echo "FAILED: $spec"
done

echo "=== scripted bots ($(date))"
python -u -m tasks.dogfight_sf_scratch.eval_matchups --config exp21_stage1_4_stage4 \
  --targets E22@100=$T/e22_100M.pt \
  E22-N@50=$N/exp23_stage5_e22/opponent_pool/snap_000050331648.pt \
  E22-N@100=$N/exp23_stage5_e22/final_policy.pt \
  E22-G@30=$N/exp23_1_stage5_e22_gate/opponent_pool/snap_000030408704.pt \
  E22-G@50=$N/exp23_1_stage5_e22_gate/opponent_pool/snap_000050331648.pt \
  E22-G@100=$N/exp23_1_stage5_e22_gate/final_policy.pt \
  --bots --episodes 25 --procs "$W" --seed 20261017 --paired \
  --noise-levels clean eval_half eval_train eval_x2 \
  --opp-lock-deg 0 --collision-radius-ft 50 --episode-time-s 300 --snapshot-s 180 \
  --out $R/exp23_1_bots_noise.json || echo "FAILED: bots"
echo "done ($(date))"
