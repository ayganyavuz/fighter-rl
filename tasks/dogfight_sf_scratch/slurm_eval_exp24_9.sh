#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 120
#SBATCH -o eval_%x-%j.out
#SBATCH -e eval_%x-%j.err
# Final evaluation of one Exp 24.9 arm: every snapshot and the final (and rollback_best of 24.9e) against E22@100 (the judge, never
# used for a decision), the finals of 24.4b, 24.7 and 24.8.3, the Stage 1.2 final and the two pursuit bots; all four start sets,
# 50 paired episodes each, the Exp 23 seed, 50 ft collisions, twice: on the fixed starts of the earlier experiments (_old, their
# rules) and on the randomised starts of Exp 24.9 (_wide). ~62,000 episodes per arm, about 25 minutes on 120 cores.
# 24.9e: E24.4b and E24.7 are also in its rollback score, so read its verdict from the E22@100 and E24.8.3 columns.
#   export REPO=$HOME/fighter-rl CONDA_ROOT=$HOME/miniconda3 && mkdir -p ~/logs && cd ~/logs
#   RUN="A:exp24_9a_stage1_4_plain" sbatch -J x4_9a -t 02:00:00 --export=ALL $REPO/tasks/dogfight_sf_scratch/slurm_eval_exp24_9.sh
source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl}"
export PYTHONPATH=.
W="${WORKERS:-120}"
[ -n "$RUN" ] || { echo "set RUN=TAG:run_dir_name"; exit 1; }
tag=${RUN%%:*}
S=tasks/dogfight_sf_scratch
N=$S/train_dir
dir=$N/${RUN#*:}
R=$S/eval_results/x4
mkdir -p $R
echo "commit: $(git log --oneline -1) workers=$W run=$RUN"

OPPONENTS=("S1.2-start=$N/exp24_3_stage1_2_mixed/final_policy.pt" "E22@100=$S/eval_pool/targets/e22_100M.pt"
  "E24.4b-final=$N/exp24_4b_stage1_4_switch/final_policy.pt" "E24.7-final=$N/exp24_7_stage1_4_anchored/final_policy.pt"
  "E24.8.3-final=$N/exp24_8_3_stage1_4_rollback_holdout/final_policy.pt")
MISSING=0
for f in "${OPPONENTS[@]#*=}" $dir/final_policy.pt; do
  [ -f "$f" ] || { echo "MISSING: $f"; MISSING=1; }
done
[ "$MISSING" -eq 0 ] || exit 1

TARGETS=()
for f in $(ls $dir/opponent_pool/snap_*.pt | sort); do
  step=$(basename $f .pt)
  step=$((10#${step#snap_}))
  [ "$step" -eq 0 ] && continue
  TARGETS+=("${tag}@$((step / 1000000))M=$f")
done
TARGETS+=("${tag}@final=$dir/final_policy.pt")
if [ -f "$dir/rollback_best.pt" ]; then TARGETS+=("${tag}@best=$dir/rollback_best.pt"); fi
echo "${#TARGETS[@]} targets, ${#OPPONENTS[@]} RL opponents + the two pursuit bots"

for set in old:exp24_3_stage1_4_stage4 wide:exp24_9_eval_wide; do
  out=$R/exp24_9_${tag}_${set%%:*}
  python -u -m tasks.dogfight_sf_scratch.eval_matchups --config ${set#*:} \
    --targets "${TARGETS[@]}" \
    --opponents "${OPPONENTS[@]}" \
    --only-bots pure_pursuit lead_pursuit --no-self \
    --episodes 50 --procs "$W" --seed 20261017 --paired --collision-radius-ft 50 \
    --out $out.json || { echo "FAILED: $out"; exit 1; }
  python -m tasks.dogfight_sf_scratch.eval_ckpt_select $out.json $out.md
done
echo "done ($(date))"
