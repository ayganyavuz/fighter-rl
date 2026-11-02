#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 120
#SBATCH -o eval_%x-%j.out
#SBATCH -e eval_%x-%j.err
# Checkpoint selection (Eval X3 protocol of Exp 24.3) for the league runs of Exp 24.4 / 24.5: every snapshot and the final of each run,
# the Stage 1.2 final they all start from and the Exp 24.3 Stage 1.4 @50M and final as references, against the Stage 1.2 final,
# E22@100, E24.2 and the two pursuit bots; the area rule of exp24_3_stage1_4_stage4 (same evaluation rules as the training configs),
# 50 ft collisions, 25 paired episodes per (opponent, start set), the Exp 23 seed, deterministic policies. Per target and opponent
# 100 episodes: ~30,000 episodes for 63 targets x 5 opponents with everything in place; without E24.2 and the Exp 24.3 references
# (skipped, loudly, when not in eval_pool/targets) 61 targets x 4 opponents = ~24,000.
# The runs are RUNS="TAG:run_dir_name TAG:run_dir_name ..." (default the three Exp 24.4 runs), the result is named OUT_NAME (default
# exp24_4_ckpt_select); with the same seed the tables of different calls are comparable (eval_ckpt_select.py merges them).
# Needs on the cluster: train_dir/<run>/ (opponent_pool/, final_policy.pt) for every run, train_dir/exp24_3_stage1_2_mixed/final_policy.pt
# and eval_pool/targets/e22_100M.pt; optional: eval_pool/targets/{e24_2_s14_final,e24_3_s14_50M,e24_3_s14_final}.pt.
#   export REPO=$HOME/fighter-rl CONDA_ROOT=$HOME/miniconda3 && mkdir -p ~/logs && cd ~/logs
#   sbatch -J exp24_4_ckpt -t 01:30:00 --export=ALL $REPO/tasks/dogfight_sf_scratch/slurm_eval_exp24_4.sh
#   RUNS="A5:exp24_5a_stage1_4_pfsp_sharp B5:exp24_5b_stage1_4_switch_strong" OUT_NAME=exp24_5_ckpt_select \
#     sbatch -J exp24_5_ckpt -t 01:30:00 --export=ALL $REPO/tasks/dogfight_sf_scratch/slurm_eval_exp24_4.sh
source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl}"
export PYTHONPATH=.
W="${WORKERS:-120}"
RUNS="${RUNS:-A:exp24_4a_stage1_4_pfsp B:exp24_4b_stage1_4_switch C:exp24_4c_stage1_4_pfsp_switch}"
OUT_NAME="${OUT_NAME:-exp24_4_ckpt_select}"
S=tasks/dogfight_sf_scratch
R=$S/eval_results
N=$S/train_dir
T=$S/eval_pool/targets
echo "commit: $(git log --oneline -1) workers=$W runs=$RUNS out=$OUT_NAME"
mkdir -p $R/x3

# the files the evaluation cannot do without must be there before the episodes are started (a missing opponent otherwise fails
# every cell): the Stage 1.2 final, E22@100 and the finals of the runs. E24.2 (opponent) and the two Exp 24.3 references (targets) are
# used when they are in eval_pool/targets and skipped, loudly, when not.
S12=$N/exp24_3_stage1_2_mixed/final_policy.pt
MISSING=0
CHECK="$S12 $T/e22_100M.pt"
for run in $RUNS; do CHECK="$CHECK $N/${run#*:}/final_policy.pt"; done
for f in $CHECK; do
  [ -f "$f" ] || { echo "MISSING: $f"; MISSING=1; }
done
[ "$MISSING" -eq 0 ] || exit 1
OPPONENTS=("S1.2-start=$S12" "E22@100=$T/e22_100M.pt")
if [ -f "$T/e24_2_s14_final.pt" ]; then OPPONENTS+=("E24.2=$T/e24_2_s14_final.pt"); else echo "SKIPPED (not found): E24.2 as an opponent"; fi

# targets: TAG@5M ... TAG@final for every run; the step-0 snapshot is the Stage 1.2 final all runs start from (not a target)
TARGETS=()
for run in $RUNS; do
  tag=${run%%:*}
  dir=$N/${run#*:}
  for f in $(ls $dir/opponent_pool/snap_*.pt | sort); do
    step=$(basename $f .pt)
    step=$((10#${step#snap_}))
    [ "$step" -eq 0 ] && continue
    TARGETS+=("${tag}@$((step / 1000000))M=$f")
  done
  TARGETS+=("${tag}@final=$dir/final_policy.pt")
done
TARGETS+=("S1.2-start=$S12")
for ref in "E24.3@50M=e24_3_s14_50M.pt" "E24.3-final=e24_3_s14_final.pt"; do
  if [ -f "$T/${ref#*=}" ]; then TARGETS+=("${ref%%=*}=$T/${ref#*=}"); else echo "SKIPPED (not found): reference ${ref%%=*}"; fi
done
echo "${#TARGETS[@]} targets, ${#OPPONENTS[@]} RL opponents (${OPPONENTS[*]%%=*}) + the two pursuit bots"

python -u -m tasks.dogfight_sf_scratch.eval_matchups --config exp24_3_stage1_4_stage4 \
  --targets "${TARGETS[@]}" \
  --opponents "${OPPONENTS[@]}" \
  --only-bots pure_pursuit lead_pursuit --no-self \
  --episodes 25 --procs "$W" --seed 20261017 --paired --collision-radius-ft 50 \
  --out $R/x3/$OUT_NAME.json || { echo "FAILED: ckpt select"; exit 1; }

python -m tasks.dogfight_sf_scratch.eval_ckpt_select $R/x3/$OUT_NAME.json $R/x3/$OUT_NAME.md
echo "done ($(date))"
