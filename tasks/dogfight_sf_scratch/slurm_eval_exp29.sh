#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 100
#SBATCH -o eval_exp29_%j.out
#SBATCH -e eval_exp29_%j.err
# Exp 29 final evaluation (TEAM_CHANGES_EXP28.md section 9.11), on starts other than the rollback evaluation's:
#   team: eval_team with the Exp 28 evaluation's config, red teams, episodes and seed (20261026; C1 used 20261213), so
#         T0 and E28 T1 must reproduce eval_results/exp28_team_eval.md (65.5, 67.0); the stage outputs are each stage's
#         rollback_best.pt (T4 accepted nothing: its output is T3's, not evaluated twice);
#   1v1:  the C2 evaluation (team_rollback_eval.run_c2) with seed 20261214 instead of 20261017.
#   export REPO=/ari/users/mgokcay/fighter-rl CONDA_ROOT=$HOME/miniconda3 && cd ~/logs
#   sbatch -A dpotgm -t 08:00:00 $REPO/tasks/dogfight_sf_scratch/slurm_eval_exp29.sh
set -e
source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl}"
export PYTHONPATH=.
echo "commit: $(git log --oneline -1)"
D=tasks/dogfight_sf_scratch
T=$D/train_dir
OUT=$D/eval_results/exp29
mkdir -p $OUT
cmp $T/exp29_team_t4/rollback_best.pt $T/exp29_team_t3/rollback_best.pt && echo "T4 output = T3 output"

python -u -m tasks.dogfight_sf_scratch.eval_team run --config exp28_team_t4 \
  --targets T0=$T/exp24_9f_c1s1_stage1_4_pfsp_switch_rollback_t0/final_policy.pt:zero \
            E28T1=$D/eval_pool/targets/e28_t1_final.pt \
            X29T1=$T/exp29_team_t1/rollback_best.pt \
            X29T2=$T/exp29_team_t2/rollback_best.pt \
            X29T3=$T/exp29_team_t3/rollback_best.pt \
  --reds E25T4=$D/eval_pool/targets/e25_t4_final.pt:team E22=$D/eval_pool/targets/e22_100M.pt:team \
         E24.3@50M=$D/eval_pool/targets/e24_3_s14_50M.pt bots=pursuit \
  --episodes 20 --seed 20261026 --procs 100 --out $OUT/exp29_team_eval.json
python -m tasks.dogfight_sf_scratch.eval_team report --results $OUT/exp29_team_eval.json > $OUT/exp29_team_eval.md
cat $OUT/exp29_team_eval.md

python -u - <<'P'
import json, yaml
from tasks.dogfight_sf_scratch import rollback_eval, team_rollback_eval
rollback_eval.EVAL_SEED = 20261214  # not the rollback evaluation's 20261017
c2 = yaml.safe_load(open("tasks/dogfight_sf_scratch/configs/exp29_team_t4.yaml"))["team_rollback"]["c2"]
T, out = "tasks/dogfight_sf_scratch/train_dir", "tasks/dogfight_sf_scratch/eval_results/exp29/v1"
targets = {"T0": f"{T}/exp24_9f_c1s1_stage1_4_pfsp_switch_rollback_t0/final_policy.pt",
           **{f"X29T{k}": f"{T}/exp29_team_t{k}/rollback_best.pt" for k in (1, 2, 3)}}
res = {}
for tag, path in targets.items():
    score, rates = team_rollback_eval.run_c2(path, c2, out, tag, 100)
    res[tag] = {"score": score, "groups": rates}
    print(f"1v1 {tag}: {score:.1f}", flush=True)
json.dump({"seed": rollback_eval.EVAL_SEED, "results": res}, open(f"{out}/exp29_v1_eval.json", "w"), indent=1)
P
