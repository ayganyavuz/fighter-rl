#!/bin/bash
#SBATCH -p cpu2dq
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 120
#SBATCH -o eval_cmd_%x-%j.out
#SBATCH -e eval_cmd_%x-%j.err
# Quick UHEM comparison of Exp 26 / Exp 27 commanders & classical baselines (Rule-*, Hungarian):
#   1) vs-fixed: paired evaluation against team-aware red teams (T4, T3, E22@100M) across 12 NvM scenarios
#   2) h2h: side-swapped Commander-vs-Commander round-robin where BOTH sides fly identical frozen T4 pilots
#   3) ood (optional, RUN_OOD=1): zero-shot scaling on 12v12 and 15v15
#
# Usage on UHEM:
#   export REPO=$HOME/fighter-rl CONDA_ROOT=$HOME/miniforge3
#   sbatch -J cmd_cmp -t 01:30:00 --export=ALL $REPO/tasks/dogfight_sf_scratch/commander/slurm_eval_commander.sh
set -euo pipefail

source "${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate fighter-rl-sf
cd "${REPO:-$HOME/fighter-rl}"
export PYTHONPATH=. OMP_NUM_THREADS=1

W="${WORKERS:-120}"
EPS_FIXED="${EPS_FIXED:-10}"
EPS_H2H="${EPS_H2H:-6}"
OUT_DIR="${OUT_DIR:-tasks/dogfight_sf_scratch/eval_results/commander}"
mkdir -p "$OUT_DIR"

CD="tasks/dogfight_sf_scratch/commander/train_dir"
TG="tasks/dogfight_sf_scratch/eval_pool/targets"

E29T3="${E29T3:-$TG/e29_t3_best.pt}"  # the pilot of both sides
T4="${T4:-$TG/e25_t4_final.pt}"
T3="${T3:-$TG/e25_t3_final.pt}"
E22="${E22:-$TG/e22_100M.pt}"
NEW="${NEW:-$CD/exp32_league_detr_s0}"
mapfile -t MILESTONES < <(ls "$NEW"/commander_snapshots/milestone_*.pt 2>/dev/null)  # 10M, 20M

echo "host=$(hostname) commit=$(git log --oneline -1) workers=$W start=$(date)"

COMMANDERS=(
  "rule_mixed=baseline:rule_mixed"
  "rule_nearest=baseline:rule_nearest"
  "rule_threat=baseline:rule_threat"
  "hungarian=baseline:hungarian"
)
H2H_COMMANDERS=(
  "rule_mixed=baseline:rule_mixed"
  "rule_nearest=baseline:rule_nearest"
  "hungarian=baseline:hungarian"
)

add_if_exists() {
  local label="$1" path="$2" flags="${3:-}" add_h2h="${4:-0}"
  if [ -f "$path" ]; then
    local spec="${label}=${path}${flags}"
    COMMANDERS+=("$spec")
    if [ "$add_h2h" -eq 1 ]; then
      H2H_COMMANDERS+=("$spec")
    fi
  else
    echo "WARN: missing checkpoint for $label: $path (skipping)"
  fi
}

add_if_exists "new_10M"       "${MILESTONES[0]:-$NEW/10M}"                  ""       1
add_if_exists "new_20M"       "${MILESTONES[1]:-$NEW/20M}"                  ""       1
add_if_exists "new_20M_nonav" "${MILESTONES[1]:-$NEW/20M}"                  ":nonav" 0
add_if_exists "new_best"      "$NEW/best_training.pt"                       ""       1
add_if_exists "e31_detr"      "$CD/exp31_league_detr_s0/commander_final.pt" ""       1
add_if_exists "e31_tr"        "$CD/exp31_league_tr_s0/commander_final.pt"   ""       1
add_if_exists "e31_gnn"       "$CD/exp31_league_gnn_s0/commander_final.pt"  ""       1
add_if_exists "e27_detr"      "$CD/exp27_detr_nav/commander_final.pt"       ""       1

REDS=()
if [ -f "$E29T3" ]; then REDS+=("E29T3=${E29T3}:team"); fi
if [ -f "$T4" ];  then REDS+=("T4=${T4}:team"); fi
if [ -f "$T3" ];  then REDS+=("T3=${T3}:team"); fi
if [ -f "$E22" ]; then REDS+=("E22=${E22}:team"); fi
[ "${#REDS[@]}" -gt 0 ] || { echo "ERROR: no red team checkpoints found under $TG"; exit 1; }

echo "=== 1. vs-fixed (${#COMMANDERS[@]} commanders vs ${#REDS[@]} reds) ==="
SCEN_FIXED_ARGS=()
if [ -n "${SCENARIOS_FIXED:-}" ]; then
  read -r -a _sf <<< "$SCENARIOS_FIXED"
  SCEN_FIXED_ARGS=(--scenarios "${_sf[@]}")
fi
python -u -m tasks.dogfight_sf_scratch.commander.eval_commander vs-fixed \
  --blue-policy "$E29T3" \
  --commanders "${COMMANDERS[@]}" \
  --reds "${REDS[@]}" \
  "${SCEN_FIXED_ARGS[@]}" \
  --episodes "$EPS_FIXED" --procs "$W" \
  --out "$OUT_DIR/cmd_vs_fixed.json" --md "$OUT_DIR/cmd_vs_fixed.md"

echo "=== 2. Head-to-Head Round-Robin (${#H2H_COMMANDERS[@]} commanders, identical T4 pilots) ==="
SCEN_H2H_ARGS=()
if [ -n "${SCENARIOS_H2H:-}" ]; then
  read -r -a _sh <<< "$SCENARIOS_H2H"
  SCEN_H2H_ARGS=(--scenarios "${_sh[@]}")
fi
python -u -m tasks.dogfight_sf_scratch.commander.eval_commander h2h \
  --blue-policy "$E29T3" \
  --commanders "${H2H_COMMANDERS[@]}" \
  "${SCEN_H2H_ARGS[@]}" \
  --episodes "$EPS_H2H" --procs "$W" \
  --out "$OUT_DIR/cmd_h2h.json" --md "$OUT_DIR/cmd_h2h.md"

if [ "${RUN_OOD:-0}" -eq 1 ]; then
  echo "=== 3. Zero-Shot OOD Fleet Scaling (12v12, 15v15, 8v12) ==="
  python -u -m tasks.dogfight_sf_scratch.commander.eval_commander vs-fixed \
    --blue-policy "$E29T3" \
    --commanders "${H2H_COMMANDERS[@]}" \
    --reds "T4=${T4}:team" \
    --scenarios 12v12 15v15 8v12 \
    --episodes 6 --procs "$W" \
    --out "$OUT_DIR/cmd_ood.json" --md "$OUT_DIR/cmd_ood.md"
fi

echo "done ($(date))"
