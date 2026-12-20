#!/usr/bin/env bash
# Exp 33 on one Linux (or WSL2) machine, without Slurm. From anywhere, with the training environment active:
#   bash tasks/dogfight_sf_scratch/run_exp33.sh check    packages, model files, the settings for this machine
#   bash tasks/dogfight_sf_scratch/run_exp33.sh smoke    1M steps under another name (exp33_smoke)
#   bash tasks/dogfight_sf_scratch/run_exp33.sh train    the run; after a stop or a crash the same command goes on
#   bash tasks/dogfight_sf_scratch/run_exp33.sh eval     the final evaluation (exp33_eval.py); also goes on after a stop
# Environment: setup_sf_env.sh. Override: PY, NUM_WORKERS (64 32 16 8 4 2), LEARNER_THREADS, GATE_PROCS, EVAL_PROCS, SEED, OUT.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=. WANDB_MODE=offline
D=tasks/dogfight_sf_scratch
PY="${PY:-python}"
CORES="$(nproc)"
if [[ -z "${NUM_WORKERS:-}" ]]; then  # 128 envs: a power of two, so every worker has an even number of them
  NUM_WORKERS=2
  while (( NUM_WORKERS * 2 <= CORES && NUM_WORKERS < 64 )); do NUM_WORKERS=$((NUM_WORKERS * 2)); done
fi
at_most() { echo $(( $1 < $2 ? $1 : $2 )); }
LEARNER_THREADS="${LEARNER_THREADS:-$(at_most "$CORES" 32)}"
GATE_PROCS="${GATE_PROCS:-$(at_most $(( CORES / 4 + 1 )) 16)}"
EVAL_PROCS="${EVAL_PROCS:-$CORES}"
OUT="${OUT:-$D/eval_results/exp33}"

check() {
  echo "commit: $(git log --oneline -1)"
  echo "cores $CORES, memory $(free -g | awk '/^Mem:/ {print $2}') GB, free disk $(df -h --output=avail . | tail -1 | tr -d ' ')"
  echo "workers $NUM_WORKERS, learner threads $LEARNER_THREADS, gate processes $GATE_PROCS, evaluation processes $EVAL_PROCS"
  "$PY" -c "import numpy, gymnasium, torch, jsbsim, sample_factory; print('packages ok: numpy', numpy.__version__, 'torch', torch.__version__)"
  if ! "$PY" -m tasks.dogfight_sf_scratch.exp33_eval files --missing; then
    echo "^ these model files are missing: copy them first" >&2
    exit 1
  fi
  "$PY" -c "from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config as l; l('exp33_team_t3_noise'); print('model files and config ok')"
}

case "${1:-}" in
  check) check ;;
  smoke)
    check
    "$PY" -u -m tasks.dogfight_sf_scratch.train exp33_team_t3_noise --run-name exp33_smoke --train-dir $D/train_dir \
      --total-steps 1000000 --sliced --eval-every-steps 0 --num-workers "$NUM_WORKERS" --no-async-rl \
      --learner-threads "$LEARNER_THREADS" --inference-threads 4 --eval-procs "$GATE_PROCS" ;;
  train)
    check
    "$PY" -u -m tasks.dogfight_sf_scratch.team_rollback_runner exp33_team_t3_noise --curriculum exp33_noise \
      --train-dir $D/train_dir --num-workers "$NUM_WORKERS" --learner-threads "$LEARNER_THREADS" --inference-threads 4 \
      --seed "${SEED:-0}" --gate-procs "$GATE_PROCS" --eval-procs "$EVAL_PROCS" ;;
  eval)
    "$PY" -u -m tasks.dogfight_sf_scratch.exp33_eval run --out "$OUT" --procs "$EVAL_PROCS" "${@:2}" ;;
  *) sed -n '2,8p' "$0"; exit 2 ;;
esac
