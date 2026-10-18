#!/bin/bash
# Builds the conda env `fighter-rl-sf` that slurm_stage.sh activates (CLAUDE.md: Python 3.12, numpy 1.26,
# gymnasium 0.29.1, pettingzoo 1.24.3, Sample Factory from commit 3d48f55). Needs internet (conda, PyPI,
# GitHub): run it where that works, e.g. inside an srun session if only the compute nodes can reach out.
#   CONDA_ROOT=$HOME/miniconda3 bash tasks/dogfight_sf_scratch/setup_sf_env.sh
set -e
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniforge3}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda create -y -n fighter-rl-sf python=3.12
conda activate fighter-rl-sf
pip install --upgrade pip
pip install "numpy==1.26.*" "gymnasium==0.29.1" "pettingzoo==1.24.3" scipy pyyaml psutil tensorboard wandb jsbsim
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build: the learner runs on cpu2dq
pip install "git+https://github.com/alex-petrenko/sample-factory.git@3d48f55"
python - <<'PY'
import numpy, gymnasium, pettingzoo, torch, jsbsim, sample_factory
print("numpy", numpy.__version__, "| gymnasium", gymnasium.__version__, "| torch", torch.__version__, "| jsbsim ok | sample_factory ok")
PY
