# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Design Approval Required

Before starting any refactor, new feature, or structural change — no matter how small — present the proposed design to the user and wait for explicit approval. This includes: merging files, extracting shared modules, changing class hierarchies, modifying reward logic, changing environment interfaces, and reorganizing directory structure.

Describe: what will change, why, and how. Only write code after the user says to proceed.

## Git Conventions

Commits follow **Conventional Commits**: `type: short description` — lowercase, no period, no capital after the colon.

Types used in this repo: `feat`, `fix`, `refactor`, `perf`, `style`, `chore`, `test`. `perf` is for throughput-only changes that leave training behavior identical.

Group logically related changes into one commit. Split unrelated changes into separate commits (e.g. a reward fix and a metrics feature are two commits, not one). Always commit `.gitignore` changes before the files they affect.

`.gitignore` covers: `*.zip`, `*.pkl`, `*.pt`, `*.pdf`, `wandb/`, `dogfight_tensorboard/`, `tensorboard/`, `tasks/dogfight/tensorboard/`, `tasks/dogfight_sf/train_dir/`, `tasks/debug_runs/`, `static/*`, `__pycache__/`, `.venv/`, `.venv-sf/`.

## Experiment Results

`EXPERIMENTS.md` is the working log for all self-play training runs (goals, configs, results, verdicts). Read it first when the user asks about experiment history or the current state of training. Every experiment entry must include a **Hypothesis** section stating what the experiment is expected to prove or disprove before the run starts. When writing a new experiment entry, always include this section.

When the user asks anything about training metrics, reward curves, learning progress, or experimental results, **immediately load the run data** before answering rather than asking the user for it: read the relevant `EXPERIMENTS.md` entry, then parse the TensorBoard event files with `tensorboard.backend.event_processing.event_accumulator.EventAccumulator`:
- SB3 runs: `tasks/dogfight/tensorboard/<run_id>/PPO_1/` (the old `tasks/dogfight/dogfight_tensorboard/` is legacy, pre-June 2026)
- Sample Factory runs: `tasks/dogfight_sf/train_dir/<name>_<timestamp>/.summary/0/`

Both log the same `rewards/*`, `winrate/*`, `outcome/*` and `metrics/*` names (`tasks/dogfight/episode_metrics.py`), indexed by env steps. Win rates there are relative to each run's own league pool; fixed-opponent comparisons come from `eval_matchups.py` (results under `tasks/dogfight/eval_results/`).

## Project Overview

This is a reinforcement learning project for training F-16 fighter jet agents to perform air-to-air dogfighting. Agents are trained using PPO (Proximal Policy Optimization) in a multi-agent self-play setup, with two interchangeable trainers on the same environment, configs and policy network: Stable-Baselines3 (`tasks/dogfight/ppo_training.py`, the original) and Sample Factory APPO (`tasks/dogfight_sf/`, ~5x faster wall-clock; see Exp 13.0 in `EXPERIMENTS.md` for the parity comparison). The flight simulation backend is JSBSim.

## Debugging Rollouts

To inspect agent behaviour in a specific episode, run the rollout debugger (see `/rollout-debug` for the full skill):

```bash
# Random policy — env sanity check
python -m tasks.rollout_debug --random

# Trained model
python -m tasks.rollout_debug --model tasks/dogfight/ppo_dogfight_final.zip
```

Output lands in `tasks/debug_runs/<timestamp>/`: JSON telemetry + PNG plots per episode. Read the PNGs with the Read tool and load the JSON to answer step-level questions about the flight.

## Running Training and Tests

All scripts must be run from the repository root (not from within subdirectories), since imports are relative to the project root:

```bash
# Standard dogfight training (self-play) — uses tasks/dogfight/configs/current.yaml
python -m tasks.dogfight.ppo_training

# Named experiment config (tasks/dogfight/configs/<name>.yaml)
python -m tasks.dogfight.ppo_training <name> [--num-cpus N]

# Resume training from the latest (or a specific) checkpoint, reading the
# original run's config.json rather than re-specifying hyperparameters
python -m tasks.dogfight.cont_train [--checkpoint PREFIX] [--total-timesteps N]

# Test/visualize standard dogfight (requires Rerun viewer)
python -m tasks.dogfight.test
```

Monitor training with TensorBoard:
```bash
tensorboard --logdir tasks/dogfight/tensorboard          # SB3 self-play experiments (Exp 1+)
tensorboard --logdir tasks/dogfight_sf/train_dir         # Sample Factory runs
```

Weights & Biases is also used for experiment tracking; `wandb` must be logged in before training (or `WANDB_MODE=disabled`).

On CPU-only machines, cap the SB3 main process's torch threads (e.g. `OMP_NUM_THREADS=16`): with torch's default (one per core) next to the SuperSuit workers, rollouts were ~2x slower on the 128-core cluster nodes.

### Sample Factory (APPO) trainer

Runs in its own venv because Sample Factory pins `numpy<2` and `gymnasium<1.0`: `.venv-sf` (Python 3.12, numpy 1.26, gymnasium 0.29.1, pettingzoo 1.24.3, sample-factory from git commit `3d48f55`). It reads the same experiment YAMLs:

```bash
# synchronous (closest to SB3 PPO) / asynchronous (fastest, collects under policy lag)
.venv-sf/bin/python -m tasks.dogfight_sf.train <name> --num-workers 64 --no-async-rl --learner-threads 32
.venv-sf/bin/python -m tasks.dogfight_sf.train <name> --num-workers 32 --async-rl --learner-threads 32
```

`--num-workers`, `--learner-threads`, `--inference-threads` are machine-resource knobs (like `--num-cpus`); `num_vec_envs` must divide evenly into workers and envs-per-worker must be even. Only league or `dummy_opponent` configs are supported (single learner). Runs land in `tasks/dogfight_sf/train_dir/<name>_<timestamp>/` (Sample Factory's own `config.json`, checkpoints, `.summary/` tensorboard, `opponent_pool/` league snapshots that double as eval checkpoints, and our run metadata in `dogfight_run/config.json`).

### Evaluation and tools

```bash
# Fixed-opponent / head-to-head evaluation for any mix of SB3 .zip and SF .pt checkpoints
python -m tasks.dogfight.eval_matchups --config <name> --targets A=ckpt.zip B=snap.pt \
    --opponents S3=path/to/stage3/ppo_dogfight_99998720_steps.zip --bots \
    --episodes 20 --procs N --out results.json

# Build a temporal-stack warm-start seed from a narrower checkpoint (e.g. Stage3 112 -> 140 dims)
python -m tasks.dogfight.widen_seed <donor_prefix> <out_dir> <new_obs_dim>
```

`eval_matchups.py` follows `eval_advanced.py`'s match rules and outcome classification but runs cells in parallel (one single-threaded process each) and is format-agnostic; `eval_advanced.py` still needs the historical pool run folders, most of which are no longer on disk.

## Architecture

### `lib/base_env.py` — `BaseEnv`
Abstract base class extending PettingZoo's `ParallelEnv`. Manages:
- JSBSim FDM (Flight Dynamics Model) instances, one per agent
- Simulation stepping: 8 JSBSim substeps per RL step
- Action space: 3-dimensional continuous `[-1, 1]` — aileron, elevator, throttle
- Render modes: `"none"` (training), `"debug"` (telemetry in infos), `"human"` (FlightGear via XML protocol)

Subclasses must implement: `_get_initial_conditions()`, `_get_obs(agent_id)`, `_calculate_rewards_and_dones(actions)`. Optional override: `_task_reset()`.

### `tasks/dogfight/dogfight.py` — `SelfPlayDogfightEnv`
Concrete 2-agent self-play environment. Observation space: 28-dimensional normalized float32 vector covering own kinematics, aerodynamics, control surface states, relative geometry (ATA/AA angles, distance), opponent state, and specific energy (Energy Maneuverability Theory).

Victory condition: maintain WEZ (Weapon Engagement Zone — within 3000 ft and ATA < 15°) for 15 consecutive steps (~1.0s at 60Hz/4-substep). Termination conditions: altitude < 1000 ft (crash), distance > 150,000 ft (out of bounds), sim time > 180 s (truncation).

`info_mode="full"` (default: per-step telemetry in every info, used by eval/debug scripts) vs `info_mode="episode"` (training: infos stay empty except one `episode_summary` on the agent's final step, flattened by `tasks/dogfight/episode_metrics.py` into the same metric names both trainers log). League opponents are loaded from the pool dir as SB3 `.zip` or `DogfightPolicyNet` `.pt` snapshots.

`DEFAULT_REWARD_WEIGHTS` and the constructor's default `offensive_gate_outer_ft`/`offensive_gate_span_ft` are only a fallback for ad hoc callers (`rollout_debug.py --random`); training scripts always pass these explicitly from an experiment config (see below).

### `tasks/dogfight/experiment_config.py` + `tasks/dogfight/configs/*.yaml`
Every value that varies between standard self-play experiments — reward weights, the offensive-reward range gate (`offensive_gate_outer_ft`/`offensive_gate_span_ft`), policy `activation_fn`/`net_arch`, PPO hyperparameters, `total_timesteps`, `dummy_opponent`, `stack_size`, `num_vec_envs`, `clip_reward` — lives in a named YAML file under `tasks/dogfight/configs/` (e.g. `current.yaml`, `exp6_repro.yaml`), loaded via `load_experiment_config()`. A new experiment is a new YAML file, not a code edit; the file's git diff is the experiment's delta. `num_cpus` is deliberately a CLI flag (`--num-cpus`), not a config field — it's a machine-resource knob, not a science knob. `tasks/run_metadata.py` persists the resolved config plus git state to `models_checkpoints/<run_id>/config.json` at launch, so a run's exact config is recoverable even if the code itself was never committed.

### SB3 Training Pipeline
The environment is wrapped with SuperSuit then SB3:
1. `ss.black_death_v3` — removes terminated agents' observations gracefully
2. `ss.frame_stack_v1` — stacks N frames (`stack_size`: 4 by default; 1 with `use_temporal_stack`, which composes its own stack inside the env)
3. `ss.pettingzoo_env_to_vec_env_v1` — converts to SB3-compatible VecEnv
4. `ss.concat_vec_envs_v1` — runs N parallel environments (`num_vec_envs`, config-driven)
5. `VecMonitor` + `VecNormalize` — reward normalization (obs normalization disabled)

PPO policy architecture and hyperparameters (`net_arch`, `activation_fn`, `lr`, `gamma`, etc.) are set per experiment config — see `tasks/dogfight/configs/` (the latest `exp*.yaml`) for the values currently training.

### `tasks/dogfight/policy_net.py` — `DogfightPolicyNet`
Framework-agnostic copy of the SB3 `MlpPolicy` (separate pi/vf MLPs, state-independent `log_std`, unsquashed means) with SB3's exact parameter names, so SB3 zips load 1:1 (read from `policy.pth`, never unpickled — safe across numpy 1/2). Shared by the Sample Factory model, the league opponent loader and `eval_matchups.py`.

### `tasks/dogfight_sf/` — Sample Factory stack
- `env_wrapper.py`: single-agent gymnasium view of `SelfPlayDogfightEnv` (`info_mode="episode"`), clips actions to `[-1, 1]` like SB3, reports episode metrics as `episode_extra_stats`.
- `model.py`: `DogfightActorCritic` wrapping `DogfightPolicyNet`; also resets torch threads in the learner/inference processes, which Sample Factory pins to 1 (it assumes a GPU learner).
- `league.py`: `LeagueSnapshotObserver` — every `league_snapshot_freq` env steps, asks the learner for a checkpoint and exports it as `snap_<steps>.pt` into the pool (snapshots land at the first checkpoint after each boundary, up to ~0.5M steps late).
- `train.py`: maps the YAML onto Sample Factory with SB3-equivalent defaults (rollout = `n_steps`, `n_steps * num_vec_envs` samples per update in `batch_size` minibatches, clip 0.2, grad norm 0.5, no obs normalization, no env decorrelation). Known remaining difference: returns are normalized by Sample Factory's own running stats, not SB3's `VecNormalize` (likely why SF starts slower from a warm start).

### Visualization
Tests use [Rerun](https://rerun.io/) for 3D visualization. The F-16 model (`static/f16.glb`) is rendered with trajectory trails. Coordinate conversion: JSBSim NED Euler angles → Rerun ENU quaternions.

## Key Paths
- Experiment configs (standard task): `tasks/dogfight/configs/*.yaml`
- Saved models: `tasks/dogfight/models_checkpoints/` — each run directory also has a `config.json` (resolved config + git state at launch time)
- Final model: `tasks/dogfight/ppo_dogfight_final.zip`
- Sample Factory runs: `tasks/dogfight_sf/train_dir/<name>_<timestamp>/` (league snapshots in `opponent_pool/`)
- Stage 1-3 checkpoints (warm-start donors for every Stage 4 run, eval anchors) are no longer in the repo; they were removed from `checkpoints_share/` and are recoverable from git history: `git show 4ac6749:checkpoints_share.tar.gz > checkpoints_share.tar.gz`
- Evaluation outputs: `tasks/dogfight/eval_results/` (`eval_advanced.py` text reports, `eval_matchups.py` JSON per experiment)
- JSBSim config for FlightGear output: `config/agent_1_protocol.xml`
