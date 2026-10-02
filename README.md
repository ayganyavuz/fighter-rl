# Self-Play Reinforcement Learning for Superhuman Air Combat Policies

Reinforcement learning project for training F-16 agents to perform air-to-air dogfighting using [JSBSim](https://github.com/JSBSim-Team/jsbsim) for flight dynamics and PPO for training, via either [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) or [Sample Factory](https://github.com/alex-petrenko/sample-factory) (APPO, ~5x faster wall-clock).

## Overview

Two agents fly against each other in a self-play loop. A win is achieved by staying within the Weapon Engagement Zone (WEZ) — within 3000 ft and antenna train angle < 15° — for 15 consecutive steps (~1.0s). Training is staged: a scripted straight-flying opponent, then six mixed scripted behaviors, then league self-play against frozen snapshots of the agent's own past policies (see `EXPERIMENTS.md`).
**Observation space (28-dim):** own kinematics, aerodynamics, control surface state, relative geometry (ATA/AA angles, distance), opponent state, specific energy (Energy Maneuverability Theory). **Action space (3-dim, continuous [-1, 1]):** aileron, elevator, throttle.

## Structure

```
lib/                        Base JSBSim environment (BaseEnv)
tasks/
  dogfight/                 Environment, SB3 self-play training, evaluation and test
  dogfight_sf/              Sample Factory (APPO) trainer for the same environment
  rollout_debug.py          Episode debugger — JSON telemetry + PNG plots
```

## Training

```bash
# Self-play (uses tasks/dogfight/configs/current.yaml by default)
python -m tasks.dogfight.ppo_training
python -m tasks.dogfight.ppo_training <experiment_name>   # tasks/dogfight/configs/<experiment_name>.yaml

# Sample Factory, separate venv (numpy<2, gymnasium<1.0) -- see CLAUDE.md
.venv-sf/bin/python -m tasks.dogfight_sf.train <experiment_name> --num-workers 32 --async-rl
```

SB3 TensorBoard logs land in `tasks/dogfight/tensorboard/<run_timestamp>/`, Sample Factory runs in `tasks/dogfight_sf/train_dir/<name>_<timestamp>/`.

```bash
tensorboard --logdir tasks/dogfight/tensorboard
```

## Visualization & Debugging

```bash
# Interactive 3D viewer (Rerun) — self-play dogfight
python -m tasks.dogfight.test                                        # latest checkpoint vs scripted "straight" dummy
python -m tasks.dogfight.test --dummy --opponent weaving              # vs a passive S-turn (generalization probe)
python -m tasks.dogfight.test --dummy --opponent defensive            # vs a reactive break-away opponent
python -m tasks.dogfight.test --checkpoint-a PREFIX_A --checkpoint-b PREFIX_B  # two different checkpoints, self-play

# Rollout debugger — saves JSON + plots to tasks/debug_runs/
python -m tasks.rollout_debug --model tasks/dogfight/ppo_dogfight_final.zip
python -m tasks.rollout_debug --model PREFIX.zip --dummy --gate-outer 30000 --gate-span 24000

# Deterministic win-rate over N episodes (reads the checkpoint's config.json)
python -m tasks.dogfight.eval_winrate --checkpoint PREFIX --episodes 500 --opponent weaving

# Frozen-checkpoint self-play — two models (or one, mirrored) play out N episodes
python -m tasks.dogfight.eval_selfplay --checkpoint-a PREFIX_A --episodes 100

# Parallel fixed-opponent / head-to-head evaluation (SB3 .zip and Sample Factory .pt)
python -m tasks.dogfight.eval_matchups --config <experiment_name> --targets A=ckpt.zip --opponents B=snap.pt --bots --out results.json
```

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies: `jsbsim`, `stable-baselines3`, `supersuit`, `pettingzoo`, `wandb`, `rerun-sdk`.
