# Self-Play Reinforcement Learning for Superhuman Air Combat Policies

Reinforcement learning project for training F-16 agents to perform air-to-air dogfighting using [JSBSim](https://github.com/JSBSim-Team/jsbsim) for flight dynamics and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) PPO for training.

## Overview

Two agents fly against each other in a self-play loop. A win is achieved by staying within the Weapon Engagement Zone (WEZ) — within 3000 ft and antenna train angle < 15° — for 15 consecutive steps (~1.0s). Training uses a 3-phase curriculum that progressively introduces offensive and lethality rewards on top of basic flight survival.
**Observation space (28-dim):** own kinematics, aerodynamics, control surface state, relative geometry (ATA/AA angles, distance), opponent state, specific energy (Energy Maneuverability Theory). **Action space (3-dim, continuous [-1, 1]):** aileron, elevator, throttle.

## Structure

```
lib/                        Base JSBSim environment (BaseEnv)
tasks/
  dogfight/                 Self-play training and test
  curriculum_dogfight/      3-phase curriculum training and test
  navigation/               Single-agent navigation task (F-15)
  climb/                    Single-agent climb task
  rollout_debug.py          Episode debugger — JSON telemetry + PNG plots
```

## Training

```bash
# Self-play (uses tasks/dogfight/configs/current.yaml by default)
python -m tasks.dogfight.ppo_training
python -m tasks.dogfight.ppo_training <experiment_name>   # tasks/dogfight/configs/<experiment_name>.yaml

# Curriculum (3 phases: Basics → Approach & Offensive → WEZ & Victory)
python -m tasks.curriculum_dogfight.curriculum_training
```

TensorBoard logs land in `tasks/<task>/tensorboard/<run_timestamp>/`. Each training run gets its own timestamped directory.

```bash
tensorboard --logdir tasks/curriculum_dogfight/tensorboard
```

## Visualization & Debugging

```bash
# Interactive 3D viewer (Rerun) — self-play dogfight
python -m tasks.dogfight.test                                        # latest checkpoint vs scripted "straight" dummy
python -m tasks.dogfight.test --dummy --opponent weaving              # vs a passive S-turn (generalization probe)
python -m tasks.dogfight.test --dummy --opponent defensive            # vs a reactive break-away opponent
python -m tasks.dogfight.test --checkpoint-a PREFIX_A --checkpoint-b PREFIX_B  # two different checkpoints, self-play

# Interactive 3D viewer (Rerun) — curriculum dogfight
python -m tasks.curriculum_dogfight.test

# Rollout debugger — saves JSON + plots to tasks/debug_runs/
python -m tasks.rollout_debug --model tasks/curriculum_dogfight/Phase_2_Approaching_and_Offensive_final.zip --task curriculum
python -m tasks.rollout_debug --model PREFIX.zip --dummy --gate-outer 30000 --gate-span 24000

# Deterministic win-rate over N episodes (reads the checkpoint's config.json)
python -m tasks.dogfight.eval_winrate --checkpoint PREFIX --episodes 500 --opponent weaving

# Frozen-checkpoint self-play — two models (or one, mirrored) play out N episodes
python -m tasks.dogfight.eval_selfplay --checkpoint-a PREFIX_A --episodes 100
```

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies: `jsbsim`, `stable-baselines3`, `supersuit`, `pettingzoo`, `wandb`, `rerun-sdk`.
