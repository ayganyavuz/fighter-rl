# Self-Play Reinforcement Learning for Superhuman Air Combat Policies

Reinforcement learning project for training F-16 agents to perform air-to-air dogfighting, 1v1 and in teams, using [JSBSim](https://github.com/JSBSim-Team/jsbsim) for flight dynamics and PPO for training, via [Sample Factory](https://github.com/alex-petrenko/sample-factory) (the current trainer) or [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (the original one).

![A 2v1 team fight in the Rerun viewer](reports/images/team_dogfight_rerun.png)

*A 2v1 in the Rerun viewer (`watch_team.py`). Two blue aircraft fly the Exp 21 final policy against a red anchor, an old SB3 checkpoint. Each aircraft shows its kill cone, its designated target and its kill counter on that target.*

## Overview

Training is a curriculum that ends in league self-play. The current chain is `tasks/dogfight_sf_scratch/`, trained from scratch on the redesigned observation:

| Stage | Opponent | Config |
|---|---|---|
| 1.1 | scripted straight-flying dummy (early exit once the evaluation gate is met) | `exp21_stage1_1_straight` |
| 1.2 | six scripted behaviors (straight, weaving, defensive, ...) | `exp21_stage1_2_mixed` |
| 1.4 | symmetric league self-play against frozen snapshots of its own past policies, mixed starts (neutral / offensive / defensive / random) | `exp21_stage1_4_stage4` |
| 1.5 | team fights: 2v1 / 3v1 / 2v2 / 3v2 / 2v3 / 3v3 (+10% 1v1) against an anchored league | `exp22_team` |

Every stage warm-starts from the previous stage's final policy. `EXPERIMENTS.md` is the log of every run: hypothesis, config, results and verdict.

### Engagement rules (`engagement_rules: v2`)

- **Kill:** 5 steps in the kill cone, about 0.33 s at 15 Hz. To be in the cone, the target must be 500–3000 ft away and our nose must point within 3° of it. The target's nose must also be at least 45° away from us (`opp_lock_deg`). Each step outside the cone takes one step back off the counter. The rule is symmetric, so the opponent kills us the same way.
- **Outcomes:** a victory is worth +300. A defeat, a crash (below 1000 ft) and a collision (within 200 ft, which takes out both aircraft) each cost −300.
- **Shaping:**
  - graded WEZ reward and danger penalty;
  - offensive, energy and g-limit terms;
  - a 200–500 ft proximity band in every aspect;
  - a closest-point-of-approach collision warning.

### Observation (v3, 308-dim) and action

- **Observation layout:** `[own(23) x5 | target(24) x5 | enemy_1(24) | enemy_2(24) | friend_1(10) | friend_2(10) | flags(5)]`.
  - The own and target frames are stacked at lags `(100, 50, 2, 1, 0)` steps.
  - Angles are measured from the aircraft nose.
  - In 1v1 the extra-enemy and friend slots are zeros, with their flags set to 0.
  - See `reports/OBSERVATION_DESIGN.md` and `reports/inputs.docx`.
- **Action (4-dim, continuous [-1, 1]):** aileron, elevator, throttle, rudder, with first-order actuator lag.

### Team training (Stage 1.5)

Team training is shared-policy IPPO: every blue aircraft runs the same policy on its own observation. Sample Factory sees three fixed agent slots per env, and dead or empty slots are masked. `env_steps` count only valid samples.

- **Targets:** each blue gets a designated target, kept 10–20 s and replaced as soon as it dies. It is chosen as the nearest enemy (50%), the most threatening (25%) or a random one (25%). Any enemy can still be killed.
- **Team reward:** ±50 per teammate kill or loss. +100 when the red team is wiped out, unless one of its aircraft crashed.
- **Red team, drawn per episode:**
  - 60%: the run's own league snapshots;
  - 30%: 26 anchor checkpoints (Exp 11–21, v3 / v2 / legacy SB3 observations);
  - 10%: the scripted bots.

Design: `reports/TEAM_TRAINING_DESIGN.md`, `reports/TEAM_ENGAGEMENT.md`.

## Structure

```
lib/                        Base JSBSim environment (BaseEnv)
tasks/
  dogfight_sf_scratch/      Current stack: v2/v3 observation, 1v1 env, team env, Sample Factory trainer,
                            evaluation, Rerun viewers, UHEM SLURM runner (see its README.md)
  dogfight/                 Original 28-dim env, SB3 self-play training and evaluation
  dogfight_sf/              Sample Factory trainer for the original env
  rollout_debug.py          Episode debugger: JSON telemetry + PNG plots
reports/                    Design documents; README figures in images/
```

## Training

Sample Factory runs in its own venv (`.venv-sf`, which needs numpy<2 and gymnasium<1.0, see `CLAUDE.md`). The viewers and the analysis scripts run in `.venv`.

```bash
# One stage (configs in tasks/dogfight_sf_scratch/configs/)
.venv-sf/bin/python -m tasks.dogfight_sf_scratch.train exp22_team --num-workers 64 --no-async-rl --learner-threads 32

# Stage 1.1 -> 1.2 -> 1.4 back to back
NUM_WORKERS=64 LEARNER_THREADS=32 tasks/dogfight_sf_scratch/run_chain.sh

# On the UHEM cluster (cpu2dq), one job per stage
sbatch -J exp22_team -t 14:00:00 --export=ALL,STAGE=exp22_team,REPO=$HOME/fighter-rl-exp22 tasks/dogfight_sf_scratch/slurm_stage.sh
```

Runs land in `tasks/dogfight_sf_scratch/train_dir/<run_name>/`. Each one holds the Sample Factory checkpoints, the league snapshots in `opponent_pool/snap_*.pt`, `final_policy.pt` and the TensorBoard logs in `.summary/0/`. On the cluster, wandb runs offline.

## Visualization & Evaluation

```bash
# Team fights as in training (scenario, red kind, targets, rewards)
PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m tasks.dogfight_sf_scratch.watch_team \
    --blue tasks/dogfight_sf_scratch/eval_pool/targets/e22_100M.pt --pool <run>/opponent_pool --scenario 2v2 --red-kind anchors --episodes 5

# 1v1: two .pt policies against each other
PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m tasks.dogfight_sf_scratch.watch --blue a.pt --red b.pt

# Parallel fixed-opponent / scripted-bot evaluation
.venv-sf/bin/python -m tasks.dogfight_sf_scratch.eval_matchups --config <experiment_name> --targets A=a.pt --bots --out results.json

# Tests
.venv-sf/bin/python -m tasks.dogfight_sf_scratch.test_observation
.venv-sf/bin/python -m tasks.dogfight_sf_scratch.test_team_dogfight
```

Checkpoints (`*.pt`, `*.zip`) are not in git. The evaluation targets and anchors live under `tasks/dogfight_sf_scratch/eval_pool/`, and the full league pools stay in each run directory.

The original SB3 stack keeps its own tools: `tasks.dogfight.test` (Rerun), `tasks.rollout_debug`, `tasks.dogfight.eval_matchups` (see `CLAUDE.md`).

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies: `jsbsim`, `sample-factory`, `stable-baselines3`, `pettingzoo`, `gymnasium`, `torch`, `wandb`, `rerun-sdk`.
