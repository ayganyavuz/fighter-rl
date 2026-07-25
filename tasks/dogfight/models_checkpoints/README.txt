F-16 Dogfight RL — Training Stages (warm-start chain)
======================================================

Three sequential PPO self-play training stages. Each stage was warm-started
(init_from_checkpoint) from the previous stage's final policy, so load / inspect
them in order 1 -> 2 -> 3.

Chain:
  stage1 (straight, 95M) --warm-start--> stage2 (6 mixed opp, 100M) --warm-start--> stage3 (league self-play, 100M)

Each stage folder contains:
  - ppo_dogfight_<steps>_steps.zip                 SB3 PPO model (the policy)
  - ppo_dogfight_vecnormalize_<steps>_steps.pkl    VecNormalize stats (reward norm; obs norm is OFF)
  - config.json                                    resolved run config + git state
                                                   (reward_weights, offensive gate, stack_size,
                                                    dummy_opponent/league flags, net_arch, etc.)

To rebuild the env for eval/inference, read config.json (reward_weights,
offensive_gate_outer_ft/span_ft, stack_size, symmetric_wez) and construct
SelfPlayDogfightEnv the same way tasks/dogfight/eval_selfplay.py does. The .pkl
matters for reproducing normalized-reward eval; for pure deterministic policy
inference the .zip is the essential file.


stage1_straight  (Exp 7.1, run 20260712_232645, 95M steps)
-----------------------------------------------------------
Opponent: a single scripted "straight" dummy — straight-and-level autopilot
(roll-hold + yaw-damp + altitude-hold + ~350 kt), never updates.
Config: dummy_opponent=True, opponent_behavior="straight", ReLU, ent_coef=0.
Note: the exact 125M checkpoint that seeded stage2 has been pruned from disk;
95M is the latest available snapshot of this run and is representative of the stage.


stage2_mixed  (Exp 8, run 20260717_211056, 100M steps)
-------------------------------------------------------
Opponent: 6 scripted behaviors, sampled uniformly per episode:
  straight, weaving, defensive, aggressive, jinking, break_extend
Config: dummy_opponent=True, opponent_behavior="mixed".
Warm-started from stage1.


stage3_selfplay  (Exp 10, run 20260720_222700, 100M steps)
-----------------------------------------------------------
Opponent: frozen-checkpoint self-play league — agent_2 is driven by a frozen
policy sampled from a pool of the learner's own past snapshots (pool grows every
5M steps). Symmetric WEZ: the frozen opponent can also score a kill, so the
learner is pushed to not-lose, not just to win.
Config: league=True, symmetric_wez=True, reset_log_std=0.4, dummy_opponent=False.
Warm-started from stage2. (Exp 9 was the earlier, superseded version of this
league stage and is not included.)
