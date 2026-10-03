"""
Frozen-checkpoint self-play evaluator: two loaded models control agent_1 and
agent_2 (both deterministic=True) and play out N episodes against each other.

Usage (from repo root):
    python -m tasks.dogfight.eval_selfplay --checkpoint-a PREFIX_A [--checkpoint-b PREFIX_B] --episodes 100

    --checkpoint-a  Agent_1's model. Defaults to the latest checkpoint of the most recent run.
    --checkpoint-b  Agent_2's model. Defaults to the same checkpoint as --checkpoint-a
                    (mirror match).
    --episodes      Number of episodes (default: 100)
    --max-steps     Safety cap on steps per episode (default: 3000)
    --stochastic    Both sides sample actions (deterministic=False) instead of the policy mean.

Runs a single (non-vectorized) env so agent index 0/1 == agent_1/agent_2 is
unambiguous -- slower than eval_winrate.py's batched envs, but avoids relying
on SuperSuit's multi-env agent-interleaving order, which isn't documented.
Reads --checkpoint-a's config.json for env setup (reward_weights, offensive
gate, stack_size); dummy_opponent is forced False regardless of what's in
the config, since both seats are RL-controlled here.
"""

import argparse
from pathlib import Path

import numpy as np
import supersuit as ss
from stable_baselines3 import PPO

from tasks.dogfight.dogfight import SelfPlayDogfightEnv
from tasks.run_metadata import read_run_metadata

REPO_ROOT = Path(__file__).resolve().parents[2]


def latest_checkpoint():
    checkpoint_base = REPO_ROOT / "tasks/dogfight/models_checkpoints"
    run_dirs = sorted(checkpoint_base.glob("2*"), reverse=True)
    for run_dir in run_dirs:
        ckpts = list(run_dir.glob("ppo_dogfight_*_steps.zip"))
        if ckpts:
            latest = max(ckpts, key=lambda p: int(p.stem.split("_")[-2]))
            return str(latest.with_suffix(""))
    return None


def classify(rc1: dict, rc2: dict) -> str:
    if rc1.get("crash_penalty", 0.0) < 0 or rc2.get("crash_penalty", 0.0) < 0:
        return "crash"
    if rc1.get("out_of_bounds_penalty", 0.0) < 0 or rc2.get("out_of_bounds_penalty", 0.0) < 0:
        return "out_of_bounds"
    if rc1.get("victory_reward", 0.0) > 0:
        return "agent_1_wins"
    if rc2.get("victory_reward", 0.0) > 0:
        return "agent_2_wins"
    return "truncation"


def evaluate(checkpoint_a=None, checkpoint_b=None, episodes=100, max_steps=3000, deterministic=True):
    checkpoint_a = checkpoint_a or latest_checkpoint()
    if checkpoint_a is None:
        raise FileNotFoundError("tasks/dogfight/models_checkpoints/ altinda checkpoint bulunamadi.")
    checkpoint_b = checkpoint_b or checkpoint_a

    cfg = read_run_metadata(str(Path(checkpoint_a).parent))
    print(
        f"agent_1: {checkpoint_a}.zip\nagent_2: {checkpoint_b}.zip\n"
        f"  env from agent_1's config.json: reward_weights, offensive_gate=({cfg['offensive_gate_outer_ft']}, "
        f"{cfg['offensive_gate_span_ft']}), stack_size={cfg['stack_size']} -- dummy_opponent forced False\n"
        f"  episodes={episodes}, deterministic={deterministic}"
    )

    env = SelfPlayDogfightEnv(
        render_mode="none",
        reward_weights=cfg["reward_weights"],
        dummy_opponent=False,
        offensive_gate_outer_ft=cfg["offensive_gate_outer_ft"],
        offensive_gate_span_ft=cfg["offensive_gate_span_ft"],
    )
    env = ss.black_death_v3(env)
    env = ss.frame_stack_v1(env, stack_size=cfg["stack_size"])
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_vec_envs=1, num_cpus=1, base_class="stable_baselines3")

    model_a = PPO.load(checkpoint_a)
    model_b = PPO.load(checkpoint_b)

    outcomes = {"agent_1_wins": 0, "agent_2_wins": 0, "crash": 0, "out_of_bounds": 0, "truncation": 0}

    for ep in range(episodes):
        obs = env.reset()
        last_rc = [{}, {}]
        outcome = "truncation"
        for step in range(max_steps):
            action_a, _ = model_a.predict(obs[0:1], deterministic=deterministic)
            action_b, _ = model_b.predict(obs[1:2], deterministic=deterministic)
            action = np.concatenate([action_a, action_b], axis=0)
            obs, rewards, dones, infos = env.step(action)

            done_now = bool(dones[0])
            for i, info in enumerate(infos):
                rc = info.get("reward_components")
                if not done_now and rc:
                    last_rc[i] = dict(rc)

            if any(dones):
                outcome = classify(last_rc[0], last_rc[1])
                outcomes[outcome] += 1
                break
        if (ep + 1) % max(1, episodes // 10) == 0:
            print(f"  {ep + 1}/{episodes} episodes...")

    completed = sum(outcomes.values())
    print(f"\n--- Frozen-checkpoint self-play over {completed} episodes ---")
    for outcome, count in outcomes.items():
        pct = 100.0 * count / completed if completed else 0.0
        print(f"  {outcome:14s} {count:5d}  ({pct:.1f}%)")

    return outcomes, completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-a", default=None, help="Agent_1's checkpoint prefix without extension.")
    parser.add_argument("--checkpoint-b", default=None, help="Agent_2's checkpoint prefix (defaults to --checkpoint-a).")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions from the policy distribution (deterministic=False) "
        "instead of taking its mean -- matches what test.py / play.py show.",
    )
    args = parser.parse_args()
    evaluate(checkpoint_a=args.checkpoint_a, checkpoint_b=args.checkpoint_b,
              episodes=args.episodes, max_steps=args.max_steps,
              deterministic=not args.stochastic)
