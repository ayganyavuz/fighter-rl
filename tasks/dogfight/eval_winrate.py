"""
Deterministic win-rate evaluator: runs N episodes with deterministic=True and
reports the outcome breakdown (victory / crash / out_of_bounds / truncation).

Usage (from repo root):
    python -m tasks.dogfight.eval_winrate --checkpoint PREFIX --episodes 500 [--num-envs 32] [--num-cpus 8] [--opponent straight|weaving]

    --checkpoint  Checkpoint prefix without extension, e.g.
                  tasks/dogfight/models_checkpoints/<run_id>/ppo_dogfight_500000_steps.
                  Defaults to the latest checkpoint of the most recent run.
    --episodes    Number of episodes to evaluate (default: 500)
    --num-envs    Parallel environments used to collect episodes (default: 32)
    --num-cpus    Worker processes for the vec env (default: 8)
    --stochastic  Sample actions (deterministic=False) instead of the policy mean.
    --opponent    Scripted opponent behavior: 'straight' (what every checkpoint was
                  trained against) or 'weaving' (a generalization probe -- the same
                  autopilot plus a slow +-20deg bank oscillation). Default: straight.

Reads the run's config.json (dummy_opponent, reward_weights, offensive gate,
stack_size) so the eval env matches the exact setup the checkpoint was trained
under -- no VecNormalize needed since norm_obs=False in every dogfight config.
"""

import argparse
from pathlib import Path

import numpy as np
import supersuit as ss
from stable_baselines3 import PPO, SAC
import torch
import zipfile
import io

# PyTorch + SB3 bug fix for Windows (miniz error on ZipExtFile)
_original_torch_load = torch.load
def _patched_torch_load(f, *args, **kwargs):
    if isinstance(f, zipfile.ZipExtFile):
        f = io.BytesIO(f.read())
    return _original_torch_load(f, *args, **kwargs)
torch.load = _patched_torch_load


from tasks.dogfight.dogfight import SelfPlayDogfightEnv
from tasks.run_metadata import read_run_metadata

REPO_ROOT = Path(__file__).resolve().parents[2]


def latest_checkpoint():
    """(run_id, checkpoint_prefix) for the highest-step checkpoint in the most recent run."""
    checkpoint_base = REPO_ROOT / "tasks/dogfight/models_checkpoints"
    run_dirs = sorted(checkpoint_base.glob("2*"), reverse=True)
    for run_dir in run_dirs:
        ckpts = list(run_dir.glob("ppo_dogfight_*_steps.zip"))
        if ckpts:
            latest = max(ckpts, key=lambda p: int(p.stem.split("_")[-2]))
            return run_dir.name, str(latest.with_suffix(""))
    return None, None


def classify(reward_components: dict) -> str:
    if reward_components.get("victory_reward", 0.0) > 0:
        return "victory"
    if reward_components.get("crash_penalty", 0.0) < 0:
        return "crash"
    if reward_components.get("out_of_bounds_penalty", 0.0) < 0:
        return "out_of_bounds"
    return "truncation"


def evaluate(
    checkpoint_prefix=None,
    episodes=500,
    num_envs=32,
    num_cpus=8,
    max_steps=2_000_000,
    opponent_behavior="straight",
    force_dummy=False,
    deterministic=True,
):
    if checkpoint_prefix is None:
        run_id, checkpoint_prefix = latest_checkpoint()
        if checkpoint_prefix is None:
            raise FileNotFoundError(
                "tasks/dogfight/models_checkpoints/ altinda checkpoint bulunamadi."
            )

    checkpoint_dir = str(Path(checkpoint_prefix).parent)
    cfg = read_run_metadata(checkpoint_dir)

    # A league/self-play run's config.json has dummy_opponent=False; evaluating such
    # a checkpoint against a scripted opponent (e.g. a catastrophic-forgetting probe
    # vs the Exp 8 scripted set) requires forcing the env into scripted-dummy mode,
    # otherwise it would silently run a 2-agent mirror match and ignore --opponent.
    dummy_opponent = True if force_dummy else cfg["dummy_opponent"]
    forced_note = (
        f"  dummy_opponent={dummy_opponent} (forced by --dummy-opponent)\n"
        if force_dummy
        else ""
    )

    print(
        f"Eval: {checkpoint_prefix}.zip\n"
        f"  config.json: dummy_opponent={cfg['dummy_opponent']}, stack_size={cfg['stack_size']}, "
        f"offensive_gate=({cfg['offensive_gate_outer_ft']}, {cfg['offensive_gate_span_ft']})\n"
        f"{forced_note}"
        f"  opponent_behavior={opponent_behavior} (eval-time override, not from config.json)\n"
        f"  episodes={episodes}, num_envs={num_envs}, num_cpus={num_cpus}, deterministic={deterministic}"
    )

    env = SelfPlayDogfightEnv(
        render_mode="none",
        reward_weights=cfg["reward_weights"],
        dummy_opponent=dummy_opponent,
        offensive_gate_outer_ft=cfg["offensive_gate_outer_ft"],
        offensive_gate_span_ft=cfg["offensive_gate_span_ft"],
        opponent_behavior=opponent_behavior,
    )
    env = ss.black_death_v3(env)
    env = ss.frame_stack_v1(env, stack_size=cfg["stack_size"])
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(
        env, num_vec_envs=num_envs, num_cpus=num_cpus, base_class="stable_baselines3"
    )

    if "sac" in Path(checkpoint_prefix).name.lower():
        model = SAC.load(checkpoint_prefix, env=env, custom_objects={'buffer_size': 1})
    else:
        model = PPO.load(checkpoint_prefix, env=env)

    outcomes = {"victory": 0, "crash": 0, "out_of_bounds": 0, "truncation": 0}
    obs = env.reset()
    completed = 0
    steps = 0
    last_progress = 0

    # The vec env's `done` flag lags one step behind the actual terminal transition
    # (the underlying env auto-resets internally before `done` is surfaced, so the
    # info dict *at* the done step has no reward_components -- see is_resetting in
    # SelfPlayDogfightEnv._get_info). Buffer the last real reward_components per env
    # slot and classify from that instead of the done-step's (empty) info.
    last_rc = [{} for _ in range(num_envs)]

    while completed < episodes and steps < max_steps:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, rewards, dones, infos = env.step(action)
        steps += 1
        for i, (done, info) in enumerate(zip(dones, infos)):
            rc = info.get("reward_components")
            # Never trust reward_components on the done step itself -- it can be
            # present but zeroed (post-auto-reset), not just absent. Copy, don't
            # alias: `rc` may be a live reference to the env's internal dict, which
            # _task_reset() later zeroes in place (only observable with num_cpus=1,
            # where there's no IPC-serialization boundary to force a copy).
            if not done and rc:
                last_rc[i] = dict(rc)
            if done and completed < episodes:
                outcomes[classify(last_rc[i])] += 1
                completed += 1
                last_rc[i] = {}
        if completed - last_progress >= max(1, episodes // 10):
            last_progress = completed
            print(f"  {completed}/{episodes} episodes...")

    if completed < episodes:
        print(
            f"WARNING: only {completed}/{episodes} episodes completed within {max_steps} steps."
        )

    mode = "Deterministic" if deterministic else "Stochastic"
    print(f"\n--- {mode} win rate over {completed} episodes ---")
    for outcome, count in outcomes.items():
        pct = 100.0 * count / completed if completed else 0.0
        print(f"  {outcome:14s} {count:5d}  ({pct:.1f}%)")

    return outcomes, completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", default=None, help="Checkpoint prefix without extension."
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--num-cpus", type=int, default=8)
    parser.add_argument(
        "--opponent",
        choices=list(SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS) + ["mixed"],
        default="straight",
        help="Scripted opponent behavior (eval-time override of the training config).",
    )
    parser.add_argument(
        "--dummy-opponent",
        action="store_true",
        help="Force the env into scripted-dummy mode regardless of config.json. "
        "Needed to evaluate a league/self-play checkpoint (dummy_opponent=False) "
        "against a scripted opponent, e.g. a catastrophic-forgetting probe.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions from the policy distribution (deterministic=False) "
        "instead of taking its mean -- matches what test.py / play.py show.",
    )
    args = parser.parse_args()
    evaluate(
        checkpoint_prefix=args.checkpoint,
        episodes=args.episodes,
        num_envs=args.num_envs,
        num_cpus=args.num_cpus,
        opponent_behavior=args.opponent,
        force_dummy=args.dummy_opponent,
        deterministic=not args.stochastic,
    )
