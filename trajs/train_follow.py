"""Train the waypoint-following policy (follow_env.py) with Sample Factory, from a trajs/configs YAML.

    .venv-sf/bin/python -m trajs.train_follow trajs/configs/follow_v1.yaml --num-workers 8 [--total-steps N]

The dogfight trainer's mapping (tasks/dogfight_sf_scratch/train.py: build_sf_argv, the DogfightPolicyNet model,
periodic .pt snapshots, final_policy.pt) with the env swapped for FollowSFEnv; no league, no bot evaluation.
Runs land in trajs/train_dir/<config name>_<timestamp>/.
"""

import argparse
import os
import sys
from datetime import datetime

from sample_factory.algo.learning.learner import Learner
from sample_factory.algo.utils.misc import ExperimentStatus
from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.train import make_runner

from tasks.dogfight_sf_scratch.experiment_config import config_to_dict, load_experiment_config
from tasks.dogfight_sf_scratch.league import LeagueSnapshotObserver, export_latest_checkpoint
from tasks.dogfight_sf_scratch.model import register_dogfight_model
from tasks.dogfight_sf_scratch.train import ENV_NAME, _activation_name, add_dogfight_args, build_sf_argv
from tasks.run_metadata import write_run_metadata
from trajs import follow_env
from trajs.follow_env import FollowSFEnv, env_kwargs_from_config

FOLLOW_ENV_NAME = "trajs_follow"


def make_follow_env(full_env_name, sf_cfg, env_config, render_mode=None):
    exp_cfg = load_experiment_config(sf_cfg.dogfight_config)
    env_id = getattr(env_config, "env_id", None) if env_config is not None else None
    seed = None if env_id is None else (sf_cfg.seed or 0) * 100_003 + env_id
    return FollowSFEnv(env_kwargs_from_config(exp_cfg), seed=seed, action_bound_penalty=exp_cfg.action_bound_penalty)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment_yaml", help="a trajs/configs/<name>.yaml path")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--worker-num-splits", type=int, default=2)
    ap.add_argument("--rollout", type=int, default=None, help="default: n_steps")
    ap.add_argument("--async-rl", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--total-steps", type=int, default=None, help="override total_timesteps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None, help="default <config name>_<timestamp>")
    ap.add_argument("--learner-threads", type=int, default=8)
    ap.add_argument("--inference-threads", type=int, default=2)
    ap.add_argument("--train-dir", default="trajs/train_dir")
    args = ap.parse_args()

    cfg = load_experiment_config(args.experiment_yaml)
    experiment = args.run_name or f"{cfg.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join(args.train_dir, experiment)
    snapshot_dir = os.path.join(run_dir, "policy_snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "dogfight_run"), exist_ok=True)

    sf_argv = build_sf_argv(cfg, args, experiment, args.train_dir, "")
    sf_argv = [f"--env={FOLLOW_ENV_NAME}" if a == f"--env={ENV_NAME}" else a for a in sf_argv]
    follow = {k: getattr(follow_env, k) for k in ("REPLAN_S", "SIGMA_FT", "ALPHA", "FOLLOW_DIM")}
    write_run_metadata(os.path.join(run_dir, "dogfight_run"), config_to_dict(cfg),
                       extra={"trainer": "sample_factory", "env": "trajs.follow_env", "follow": follow,
                              "sf_argv": sf_argv, "cli": vars(args)})

    register_env(FOLLOW_ENV_NAME, make_follow_env)
    register_dogfight_model()
    parser, _ = parse_sf_args(argv=sf_argv, evaluation=False)
    add_dogfight_args(parser)
    sf_cfg = parse_full_cfg(parser, argv=sf_argv)
    sf_cfg, runner = make_runner(sf_cfg)
    runner.register_observer(LeagueSnapshotObserver(snapshot_dir, cfg.league_snapshot_freq, _activation_name(cfg)))
    status = runner.init()
    if status == ExperimentStatus.SUCCESS:
        status = runner.run()
    final_path = os.path.join(run_dir, "final_policy.pt")
    steps = export_latest_checkpoint(Learner.checkpoint_dir(sf_cfg, 0), final_path, _activation_name(cfg))
    print(f"final policy ({steps} env steps) -> {final_path}")
    return status


if __name__ == "__main__":
    sys.exit(main())
