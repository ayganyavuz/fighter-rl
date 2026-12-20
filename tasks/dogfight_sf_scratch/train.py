"""Train the dogfight policy with Sample Factory, from the same experiment YAMLs
as tasks.dogfight_sf_scratch.ppo_training.

    .venv-sf/bin/python -m tasks.dogfight_sf_scratch.train <name-or-yaml> --num-workers 32 [--async-rl]

Hyperparameters are mapped so a synchronous run (--no-async-rl, the default)
matches SB3 PPO as closely as Sample Factory allows: rollout == n_steps (same
GAE horizon), n_steps * num_vec_envs samples per update split into
batch_size minibatches, SB3's clip range / grad-norm / vf coef defaults, no
observation normalization. Known remaining differences: Sample Factory
normalizes returns (running mean/std) where SB3 used VecNormalize reward scaling
with clip_reward, and with --async-rl experience is collected under policy lag.

League: the opponent pool lives in <train_dir>/<experiment>/opponent_pool as
DogfightPolicyNet .pt snapshots, seeded with init_from_checkpoint and grown every
league_snapshot_freq env steps by LeagueSnapshotObserver (tasks/dogfight_sf_scratch/league.py).
"""

import argparse
import glob
import os
import sys
from datetime import datetime

from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.algo.utils.misc import ExperimentStatus
from sample_factory.train import make_runner
from sample_factory.utils.utils import str2bool

from tasks.dogfight_sf_scratch.experiment_config import config_to_dict, load_experiment_config, team_zeroes_inputs
from tasks.dogfight_sf_scratch.observation import DEFAULT_LAGS
from tasks.dogfight_sf_scratch.policy_net import load_policy
from tasks.dogfight_sf_scratch.env_wrapper import DogfightSFEnv
from tasks.dogfight_sf_scratch.team_dogfight import team_start_policy
from tasks.dogfight_sf_scratch.team_env_wrapper import MAX_BLUE, TeamDogfightSFEnv
from sample_factory.algo.learning.learner import Learner
from tasks.dogfight_sf_scratch.bot_eval import BotEvalObserver, EarlyExitObserver, run_final_eval
from tasks.dogfight_sf_scratch.league import (LeagueSnapshotObserver, NoiseProgressObserver, export_checkpoint,
                                              export_latest_checkpoint)
from tasks.dogfight_sf_scratch.rollback_store import checkpoint_dir, checkpoint_env_steps, latest_checkpoint
from tasks.dogfight_sf_scratch.noise_wiring import progress_path, seed_legacy_opponents, write_progress
from tasks.dogfight_sf_scratch.model import register_dogfight_model
from tasks.dogfight_sf_scratch.pfsp_gate import PfspGate
from tasks.dogfight_sf_scratch.pool_gate import PoolGate
from tasks.dogfight_sf_scratch.pool_weights import weights_path
from tasks.run_metadata import write_run_metadata

ENV_NAME = "dogfight"


def _activation_name(cfg):
    return cfg.activation_fn.__name__.lower()  # torch.nn.ReLU -> "relu"


def env_kwargs_from_config(cfg, pool_dir):
    return dict(
        reward_weights=cfg.reward_weights,
        dummy_opponent=cfg.dummy_opponent,
        offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
        offensive_gate_span_ft=cfg.offensive_gate_span_ft,
        opponent_behavior=cfg.opponent_behavior,
        league_pool_dir=pool_dir if cfg.league else "",
        symmetric_wez=cfg.symmetric_wez,
        ic_mode=cfg.ic_mode,
        temporal_stack_lags=cfg.temporal_stack_lags,
        obs_version=cfg.obs_version,
        use_rudder=cfg.use_rudder,
        tracking_steps_to_win=cfg.tracking_steps_to_win,
        engagement_rules=cfg.engagement_rules,
        opp_lock_deg=cfg.opp_lock_deg,
        proximity_all_aspects=cfg.proximity_all_aspects,
        collision_risk=cfg.collision_risk,
        collision_radius_ft=cfg.collision_radius_ft,
        proximity_inner_ft=cfg.proximity_inner_ft,
        proximity_outer_ft=cfg.proximity_outer_ft,
        cpa_full_ft=cfg.cpa_full_ft,
        cpa_zero_ft=cfg.cpa_zero_ft,
        scripted_behaviors=cfg.scripted_behaviors,
        bot_wez=cfg.bot_wez,
        **({} if cfg.ic_mixed_weights is None else {"ic_mixed_weights": cfg.ic_mixed_weights}),
        **({} if cfg.ic_geometry is None else {"ic_geometry": cfg.ic_geometry}),
        scripted_weights=cfg.scripted_weights,
        kill_rule=cfg.kill_rule,
        kill_area_ref_m2=cfg.kill_area_ref_m2,
        **({} if cfg.scripted_prob is None else {"scripted_prob": cfg.scripted_prob}),
        # Exp 24.4: episodes whose opponent changes during the episode (None = one opponent per episode, as before)
        **({} if cfg.switching is None else {
            "switch_prob": cfg.switching["prob"],
            **{f"switch_{key}": tuple(cfg.switching[key]) for key in ("bot_s", "other_s") if key in cfg.switching}}),
        # Stage 5: noise plan per episode from the ramp position (None = no noise, identical to before)
        noise_cfg=cfg.noise,
        noise_progress_path=progress_path(pool_dir) if cfg.noise is not None else "",
        pool_weights_path=weights_path(pool_dir) if ((cfg.pool_gate or {}).get("weighting") or cfg.pfsp is not None) else "",
    )


def make_dogfight_env(full_env_name, sf_cfg, env_config, render_mode=None):
    exp_cfg = load_experiment_config(sf_cfg.dogfight_config)
    env_id = getattr(env_config, "env_id", None) if env_config is not None else None
    seed = None if env_id is None else (sf_cfg.seed or 0) * 100_003 + env_id
    if exp_cfg.team is not None:
        return TeamDogfightSFEnv(
            env_kwargs_from_config(exp_cfg, sf_cfg.dogfight_pool_dir), exp_cfg.team, sf_cfg.dogfight_pool_dir,
            seed=seed, action_bound_penalty=exp_cfg.action_bound_penalty,
        )
    return DogfightSFEnv(
        env_kwargs_from_config(exp_cfg, sf_cfg.dogfight_pool_dir), seed=seed,
        action_bound_penalty=exp_cfg.action_bound_penalty,
    )


def register_components():
    register_env(ENV_NAME, make_dogfight_env)
    register_dogfight_model()


def add_dogfight_args(parser):
    p = parser
    p.add_argument("--dogfight_config", type=str, required=True, help="experiment YAML (name or path)")
    p.add_argument("--dogfight_pool_dir", type=str, default="", help="league opponent pool dir")
    p.add_argument("--dogfight_init_policy", type=str, default="", help="SB3 .zip or DogfightPolicyNet .pt")
    p.add_argument("--dogfight_anchor_policy", type=str, default="", help="anchor_kl.py: the frozen policy")
    p.add_argument("--dogfight_anchor_coeff", type=float, default=0.0)
    p.add_argument("--dogfight_reset_log_std", type=float, default=None)
    p.add_argument("--dogfight_activation", type=str, default="relu")
    p.add_argument("--dogfight_pi_layers", type=int, nargs="*", default=[256, 128, 64])
    p.add_argument("--dogfight_vf_layers", type=int, nargs="*", default=[256, 256, 128])
    p.add_argument("--dogfight_zero_team_inputs", type=str2bool, default=False,
                   help="team run from a 1v1 policy: zero the extra enemy / friend input weights")
    p.add_argument("--dogfight_lags", type=int, nargs="*", default=list(DEFAULT_LAGS))
    p.add_argument("--dogfight_count_valid_only", type=str2bool, default=False,
                   help="env_steps count only valid samples (team runs: dead / empty slots excluded)")
    p.add_argument("--dogfight_learner_threads", type=int, default=16)
    p.add_argument("--dogfight_inference_threads", type=int, default=4)


def build_sf_argv(cfg, args, experiment, train_dir, pool_dir):
    # team runs: MAX_BLUE agent slots per env, each one a sample per step (inactive ones are masked)
    samples_per_update = cfg.n_steps * cfg.num_vec_envs * (MAX_BLUE if cfg.team is not None else 1)
    if samples_per_update % cfg.batch_size:
        raise ValueError(f"n_steps*num_vec_envs={samples_per_update} not divisible by batch_size={cfg.batch_size}")
    if cfg.num_vec_envs % args.num_workers:
        raise ValueError(f"num_vec_envs={cfg.num_vec_envs} not divisible by --num-workers={args.num_workers}")
    envs_per_worker = cfg.num_vec_envs // args.num_workers
    if envs_per_worker % args.worker_num_splits:
        raise ValueError(f"{envs_per_worker} envs/worker not divisible by worker_num_splits={args.worker_num_splits}")

    argv = [
        f"--env={ENV_NAME}",
        f"--experiment={experiment}",
        f"--train_dir={train_dir}",
        "--device=cpu" if args.device == "cpu" else "--device=gpu",
        f"--num_workers={args.num_workers}",
        f"--num_envs_per_worker={envs_per_worker}",
        f"--worker_num_splits={args.worker_num_splits}",
        f"--rollout={args.rollout or cfg.n_steps}",
        f"--batch_size={cfg.batch_size}",
        f"--num_batches_per_epoch={samples_per_update // cfg.batch_size}",
        f"--num_epochs={cfg.n_epochs}",
        f"--learning_rate={cfg.lr}",
        f"--gamma={cfg.gamma}",
        "--gae_lambda=0.95",
        "--ppo_clip_ratio=0.2",
        "--value_loss_coeff=0.5",
        f"--exploration_loss_coeff={cfg.ent_coef}",
        "--max_grad_norm=0.5",
        "--normalize_input=False",
        "--normalize_returns=True",
        "--use_rnn=False",
        # SB3 starts all envs together; Sample Factory's default instead burns
        # env_i * rollout warm-up steps per env (~500k steps/worker at rollout=1024).
        "--decorrelate_envs_on_one_worker=False",
        "--adaptive_stddev=False",
        f"--async_rl={args.async_rl}",
        f"--train_for_env_steps={args.total_steps or cfg.total_timesteps}",
        "--save_every_sec=600",
        "--keep_checkpoints=3",
        f"--seed={args.seed}",
        f"--dogfight_config={args.experiment_yaml}",
        f"--dogfight_pool_dir={pool_dir}",
        f"--dogfight_activation={_activation_name(cfg)}",
        f"--dogfight_learner_threads={args.learner_threads}",
        f"--dogfight_inference_threads={args.inference_threads}",
        "--dogfight_pi_layers", *map(str, cfg.net_arch["pi"]),
        "--dogfight_vf_layers", *map(str, cfg.net_arch["vf"]),
    ]
    if cfg.init_from_checkpoint:
        argv.append(f"--dogfight_init_policy={cfg.init_from_checkpoint}")
    if cfg.reset_log_std is not None:
        argv.append(f"--dogfight_reset_log_std={cfg.reset_log_std}")
    if cfg.anchor_kl is not None:
        argv += [f"--dogfight_anchor_policy={cfg.anchor_kl['policy']}", f"--dogfight_anchor_coeff={cfg.anchor_kl['coeff']}"]
    if cfg.team is not None:
        argv.append("--dogfight_count_valid_only=True")
    if cfg.team is not None and cfg.init_from_checkpoint:
        if cfg.obs_version != "v3":
            raise ValueError("team runs use observation v3")
        argv += [f"--dogfight_zero_team_inputs={team_zeroes_inputs(cfg.team)}", "--dogfight_lags",
                 *map(str, cfg.temporal_stack_lags or DEFAULT_LAGS)]
    return argv


def copy_pool_history(dirs, dest, skip=None):
    """Exp 29: the league snapshots of the earlier stages (their opponent_pool dirs, oldest first; snap_0, a stage's start, and
    their own copied history left out), copied under names unique across the stages (<stage dir>_<file stem>.pt) so they
    join this stage's pool as league_extra_seeds (snap_legacy_<name>.pt) and go through the PFSP gate's first round.
    skip: this stage's start policy (init_from_checkpoint). A snapshot with the same bytes is left out: the start is
    already in the pool as snap_000000000000.pt (a stage's output, rollback_best.pt, is a copy of one of its snapshots)."""
    import filecmp
    import glob
    import shutil
    os.makedirs(dest, exist_ok=True)
    out = []
    for d in dirs:
        stage = os.path.basename(os.path.dirname(os.path.normpath(d)))
        paths = [p for p in sorted(glob.glob(os.path.join(d, "snap_*.pt")))
                 if os.path.basename(p) != "snap_000000000000.pt" and not os.path.basename(p).startswith("snap_legacy_")]
        if not paths:
            raise FileNotFoundError(f"team.pool_history: no snapshots in '{d}'")
        for p in paths:
            if skip is not None and os.path.isfile(skip) and filecmp.cmp(p, skip, shallow=False):
                print(f"pool_history: skipped {stage}/{os.path.basename(p)} (the same file as the start policy, "
                      f"already snap_000000000000.pt)")
                continue
            target = os.path.join(dest, f"{stage}_{os.path.splitext(os.path.basename(p))[0]}.pt")
            shutil.copy2(p, target)
            out.append(target)
    return out


def sliced_shutdown_ok(status, ran, sliced, steps, total_steps):
    """Exp 29: Sample Factory sometimes fails while stopping (its _on_everything_stopped runs twice: 'list' object has no
    attribute 'items') after the training itself finished. A slice whose run started and whose newest checkpoint reached
    --total-steps is done; any other failure stays a failure."""
    return (sliced and ran and status != ExperimentStatus.SUCCESS and steps is not None and total_steps is not None
            and steps >= total_steps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment_yaml", help="tasks/dogfight_sf_scratch/configs/<name>.yaml name, or a path")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--worker-num-splits", type=int, default=2)
    ap.add_argument("--rollout", type=int, default=None, help="default: n_steps (SB3-equivalent GAE horizon)")
    ap.add_argument("--async-rl", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--total-steps", type=int, default=None, help="override total_timesteps (e.g. benchmarks)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None,
                    help="run directory name under --train-dir (default <config name>_<timestamp>). "
                    "The stage chain uses the bare config name so the next stage's "
                    "init_from_checkpoint path is static.")
    # Machine-resource knobs (like --num-cpus for SB3), not science knobs.
    ap.add_argument("--learner-threads", type=int, default=16, help="torch threads in the CPU learner")
    ap.add_argument("--inference-threads", type=int, default=4, help="torch threads in the inference worker")
    ap.add_argument("--train-dir", default="tasks/dogfight_sf_scratch/train_dir")
    ap.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False,
                    help="log training curves and bot evaluations to Weights & Biases (needs `wandb login`)")
    ap.add_argument("--wandb-project", default="f16-dogfight-v2-scratch")
    ap.add_argument("--wandb-group", default="stage1-chain")
    # Scripted-bot evaluation (bot_eval.py); procs are a machine-resource knob like --num-workers.
    ap.add_argument("--eval-every-steps", type=int, default=50_000_000,
                    help="evaluate against the six scripted bots every N env steps (0 = off); "
                    "uses the first policy snapshot past each boundary")
    ap.add_argument("--eval-episodes", type=int, default=10, help="episodes per (bot, initial-condition) cell")
    ap.add_argument("--eval-procs", type=int, default=8)
    # Exp 24.8 (rollback_runner.py runs these, one slice per call): --sliced stops the league's own 5M boundary snapshots and
    # instead stages the finished slice's checkpoint as the snapshot (pool_staging, not yet in the pool); --resume continues
    # a run dir the controller restored: the pool is not seeded again, the PFSP members are read from pfsp_state.json and
    # the staged snapshot goes through the gate while this slice trains. Both need the PFSP league.
    ap.add_argument("--sliced", action="store_true")
    ap.add_argument("--resume", action="store_true")
    # Exp 29 (team_rollback_runner.py): a rollback to the start of a stage starts again from this policy file (the init
    # checkpoint with a raised log_std) instead of the config's init_from_checkpoint
    ap.add_argument("--init-from", default=None)
    args = ap.parse_args()

    cfg = load_experiment_config(args.experiment_yaml)
    if args.init_from:
        cfg.init_from_checkpoint = args.init_from
    experiment = args.run_name or f"{cfg.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join(args.train_dir, experiment)
    pool_dir = os.path.join(run_dir, "opponent_pool")
    os.makedirs(pool_dir, exist_ok=True)
    # Non-league runs keep the same periodic .pt snapshots (evaluation checkpoints) in
    # their own dir -- not the pool dir, which env workers sample opponents from.
    snapshot_dir = pool_dir if cfg.league else os.path.join(run_dir, "policy_snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "dogfight_run"), exist_ok=True)

    gate = None
    if cfg.pool_gate is not None:  # pool_gate.py: snapshots and seed opponents must beat the Han tree to join the pool
        gate = PoolGate(run_dir, args.experiment_yaml, cfg.pool_gate["min_win"],
                        cfg.pool_gate.get("workers", args.eval_procs), cfg.pool_gate.get("ic_episodes"), log=print,
                        seed_min_win=cfg.pool_gate.get("seed_min_win"), weighting=cfg.pool_gate.get("weighting"),
                        weights_file=weights_path(pool_dir))
    elif cfg.pfsp is not None and cfg.team is not None:  # Exp 29: the team gate (team_pfsp_gate.py)
        from tasks.dogfight_sf_scratch.team_pfsp_gate import TeamPfspGate
        gate = TeamPfspGate(run_dir, args.experiment_yaml, pool_dir, weights_path(pool_dir),
                            cfg.pfsp.get("workers", args.eval_procs),
                            params={k: v for k, v in cfg.pfsp.items() if k != "workers"}, ic_mix=cfg.team.get("ic_mix"),
                            init_path=cfg.init_from_checkpoint, log=print)
    elif cfg.pfsp is not None:  # pfsp_gate.py: the pool is drawn with 0.5 P_bot + 0.5 P_PFSP, nobody is rejected
        gate = PfspGate(run_dir, args.experiment_yaml, pool_dir, weights_path(pool_dir),
                        cfg.pfsp.get("workers", args.eval_procs),
                        params={k: v for k, v in cfg.pfsp.items() if k != "workers"}, log=print)

    if (args.sliced or args.resume) and not isinstance(gate, PfspGate):
        raise SystemExit("--sliced / --resume need a config with the pfsp league")
    if args.resume:
        if not os.path.exists(os.path.join(pool_dir, "snap_000000000000.pt")):
            raise SystemExit(f"--resume: {pool_dir} has no snap_000000000000.pt (nothing to resume)")
        gate.load_state()
        staged = gate.submit_staged()
        if cfg.noise is not None:  # a rollback restored an earlier checkpoint: the ramp goes back with it from the first episode
            write_progress(progress_path(pool_dir), checkpoint_env_steps(latest_checkpoint(checkpoint_dir(run_dir))))
        print(f"resume: {len(gate.members)} pool members, staged snapshots submitted to the gate: {staged}")
    elif cfg.league:
        # Seed the pool with the warm-start policy as-is (reset_log_std only
        # re-inflates the learner), mirroring ppo_training's snap_000000000000.zip.
        seed = load_policy(cfg.init_from_checkpoint, _activation_name(cfg))
        if cfg.team is not None and team_zeroes_inputs(cfg.team):  # 1v1 warm start: zeroed like the learner (model.py)
            seed = team_start_policy(seed, cfg.temporal_stack_lags or DEFAULT_LAGS)
        seed.save_pt(os.path.join(pool_dir, "snap_000000000000.pt"))
        extras = list(cfg.league_extra_seeds)
        if cfg.team is not None and cfg.team.get("pool_history"):
            extras += copy_pool_history(cfg.team["pool_history"], os.path.join(run_dir, "history_seeds"),
                                        skip=cfg.init_from_checkpoint)
        if gate is not None:
            # the same test as for the snapshots, once, with every core idle; the init policy is only scored
            scores = gate.check(list(extras) + [cfg.init_from_checkpoint], workers=args.num_workers,
                                exempt=[cfg.init_from_checkpoint])
            extras = [p for p in extras if scores[p][1]]
        if extras:  # clean-trained "legacy" opponents (Stage 5 pool, STAGE5_DESIGN.md section 7)
            seed_legacy_opponents(pool_dir, extras, _activation_name(cfg))
        if cfg.noise is not None:
            write_progress(progress_path(pool_dir), 0)

    sf_argv = build_sf_argv(cfg, args, experiment, args.train_dir, pool_dir)
    # Not run_dir/config.json: Sample Factory owns that file (its own cfg, which
    # it would otherwise load as an "existing experiment" config and overwrite).
    write_run_metadata(
        os.path.join(run_dir, "dogfight_run"),
        config_to_dict(cfg),
        extra={"trainer": "sample_factory", "sf_argv": sf_argv, "cli": vars(args)},
    )

    if args.wandb:
        # Not Sample Factory's --with_wandb: its init passes Settings(start_method="fork"),
        # which wandb >= 0.2x rejects. Initialised before the runner so the tensorboard
        # summaries it creates are synced; bot evaluations log into the same run.
        import wandb

        wandb.init(
            project=args.wandb_project, group=args.wandb_group, job_type=cfg.name, name=experiment,
            id=experiment, resume="allow", config=config_to_dict(cfg), sync_tensorboard=True,
            dir=run_dir,
        )

    register_components()
    parser, _ = parse_sf_args(argv=sf_argv, evaluation=False)
    add_dogfight_args(parser)
    sf_cfg = parse_full_cfg(parser, argv=sf_argv)
    sf_cfg, runner = make_runner(sf_cfg)
    # sliced: no snapshot boundary inside a slice (the slice end is the boundary); the observer still polls the gate
    runner.register_observer(
        LeagueSnapshotObserver(snapshot_dir, 10**15 if args.sliced else cfg.league_snapshot_freq, _activation_name(cfg),
                               gate=gate)
    )
    if cfg.noise is not None:
        runner.register_observer(NoiseProgressObserver(progress_path(pool_dir)))
    eval_dir = os.path.join(run_dir, "bot_eval")
    early_exit = None
    if cfg.early_exit is not None:
        ee = cfg.early_exit
        early_exit = EarlyExitObserver(
            snapshot_dir, os.path.join(run_dir, "early_exit_eval"), args.experiment_yaml,
            os.path.join(run_dir, "early_exit.json"),
            bots=ee["bots"], every_steps=ee["every_steps"], episodes=ee.get("episodes", 10),
            consecutive=ee.get("consecutive", 3), min_win_rate=ee.get("min_win_rate", 1.0),
            min_bot_win_rate=ee.get("min_bot_win_rate"),
            procs=args.eval_procs,
        )
        runner.register_observer(early_exit)
    bot_eval = None
    if args.eval_every_steps > 0:
        bot_eval = BotEvalObserver(snapshot_dir, eval_dir, args.experiment_yaml, args.eval_every_steps,
                                   args.eval_episodes, args.eval_procs)
        runner.register_observer(bot_eval)
    status = runner.init()
    ran = status == ExperimentStatus.SUCCESS
    if ran:
        status = runner.run()
    for observer in (gate, bot_eval, early_exit):
        if observer is not None:
            observer.finish()
    # The next stage warm-starts from this file (init_from_checkpoint).
    final_path = os.path.join(run_dir, "final_policy.pt")
    steps = export_latest_checkpoint(Learner.checkpoint_dir(sf_cfg, 0), final_path, _activation_name(cfg))
    print(f"final policy ({steps} env steps) -> {final_path}")
    if sliced_shutdown_ok(status, ran, args.sliced, steps, args.total_steps):
        print(f"sliced: Sample Factory ended with status {status} after the slice reached its steps ({steps} >= "
              f"{args.total_steps}): a shutdown error, the slice counts as done")
        status = ExperimentStatus.SUCCESS
    if args.sliced and steps is not None:
        # the slice's snapshot: staged, joins the pool through the gate during the next slice (rollback_store.save_slice keeps it)
        checkpoint = max(glob.glob(os.path.join(Learner.checkpoint_dir(sf_cfg, 0), "checkpoint_*.pth")),
                         key=checkpoint_env_steps)
        staged = os.path.join(gate.staging_dir, f"snap_{checkpoint_env_steps(checkpoint):012d}.pt")
        export_checkpoint(checkpoint, staged, _activation_name(cfg))
        print(f"sliced: snapshot staged -> {staged}")
    if args.eval_every_steps > 0 and steps is not None:
        run_final_eval(args.experiment_yaml, final_path, eval_dir, steps, args.eval_episodes, args.eval_procs)
    if args.wandb:
        wandb.finish()
    return status


if __name__ == "__main__":
    sys.exit(main())
