import argparse
import os
import pickle
import shutil
from datetime import datetime
import supersuit as ss
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from tasks.dogfight.dogfight import SelfPlayDogfightEnv
from tasks.dogfight.experiment_config import config_to_dict, load_experiment_config
from tasks.callbacks import (
    DogfightMetricsCallback,
    FullStateCheckpointCallback,
    LeagueSnapshotCallback,
    NoiseProgressCallback,
    TimedPPO,
)
from tasks.dogfight.noise_config import NoiseConfig
from tasks.run_metadata import write_run_metadata
import wandb
from wandb.integration.sb3 import WandbCallback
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

# SuperSuit black_death_v3 bug fix: env_is_done uses AND instead of OR between
# terminations/truncations, so a plain termination (e.g. a crash) never flags
# done on its own step -- the real terminal reward/info lands one step early
# (mislabeled as non-terminal), then a zero-reward ghost step follows before
# reset. Patches the OR; harmless no-op if upstream ever fixes it upstream.
# Also keeps terminations and truncations apart (the original returned the same
# dict for both) so the time-limit fix below can tell a timeout from a crash.
# Keep both SuperSuit patches identical in ppo_training.py and cont_train.py
# (tasks/test_supersuit_patches.py checks this).
import numpy as _np
from supersuit.multiagent_wrappers.black_death import black_death_par as _BlackDeathPar
from supersuit.vector.sb3_vector_wrapper import SB3VecEnvWrapper as _SB3VecEnvWrapper

def _patched_black_death_step(self, actions):
    active_actions = {agent: actions[agent] for agent in self.env.agents}
    obss, rews, terms, truncs, infos = self.env.step(active_actions)
    black_obs = {a: _np.zeros_like(self.observation_space(a).low) for a in self.agents if a not in obss}
    black_rews = {a: 0.0 for a in self.agents if a not in obss}
    black_infos = {a: {} for a in self.agents if a not in obss}
    terminations = _np.fromiter(terms.values(), dtype=bool)
    truncations = _np.fromiter(truncs.values(), dtype=bool)
    env_is_done = (terminations | truncations).all()
    total_obs = {**black_obs, **obss}
    total_rews = {**black_rews, **rews}
    total_infos = {**black_infos, **infos}
    # When the episode ends, an agent that really ended (crash, kill) or was
    # already dead (black death) is a termination; one still flying when the
    # time limit hit is a truncation. A same-step termination wins.
    total_terms = {a: bool(env_is_done and (terms.get(a, False) or a not in obss)) for a in self.agents}
    total_truncs = {a: bool(env_is_done and not total_terms[a]) for a in self.agents}
    if env_is_done:
        self.agents.clear()
    return total_obs, total_rews, total_terms, total_truncs, total_infos
_BlackDeathPar.step = _patched_black_death_step

# SuperSuit time-limit fix: SB3VecEnvWrapper folds truncations into SB3's single
# `dones` array without setting info["TimeLimit.truncated"], so SB3 treated the
# 180 s limit like a crash (future return 0). Flag truncation-only endings so
# SB3's rollout bootstraps them with gamma * V(terminal_observation)
# (Pardo et al. 2018, "Time Limits in Reinforcement Learning").
def _patched_sb3_step_wait(self):
    observations, rewards, terminations, truncations, infos = self.venv.step_wait()
    dones = _np.logical_or(terminations, truncations)
    for i in range(len(dones)):
        if truncations[i] and not terminations[i]:
            infos[i]["TimeLimit.truncated"] = True
    return observations, rewards, dones, infos
_SB3VecEnvWrapper.step_wait = _patched_sb3_step_wait


def _vecnormalize_path(checkpoint_prefix):
    # FullStateCheckpointCallback naming: ppo_dogfight_<N>_steps.zip sits next to
    # ppo_dogfight_vecnormalize_<N>_steps.pkl (same convention cont_train.py uses).
    prefix = os.path.basename(checkpoint_prefix)
    steps = prefix.removeprefix("ppo_dogfight_").removesuffix("_steps")
    path = os.path.join(
        os.path.dirname(checkpoint_prefix), f"ppo_dogfight_vecnormalize_{steps}_steps.pkl"
    )
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No VecNormalize stats next to init_from_checkpoint: {path}"
        )
    return path


def train(experiment_name="current", num_cpus=6):
    cfg = load_experiment_config(experiment_name)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    tb_log = f"./tasks/dogfight/tensorboard/{run_id}/"

    checkpoint_dir = f"./tasks/dogfight/models_checkpoints/{run_id}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Dynamic-league self-play: the opponent pool lives under the run's checkpoint
    # dir (a path, not a science knob, so it's derived here rather than in the
    # YAML). Seed it with the warm-start checkpoint so an opponent exists from
    # step 0; the LeagueSnapshotCallback grows it during training.
    league_pool_dir = ""
    if cfg.league:
        league_pool_dir = os.path.join(checkpoint_dir, "opponent_pool")
        os.makedirs(league_pool_dir, exist_ok=True)
        shutil.copy(
            f"{cfg.init_from_checkpoint}.zip",
            os.path.join(league_pool_dir, "snap_000000000000.zip"),
        )
        # Stage 5: extra clean-trained "legacy" opponents (noise-group classification
        # in noise_config.opponent_group goes by the snap_legacy_ prefix).
        for prefix in cfg.league_extra_seeds:
            shutil.copy(
                f"{prefix}.zip",
                os.path.join(
                    league_pool_dir,
                    f"snap_legacy_{os.path.basename(os.path.dirname(prefix))}_{os.path.basename(prefix)}.zip",
                ),
            )

    # Stage 5 noise: the ramp position is shared with the env workers through a small
    # file the NoiseProgressCallback keeps updated (see tasks/callbacks.py).
    noise_cfg = None
    noise_progress_path = ""
    if cfg.noise is not None:
        noise_cfg = NoiseConfig.from_dict(cfg.noise)
        noise_progress_path = os.path.join(checkpoint_dir, "noise_progress.txt")
        with open(noise_progress_path, "w") as f:
            f.write("0")

    env = SelfPlayDogfightEnv(
        render_mode="none",
        reward_weights=cfg.reward_weights,
        dummy_opponent=cfg.dummy_opponent,
        offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
        offensive_gate_span_ft=cfg.offensive_gate_span_ft,
        opponent_behavior=cfg.opponent_behavior,
        league_pool_dir=league_pool_dir,
        stack_size=cfg.stack_size,
        symmetric_wez=cfg.symmetric_wez,
        ic_mode=cfg.ic_mode,
        use_temporal_stack=cfg.use_temporal_stack,
        temporal_stack_lags=cfg.temporal_stack_lags,
        noise_cfg=noise_cfg,
        noise_progress_path=noise_progress_path,
        # Training reads only episode aggregates (DogfightMetricsCallback);
        # skipping per-step infos avoids ~1KB/env/step of IPC + deepcopy.
        info_mode="episode",
    )

    env = ss.black_death_v3(env)
    env = ss.frame_stack_v1(env, stack_size=cfg.stack_size)
    env = ss.pettingzoo_env_to_vec_env_v1(env)

    env = ss.concat_vec_envs_v1(
        env, num_vec_envs=cfg.num_vec_envs, num_cpus=num_cpus, base_class="stable_baselines3"
    )
    env = VecMonitor(env)
    if cfg.init_from_checkpoint:
        # Warm start: carry the source run's reward-normalization statistics so the
        # loaded value function sees rewards on the scale it was trained against.
        # VecNormalize.load re-binds to the new venv (num_vec_envs may differ).
        vecnorm_path = _vecnormalize_path(cfg.init_from_checkpoint)
        try:
            env = VecNormalize.load(vecnorm_path, env)
        except AssertionError:
            # Observation width differs from the source run's (e.g. widening
            # the stack for a new temporal_stack_lags) -- VecNormalize.load's
            # shape check fails, but the reward-normalization stats it stores
            # (ret_rms) don't depend on observation width (norm_obs=False
            # throughout this pipeline). Build fresh and port just those over.
            with open(vecnorm_path, "rb") as f:
                old_vecnorm = pickle.load(f)
            env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=cfg.clip_reward)
            env.ret_rms = old_vecnorm.ret_rms
        env.training = True
        env.clip_reward = cfg.clip_reward
    else:
        env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=cfg.clip_reward)

    write_run_metadata(
        checkpoint_dir,
        config_to_dict(cfg),
        extra={"experiment_name": experiment_name, "num_cpus": num_cpus, "run_id": run_id},
    )

    run = wandb.init(
        project="f16-dogfight-selfplay",
        config=config_to_dict(cfg),
        sync_tensorboard=True,
        monitor_gym=True,
    )

    global_save_freq = 5_000_000
    real_save_freq = max(1, global_save_freq // env.num_envs)

    checkpoint_callback = FullStateCheckpointCallback(
        save_freq=real_save_freq,
        save_path=checkpoint_dir,
        name_prefix="ppo_dogfight",
        save_vecnormalize=True,
    )

    metrics_callback = DogfightMetricsCallback()

    if cfg.init_from_checkpoint:
        # Warm start: weights + optimizer state come from the checkpoint; every PPO
        # hyperparameter is overridden from this experiment's config so the yaml
        # stays the single source of truth (e.g. the source run's n_steps must not
        # leak in from the zip).
        model = TimedPPO.load(
            cfg.init_from_checkpoint,
            env=env,
            verbose=1,
            learning_rate=cfg.lr,
            n_steps=cfg.n_steps,
            n_epochs=cfg.n_epochs,
            ent_coef=cfg.ent_coef,
            batch_size=cfg.batch_size,
            gamma=cfg.gamma,
            device=cfg.device,
            tensorboard_log=tb_log,
        )
        if cfg.reset_log_std is not None:
            # One-shot exploration kick: overwrite the loaded (collapsed) std in
            # place so the optimizer keeps referencing the same Parameter. The
            # stale Adam moment for log_std is a minor second-order effect.
            import math
            import torch

            new_log_std = math.log(cfg.reset_log_std)
            with torch.no_grad():
                model.policy.log_std.data.fill_(new_log_std)
            print(
                f"[warm-start] reset policy log_std to log({cfg.reset_log_std}) "
                f"= {new_log_std:.4f} (std={cfg.reset_log_std})"
            )
    else:
        model = TimedPPO(
            "MlpPolicy",
            env,
            policy_kwargs=dict(activation_fn=cfg.activation_fn, net_arch=cfg.net_arch),
            verbose=1,
            learning_rate=cfg.lr,
            n_steps=cfg.n_steps,
            n_epochs=cfg.n_epochs,
            ent_coef=cfg.ent_coef,
            batch_size=cfg.batch_size,
            gamma=cfg.gamma,
            device=cfg.device,
            tensorboard_log=tb_log,
        )

    callbacks = [checkpoint_callback, WandbCallback(), metrics_callback]
    if noise_cfg is not None:
        callbacks.append(NoiseProgressCallback(noise_progress_path, noise_cfg.ramp_steps))
    if cfg.league:
        league_save_freq = max(1, cfg.league_snapshot_freq // env.num_envs)
        callbacks.append(
            LeagueSnapshotCallback(
                save_freq=league_save_freq, pool_dir=league_pool_dir, verbose=1
            )
        )

    model.learn(total_timesteps=cfg.total_timesteps, callback=callbacks)

    model.save("tasks/dogfight/ppo_dogfight_final")
    # Shut down the SuperSuit worker processes: left open, they keep the
    # interpreter alive after training and the job holds its node until
    # the SLURM time limit (Exp 13.0's SB3 arm sat idle ~5.5h this way).
    env.close()
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        nargs="?",
        default="current",
        help="Experiment name (tasks/dogfight/configs/<name>.yaml) or a path to a config YAML file.",
    )
    parser.add_argument("--num-cpus", type=int, default=6)
    args = parser.parse_args()
    train(experiment_name=args.experiment, num_cpus=args.num_cpus)
