import argparse
import os
import torch
import zipfile
import io
from pathlib import Path
import supersuit as ss
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from tasks.dogfight.dogfight import SelfPlayDogfightEnv
from tasks.callbacks import (
    DogfightMetricsCallback,
    FullStateCheckpointCallback,
    LeagueSnapshotCallback,
    NoiseProgressCallback,
    TimedPPO,
    load_rng_state,
)
from tasks.dogfight.noise_config import NoiseConfig
from tasks.run_metadata import read_run_metadata
import wandb
from wandb.integration.sb3 import WandbCallback

REPO_ROOT = Path(__file__).resolve().parents[2]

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


def train(checkpoint_prefix=None, total_timesteps=None, num_cpus=6):
    if checkpoint_prefix is None:
        run_id, checkpoint_prefix = latest_checkpoint()
        if checkpoint_prefix is None:
            raise FileNotFoundError(
                "tasks/dogfight/models_checkpoints/ altinda checkpoint bulunamadi."
            )
    else:
        run_id = Path(checkpoint_prefix).parent.name

    checkpoint_dir = str(Path(checkpoint_prefix).parent)
    steps = Path(checkpoint_prefix).name.split("_")[-2]
    vecnormalize_path = f"{checkpoint_dir}/ppo_dogfight_vecnormalize_{steps}_steps.pkl"
    rng_path = f"{checkpoint_dir}/ppo_dogfight_rng_{steps}_steps.pt"

    for path in (checkpoint_prefix + ".zip", vecnormalize_path, rng_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} bulunamadi. Bu checkpoint FullStateCheckpointCallback ile "
                "alinmamis olabilir (eski run'lardan kalma checkpoint'ler icin VecNormalize/RNG dosyalari yok)."
            )

    original = read_run_metadata(checkpoint_dir)
    resumed_timesteps = (
        total_timesteps if total_timesteps is not None else original["total_timesteps"]
    )

    print(
        f"Devam ediliyor: run={run_id}, checkpoint={checkpoint_prefix}.zip\n"
        f"  loaded from config.json: dummy_opponent={original['dummy_opponent']}, "
        f"stack_size={original['stack_size']}, num_vec_envs={original['num_vec_envs']}, "
        f"offensive_gate=({original['offensive_gate_outer_ft']}, {original['offensive_gate_span_ft']})\n"
        f"  total_timesteps: {resumed_timesteps} (original budget: {original['total_timesteps']})"
    )

    tb_log = f"./tasks/dogfight/tensorboard/{run_id}/"

    league_pool_dir = ""
    if original.get("league"):
        league_pool_dir = os.path.join(checkpoint_dir, "opponent_pool")
        if not os.path.isdir(league_pool_dir):
            raise FileNotFoundError(
                f"{league_pool_dir} bulunamadi. league run'i icin opponent pool dizini eksik."
            )
        print(
            f"  league: resuming with existing pool ({league_pool_dir}), "
            f"snapshot_freq={original['league_snapshot_freq']}"
        )

    # Stage 5 noise: resumes on the ramp from the checkpoint's step count
    # (reset_num_timesteps=False below keeps model.num_timesteps continuous).
    noise_cfg = None
    noise_progress_path = ""
    if original.get("noise") is not None:
        noise_cfg = NoiseConfig.from_dict(original["noise"])
        noise_progress_path = os.path.join(checkpoint_dir, "noise_progress.txt")
        with open(noise_progress_path, "w") as f:
            f.write(str(int(steps)))

    env = SelfPlayDogfightEnv(
        render_mode="none",
        reward_weights=original["reward_weights"],
        dummy_opponent=original["dummy_opponent"],
        offensive_gate_outer_ft=original["offensive_gate_outer_ft"],
        offensive_gate_span_ft=original["offensive_gate_span_ft"],
        opponent_behavior=original.get("opponent_behavior", "straight"),
        league_pool_dir=league_pool_dir,
        stack_size=original["stack_size"],
        symmetric_wez=original.get("symmetric_wez", False),
        ic_mode=original.get("ic_mode", "random"),
        use_temporal_stack=original.get("use_temporal_stack", False),
        temporal_stack_lags=original.get("temporal_stack_lags"),
        noise_cfg=noise_cfg,
        noise_progress_path=noise_progress_path,
        # Training reads only episode aggregates (DogfightMetricsCallback);
        # skipping per-step infos avoids ~1KB/env/step of IPC + deepcopy.
        info_mode="episode",
    )
    env = ss.black_death_v3(env)
    env = ss.frame_stack_v1(env, stack_size=original["stack_size"])
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(
        env,
        num_vec_envs=original["num_vec_envs"],
        num_cpus=num_cpus,
        base_class="stable_baselines3",
    )
    env = VecMonitor(env)
    env = VecNormalize.load(vecnormalize_path, env)
    env.training = True

    load_rng_state(rng_path)

    run = wandb.init(
        project="f16-dogfight-selfplay",
        sync_tensorboard=True,
        monitor_gym=True,
    )

    model = TimedPPO.load(
        checkpoint_prefix, env=env, device=original.get("device", "auto")
    )
    model.tensorboard_log = tb_log

    global_save_freq = 5_000_000
    real_save_freq = max(1, global_save_freq // env.num_envs)

    checkpoint_callback = FullStateCheckpointCallback(
        save_freq=real_save_freq,
        save_path=checkpoint_dir,
        name_prefix="ppo_dogfight",
        save_vecnormalize=True,
    )
    metrics_callback = DogfightMetricsCallback()

    callbacks = [checkpoint_callback, WandbCallback(), metrics_callback]
    if noise_cfg is not None:
        callbacks.append(NoiseProgressCallback(noise_progress_path, noise_cfg.ramp_steps))
    if original.get("league"):
        league_save_freq = max(1, original["league_snapshot_freq"] // env.num_envs)
        callbacks.append(
            LeagueSnapshotCallback(
                save_freq=league_save_freq, pool_dir=league_pool_dir, verbose=1
            )
        )

    # config.json in checkpoint_dir is left untouched — it's the original launch
    # snapshot, not a running log of resume events.
    model.learn(
        total_timesteps=resumed_timesteps,
        reset_num_timesteps=False,
        callback=callbacks,
    )

    model.save("tasks/dogfight/ppo_dogfight_final")
    # Shut down the SuperSuit worker processes: left open, they keep the
    # interpreter alive after training and the job holds its node until
    # the SLURM time limit (Exp 13.0's SB3 arm sat idle ~5.5h this way).
    env.close()
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "Checkpoint prefix without extension, e.g. "
            "tasks/dogfight/models_checkpoints/<run_id>/ppo_dogfight_500000_steps. "
            "Defaults to the latest checkpoint of the most recent run."
        ),
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Extend the training budget. Defaults to the original run's config.json total_timesteps.",
    )
    parser.add_argument("--num-cpus", type=int, default=6)
    args = parser.parse_args()
    train(
        checkpoint_prefix=args.checkpoint,
        total_timesteps=args.total_timesteps,
        num_cpus=args.num_cpus,
    )
