import os
import random
import time
import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from tasks.dogfight.episode_metrics import REWARD_KEYS, flatten_episode_summary


class TimedPPO(PPO):
    """PPO subclass that logs wall-clock time spent per iteration in rollout
    collection (simulation) vs the gradient update (training), so it's visible
    whether a given run is simulation-bound or training-bound."""

    def collect_rollouts(self, *args, **kwargs):
        t0 = time.perf_counter()
        result = super().collect_rollouts(*args, **kwargs)
        self.logger.record("time/rollout_seconds", time.perf_counter() - t0)
        return result

    def train(self):
        t0 = time.perf_counter()
        super().train()
        self.logger.record("time/train_seconds", time.perf_counter() - t0)


def save_rng_state(path: str) -> None:
    """Save python/numpy/torch RNG state so a resumed run draws the same sample
    sequence instead of just restoring model weights."""
    torch.save(
        {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        path,
    )


def load_rng_state(path: str) -> None:
    rng_state = torch.load(path, weights_only=False)
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch"])
    if rng_state["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_state["torch_cuda"])


class FullStateCheckpointCallback(CheckpointCallback):
    """CheckpointCallback that also persists RNG state (python/numpy/torch)
    alongside the model and VecNormalize stats, so a mid-training checkpoint
    captures everything needed to resume, not just the policy weights."""

    def _on_step(self) -> bool:
        result = super()._on_step()
        if self.n_calls % self.save_freq == 0:
            rng_path = self._checkpoint_path("rng_", extension="pt")
            save_rng_state(rng_path)
            if self.verbose >= 2:
                print(f"Saving RNG state checkpoint to {rng_path}")
        return result


class TimedSAC(SAC):
    """SAC subclass that logs wall-clock time spent per iteration in rollout
    collection (simulation) vs the gradient update (training), so it's visible
    whether a given run is simulation-bound or training-bound."""

    def collect_rollouts(self, *args, **kwargs):
        t0 = time.perf_counter()
        result = super().collect_rollouts(*args, **kwargs)
        self.logger.record("time/rollout_seconds", time.perf_counter() - t0)
        return result

    def train(self, *args, **kwargs):
        t0 = time.perf_counter()
        super().train(*args, **kwargs)
        self.logger.record("time/train_seconds", time.perf_counter() - t0)

class DogfightMetricsCallback(BaseCallback):
    """Logs per-episode metrics, reward-component sums and outcome rates.

    Two info formats: SelfPlayDogfightEnv(info_mode="episode") sends one
    precomputed "episode_summary" on the final step (training, fast path);
    any other env (curriculum, SAC, info_mode="full") sends per-step telemetry,
    which is accumulated here and reduced to the same summary at episode end."""

    REWARD_KEYS = REWARD_KEYS

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.env_data = {}

    def _new_env_data(self):
        return {
            "dists": [],
            "energies": [],
            "tracking": [],
            "jsbsim_times": [],
            "reward_times": [],
            "obs_times": [],
            "rewards": {key: [] for key in self.REWARD_KEYS},
        }

    def _on_step(self) -> bool:
        for i, (info, done) in enumerate(zip(self.locals['infos'], self.locals['dones'])):
            summary = info.get("episode_summary")
            if summary is not None:
                self._log_episode(summary)
            elif "reward_components" in info or "dist_ft" in info:
                summary = self._accumulate_full_info(i, info, done)
                if summary is not None:
                    self._log_episode(summary)
        return True

    def _accumulate_full_info(self, i, info, done):
        """info_mode="full" path: returns the episode summary on a done step."""
        data = self.env_data.setdefault(i, self._new_env_data())
        # At a done step the vec env has already auto-reset, so `info` belongs to
        # the NEXT episode. Opponent attribution must therefore come from the
        # behavior remembered from the finished episode's earlier steps.
        if not done:
            data["behavior"] = info.get("opponent_behavior")
            data["ic_mode"] = info.get("ic_mode")
        # Raw values only: nan_to_num runs once per episode on the whole array
        # (below), not per scalar per step -- per-scalar calls were ~100ms of
        # every 256-env step in profiling, the single largest rollout cost.
        data["dists"].append(info.get('dist_ft', 0))
        data["energies"].append(info.get('energy', 0))
        data["tracking"].append(info.get('tracking_time', 0))

        timing = info.get('sim_timing', {})
        data["jsbsim_times"].append(timing.get('jsbsim_s', 0.0))
        data["reward_times"].append(timing.get('reward_s', 0.0))
        data["obs_times"].append(timing.get('obs_s', 0.0))

        comps = info.get('reward_components', {})
        for key in data["rewards"]:
            data["rewards"][key].append(comps.get(key, 0.0))

        if not done:
            return None

        summary = {
            "avg_distance_ft": np.mean(np.nan_to_num(np.asarray(data["dists"]))),
            "avg_energy": np.mean(np.nan_to_num(np.asarray(data["energies"]))),
            "avg_tracking_time": np.mean(np.nan_to_num(np.asarray(data["tracking"]))),
            "time_jsbsim_ms": np.mean(data["jsbsim_times"]) * 1000,
            "time_reward_ms": np.mean(data["reward_times"]) * 1000,
            "time_obs_ms": np.mean(data["obs_times"]) * 1000,
            "reward_sums": {
                key: np.sum(np.nan_to_num(np.asarray(values)))
                for key, values in data["rewards"].items()
            },
            "ic_mode": data.get("ic_mode"),
            "opponent_behavior": data.get("behavior"),
        }
        self.env_data[i] = self._new_env_data()
        return summary

    def _log_episode(self, summary):
        for key, value in flatten_episode_summary(summary).items():
            self.logger.record_mean(key, value)


class NoiseProgressCallback(BaseCallback):
    """Stage 5: publishes the global env-step count to a small file that every env
    worker reads at episode reset to place itself on the noise ramp (works across
    SuperSuit worker processes and on any OS; ramp granularity = one rollout)."""

    def __init__(self, path, ramp_steps, verbose=0):
        super().__init__(verbose)
        self.path = path
        self.ramp_steps = ramp_steps

    def _write(self):
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w") as f:
                f.write(str(int(self.num_timesteps)))
            os.replace(tmp, self.path)
        except OSError:
            pass  # a reader holding the file open (Windows); next rollout rewrites it
        self.logger.record("noise/ramp_fraction", min(1.0, self.num_timesteps / self.ramp_steps))

    def _on_training_start(self) -> None:
        self._write()

    def _on_rollout_start(self) -> None:
        self._write()

    def _on_step(self) -> bool:
        return True


class LeagueSnapshotCallback(BaseCallback):
    """Dynamic-league self-play: periodically freeze the current learner into the
    opponent pool dir. The env workers glob that dir on each episode reset, so a
    new snapshot becomes a sampleable opponent shortly after it lands -- this is
    what grows the league into an arms race against ever-stronger past selves.

    save_freq is in _on_step calls (one per vectorized env step), matching
    FullStateCheckpointCallback's convention, so callers pass
    league_snapshot_freq // num_envs."""

    def __init__(self, save_freq, pool_dir, verbose=0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.pool_dir = pool_dir

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(self.pool_dir, f"snap_{self.num_timesteps:012d}.zip")
            # Write to a temp path then atomically rename, so an env worker that
            # globs the pool mid-write never tries to load a half-written zip
            # (glob("snap_*.zip") does not match the .tmp).
            tmp = path + ".tmp"
            self.model.save(tmp)
            os.replace(tmp, path)
            if self.verbose:
                print(f"[league] snapshotted learner into pool -> {path}")
        return True
