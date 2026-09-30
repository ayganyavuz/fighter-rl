import os
import random
import time
import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback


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
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.env_data = {}

    def _on_step(self) -> bool:
        n_envs = len(self.locals['dones'])

        if not self.env_data:
            for i in range(n_envs):
                self.env_data[i] = {
                    "dists": [],
                    "energies": [],
                    "tracking": [],
                    "jsbsim_times": [],
                    "reward_times": [],
                    "obs_times": [],
                    "rewards": {
                        "survival_reward": [],
                        "g_limit_penalty": [],
                        "action_penalty": [],
                        "offensive_reward": [],
                        "delta_energy_reward": [],
                        "distance_reward": [],
                        "wez_reward": [],
                        "crash_penalty": [],
                        "out_of_bounds_penalty": [],
                        "victory_reward": [],
                        "defeat_penalty": [],
                        "opponent_crash": [],
                        "danger_penalty": [],
                        "collision_penalty": [],
                        "proximity_penalty": [],
                        "roll_penalty": [],
                        "low_altitude_penalty": [],
                        "time_penalty": [],
                        "energy_trend_penalty": [],
                        "recovery_reward": [],
                    }
                }

        for i, (info, done) in enumerate(zip(self.locals['infos'], self.locals['dones'])):
            # At a done step the vec env has already auto-reset, so `info` belongs to
            # the NEXT episode. Opponent attribution must therefore come from the
            # behavior remembered from the finished episode's earlier steps.
            if not done:
                self.env_data[i]["behavior"] = info.get("opponent_behavior")
                self.env_data[i]["ic_mode"] = info.get("ic_mode")
            # Raw values only: nan_to_num runs once per episode on the whole array
            # (below), not per scalar per step -- per-scalar calls were ~100ms of
            # every 256-env step in profiling, the single largest rollout cost.
            self.env_data[i]["dists"].append(info.get('dist_ft', 0))
            self.env_data[i]["energies"].append(info.get('energy', 0))
            self.env_data[i]["tracking"].append(info.get('tracking_time', 0))

            timing = info.get('sim_timing', {})
            self.env_data[i]["jsbsim_times"].append(timing.get('jsbsim_s', 0.0))
            self.env_data[i]["reward_times"].append(timing.get('reward_s', 0.0))
            self.env_data[i]["obs_times"].append(timing.get('obs_s', 0.0))

            comps = info.get('reward_components', {})
            for key in self.env_data[i]["rewards"]:
                self.env_data[i]["rewards"][key].append(comps.get(key, 0.0))

            if done and len(self.env_data[i]["dists"]) > 0:
                self.logger.record_mean("metrics/avg_distance_ft", np.mean(np.nan_to_num(np.asarray(self.env_data[i]["dists"]))))
                self.logger.record_mean("metrics/avg_energy", np.mean(np.nan_to_num(np.asarray(self.env_data[i]["energies"]))))
                self.logger.record_mean("metrics/avg_tracking_time", np.mean(np.nan_to_num(np.asarray(self.env_data[i]["tracking"]))))
                self.logger.record_mean("metrics/time_jsbsim_ms", np.mean(self.env_data[i]["jsbsim_times"]) * 1000)
                self.logger.record_mean("metrics/time_reward_ms", np.mean(self.env_data[i]["reward_times"]) * 1000)
                self.logger.record_mean("metrics/time_obs_ms", np.mean(self.env_data[i]["obs_times"]) * 1000)
                rw = {k: np.nan_to_num(np.asarray(v)) for k, v in self.env_data[i]["rewards"].items()}
                for key, values in rw.items():
                    if values.size:
                        self.logger.record_mean(f"rewards/{key}", np.sum(values))

                # Episode outcome, classified from the summed reward components the
                # same way eval_winrate.py does. These are STOCHASTIC training-policy
                # rates averaged over the logging interval -- they trend with, but
                # read lower than, the deterministic eval_winrate numbers that decide
                # experiment gates. Per-opponent splits only exist in dummy mode
                # (info["opponent_behavior"]).
                victory = np.sum(rw["victory_reward"]) > 0
                if victory:
                    outcome = "victory"
                elif np.sum(rw["crash_penalty"]) < 0:
                    outcome = "crash"
                elif np.sum(rw["out_of_bounds_penalty"]) < 0:
                    outcome = "out_of_bounds"
                elif np.sum(rw["opponent_crash"]) > 0:
                    # League only: the frozen opponent flew into the ground. Not
                    # the learner's win and not its crash -- its own bucket so the
                    # learner's true crash rate stays honest.
                    outcome = "opponent_crash"
                elif np.sum(rw["defeat_penalty"]) < 0:
                    # symmetric_wez league only: the frozen opponent held WEZ on
                    # the learner long enough to score a kill -- the learner lost.
                    outcome = "defeated"
                else:
                    outcome = "truncation"
                self.logger.record_mean("winrate/overall", float(victory))
                for oc in ("crash", "out_of_bounds", "truncation", "opponent_crash", "defeated"):
                    self.logger.record_mean(f"outcome/{oc}", float(outcome == oc))
                behavior = self.env_data[i].get("behavior")
                if behavior:
                    self.logger.record_mean(f"winrate/{behavior}", float(victory))
                    for oc in ("crash", "out_of_bounds", "truncation"):
                        self.logger.record_mean(
                            f"outcome/{behavior}_{oc}", float(outcome == oc)
                        )

                # Per-scenario split by starting geometry (ic_mode="mixed" resolves
                # to one of these per episode -- see _get_initial_conditions).
                # Always present (unlike `behavior`, which is dummy-opponent only),
                # so this is the one that actually tracks DEFENSIVE/NEUTRAL/OFFENSIVE
                # progress during Stage 4 self-play training.
                ic_mode = self.env_data[i].get("ic_mode")
                if ic_mode:
                    self.logger.record_mean(f"winrate/ic_{ic_mode}", float(victory))
                    for oc in ("crash", "out_of_bounds", "truncation", "opponent_crash", "defeated"):
                        self.logger.record_mean(
                            f"outcome/ic_{ic_mode}_{oc}", float(outcome == oc)
                        )

                self.env_data[i] = {
                    "dists": [],
                    "energies": [],
                    "tracking": [],
                    "jsbsim_times": [],
                    "reward_times": [],
                    "obs_times": [],
                    "rewards": {k: [] for k in self.env_data[i]["rewards"]},
                }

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
