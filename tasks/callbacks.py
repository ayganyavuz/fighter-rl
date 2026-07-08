import time
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback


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
                    }
                }

        for i, (info, done) in enumerate(zip(self.locals['infos'], self.locals['dones'])):
            self.env_data[i]["dists"].append(np.nan_to_num(info.get('dist_ft', 0)))
            self.env_data[i]["energies"].append(np.nan_to_num(info.get('energy', 0)))
            self.env_data[i]["tracking"].append(np.nan_to_num(info.get('tracking_time', 0)))

            timing = info.get('sim_timing', {})
            self.env_data[i]["jsbsim_times"].append(timing.get('jsbsim_s', 0.0))
            self.env_data[i]["reward_times"].append(timing.get('reward_s', 0.0))
            self.env_data[i]["obs_times"].append(timing.get('obs_s', 0.0))

            comps = info.get('reward_components', {})
            for key in self.env_data[i]["rewards"]:
                self.env_data[i]["rewards"][key].append(np.nan_to_num(comps.get(key, 0.0)))

            if done and len(self.env_data[i]["dists"]) > 0:
                self.logger.record_mean("metrics/avg_distance_ft", np.mean(self.env_data[i]["dists"]))
                self.logger.record_mean("metrics/avg_energy", np.mean(self.env_data[i]["energies"]))
                self.logger.record_mean("metrics/avg_tracking_time", np.mean(self.env_data[i]["tracking"]))
                self.logger.record_mean("metrics/time_jsbsim_ms", np.mean(self.env_data[i]["jsbsim_times"]) * 1000)
                self.logger.record_mean("metrics/time_reward_ms", np.mean(self.env_data[i]["reward_times"]) * 1000)
                self.logger.record_mean("metrics/time_obs_ms", np.mean(self.env_data[i]["obs_times"]) * 1000)
                for key, values in self.env_data[i]["rewards"].items():
                    if values:
                        self.logger.record_mean(f"rewards/{key}", np.sum(values))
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
