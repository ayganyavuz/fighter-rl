"""Single-agent gymnasium view of SelfPlayDogfightEnv for Sample Factory.

Only league / dummy-opponent modes are supported: there agent_2 is driven inside
the env, so agent_1 is the sole learner and the env is plain single-agent RL
(Sample Factory's NonBatchedMultiAgentWrapper auto-resets it).
"""

import gymnasium as gym
import numpy as np

from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.episode_metrics import flatten_episode_summary

AGENT = "agent_1"


class DogfightSFEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, env_kwargs, seed=None):
        # SelfPlayDogfightEnv draws initial conditions and opponents from the
        # global np.random stream; forked workers would otherwise all inherit the
        # same state and replay identical episode sequences.
        if seed is not None:
            np.random.seed(seed)
        self._env = SelfPlayDogfightEnv(render_mode="none", info_mode="episode", **env_kwargs)
        if self._env.possible_agents != [AGENT]:
            raise ValueError(
                "DogfightSFEnv needs a single learner: set league (league_pool_dir) or dummy_opponent"
            )
        self.observation_space = self._env.observation_space(AGENT)
        self.action_space = self._env.action_space(AGENT)

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        obs, _ = self._env.reset(seed=seed, options=options)
        return obs[AGENT], {}

    def step(self, action):
        # SB3 clips sampled actions to the Box bounds before env.step; Sample
        # Factory passes raw Gaussian samples, so clip here to keep the env's
        # control inputs identical between the two trainers.
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        obs, rewards, terms, truncs, infos = self._env.step({AGENT: action})
        info = {}
        summary = infos.get(AGENT, {}).get("episode_summary")
        if summary is not None:
            info["episode_extra_stats"] = flatten_episode_summary(summary)
        return obs[AGENT], float(rewards[AGENT]), bool(terms[AGENT]), bool(truncs[AGENT]), info

    def close(self):
        pass
