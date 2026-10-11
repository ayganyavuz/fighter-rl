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

    def __init__(self, env_kwargs, seed=None, action_bound_penalty=0.0):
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
        # Raw-action overshoot penalty (Exp 17): Sample Factory hands us the raw Gaussian sample,
        # the env gets it clipped to [-1, 1]. Beyond the bound the executed action no longer
        # changes, so no reward could pull a saturated mean back; penalising the unclipped excess
        # `c * sum max(0, |a_raw| - 1)^2` gives that gradient. Aileron, elevator and rudder only:
        # permanent full throttle is a legitimate optimum at the bound.
        self._bound_coef = float(action_bound_penalty)
        self._bound_idx = [0, 1, 3] if self._env.action_dim == 4 else [0, 1]
        self._reset_episode_stats()

    def _reset_episode_stats(self):
        self._ep_penalty, self._ep_ail_abs, self._ep_ail_over, self._ep_steps = 0.0, 0.0, 0, 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        obs, _ = self._env.reset(seed=seed, options=options)
        self._reset_episode_stats()
        return obs[AGENT], {}

    def step(self, action):
        # SB3 clips sampled actions to the Box bounds before env.step; Sample
        # Factory passes raw Gaussian samples, so clip here to keep the env's
        # control inputs identical between the two trainers.
        raw = np.asarray(action, dtype=np.float32)
        action = np.clip(raw, -1.0, 1.0)
        over = np.maximum(np.abs(raw[self._bound_idx]) - 1.0, 0.0)
        penalty = self._bound_coef * float(np.sum(over**2))
        self._ep_penalty += penalty
        self._ep_ail_abs += abs(float(raw[0]))
        self._ep_ail_over += abs(float(raw[0])) > 1.0
        self._ep_steps += 1
        obs, rewards, terms, truncs, infos = self._env.step({AGENT: action})
        info = {}
        summary = infos.get(AGENT, {}).get("episode_summary")
        if summary is not None:
            stats = flatten_episode_summary(summary)
            # saturation tracking (logged whatever the coefficient, so a c=0 run can be compared)
            stats["rewards/action_bound_penalty"] = -self._ep_penalty
            stats["metrics/raw_aileron_abs_mean"] = self._ep_ail_abs / max(self._ep_steps, 1)
            stats["metrics/raw_aileron_over1_share"] = self._ep_ail_over / max(self._ep_steps, 1)
            info["episode_extra_stats"] = stats
        return obs[AGENT], float(rewards[AGENT]) - penalty, bool(terms[AGENT]), bool(truncs[AGENT]), info

    def close(self):
        pass
