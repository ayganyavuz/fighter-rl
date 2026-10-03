"""Tests for tasks/supersuit_patches.py (termination vs. truncation through the SB3 wrapper chain).

    python -m tasks.test_supersuit_patches          # from the repo root
    python -m tasks.test_supersuit_patches --fast   # skip the JSBSim episode

Plain asserts, no pytest needed (pytest also collects the test_* functions).
Most cases use a tiny fake 2-agent env whose ending is scripted, wrapped exactly
like ppo_training.py does (black_death -> pettingzoo_env_to_vec_env ->
concat_vec_envs, stable_baselines3 base class).
"""

import sys

import numpy as np
import supersuit as ss
from gymnasium import spaces
from pettingzoo import ParallelEnv

import tasks.supersuit_patches  # noqa: F401  (applies the patches)

AGENTS = ["agent_1", "agent_2"]
END_STEP = 10


class ScriptedDuel(ParallelEnv):
    """Two agents; `events` maps step -> {agent: "term" | "trunc"} (both may be listed)."""

    metadata = {"name": "scripted_duel", "render_modes": []}

    def __init__(self, events):
        self.events = events
        self.render_mode = None
        self.possible_agents = AGENTS[:]
        self._obs_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self._act_space = spaces.Box(-1.0, 1.0, (1,), np.float32)

    def observation_space(self, agent):
        return self._obs_space

    def action_space(self, agent):
        return self._act_space

    def _obs(self):
        return np.full(3, self.t / 100.0, dtype=np.float32)

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        self.t = 0
        return {a: self._obs() for a in self.agents}, {a: {} for a in self.agents}

    def step(self, actions):
        self.t += 1
        terms = {a: False for a in self.agents}
        truncs = {a: False for a in self.agents}
        for agent, kinds in self.events.get(self.t, {}).items():
            if agent in self.agents:
                terms[agent] = terms[agent] or "term" in kinds
                truncs[agent] = truncs[agent] or "trunc" in kinds
        obs = {a: self._obs() for a in self.agents}
        rews = {a: 1.0 for a in self.agents}
        infos = {a: {} for a in self.agents}
        self.agents = [a for a in self.agents if not (terms[a] or truncs[a])]
        return obs, rews, terms, truncs, infos


def _vec_env(events):
    env = ss.black_death_v3(ScriptedDuel(events))
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    return ss.concat_vec_envs_v1(env, num_vec_envs=1, num_cpus=0, base_class="stable_baselines3")


def _run_until_done(events, max_steps=50):
    env = _vec_env(events)
    env.reset()
    for step in range(1, max_steps + 1):
        _, _, dones, infos = env.step(np.zeros((env.num_envs, 1), dtype=np.float32))
        if dones.any():
            env.close()
            return step, dones, infos
    raise AssertionError("episode never ended")


def _flags(infos):
    return [bool(info.get("TimeLimit.truncated", False)) for info in infos]


def test_time_limit_sets_flag():
    step, dones, infos = _run_until_done({END_STEP: {a: "trunc" for a in AGENTS}})
    assert step == END_STEP and dones.all()
    assert _flags(infos) == [True, True]
    for info in infos:  # SB3 bootstraps from this observation
        assert np.allclose(info["terminal_observation"], END_STEP / 100.0)


def test_termination_has_no_flag():
    step, dones, infos = _run_until_done({END_STEP: {a: "term" for a in AGENTS}})
    assert step == END_STEP and dones.all()
    assert _flags(infos) == [False, False]
    assert all("terminal_observation" in info for info in infos)


def test_termination_wins_over_same_step_time_limit():
    step, _, infos = _run_until_done({END_STEP: {a: ("term", "trunc") for a in AGENTS}})
    assert step == END_STEP
    assert _flags(infos) == [False, False]


def test_dead_agent_is_termination_survivor_is_truncation():
    # agent_2 crashes at step 4 (black death keeps the env running), then the
    # time limit ends the episode with agent_1 still flying.
    step, dones, infos = _run_until_done({4: {"agent_2": "term"}, END_STEP: {"agent_1": "trunc"}})
    assert step == END_STEP and dones.all()
    assert _flags(infos) == [True, False]


def test_termination_ends_episode_on_its_own_step():
    # The original black_death bug: a plain termination did not flag done on its
    # own step. With the OR fix the episode ends exactly at step 6.
    step, _, infos = _run_until_done({4: {"agent_2": "term"}, 6: {"agent_1": "term"}})
    assert step == 6
    assert _flags(infos) == [False, False]


def _timeout_step_reward(events):
    """Reward PPO stores for the final step (index END_STEP-1) of a scripted episode."""
    from stable_baselines3 import PPO

    env = _vec_env(events)
    model = PPO("MlpPolicy", env, n_steps=END_STEP, batch_size=END_STEP, device="cpu", verbose=0)
    _, callback = model._setup_learn(END_STEP, callback=None)
    callback.on_training_start(locals(), globals())
    model.collect_rollouts(model.env, callback, model.rollout_buffer, n_rollout_steps=END_STEP)
    env.close()
    return model.rollout_buffer.rewards[END_STEP - 1]


def test_sb3_bootstraps_only_time_limits():
    # Raw reward is 1.0 per step. SB3 adds gamma * V(terminal_obs) on truncation only.
    timeout = _timeout_step_reward({END_STEP: {a: "trunc" for a in AGENTS}})
    crash = _timeout_step_reward({END_STEP: {a: "term" for a in AGENTS}})
    assert np.allclose(crash, 1.0), crash
    assert not np.allclose(timeout, 1.0), timeout


def test_real_env_episode():
    # One real dummy-opponent episode with zero actions (usually a crash, ~1000
    # steps): the flag must be set iff the episode lasted the full 180 s.
    from tasks.dogfight.dogfight import SelfPlayDogfightEnv

    env = ss.black_death_v3(SelfPlayDogfightEnv(dummy_opponent=True))
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_vec_envs=1, num_cpus=0, base_class="stable_baselines3")
    np.random.seed(0)
    env.reset()
    for step in range(1, 3001):
        _, _, dones, infos = env.step(np.zeros((env.num_envs, 3), dtype=np.float32))
        if dones.any():
            break
    env.close()
    assert dones.any()
    assert "terminal_observation" in infos[0]
    reached_time_limit = step >= 2700  # 180 s at 60 Hz x 4 substeps
    assert _flags(infos)[0] == reached_time_limit, (step, infos[0].keys())


if __name__ == "__main__":
    tests = [
        test_time_limit_sets_flag,
        test_termination_has_no_flag,
        test_termination_wins_over_same_step_time_limit,
        test_dead_agent_is_termination_survivor_is_truncation,
        test_termination_ends_episode_on_its_own_step,
        test_sb3_bootstraps_only_time_limits,
    ]
    if "--fast" not in sys.argv:
        tests.append(test_real_env_episode)
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception as exc:  # noqa: BLE001 -- report every failure, not just the first
            failed += 1
            print(f"FAIL  {test.__name__}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
