"""Checks for TeamDogfightEnv up to 10 a side: sizes, starts (every kind keeps aircraft >= 1500 ft apart), a short
10v10 episode with policies on both sides, scenario parsing for evaluation. Plain asserts:

    .venv/bin/python -m tasks.dogfight_sf_scratch.test_team_nvn
"""

import time

import numpy as np

from tasks.dogfight_sf_scratch.team_dogfight import TeamDogfightEnv
from tasks.dogfight_sf_scratch.team_env_wrapper import MAX_BLUE, MAX_SIDE, parse_scenarios
from tasks.dogfight_sf_scratch.test_exp25_team import _env


def test_sizes():
    for nb, nr in ((1, 10), (10, 1), (10, 10), (7, 3)):
        env, _ = _env(nb, nr)
        assert len(env.blue) == nb and len(env.red) == nr and len(env.sim_agents) == nb + nr
    for nb, nr in ((0, 1), (11, 1), (1, 11)):
        try:
            _env(nb, nr)
        except ValueError:
            continue
        raise AssertionError((nb, nr))


def test_starts_apart():
    for nb, nr in ((10, 10), (10, 3), (2, 10)):
        env, _ = _env(nb, nr)
        for kind in ("formation", "pairs", "energy"):
            env.ic_mix = np.array([float(k == kind) for k in env.IC_KINDS])
            for mode in ("neutral", "offensive", "defensive", "random"):
                env.ic_mode = mode
                for seed in range(8):
                    np.random.seed(seed)
                    ics = env._get_initial_conditions()
                    assert set(ics) == set(env.sim_agents)
                    gap = env._min_start_gap(ics)
                    assert gap >= 0.93 * env._min_sep_ft(), (nb, nr, kind, mode, seed, gap)


def test_10v10_episode():
    env, policy = _env(10, 10, red_mix={"league": 1.0})
    np.random.seed(0)
    obs, _ = env.reset()
    assert set(obs) == set(env.blue)
    t0, steps = time.time(), 0
    while env.agents and steps < 300:
        obs, r, te, tr, _ = env.step({a: policy.predict(obs[a], deterministic=False)[0] for a in env.agents})
        assert all(np.all(np.isfinite(o)) for o in obs.values()) and all(np.isfinite(v) for v in r.values())
        steps += 1
    print(f"  10v10: {steps} steps, {1000 * (time.time() - t0) / steps:.0f} ms per step, {env.team_stats}")


def test_parse_scenarios():
    keys, _ = parse_scenarios({"10v10": 1, "1v10": 1, "7v3": 2}, MAX_SIDE, MAX_SIDE)
    assert keys == [(10, 10), (1, 10), (7, 3)]
    try:  # the IPPO wrapper keeps its 3 blue slots
        parse_scenarios({"4v1": 1})
    except ValueError:
        pass
    else:
        raise AssertionError("4 blues accepted with MAX_BLUE = %d" % MAX_BLUE)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
