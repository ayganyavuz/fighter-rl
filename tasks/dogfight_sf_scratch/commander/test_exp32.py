"""Checks for the Exp 32 commander: observation, retargeting, starts, formation reward.

    .venv-sf/bin/python -m tasks.dogfight_sf_scratch.commander.test_exp32 [pilot.pt]
"""
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from .config import load_commander_config
from .env import MAX_SIDE, NAV_CHOICE, CommanderEnv, target_order, unpack_detr_obs
from .formation import FormationReward, geometry_score
from .history import DIMS
from .model import DETRCommanderNet, top_targets
from ..observation import read_state, relative_ned
from . import starts


def make_env(seed=0):
    c = load_commander_config("exp32_league_detr")
    if len(sys.argv) > 1:
        c.blue_policy = c.reds[0]["path"] = sys.argv[1]
    return CommanderEnv(c, seed=seed)


def test_target_order():
    for n in range(11):
        logits = torch.arange(11, dtype=torch.float32)
        logits[n:10] = -1e9
        values = top_targets(logits)
        assert values.shape == (5,) and values.abs().max() <= 1
        assert target_order(values, list(range(10))) == list(reversed(range(n)))[:5]


def test_geometry_score():
    for n in range(3, 7):
        for kind in starts.FLIGHT_TYPES[n]:
            for _ in range(20):
                assert geometry_score(starts.flight_slots(n, kind), 0.0) > 0.99, (n, kind)
    box = starts.rows([3, 3], 6000, 4000)
    assert geometry_score(starts.rotate(box, 40), 40.0) > 0.99 and geometry_score(starts.rotate(box, 12), 0.0) > 0.9
    assert np.mean([geometry_score(np.random.uniform(0, 1e4, (6, 2)), 0.0) for _ in range(100)]) < 0.05


def test_starts():
    np.random.seed(1)
    for n in range(1, 11):
        for _ in range(30):
            assert starts.flight_sizes(n).sum() == n and len(starts.team_slots(n)) == n
    env, kinds = make_env(), Counter()
    for nb, nr in ((1, 1), (2, 5), (5, 5), (10, 10), (1, 4)):
        e = env._team_env(nb, nr)
        for _ in range(60):
            ics = starts.commander_starts(e)
            kinds[e._active_ic_kind] += 1
            assert e._min_start_gap(ics) >= starts.MIN_SEP_FT * 0.99 and len(ics) == nb + nr
            assert nb + nr > 2 or e._active_ic_kind != "pincer"
    print("  start kinds", dict(kinds))


def formation_env(n=3):
    """Three level aircraft abreast, 4000 ft apart, the enemy `gap` ft ahead."""
    prop = lambda north, east: {
        "position/h-sl-ft": 15000.0, "position/lat-geod-rad": north / 20925000.0, "position/long-gc-rad": east / 20925000.0,
        "velocities/vt-fps": 800.0, "velocities/v-north-fps": 800.0}
    e = SimpleNamespace(blue=[f"b{i}" for i in range(n)], red=["r"], t=0.0, _sim_time=lambda: e.t)
    e.fdms = {b: __import__("collections").defaultdict(float, prop(0, 4000.0 * i)) for i, b in enumerate(e.blue)}
    e.fdms["r"] = __import__("collections").defaultdict(float, prop(50000, 4000))
    e._alive = set(e.fdms)
    return e


def test_formation_reward():
    e = formation_env()
    f = FormationReward(e, 0.10)
    assert f.q == 0 and f.step() == 0 and f.q > 0.99  # links need two decisions, the start itself pays nothing
    e.fdms["b2"]["position/long-gc-rad"] = 30000 / 20925000.0  # one aircraft leaves: no group of 3
    assert np.isclose(f.step(), -0.10 * 1.0, atol=2e-3)
    e.fdms["b2"]["position/long-gc-rad"] = 8000 / 20925000.0
    assert f.step() == 0
    e.t = 30.0  # time weight 0.5
    assert np.isclose(f.step(), 0.05, atol=1e-3)
    e._alive.remove("b0")
    assert f.step() == 0 and not f.open
    e = formation_env()
    e.fdms["r"]["position/lat-geod-rad"] = 25000 / 20925000.0  # half weight, and it never grows back
    f = FormationReward(e, 0.10)
    e.fdms["r"]["position/lat-geod-rad"] = 60000 / 20925000.0
    f.step()
    e.fdms["b2"]["position/long-gc-rad"] = 30000 / 20925000.0
    assert np.isclose(f.step(), -0.05, atol=1e-3)


def test_group_angles():
    for kind in ("v", "inverted v", "echelon left", "echelon right"):
        steps = np.array([starts.flight_centres(5, kind) for _ in range(20)])
        delta = np.diff(steps, axis=1)
        gaps = np.linalg.norm(delta, axis=2)
        angles = np.degrees(np.arctan2(abs(delta[:, :, 1]), abs(delta[:, :, 0])))
        assert np.all((8000 <= gaps) & (gaps <= 30000)) and np.allclose(gaps, gaps[:, :1])
        assert np.all((30 <= angles) & (angles <= 60)) and np.ptp(angles) > 1
        assert np.allclose(angles, angles[:, :1])


def test_formation_stats():
    assert FormationReward(formation_env(2), 0.1).stats() == {"formation/reward": 0, "formation/active_rate": 0}
    e = formation_env()
    e.fdms["b0"]["velocities/vt-fps"] = 700
    f = FormationReward(e, 0.1)
    assert "formation/q_mean" not in f.stats()
    assert "formation/team_q" not in f.stats()
    e.t = 1
    f.step()
    reference = f.q
    assert f.stats()["formation/team_q"] == reference
    e.t = 2
    e.fdms["b2"]["position/long-gc-rad"] = 30000 / 20925000.0
    f.step()
    e.t = 42
    f.step()
    s = f.stats()
    assert s["formation/window_s"] == 40 and s["formation/active_rate"] == 1
    assert s["formation/group_size"] == 3 and np.isclose(s["formation/reward"], -0.1 * reference)
    assert np.isclose(s["formation/q_mean"], 1) and s["formation/q_mean"] > reference
    assert s["formation/team_q"] == reference / 2


def test_episode():
    env = make_env(3)
    net = DETRCommanderNet(d=128, heads=8, stacked=True)
    env.force_sizes = (4, 3)
    obs, _ = env.reset()
    assert obs.shape == (8740,) == env.observation_space.shape
    for k in range(12):
        act = net.act(obs, deterministic=False)
        obs, r, done, _, info = env.step(act)
        assert np.isfinite(r) and np.abs(obs).max() <= 1
        if done:
            break
        tok, br, bb, bp, ra = unpack_detr_obs(obs, DIMS)
        for i, b in enumerate(env.env.blue):
            if bp[i]:
                assert tok[i, 30 + 14] == (act[i] == NAV_CHOICE)
                if act[i] != NAV_CHOICE:
                    assert env.env.target_orders[b][0] is not None
    # the commanded target dies: the next living one by logit, not the nearest
    e = env.env
    e._alive = set(e.sim_agents)
    e.commander_targets, e.target_orders = {"agent_1": e.red[0]}, {"agent_1": [e.red[0], e.red[2], e.red[1]]}
    e._alive.discard(e.red[0])
    e._update_targets()
    assert e._targets["agent_1"] == e.red[2]
    env.force_sizes = (1, 7)
    env.reset()
    e = env.env
    b = e.blue[0]
    own = read_state(e.fdms[b])
    ranked = sorted(e.red, key=lambda r: np.linalg.norm(relative_ned(own, read_state(e.fdms[r]))), reverse=True)
    e.commander_targets[b] = ranked[0]
    e.target_orders[b] = ranked[:5]
    for i in range(5):
        e._alive.discard(ranked[i])
        e._update_targets()
        assert e._targets[b] == (ranked[i+1] if i < 4 else ranked[-1])
    print("  parameters", sum(p.numel() for p in net.parameters()))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
