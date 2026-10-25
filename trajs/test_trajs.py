"""Checks for the trajectory representations. Plain asserts:

    .venv/bin/python -m trajs.test_trajs
"""

import numpy as np

from tasks.dogfight_sf_scratch.aml_bot import G
from trajs.reps import REPS, Path, Scene, dubins_2d, required_g
from trajs.rules import RULES, fit, goal_error

V = 750.0


def scene():
    return Scene(v=np.array([V, 0.0, 0.0]), opp_p=np.array([6000.0, 2000.0, -500.0]),
                 opp_v=np.array([600.0, 400.0, 0.0]))


def test_required_g_level_flight_and_level_turn():
    straight = Path(np.stack([np.linspace(0, 10000, 50), np.zeros(50), np.zeros(50)], axis=1))
    assert np.allclose(required_g(straight, V)[5:-5], 1.0, atol=1e-6)
    r = 5000.0
    a = np.linspace(0, np.pi, 400)
    circle = Path(np.stack([r * np.sin(a), r * (1 - np.cos(a)), np.zeros_like(a)], axis=1))
    expect = np.hypot(V * V / r / G, 1.0)
    assert np.allclose(required_g(circle, V)[10:-10], expect, rtol=1e-3)


def test_dubins_reaches_goal_state():
    for seed in range(200):
        rng = np.random.default_rng(seed)
        goal = rng.uniform(-20000, 20000, 2)
        th0, th1 = rng.uniform(-np.pi, np.pi, 2)
        pts, _ = dubins_2d(goal, th0, th1, 4000.0)
        assert np.linalg.norm(pts[0]) < 1e-6 and np.linalg.norm(pts[-1] - goal) < 30.0
        end = pts[-1] - pts[-2]
        assert abs((np.arctan2(end[1], end[0]) - th1 + np.pi) % (2 * np.pi) - np.pi) < 0.05


def test_paths_start_at_us_along_our_velocity():
    sc = scene()
    for name, rep in REPS.items():
        for x in np.random.default_rng(0).uniform(-1, 1, (20, rep.dim)):
            p = rep.build(x, sc).pts
            assert np.linalg.norm(p[0]) < 1e-6
            d = p[1] - p[0]  # a chord: half the first sample's turn angle off the tangent
            assert d @ sc.v / (np.linalg.norm(d) * V) > 0.99, name


def test_goal_state_reps_encode_reaches_goal():
    """Goal-state reps hit a goal inside their ranges exactly (dubins: horizontal direction only; hermite_opp's
    ranges are around the opponent, extend's goal is far outside them)."""
    sc = scene()
    for name in ["hermite_own", "hermite_opp", "dubins", "quintic"]:
        rep = REPS[name]
        for rule in ("pure", "rear_quarter", "extend"):
            gp, gd = RULES[rule](sc)
            if name == "hermite_opp" and rule == "extend":
                continue
            if name == "dubins":
                gd = gd * np.array([1.0, 1.0, 0.0]) / np.linalg.norm(gd[:2])
            pos_e, ang_e = goal_error(rep.build(rep.encode(sc, gp, gd), sc), gp, gd)
            assert pos_e < 50.0 and ang_e < 3.0, (name, rule, pos_e, ang_e)


def test_fit_improves_free_form_rep():
    sc = scene()
    gp, gd = RULES["rear_quarter"](sc)
    x, c = fit(REPS["primitives"], sc, gp, gd, restarts=2)
    assert c < 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
