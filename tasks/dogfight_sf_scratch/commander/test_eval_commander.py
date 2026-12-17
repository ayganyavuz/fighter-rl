"""Fast unit tests for commander baselines, eval_commander observation parity, H2H env, and zero-shot scaling.

    .venv/bin/python -m tasks.dogfight_sf_scratch.commander.test_eval_commander
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from tasks.dogfight_sf_scratch.commander.baselines import (
    HungarianCommander,
    RuleMixedCommander,
    RuleNearestCommander,
    RuleThreatCommander,
    linear_sum_assignment_exact,
)
from tasks.dogfight_sf_scratch.commander.config import load_commander_config
from tasks.dogfight_sf_scratch.commander.env import CommanderEnv, MAX_SIDE
from tasks.dogfight_sf_scratch.commander.eval_commander import (
    DualCommanderTeamEnv,
    SideController,
    _compute_elo,
    act_flexible,
    observe_commander,
    parse_commander_spec,
    render_fixed_markdown,
    render_h2h_markdown,
    run_episode,
)
from tasks.dogfight_sf_scratch.commander.model import CommanderNet, DETRCommanderNet, save_commander

T4_PATH = "tasks/dogfight_sf_scratch/eval_pool/targets/e25_t4_final.pt"


def test_hungarian_solver_exact():
    """Verify pure-NumPy Hungarian fallback matches scipy (or brute-force if scipy is absent)."""
    import itertools
    import tasks.dogfight_sf_scratch.commander.baselines as bm

    try:
        import scipy.optimize
    except ImportError:
        scipy = None

    rng = np.random.default_rng(42)
    saved = bm._scipy_lsa
    try:
        bm._scipy_lsa = None
        shapes = [(1, 1), (3, 3), (3, 7), (7, 3), (10, 10), (12, 8)] if scipy else [(1, 1), (3, 3), (3, 5), (5, 3), (4, 4)]
        for shape in shapes:
            for _ in range(10 if scipy else 5):
                C = rng.uniform(-5.0, 10.0, size=shape)
                r_np, c_np = linear_sum_assignment_exact(C)
                assert len(r_np) == min(shape)
                assert len(set(r_np)) == len(r_np) and len(set(c_np)) == len(c_np)
                cost_np = C[r_np, c_np].sum()
                if scipy is not None:
                    r_sp, c_sp = scipy.optimize.linear_sum_assignment(C)
                    cost_ref = C[r_sp, c_sp].sum()
                else:
                    n, m = shape
                    if n <= m:
                        cost_ref = min(sum(C[i, p[i]] for i in range(n)) for p in itertools.permutations(range(m), n))
                    else:
                        cost_ref = min(sum(C[p[j], j] for j in range(m)) for p in itertools.permutations(range(n), m))
                assert abs(cost_np - cost_ref) < 1e-9, f"mismatch {shape}: {cost_np} vs {cost_ref}"
    finally:
        bm._scipy_lsa = saved
    print("PASS: test_hungarian_solver_exact")


def test_observation_parity_and_flexible_inference():
    """Verify observe_commander + act_flexible match CommanderEnv._observe + net.act bit-for-bit at side_cap=10."""
    for cfg_name, net in [
        ("exp26_transformer", CommanderNet("transformer", d=32, layers=1, heads=4)),
        ("exp26_deepsets", CommanderNet("deepsets", d=32, layers=1, heads=4)),
        ("exp27_detr_nav", DETRCommanderNet(d=32, enc_layers=1, dec_layers=2, heads=4)),
    ]:
        net.eval()
        ccfg = load_commander_config(cfg_name)
        ccfg.reds = [{"name": "T4", "kind": "league", "path": T4_PATH}]
        ccfg.red_weights = None
        cenv = CommanderEnv(ccfg, seed=7, eval_rules=True)
        cenv.force_sizes = (3, 4)
        cenv.force_red = "T4"
        obs_ref, _ = cenv.reset(seed=7)

        tok, br, bb, own_p, opp_a = observe_commander(
            cenv.env, team="blue", nav_enabled=ccfg.nav_enabled,
            navigating=cenv._navigating, task_age_s=cenv._task_age_s, side_cap=MAX_SIDE,
        )
        parts = [tok.ravel(), br.ravel()]
        if ccfg.nav_enabled:
            parts.append(bb.ravel())
        parts += [own_p, opp_a]
        obs_new = np.concatenate(parts).astype(np.float32)
        diff = float(np.max(np.abs(obs_ref - obs_new)))
        assert diff < 1e-6, f"{cfg_name} obs mismatch: max diff {diff}"

        if ccfg.nav_enabled:
            act_ref = net.act(obs_ref, deterministic=True, allow_nav=True)
            disc_f, cont_f = act_flexible(net, tok, br, bb, own_p, opp_a, deterministic=True, allow_nav=True)
            assert list(disc_f) == act_ref[:MAX_SIDE], f"{cfg_name} disc mismatch"
            assert np.allclose(cont_f, np.stack(act_ref[MAX_SIDE:]), atol=1e-6), f"{cfg_name} cont mismatch"

            act_ref_nn = net.act(obs_ref, deterministic=True, allow_nav=False)
            disc_f_nn, _ = act_flexible(net, tok, br, bb, own_p, opp_a, deterministic=True, allow_nav=False)
            assert list(disc_f_nn) == act_ref_nn[:MAX_SIDE], f"{cfg_name} nonav mismatch"
            assert not any(disc_f_nn[i] == MAX_SIDE for i in range(3)), "nonav chose NAV!"
        else:
            act_ref = net.act(obs_ref, deterministic=True)
            disc_f, cont_f = act_flexible(net, tok, br, bb, own_p, opp_a, deterministic=True)
            assert cont_f is None
            assert np.array_equal(disc_f, act_ref), f"{cfg_name} disc mismatch"
    print("PASS: test_observation_parity_and_flexible_inference")


def test_zero_shot_side_cap_15():
    """Verify act_flexible scales cleanly to 12v15 (side_cap=15) without retraining."""
    rng = np.random.default_rng(123)
    S = 15
    for net in [
        CommanderNet("transformer", d=32, layers=1, heads=4),
        CommanderNet("deepsets", d=32, layers=1, heads=4),
        DETRCommanderNet(d=32, enc_layers=1, dec_layers=2, heads=4),
    ]:
        net.eval()
        nav = net.kind == "detr_nav"
        tok = rng.normal(size=(2 * S, 14 if nav else 12)).astype(np.float32)
        br = rng.normal(size=(S, S + 1 if nav else S, 10)).astype(np.float32)
        bb = rng.normal(size=(S, S, 4)).astype(np.float32) if nav else None
        own_p = np.array([1.0] * 12 + [0.0] * 3, dtype=np.float32)
        opp_a = np.ones(S, dtype=np.float32)
        disc, cont = act_flexible(net, tok, br, bb, own_p, opp_a, deterministic=True, allow_nav=True)
        assert disc.shape == (S,)
        assert all(disc[i] == 0 for i in range(12, S)), "absent slots must map to 0"
        if nav:
            assert cont.shape == (S, 5) and np.isfinite(cont).all()
    print("PASS: test_zero_shot_side_cap_15")


def test_baselines_and_dual_env_step():
    """Verify all 4 baselines + DualCommanderTeamEnv with red DETR commander & red Dubins navigation."""
    ccfg = load_commander_config("exp27_detr_nav")
    ccfg.reds = [{"name": "T4", "kind": "league", "path": T4_PATH}]
    ccfg.red_weights = None
    cenv = CommanderEnv(ccfg, seed=11, eval_rules=True)
    for nb, nr in [(3, 3), (2, 4), (5, 2)]:
        cenv.force_sizes = (nb, nr)
        cenv.force_red = "T4"
        cenv.reset(seed=11)
        rng = np.random.default_rng(11)
        for cls in (RuleMixedCommander, RuleNearestCommander, RuleThreatCommander, HungarianCommander):
            cmd = cls()
            t_b = cmd.select_targets(cenv.env, "blue", rng)
            t_r = cmd.select_targets(cenv.env, "red", rng)
            assert set(t_b.keys()) == set(cenv.env.blue)
            assert set(t_r.keys()) == set(cenv.env.red)
            assert all(v in cenv.env.red for v in t_b.values())
            assert all(v in cenv.env.blue for v in t_r.values())
            if cls is HungarianCommander and nb <= nr:
                assert len(set(t_b.values())) == nb, "Hungarian must assign distinct targets when nb <= nr"

    # DualCommanderTeamEnv with DETR-Nav on Red + Hungarian on Blue (2 decision steps)
    with tempfile.TemporaryDirectory() as tmp:
        detr_path = os.path.join(tmp, "detr_test.pt")
        net = DETRCommanderNet(d=32, enc_layers=1, dec_layers=2, heads=4)
        save_commander(net, detr_path, steps=0)
        from tasks.dogfight_sf_scratch.commander.eval_commander import _make_dual_env

        env = _make_dual_env("exp25_team_t1", 2, 2, {"name": "T4", "kind": "team", "path": T4_PATH, "behaviors": None})
        env.commander_targets = {}
        env.red_commander_targets = {}
        np.random.seed(99)
        obs, _ = env.reset()
        b_ctrl = SideController(parse_commander_spec("h=baseline:hungarian"), "blue", env, 15)
        r_ctrl = SideController(parse_commander_spec(f"d={detr_path}"), "red", env, 15, net=net)
        rng = np.random.default_rng(99)
        for _ in range(2):
            env.commander_targets = b_ctrl.decide(rng)
            env.red_commander_targets = r_ctrl.decide(rng)
            env._update_targets()
            # Force one red into nav to verify red_nav_actions path
            r0 = env.red[0]
            if r0 in env._alive:
                r_ctrl.nav_followers[r0].set_command(env.fdms[r0], np.zeros(5, dtype=np.float32))
                env.red_nav_actions = {r0: r_ctrl.nav_followers[r0].step_nav(env.fdms[r0])}
            obs, _, _, _, _ = env.step({a: np.zeros(4, dtype=np.float32) for a in env.agents})
    print("PASS: test_baselines_and_dual_env_step")


def test_elo_and_markdown_rendering():
    names = ["A", "B", "C"]
    games = np.array([[0, 20, 20], [20, 0, 20], [20, 20, 0]], dtype=float)
    wins = np.array([[0, 16, 18], [4, 0, 14], [2, 6, 0]], dtype=float)
    elo = _compute_elo(names, wins, games)
    assert elo["A"] > elo["B"] > elo["C"], f"Elo ordering wrong: {elo}"
    assert abs(np.mean(list(elo.values())) - 1500.0) < 1e-6

    dummy_fix = {
        "mode": "vs-fixed", "blue_policy": T4_PATH, "commanders": ["A"], "reds": ["T4"],
        "scenarios": ["2v2"], "episodes_per_cell": 1, "decision_steps": 15, "obs_noise_std": 0.0, "seed": 0,
        "episodes": [{
            "commander": "A", "red": "T4", "n_blue": 2, "n_red": 2, "scenario": "2v2",
            "win": 1, "clean_win": 1, "loss": 0, "timeout": 0, "blue_lost": 0, "red_lost": 2,
            "blue_lost_frac": 0.0, "red_lost_frac": 1.0, "blue_fc": 0, "red_fc": 0,
            "episode_s": 50.0, "nav_share": 0.1, "switch_rate": 0.2, "latency_ms": 1.5,
        }],
    }
    assert "Overall & Regime Summary" in render_fixed_markdown(dummy_fix)

    dummy_h2h = {
        "mode": "h2h", "blue_policy": T4_PATH, "commanders": ["A", "B"], "scenarios": ["2v2"],
        "episodes_per_pair": 1, "seed": 0,
        "episodes": [
            {"blue_cmd": "A", "red_cmd": "B", "outcome": "win", "blue_fc": 0, "red_fc": 0, "nav_share": 0.2, "red_nav_share": 0.0},
            {"blue_cmd": "B", "red_cmd": "A", "outcome": "loss", "blue_fc": 0, "red_fc": 0, "nav_share": 0.0, "red_nav_share": 0.2},
        ],
    }
    assert "Leaderboard" in render_h2h_markdown(dummy_h2h)
    print("PASS: test_elo_and_markdown_rendering")


if __name__ == "__main__":
    test_hungarian_solver_exact()
    test_observation_parity_and_flexible_inference()
    test_zero_shot_side_cap_15()
    test_baselines_and_dual_env_step()
    test_elo_and_markdown_rendering()
    print("ALL TESTS PASSED")
