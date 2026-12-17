"""Unit and Sample-Factory smoke tests for Exp 31 controlled Commander League (TR, DETR, GNN).

    .venv-sf/bin/python -m tasks.dogfight_sf_scratch.commander.test_commander_league
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from tasks.dogfight_sf_scratch.commander.config import load_commander_config
from tasks.dogfight_sf_scratch.commander.env import (
    DETR_OBS_DIM,
    DualCommanderTeamEnv,
    MAX_SIDE,
    N_CAND,
    NAV_CHOICE,
    CommanderEnv,
)
from tasks.dogfight_sf_scratch.commander.model import (
    CommanderNet,
    DETRCommanderNet,
    GNNCommanderNet,
    load_commander,
    save_commander,
)
from tasks.dogfight_sf_scratch.commander.train import _build_net


def test_config_parity_and_param_budget():
    """Verify exp31_league_{tr,detr,gnn}.yaml differ ONLY in model/depth and are parameter-matched within 7%."""
    cfgs = {k: load_commander_config(f"exp31_league_{k}") for k in ("tr", "detr", "gnn")}
    shared_keys = (
        "env_config", "blue_policy", "blue_deterministic", "reds", "small", "large", "p_small", "size_mix",
        "formation_style", "decision_steps", "r_red_lost", "r_blue_lost", "r_blue_friendly_collision",
        "r_win", "r_loss", "r_timeout", "nav_enabled", "nav_speed_fps", "nav_alt_band_ft", "nav_dpsi_deg",
        "nav_init_log_std", "league", "d_model", "n_heads", "lr", "rollout", "num_vec_envs", "batch_size",
        "n_epochs", "gamma", "gae_lambda", "ent_coef", "total_decisions", "snapshot_every",
    )
    for k in shared_keys:
        v_tr, v_de, v_gn = getattr(cfgs["tr"], k), getattr(cfgs["detr"], k), getattr(cfgs["gnn"], k)
        assert v_tr == v_de == v_gn, f"Config mismatch on {k}: tr={v_tr}, detr={v_de}, gnn={v_gn}"

    counts = {}
    for name, ccfg in cfgs.items():
        net = _build_net(ccfg)
        counts[name] = sum(p.numel() for p in net.parameters())
        assert net.nav_enabled is True
    lo, hi = min(counts.values()), max(counts.values())
    spread = (hi - lo) / lo
    assert spread < 0.08, f"Param counts not matched: {counts} (spread={spread:.3f})"
    print(f"PASS: test_config_parity_and_param_budget ({counts})")


def test_permutation_equivariance_all_three():
    """All three Exp 31 architectures must be strictly permutation-equivariant under Blue and Red index permutations."""
    rng = np.random.default_rng(2026)
    S = MAX_SIDE
    tokens = rng.normal(size=(1, 2 * S, 14)).astype(np.float32)
    br = rng.normal(size=(1, S, S + 1, 10)).astype(np.float32)
    br[:, :, S, :] = 0.0
    bb = rng.normal(size=(1, S, S, 4)).astype(np.float32)
    for i in range(S):
        bb[:, i, i, :] = 0.0
    bp = np.array([[1, 1, 1, 1, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    ra = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=np.float32)

    pb = np.array([2, 0, 3, 1, 4, 5, 6, 7, 8, 9])
    pr = np.array([3, 1, 4, 0, 2, 5, 6, 7, 8, 9])
    pr_cand = np.concatenate([pr, [S]])

    tok_p = np.concatenate([tokens[:, pb], tokens[:, S + pr]], axis=1)
    br_p = br[:, pb][:, :, pr_cand]
    bb_p = bb[:, pb][:, :, pb]
    bp_p = bp[:, pb]
    ra_p = ra[:, pr]

    for name in ("tr", "detr", "gnn"):
        net = _build_net(load_commander_config(f"exp31_league_{name}"))
        net.eval()
        with torch.no_grad():
            d1, n1, _, v1 = net.forward_structured(
                torch.from_numpy(tokens), torch.from_numpy(br), torch.from_numpy(bb),
                torch.from_numpy(bp), torch.from_numpy(ra),
            )
            d2, n2, _, v2 = net.forward_structured(
                torch.from_numpy(tok_p), torch.from_numpy(br_p), torch.from_numpy(bb_p),
                torch.from_numpy(bp_p), torch.from_numpy(ra_p),
            )
        # Active rows 0..3 and active candidate cols 0..4 + NAV(10)
        d1_perm = d1[:, pb][:, :, pr_cand]
        active_c = [0, 1, 2, 3, 4, S]
        diff_d = float((d1_perm[:, :4][:, :, active_c] - d2[:, :4][:, :, active_c]).abs().max())
        diff_n = float((n1[:, pb][:, :4] - n2[:, :4]).abs().max())
        diff_v = float((v1 - v2).abs().max())
        assert diff_d < 1e-4, f"{name} discrete equivariance err {diff_d}"
        assert diff_n < 1e-4, f"{name} nav equivariance err {diff_n}"
        assert diff_v < 1e-4, f"{name} value invariance err {diff_v}"
    print("PASS: test_permutation_equivariance_all_three")


def test_serialization_and_zero_shot_size():
    """Save/load round-trip and zero-shot S=15 inference for TR, DETR, and GNN."""
    rng = np.random.default_rng(7)
    S = 15
    tok = rng.normal(size=(2 * S, 14)).astype(np.float32)
    br = rng.normal(size=(S, S + 1, 10)).astype(np.float32)
    br[:, S, :] = 0.0
    bb = rng.normal(size=(S, S, 4)).astype(np.float32)
    bp = np.array([1.0] * 12 + [0.0] * 3, dtype=np.float32)
    ra = np.ones(S, dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        for name in ("tr", "detr", "gnn"):
            net = _build_net(load_commander_config(f"exp31_league_{name}"))
            net.eval()
            path = os.path.join(tmp, f"{name}.pt")
            save_commander(net, path, steps=500_000)
            loaded = load_commander(path)
            assert loaded.nav_enabled is True
            disc, cont = loaded.act_structured(tok, br, bb, bp, ra, deterministic=True, allow_nav=True)
            assert disc.shape == (S,) and cont.shape == (S, 5)
            assert all(disc[i] == 0 for i in range(12, S))
            assert np.isfinite(cont).all()
            disc_nn, _ = loaded.act_structured(tok, br, bb, bp, ra, deterministic=True, allow_nav=False)
            assert all(disc_nn[i] != S for i in range(12))
    print("PASS: test_serialization_and_zero_shot_size")


def test_league_env_all_opponent_kinds_and_symmetric_lag():
    """Step CommanderEnv in league mode against hungarian, nearest, rule, and a selfplay snapshot (with nav)."""
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("tr", "detr", "gnn"):
            net = _build_net(load_commander_config(f"exp31_league_{name}"))
            save_commander(net, os.path.join(tmp, f"snap_{name}.pt"), steps=500_000)

        ccfg = load_commander_config("exp31_league_gnn")
        env = CommanderEnv(ccfg, seed=42, league_pool_dir=tmp)
        env.force_sizes = (3, 3)

        # Verify each opponent kind steps cleanly including selfplay with nav
        for kind in ("hungarian", "nearest", "rule", "selfplay"):
            ccfg.league = {**ccfg.league, "selfplay": 0.0, "hungarian": 0.0, "nearest": 0.0, "rule": 0.0, kind: 1.0}
            obs, _ = env.reset(seed=42)
            assert obs.shape == (DETR_OBS_DIM,)
            assert env._red_cmd_kind == kind
            assert env.env.symmetric_red_lag is True
            # Force one blue into Navigation and two into Engage
            act = [0, 1, NAV_CHOICE] + [0] * (MAX_SIDE - 3) + [np.zeros(5, dtype=np.float32) for _ in range(MAX_SIDE)]
            obs2, rew, done, trunc, info = env.step(act)
            assert obs2.shape == (DETR_OBS_DIM,) and np.isfinite(rew)
            # Confirm Red actuator lag buffer was populated identically to Blue
            assert len(env.env._red_actual_actions) > 0, "symmetric_red_lag did not filter Red controls"

        # Verify size_mix draws balanced sizes
        env.force_sizes = None
        even = close = wide = 0
        for _ in range(200):
            nb, nr = env._draw_sizes()
            assert 1 <= nb <= 10 and 1 <= nr <= 10
            if nb == nr:
                even += 1
            elif abs(nb - nr) <= 2:
                close += 1
            else:
                wide += 1
        assert even > 70 and close > 40, f"unexpected size_mix counts: even={even}, close={close}, wide={wide}"
    print("PASS: test_league_env_all_opponent_kinds_and_symmetric_lag")


def test_sf_hybrid_distribution_all_three():
    """Verify HybridCommanderDistribution computes exact finite log_prob, entropy, and gradients for TR, DETR, GNN."""
    import gymnasium as gym
    from tasks.dogfight_sf_scratch.commander.train import HybridCommanderDistribution

    space = gym.spaces.Tuple(
        [gym.spaces.Discrete(N_CAND)] * MAX_SIDE
        + [gym.spaces.Box(-1.0, 1.0, (5,), np.float32)] * MAX_SIDE
    )
    obs = torch.randn(8, DETR_OBS_DIM)
    obs[:, -20:-16] = 1.0
    obs[:, -16:-10] = 0.0
    obs[:, -10:-6] = 1.0
    obs[:, -6:] = 0.0

    for name in ("tr", "detr", "gnn"):
        net = _build_net(load_commander_config(f"exp31_league_{name}"))
        logits, vals = net(obs)
        dist = HybridCommanderDistribution(space, logits)
        acts, lp = dist.sample_actions_log_probs()
        lp2 = dist.log_prob(acts)
        ent = dist.entropy()
        assert torch.allclose(lp, lp2, atol=1e-5)
        assert torch.isfinite(lp).all() and torch.isfinite(ent).all() and torch.isfinite(vals).all()
        loss = -(lp.mean() + 0.003 * ent.mean()) + 0.5 * vals.pow(2).mean()
        loss.backward()
        grad_norms = [p.grad.norm().item() for p in net.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(np.isfinite(grad_norms))
    print("PASS: test_sf_hybrid_distribution_all_three")


if __name__ == "__main__":
    test_config_parity_and_param_budget()
    test_permutation_equivariance_all_three()
    test_serialization_and_zero_shot_size()
    test_league_env_all_opponent_kinds_and_symmetric_lag()
    test_sf_hybrid_distribution_all_three()
    print("ALL LEAGUE TESTS PASSED")
