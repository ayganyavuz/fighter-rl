"""Checks for the Exp 26 commander: observation layout and masks, the commander's targets reaching the team env,
rewards matching the losses, both models (shapes, masks, permutation equivariance, any team size), save / load.
Plain asserts (needs the e25_t4_final.pt and e24_3_s14_50M.pt checkpoints):

    .venv-sf/bin/python -m tasks.dogfight_sf_scratch.commander.test_commander
"""

import os
import tempfile

import numpy as np
import torch

from tasks.dogfight_sf_scratch.commander.config import load_commander_config
from tasks.dogfight_sf_scratch.commander.env import (
    DETR_OBS_DIM,
    MAX_SIDE,
    N_CAND,
    NAV_CHOICE,
    NAV_PARAM_DIM,
    OBS_DIM,
    CommanderEnv,
    unpack_detr_obs,
    unpack_obs,
)
from tasks.dogfight_sf_scratch.commander.model import CommanderNet, DETRCommanderNet, load_commander, save_commander
from tasks.dogfight_sf_scratch.commander.train import HybridCommanderDistribution

T = "tasks/dogfight_sf_scratch/eval_pool/targets/"


def _cfg(**over):
    c = load_commander_config("exp26_transformer")
    c.reds = [{"name": "T4", "kind": "league", "path": T + "e25_t4_final.pt"},
              {"name": "E24.3@50M", "kind": "anchor", "path": T + "e24_3_s14_50M.pt"},
              {"name": "bots", "kind": "bots"}]
    c.red_weights = None
    for k, v in over.items():
        setattr(c, k, v)
    return c


def test_obs_layout_and_masks():
    env = CommanderEnv(_cfg(), seed=0)
    for nb, nr in ((1, 1), (3, 7), (10, 10)):
        env.force_sizes = (nb, nr)
        obs, _ = env.reset()
        assert obs.shape == (OBS_DIM,) and np.all(np.isfinite(obs))
        tokens, pairs, bp, ra = unpack_obs(obs)
        assert bp.sum() == nb and ra.sum() == nr and bp[:nb].all() and ra[:nr].all()
        assert tokens[:nb, 0].all() and not tokens[MAX_SIDE:MAX_SIDE + nr, 0].any()  # is_blue flags
        assert not tokens[nb:MAX_SIDE].any() and not pairs[nb:].any() and not pairs[:, nr:].any()
        assert np.allclose(pairs[:nb, :nr, 7].sum(1), 0) or pairs[:nb, :nr, 6].sum() == nb  # targets set


def test_targets_and_rewards():
    env = CommanderEnv(_cfg(), seed=1)
    env.force_sizes, env.force_red = (3, 3), "E24.3@50M"
    obs, _ = env.reset()
    action = np.array([2, 1, 0] + [0] * (MAX_SIDE - 3))
    obs, r, done, _, _ = env.step(action)
    e = env.env
    for i, b in enumerate(e.blue):
        if b in e._alive:
            assert e._targets[b] == e.red[action[i]], (b, e._targets[b])
    total, lost = r, (0, 0)
    while not done:
        obs, r, done, _, info = env.step(action)
        total += r
    st = e.team_stats
    outcome_bonus = {1.0: 2.0}.get(info["episode_extra_stats"]["cmd/win"], 0.0)
    assert abs(total - (st["red_lost"] - st["blue_lost"] + (2.0 if info["episode_extra_stats"]["cmd/win"] else
                         -2.0 if info["episode_extra_stats"]["cmd/loss"] else
                         -1.0 if info["episode_extra_stats"]["cmd/timeout"] else 0.0))) < 1e-6, (total, st)
    print("  3v3 vs E24.3@50M:", {k: v for k, v in info["episode_extra_stats"].items() if k in ("cmd/win", "cmd/loss",
          "cmd/timeout", "cmd/episode_s", "cmd/invalid_choice_share")})


def test_models():
    env = CommanderEnv(_cfg(), seed=2)
    obs = []
    for nb, nr in ((2, 5), (6, 6), (10, 3)):
        env.force_sizes = (nb, nr)
        o, _ = env.reset()
        obs.append(o)
    x = torch.as_tensor(np.stack(obs))
    for kind in ("transformer", "deepsets"):
        torch.manual_seed(0)
        net = CommanderNet(kind)
        logits, values = net(x)
        assert logits.shape == (3, MAX_SIDE * MAX_SIDE) and values.shape == (3,)
        assert torch.isfinite(logits).all() and torch.isfinite(values).all()
        lg = logits.reshape(3, MAX_SIDE, MAX_SIDE)
        _, _, bp, ra = unpack_obs(x)
        for k in range(3):
            for i in range(MAX_SIDE):
                valid = lg[k, i] > -1e8
                if bp[k, i] > 0:
                    assert torch.equal(valid, ra[k] > 0), (kind, k, i)
                else:
                    assert valid.sum() == 1 and valid[0]
        # permutation equivariance: swapping two reds swaps their logits columns
        tokens, pairs, bp1, ra1 = [t.clone() for t in unpack_obs(x[:1])]
        perm = list(range(MAX_SIDE))
        perm[0], perm[1] = 1, 0
        t2, p2, r2 = tokens.clone(), pairs.clone(), ra1.clone()
        t2[:, MAX_SIDE:] = tokens[:, MAX_SIDE:][:, perm]
        p2 = pairs[:, :, perm]
        r2 = ra1[:, perm]
        x2 = torch.cat([t2.reshape(1, -1), p2.reshape(1, -1), bp1, r2], 1)
        net.eval()
        l1, v1 = net(x[:1])
        l1 = l1.reshape(1, MAX_SIDE, MAX_SIDE)
        l2, v2 = net(x2)
        l2 = l2.reshape(1, MAX_SIDE, MAX_SIDE)
        nb_, nr_ = int(bp1.sum()), int(ra1.sum())  # absent rows / dead columns are fixed masks, not permuted
        assert torch.allclose(l1[..., perm][:, :nb_, :nr_], l2[:, :nb_, :nr_], atol=1e-4), kind
        assert torch.allclose(v1, v2, atol=1e-4), kind
        path = os.path.join(tempfile.mkdtemp(), "c.pt")
        save_commander(net, path, 0)
        assert torch.allclose(load_commander(path)(x)[0], net(x)[0])
        print(f"  {kind}: {sum(p.numel() for p in net.parameters())} parameters")


def test_episode_with_model():
    env = CommanderEnv(_cfg(), seed=3)
    env.force_sizes, env.force_red = (4, 4), "T4"
    net = CommanderNet("transformer")
    obs, _ = env.reset()
    done, steps = False, 0
    while not done and steps < 60:
        obs, r, done, _, info = env.step(net.act(obs, deterministic=False))
        steps += 1
    print(f"  4v4 vs T4, {steps} decisions, done={done}")


def _detr_cfg(**over):
    c = load_commander_config("exp27_detr_nav")
    # Local repo has T4 and E22@100M (T3 lives on UHEM)
    c.reds = [{"name": "T4", "kind": "league", "path": T + "e25_t4_final.pt"},
              {"name": "E22_100M", "kind": "league", "path": T + "e22_100M.pt"}]
    c.red_weights = None
    for k, v in over.items():
        setattr(c, k, v)
    return c


def test_detr_nav_obs_and_navigation():
    env = CommanderEnv(_detr_cfg(), seed=10)
    env.force_sizes, env.force_red = (3, 4), "T4"
    obs, _ = env.reset()
    assert obs.shape == (DETR_OBS_DIM,) and DETR_OBS_DIM == 1800 and np.all(np.isfinite(obs))
    tokens, br, bb, bp, ra = unpack_detr_obs(obs)
    assert bp.sum() == 3 and ra.sum() == 4
    assert not br[:, NAV_CHOICE, :].any()  # [NAV] edge column is always 0
    assert not np.diagonal(bb, axis1=0, axis2=1).any()  # blue-blue diagonal is 0
    # Step 1: blue 0 navigates (extreme dive + min speed), blues 1 and 2 engage red 0
    extreme_nav = np.array([1.0, 0.5, -1.0, 1.0, -1.0], dtype=np.float32)
    act = [NAV_CHOICE, 0, 0] + [0] * (MAX_SIDE - 3) + [extreme_nav] * MAX_SIDE
    obs, r, done, _, _ = env.step(act)
    if not done:
        tokens, br, bb, bp, ra = unpack_detr_obs(obs)
        if bp[0] > 0:
            assert tokens[0, 12] == 1.0 and tokens[0, 13] > 0.0  # is_navigating=1, task_age > 0
            assert not br[0, :, 6].any()  # navigating blue has is_current_target = 0 for all reds
            # Goal altitude of the Dubins plan was clipped inside [6000, 35000] ft
            plan = env._nav_followers[env.env.blue[0]].plan
            goal_alt = plan["origin"]["alt"] - plan["pts"][-1, 2]
            assert 6000.0 - 1.0 <= goal_alt <= 35000.0 + 1.0, goal_alt
        if bp[1] > 0 and bp[2] > 0 and ra[0] > 0:
            assert abs(br[1, 0, 7] * 5.0 - 2.0) < 1e-5  # on_target[red 0] == 2 (excludes navigating blue 0)
    # Run to completion with DETRCommanderNet
    net = DETRCommanderNet()
    steps = 0
    while not done and steps < 25:
        obs, r, done, _, info = env.step(net.act(obs, deterministic=False))
        steps += 1
    print(f"  detr_nav 3v4 vs T4: {steps} decisions, done={done}")


def test_detr_model_masks_equivariance_and_save():
    env = CommanderEnv(_detr_cfg(), seed=11)
    obs = []
    for nb, nr in ((2, 5), (6, 6), (10, 3)):
        env.force_sizes = (nb, nr)
        o, _ = env.reset()
        obs.append(o)
    obs.append(np.zeros(DETR_OBS_DIM, np.float32))  # terminal all-zero obs must not produce NaN
    x = torch.as_tensor(np.stack(obs))
    torch.manual_seed(0)
    net = DETRCommanderNet(d=64, enc_layers=2, dec_layers=3, heads=4)
    net.eval()
    params, values = net(x)
    assert params.shape == (4, MAX_SIDE * N_CAND + MAX_SIDE * 2 * NAV_PARAM_DIM) and values.shape == (4,)
    assert torch.isfinite(params).all() and torch.isfinite(values).all()
    disc_lg, nav_mu, nav_ls, _ = net.forward_parts(x)
    _, _, _, bp, ra = unpack_detr_obs(x)
    for k in range(3):
        for i in range(MAX_SIDE):
            valid = disc_lg[k, i] > -1e8
            if bp[k, i] > 0:
                expected = torch.cat([ra[k] > 0, torch.tensor([True])])
                assert torch.equal(valid, expected), (k, i, valid, expected)
            else:
                assert valid.sum() == 1 and valid[0] and not valid[NAV_CHOICE]
    # Permutation equivariance: swap reds 0 <-> 1 AND blues 0 <-> 1
    tokens, br, bb, bp1, ra1 = [t.clone() for t in unpack_detr_obs(x[:1])]
    pr = list(range(MAX_SIDE))
    pr[0], pr[1] = 1, 0
    pb = list(range(MAX_SIDE))
    pb[0], pb[1] = 1, 0
    pc = pr + [NAV_CHOICE]
    t2 = tokens.clone()
    t2[:, :MAX_SIDE] = tokens[:, :MAX_SIDE][:, pb]
    t2[:, MAX_SIDE:] = tokens[:, MAX_SIDE:][:, pr]
    br2 = br[:, pb][:, :, pc]
    bb2 = bb[:, pb][:, :, pb]
    bp2, ra2 = bp1[:, pb], ra1[:, pr]
    x2 = torch.cat([t2.reshape(1, -1), br2.reshape(1, -1), bb2.reshape(1, -1), bp2, ra2], 1)
    l1, m1, _, v1 = net.forward_parts(x[:1])
    l2, m2, _, v2 = net.forward_parts(x2)
    nb_, nr_ = int(bp1.sum()), int(ra1.sum())
    assert torch.allclose(l1[:, pb][:, :, pc][:, :nb_, :nr_], l2[:, :nb_, :nr_], atol=1e-4)
    assert torch.allclose(l1[:, pb][:, :nb_, NAV_CHOICE], l2[:, :nb_, NAV_CHOICE], atol=1e-4)
    assert torch.allclose(m1[:, pb][:, :nb_], m2[:, :nb_], atol=1e-4)
    assert torch.allclose(v1, v2, atol=1e-4)
    # allow_nav=False ablation never picks NAV_CHOICE when reds are alive
    a_no_nav = net.act(obs[0], deterministic=True, allow_nav=False)
    assert all(a_no_nav[i] != NAV_CHOICE for i in range(2))
    # Save / load round-trip
    path = os.path.join(tempfile.mkdtemp(), "detr.pt")
    save_commander(net, path, 123)
    loaded = load_commander(path)
    assert torch.allclose(loaded(x)[0], net(x)[0])
    print(f"  detr_nav: {sum(p.numel() for p in net.parameters())} parameters")


def test_hybrid_distribution_conditional_masking():
    env = CommanderEnv(_detr_cfg(), seed=12)
    env.force_sizes = (3, 3)
    o, _ = env.reset()
    x = torch.as_tensor(o).unsqueeze(0)
    net = DETRCommanderNet()
    params, _ = net(x)
    dist = HybridCommanderDistribution(env.action_space, params)
    # Build an action where blue 0 engages red 0, blue 1 navigates (10), blue 2 engages red 1
    disc = torch.tensor([[0, NAV_CHOICE, 1] + [0] * (MAX_SIDE - 3)], dtype=torch.float32)
    cont_a = torch.zeros((1, MAX_SIDE * NAV_PARAM_DIM), dtype=torch.float32)
    cont_b = cont_a.clone()
    cont_b[0, :NAV_PARAM_DIM] = 0.7  # change blue 0's continuous action (NOT navigating)
    cont_c = cont_a.clone()
    cont_c[0, NAV_PARAM_DIM:2 * NAV_PARAM_DIM] = 0.7  # change blue 1's continuous action (IS navigating)
    lp_a = dist.log_prob(torch.cat([disc, cont_a], dim=1))
    lp_b = dist.log_prob(torch.cat([disc, cont_b], dim=1))
    lp_c = dist.log_prob(torch.cat([disc, cont_c], dim=1))
    assert torch.allclose(lp_a, lp_b, atol=0.0), "unused continuous action must not affect log_prob"
    assert not torch.allclose(lp_a, lp_c), "active navigation continuous action must affect log_prob"
    # Zero gradient to nav_mlp when no blue picks NAV_CHOICE
    net.zero_grad()
    params2, _ = net(x)
    dist2 = HybridCommanderDistribution(env.action_space, params2)
    disc_no_nav = torch.zeros((1, MAX_SIDE), dtype=torch.float32)
    (-dist2.log_prob(torch.cat([disc_no_nav, cont_a], dim=1)).sum()).backward()
    assert net.nav_mlp[-1].weight.grad is None or net.nav_mlp[-1].weight.grad.abs().max().item() == 0.0
    assert net.nav_log_std.grad is None or net.nav_log_std.grad.abs().max().item() == 0.0
    # Entropy is strictly independent of nav_log_std
    e1 = dist.entropy().detach().clone()
    with torch.no_grad():
        net.nav_log_std.fill_(-1.5)
    params3, _ = net(x)
    e2 = HybridCommanderDistribution(env.action_space, params3).entropy().detach()
    assert torch.allclose(e1, e2, atol=0.0), "entropy must depend only on discrete head"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
