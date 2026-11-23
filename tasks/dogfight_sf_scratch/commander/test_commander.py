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
from tasks.dogfight_sf_scratch.commander.env import MAX_SIDE, OBS_DIM, CommanderEnv, unpack_obs
from tasks.dogfight_sf_scratch.commander.model import CommanderNet, load_commander, save_commander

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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
