"""Checks for team_dogfight.py. No pytest in .venv-sf, so plain asserts:

    .venv-sf/bin/python -m tasks.dogfight_sf_scratch.test_team_dogfight

The opponent is the Exp 21 final (eval_pool/targets/e21_s14.pt) when it is on disk (real fights: kills,
defeats), otherwise a randomly initialised policy net.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv, _load_opponent_policy
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.observation import obs_dim
from tasks.dogfight_sf_scratch.policy_net import DogfightPolicyNet
from tasks.dogfight_sf_scratch.team_dogfight import TeamDogfightEnv, formation_slots

E21_FINAL = Path(__file__).resolve().parent / "eval_pool" / "targets" / "e21_s14.pt"


def _env_kwargs():
    cfg = load_experiment_config("exp21_stage1_4_stage4", eval_only=True)
    return dict(reward_weights=cfg.reward_weights, offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
                offensive_gate_span_ft=cfg.offensive_gate_span_ft, symmetric_wez=True, ic_mode="mixed",
                temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version, use_rudder=cfg.use_rudder,
                tracking_steps_to_win=cfg.tracking_steps_to_win, engagement_rules=cfg.engagement_rules,
                opp_lock_deg=cfg.opp_lock_deg, proximity_all_aspects=cfg.proximity_all_aspects,
                collision_risk=cfg.collision_risk, info_mode="full")


def _pool_dir():
    """A one-snapshot league pool: the Exp 21 final, or a random net of the same shape."""
    pool = tempfile.mkdtemp()
    dst = os.path.join(pool, "snap_1.pt")
    if E21_FINAL.exists():
        os.symlink(E21_FINAL, dst)
    else:
        torch.manual_seed(0)
        DogfightPolicyNet(obs_dim(version="v3"), 4, [256, 128, 64], [256, 256, 128]).save_pt(dst)
    return pool, dst


def _rollout(env, policy, seed, max_steps=3000):
    np.random.seed(seed)
    torch.manual_seed(seed)
    obs, _ = env.reset()
    trace = [obs["agent_1"].copy()]
    for _ in range(max_steps):
        if not env.agents:
            break
        action, _ = policy.predict(obs["agent_1"], deterministic=True)
        obs, r, te, tr, _ = env.step({"agent_1": action})
        comps = {k: v for k, v in env.reward_components["agent_1"].items() if k != "team_reward"}
        trace.append((r["agent_1"], te["agent_1"], tr["agent_1"], comps, obs.get("agent_1")))
    return trace


def test_team_env_matches_1v1(seeds=(0, 1, 2, 3, 4, 5)):
    """N = M = 1 with compat_1v1 and the team terms off: the team reward code gives the 1v1 env's
    rewards, reward components, dones and observations at every step (same random draws)."""
    pool, path = _pool_dir()
    policy = _load_opponent_policy(path)
    kw = _env_kwargs()
    ref = SelfPlayDogfightEnv(league_pool_dir=pool, **kw)
    team = TeamDogfightEnv(n_blue=1, n_red=1, red_pool_dir=pool, compat_1v1=True, team_kill_share=0.0,
                           team_death_share=0.0, team_win_bonus=0.0, episode_time_s=180.0, **kw)
    ends = []
    for seed in seeds:
        a, b = _rollout(ref, policy, seed), _rollout(team, policy, seed)
        assert len(a) == len(b), (seed, len(a), len(b))
        assert np.array_equal(a[0], b[0]), seed
        for t, (sa, sb) in enumerate(zip(a[1:], b[1:]), start=1):
            assert sa[:3] == sb[:3], (seed, t, sa[:3], sb[:3])
            assert sa[3] == sb[3], (seed, t, {k: (sa[3][k], sb[3][k]) for k in sa[3] if sa[3][k] != sb[3][k]})
            assert (sa[4] is None) == (sb[4] is None) and (sa[4] is None or np.array_equal(sa[4], sb[4])), (seed, t)
        last = a[-1][3]
        ends.append(next((k for k in ("victory_reward", "defeat_penalty", "crash_penalty", "collision_penalty",
                                      "out_of_bounds_penalty", "opponent_crash") if last.get(k)), "truncation"))
    print("  1v1 regression:", dict(zip(seeds, ends)), "steps compared")


def test_formation_slots():
    assert formation_slots(1, "vic", 3000.0) == [(0.0, 0.0)]
    vic = formation_slots(3, "vic", 3000.0)
    assert vic[0] == (0.0, 0.0) and vic[1][1] == -vic[2][1] and vic[1][0] == vic[2][0] < 0.0
    ab = formation_slots(3, "abreast", 2000.0)
    assert [s[1] for s in ab] == [-2000.0, 0.0, 2000.0] and all(s[0] == 0.0 for s in ab)


def test_team_env_runs(scenarios=((2, 1), (2, 3), (3, 3))):
    """NvM episodes run to the end with finite observations / rewards; every blue gets an observation
    while it flies; the red team never appears in the agent dicts."""
    pool, path = _pool_dir()
    policy = _load_opponent_policy(path)
    for nb, nr in scenarios:
        env = TeamDogfightEnv(n_blue=nb, n_red=nr, red_pool_dir=pool, red_anchor_paths=[path],
                              episode_time_s=60.0, **_env_kwargs())
        np.random.seed(nb * 10 + nr)
        obs, _ = env.reset()
        assert set(obs) == {f"agent_{i + 1}" for i in range(nb)}
        assert all(o.shape == (obs_dim(version="v3"),) for o in obs.values())
        steps = 0
        while env.agents:
            obs, r, te, tr, _ = env.step({a: policy.predict(obs[a], deterministic=False)[0] for a in env.agents})
            assert set(obs) <= set(env.possible_agents) and set(env.agents) <= set(obs)
            assert all(np.all(np.isfinite(o)) for o in obs.values()) and all(np.isfinite(v) for v in r.values())
            steps += 1
            assert steps < 60 * 15 + 5
        print(f"  {nb}v{nr}: {steps} steps, {env.team_stats}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
