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


def test_red_kinds():
    """Each red team kind flies: scripted bots (a behavior per red) and anchor checkpoints in every
    observation format (v3 308, v2 294, legacy SB3), when those files are on disk."""
    pool, path = _pool_dir()
    policy = _load_opponent_policy(path)
    here = Path(__file__).resolve().parent / "eval_pool"
    anchors = [p for p in (here / "targets" / "e21_s14.pt", here / "targets" / "e18_s14.pt",
                           here / "20260930_010732" / "ppo_dogfight_109998592_steps.zip") if p.exists()]
    cases = [("bots", {"bots": 1.0}, [])] + [("anchors", {"anchors": 1.0}, [str(a)]) for a in anchors]
    for kind, mix, paths in cases:
        env = TeamDogfightEnv(n_blue=2, n_red=2, red_pool_dir=pool, red_anchor_paths=paths, red_mix=mix,
                              episode_time_s=30.0, **_env_kwargs())
        np.random.seed(7)
        obs, _ = env.reset()
        assert env._red_kind == kind
        if kind == "bots":
            assert set(env._red_bots) == set(env.red) and env._red_policy is None
        while env.agents:
            obs, r, te, tr, _ = env.step({a: policy.predict(obs[a], deterministic=False)[0] for a in env.agents})
        label = Path(paths[0]).name if paths else ",".join(b for b, _ in env._red_bots.values())
        print(f"  {kind} ({label}): {env.team_stats}")


def test_team_start_policy():
    """1v1 policies entering a team setup (anchors, the league seed) ignore the team inputs, act as before on
    1v1 inputs, and the process-shared 1v1 policy object is not modified."""
    from tasks.dogfight_sf_scratch.observation import DEFAULT_LAGS, team_input_columns
    from tasks.dogfight_sf_scratch.team_dogfight import load_team_anchor

    _, path = _pool_dir()
    shared = _load_opponent_policy(path)
    before = {k: v.clone() for k, v in shared.state_dict().items()}
    anchor = load_team_anchor(path, DEFAULT_LAGS)
    assert anchor is not shared and load_team_anchor(path, DEFAULT_LAGS) is anchor
    assert all(torch.equal(before[k], v) for k, v in shared.state_dict().items())
    cols = team_input_columns(DEFAULT_LAGS, "v3")
    x = torch.rand(4, obs_dim(version="v3"))
    x[:, cols] = 0.0
    xt = x.clone()
    xt[:, cols] = torch.rand(4, len(cols))
    with torch.no_grad():
        assert torch.equal(anchor.action_mean(x), shared.action_mean(x))
        assert torch.equal(anchor.action_mean(xt), anchor.action_mean(x))
        assert not torch.equal(shared.action_mean(xt), shared.action_mean(x))


def test_zero_team_inputs():
    """After zeroing, the policy ignores the extra enemy / friend inputs and is unchanged on 1v1 inputs."""
    from tasks.dogfight_sf_scratch.observation import DEFAULT_LAGS, team_input_columns

    torch.manual_seed(1)
    dim = obs_dim(version="v3")
    net = DogfightPolicyNet(dim, 4, [64, 32], [64, 32])
    cols = team_input_columns(DEFAULT_LAGS, "v3")
    assert len(cols) == 2 * 24 + 2 * 10 + 4 and max(cols) == dim - 1 and min(cols) == (23 + 24) * 5
    x1v1 = torch.rand(8, dim)
    x1v1[:, cols] = 0.0
    before_pi, before_v = net.action_mean(x1v1), net.value(x1v1)
    net.zero_input_columns(cols)
    assert torch.equal(before_pi, net.action_mean(x1v1)) and torch.equal(before_v, net.value(x1v1))
    xteam = x1v1.clone()
    xteam[:, cols] = torch.rand(8, len(cols))
    assert torch.equal(net.action_mean(xteam), before_pi) and torch.equal(net.value(xteam), before_v)


def test_zero_team_inputs_setting():
    """Only the 1v1 -> team step zeroes: explicit in every team config, no default, not passed to the env."""
    from pathlib import Path

    import yaml

    from tasks.dogfight_sf_scratch.experiment_config import team_zeroes_inputs
    from tasks.dogfight_sf_scratch.team_env_wrapper import TeamDogfightSFEnv

    configs = Path(__file__).parent / "configs"
    teams = {p.stem: yaml.safe_load(p.read_text(encoding="utf-8")).get("team") for p in configs.glob("*.yaml")
             if not p.stem.startswith(("exp28_", "exp29_", "exp33_"))}  # test_exp28_team.py, test_exp29_team.py, test_exp33_noise.py
    assert {name: team_zeroes_inputs(team) for name, team in teams.items() if team} == {
        "exp22_team": True, "exp25_team_t1": True, "exp25_team_t2": False, "exp25_team_t3": False,
        "exp25_team_t4": False}
    try:
        team_zeroes_inputs({"scenarios": {"2v1": 1.0}})
    except ValueError:
        pass
    else:
        raise AssertionError("a team block without zero_team_inputs must be refused")

    pool, path = _pool_dir()
    kw = _env_kwargs()
    kw.pop("info_mode")
    team_cfg = {"scenarios": {"2v1": 1.0}, "red_anchor_paths": [path], "zero_team_inputs": False}
    TeamDogfightSFEnv(kw, team_cfg, pool, seed=3).reset()
    assert team_cfg["zero_team_inputs"] is False  # the caller's dict is left alone


def test_sf_wrapper_slots(episodes=4):
    """3 slots always; empty slots end on step 1 then stay inactive; a slot that ended reports done once;
    the team stats come once per episode; the wrapper resets itself with every slot active again."""
    from tasks.dogfight_sf_scratch.team_env_wrapper import MAX_BLUE, TeamDogfightSFEnv

    pool, path = _pool_dir()
    policy = _load_opponent_policy(path)
    kw = _env_kwargs()
    kw.pop("info_mode")
    team_cfg = {"scenarios": {"2v1": 1.0, "3v2": 1.0}, "red_anchor_paths": [path], "episode_time_s": 40.0}
    env = TeamDogfightSFEnv(kw, team_cfg, pool, seed=3)
    obs, infos = env.reset()
    assert len(obs) == MAX_BLUE and all(i["is_active"] for i in infos)
    done_eps, active, ends, step = 0, [True] * MAX_BLUE, [0] * MAX_BLUE, 0
    scenario, team_reports = env._scenario, 0
    while done_eps < episodes:
        acts = [policy.predict(o, deterministic=False)[0] for o in obs]
        obs, r, te, tr, infos = env.step(acts)
        step += 1
        for i in range(MAX_BLUE):
            if not active[i]:
                assert r[i] == 0.0 and not te[i] and not tr[i], (i, step)
            if te[i] or tr[i]:
                ends[i] += 1
            if i >= scenario[0] and step == 1:
                assert te[i] and not infos[i]["is_active"]
            team_reports += "team/win" in infos[i].get("episode_extra_stats", {})
            active[i] = infos[i]["is_active"]
        if all(active) and any(a or b for a, b in zip(te, tr)) and step > 1:  # an end + all active = auto-reset
            assert all(e == 1 for e in ends), ends
            assert team_reports == 1
            print(f"  {scenario[0]}v{scenario[1]}: {step} steps")
            done_eps, step, ends, team_reports, scenario = done_eps + 1, 0, [0] * MAX_BLUE, 0, env._scenario


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
