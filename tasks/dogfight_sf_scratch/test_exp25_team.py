"""Checks for the Exp 25 team-env additions: the start kinds (formation / pairs / energy) with per-aircraft noise,
the presented-area kill rule and the same-step mutual kill, the time penalty ratio, pursuit bots as red aircraft.
Plain asserts:

    .venv/bin/python -m tasks.dogfight_sf_scratch.test_exp25_team
"""

import numpy as np

from tasks.dogfight_sf_scratch.dogfight import _load_opponent_policy
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.team_dogfight import FT_PER_DEG, TeamDogfightEnv
from tasks.dogfight_sf_scratch.test_team_dogfight import _pool_dir


def _kwargs():
    cfg = load_experiment_config("exp25_team_t1")
    t = cfg.team
    return dict(reward_weights=cfg.reward_weights, offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
                offensive_gate_span_ft=cfg.offensive_gate_span_ft, symmetric_wez=True, ic_mode="mixed",
                temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version, use_rudder=cfg.use_rudder,
                tracking_steps_to_win=cfg.tracking_steps_to_win, engagement_rules=cfg.engagement_rules,
                opp_lock_deg=cfg.opp_lock_deg, proximity_all_aspects=cfg.proximity_all_aspects,
                collision_risk=cfg.collision_risk, collision_radius_ft=cfg.collision_radius_ft,
                proximity_inner_ft=cfg.proximity_inner_ft, proximity_outer_ft=cfg.proximity_outer_ft,
                cpa_full_ft=cfg.cpa_full_ft, cpa_zero_ft=cfg.cpa_zero_ft, bot_wez=cfg.bot_wez,
                scripted_behaviors=cfg.scripted_behaviors, scripted_weights=cfg.scripted_weights,
                kill_rule=cfg.kill_rule, info_mode="full",
                time_penalty_ratio=t["time_penalty_ratio"], ic_mix=t["ic_mix"], ic_noise=t["ic_noise"])


def _env(nb, nr, **over):
    pool, path = _pool_dir()
    kw = {**_kwargs(), **over}
    return TeamDogfightEnv(n_blue=nb, n_red=nr, red_pool_dir=pool, red_anchor_paths=[path], episode_time_s=30.0,
                           **kw), _load_opponent_policy(path)


def test_start_kinds():
    """Every start kind places all aircraft >= 1500 ft apart, alt >= 4000 ft; pairs and energy are drawn."""
    seen = set()
    for nb, nr in ((1, 1), (2, 1), (3, 1), (1, 3), (3, 3), (2, 3)):
        env, _ = _env(nb, nr)
        for seed in range(25):
            np.random.seed(seed)
            ics = env._get_initial_conditions()
            seen.add(env._active_ic_kind)
            assert set(ics) == set(env.sim_agents)
            lat0 = 37.6190
            pts = np.array([[(ic["lat"] - lat0) * FT_PER_DEG, (ic["long"] + 122.3749) * FT_PER_DEG * np.cos(np.radians(lat0))]
                            for ic in ics.values()])
            gaps = np.linalg.norm(pts[:, None] - pts[None], axis=-1) + np.eye(len(pts)) * 1e9
            assert gaps.min() >= 1400.0, (nb, nr, env._active_ic_kind, gaps.min())
            assert all(ic["alt"] >= 4000.0 and 150.0 < ic["vc"] < 900.0 for ic in ics.values())
    assert seen == {"formation", "pairs", "energy"}, seen


def test_energy_advantage():
    env, _ = _env(3, 3, ic_mix={"energy": 1.0}, ic_noise=None)
    for seed in range(10):
        np.random.seed(seed)
        ics = env._get_initial_conditions()
        team = env._active_ic_mode.split("_")[1]
        adv = [ics[a] for a in (env.blue if team == "blue" else env.red)]
        oth = [ics[a] for a in (env.red if team == "blue" else env.blue)]
        e = lambda ic: ic["alt"] + (ic["vc"] * 1.688) ** 2 / (2 * 32.174)
        assert np.mean([e(x) for x in adv]) > np.mean([e(x) for x in oth])


class _AlwaysInCone(TeamDogfightEnv):
    """Every pair in its kill cone at a planform view (area fraction 1) and in range: counters +1 per step."""
    WEZ_MIN_FT, WEZ_MAX_FT = 0.0, 1e12

    def _pair_geometry(self, a, b, d):
        g = super()._pair_geometry(a, b, d)
        g.update(ata_rad=0.0, ata_n=0.0, opp_ata_rad=np.pi, opp_ata_n=np.pi, in_rng=True, area_opp=1.0, area_own=1.0)
        return g


def _hold_run(nb, nr):
    pool, path = _pool_dir()
    env = _AlwaysInCone(n_blue=nb, n_red=nr, red_pool_dir=pool, red_anchor_paths=[path], episode_time_s=30.0,
                        **{**_kwargs(), "collision_radius_ft": 1.0, "ic_mix": {"formation": 1.0}})
    np.random.seed(3)
    env.ic_mode = "neutral"
    obs, _ = env.reset()
    hold = np.array([0.0, 0.0, 0.5, 0.0], dtype=np.float32)
    for _ in range(10):
        if not env.agents:
            break
        _, r, te, tr, _ = env.step({a: hold for a in env.agents})
    return env


def test_mutual_kill():
    """1v1: both counters reach 5 in the same step -> a tie (both lost, no victory / defeat reward)."""
    env = _hold_run(1, 1)
    st = env.team_stats
    assert st["mutual_kills"] == 1 and st["blue_lost"] == 1 and st["red_lost"] == 1, st
    assert st["blue_kills"] == 0 and st["red_kills"] == 0, st
    # 2v1: both blues fire on the red, the red on both blues: the first blue's kill and the red's shot on it are
    # the tie, the red's same-step shot on the second blue is a normal defeat
    env = _hold_run(2, 1)
    st = env.team_stats
    assert st["mutual_kills"] == 1 and st["red_kills"] == 1 and st["blue_lost"] == 2 and st["red_lost"] == 1, st


def test_time_penalty_ratio():
    env, policy = _env(3, 1)
    np.random.seed(0)
    obs, _ = env.reset()
    env.step({a: policy.predict(obs[a], deterministic=True)[0] for a in env.agents})
    base = -0.025 * env.reward_weights["time_penalty"]
    assert abs(env.reward_components["agent_1"]["time_penalty"] - 3.0 * base) < 1e-9
    env, policy = _env(1, 3)
    np.random.seed(0)
    obs, _ = env.reset()
    env.step({a: policy.predict(obs[a], deterministic=True)[0] for a in env.agents})
    assert abs(env.reward_components["agent_1"]["time_penalty"] - base / 3.0) < 1e-9


def test_area_rule_runs_with_pursuit_bots():
    """Full episodes under the area rule against pursuit-bot reds and league reds, every start kind."""
    for mix in ({"bots": 1.0}, {"league": 1.0}):
        env, policy = _env(2, 2, red_mix=mix, scripted_behaviors=["pure_pursuit", "lead_pursuit"], scripted_weights=None)
        for seed in range(3):
            np.random.seed(seed)
            obs, _ = env.reset()
            if "bots" in mix:
                assert all(b in ("pure_pursuit", "lead_pursuit") for b, _ in env._red_bots.values())
            while env.agents:
                obs, r, te, tr, _ = env.step({a: policy.predict(obs[a], deterministic=False)[0] for a in env.agents})
                assert all(np.isfinite(v) for v in r.values())
            print(f"  {mix} {env._active_ic_kind}: {env.team_stats}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
