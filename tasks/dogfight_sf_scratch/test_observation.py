"""Checks for observation.py (v2 layout). No pytest in .venv-sf, so plain asserts:

    .venv-sf/bin/python -m tasks.dogfight_sf_scratch.test_observation          # unit checks
    .venv-sf/bin/python -m tasks.dogfight_sf_scratch.test_observation --stats  # + rollout feature stats
"""

import sys
from pathlib import Path

import numpy as np

from tasks.dogfight_sf_scratch import observation as ob

DT = 1.0 / 15.0
FT_PER_RAD = ob.R_FT


def state(lat_ft=0.0, lon_ft=0.0, alt=10000.0, psi=0.0, phi=0.0, theta=0.0, speed_fps=600.0, hdot=0.0):
    """Aircraft at (north, east) ft from the origin flying along its heading."""
    v_ned = np.array([speed_fps * np.cos(psi), speed_fps * np.sin(psi), -hdot])
    return {
        "alt": alt, "lat": lat_ft / FT_PER_RAD, "lon": lon_ft / FT_PER_RAD,
        "vc_kts": 350.0, "vt_fps": speed_fps, "mach": 0.6, "phi": phi, "theta": theta, "psi": psi,
        "p": 0.0, "q": 0.0, "r": 0.0, "hdot": hdot, "alpha": 0.05, "beta": 0.0, "nz": 1.0,
        "qbar": 500.0, "thrust": 8000.0, "elev": 0.0, "ail": 0.0, "rud": 0.0, "thr": 0.5, "v_ned": v_ned,
    }


def test_dims_and_layout():
    assert ob.obs_dim() == 294
    assert ob.obs_dim((0,)) == 23 + 22 + 44 + 20 + 5
    b = ob.ObservationBuilder()
    vec = b.build(state(), state(lat_ft=5000.0))
    assert vec.shape == (294,) and vec.dtype == np.float32
    assert np.all(np.abs(vec) <= 1.0) and np.isfinite(vec).all()
    tail = vec[-(2 * 22 + 2 * 10 + 5):]
    assert np.all(tail[:64] == 0.0), "empty enemy/friend slots must be zero"
    assert list(tail[64:]) == [1.0, 0.0, 0.0, 0.0, 0.0], "only the target flag is set in 1v1"


def test_body_frame_signs():
    own = state()  # heading north, level
    for name, tgt, expect in [
        ("ahead", state(lat_ft=6000.0), (1, 0, 0)),
        ("right", state(lon_ft=6000.0), (0, 1, 0)),
        ("above", state(alt=16000.0), (0, 0, -1)),
        ("behind", state(lat_ft=-6000.0), (-1, 0, 0)),
    ]:
        los = ob.geometry(own, tgt)["los_b"]
        assert np.allclose(los, expect, atol=1e-6), (name, los)
    # Rolled 90 deg right (right wing down): a target to the right is now "above" in z (z points down).
    rolled = state(phi=np.pi / 2)
    los = ob.geometry(rolled, state(lon_ft=6000.0))["los_b"]
    assert np.allclose(los, (0, 0, -1), atol=1e-6), los


def test_ata_aa_and_dir():
    own = state()
    tgt = state(lat_ft=6000.0, psi=0.0)  # ahead, flying away
    g = ob.geometry(own, tgt)
    assert abs(g["ata"]) < 1e-6 and abs(g["aa"]) < 1e-6
    assert np.allclose(g["dir_b"], (1, 0, 0), atol=1e-6)
    tgt = state(lat_ft=6000.0, psi=np.pi)  # ahead, head-on
    g = ob.geometry(own, tgt)
    assert abs(g["aa"] - np.pi) < 1e-6 and np.allclose(g["dir_b"], (-1, 0, 0), atol=1e-6)


def test_roll_continuity():
    a = ob.own_features(state(phi=np.pi - 1e-3))
    b = ob.own_features(state(phi=-np.pi + 1e-3))
    i_sin, i_cos = ob.OWN_NAMES.index("roll_sin"), ob.OWN_NAMES.index("roll_cos")
    assert abs(a[i_sin] - b[i_sin]) < 3e-3 and abs(a[i_cos] - b[i_cos]) < 1e-5


def test_tti():
    i = ob.OWN_NAMES.index("norm_tti")
    assert ob.own_features(state())[i] == -1.0  # level flight: tti = inf
    dive = state(alt=3000.0, hdot=-1000.0)  # 2000 ft above the floor, sinking 1000 fps -> 2 s
    assert abs(ob.own_features(dive)[i] - (2.0 * np.exp(-0.2) - 1.0)) < 1e-9
    assert abs(ob.own_features(state(alt=1000.0, hdot=-500.0))[i] - 1.0) < 1e-9  # at the floor: 0 s -> +1


def test_rates():
    b = ob.ObservationBuilder()
    names = ob.ENEMY_NAMES
    j_close, j_rate = names.index("closure_rate"), names.index("ata_rate")
    own = state(speed_fps=0.0)
    first = b.build(own, state(lat_ft=10000.0))
    tgt0 = (ob.OWN_DIM * len(b.lags))
    assert first[tgt0 + j_close] == 0.0 and first[tgt0 + j_rate] == 0.0
    # Target moved 100 ft closer in one step -> 100 / DT / 2200 closure.
    second = b.build(own, state(lat_ft=9900.0))
    t_last = tgt0 + (len(b.lags) - 1) * ob.ENEMY_DIM  # newest frame of the target stack
    assert abs(second[t_last + j_close] - 100.0 / DT / 2200.0) < 1e-5
    # Target slides sideways -> ATA grows -> positive ata_rate.
    third = b.build(own_moving := state(speed_fps=600.0), state(lat_ft=9900.0, lon_ft=500.0))
    fourth = b.build(own_moving, state(lat_ft=9900.0, lon_ft=1500.0))
    assert fourth[t_last + j_rate] > 0.0


def test_lag_stacking():
    b = ob.ObservationBuilder()
    i_alt = ob.OWN_NAMES.index("norm_alt")
    n = len(b.lags)
    alts = [5000.0 + 50.0 * k for k in range(130)]
    outs = [b.build(state(alt=a), state(alt=a, lat_ft=8000.0)) for a in alts]
    own_block = lambda vec, slot: vec[slot * ob.OWN_DIM + i_alt]  # slot index into lags
    expect = lambda a: ob.own_features(state(alt=a))[i_alt]
    # Early on (< 100 steps of history) the t-100 / t-50 slots fall back to the current frame.
    assert abs(own_block(outs[10], 0) - expect(alts[10])) < 1e-6
    assert abs(own_block(outs[10], 1) - expect(alts[10])) < 1e-6
    # With enough history each slot holds the frame `lag` steps ago.
    k = 120
    for slot, lag in enumerate(b.lags):
        assert abs(own_block(outs[k], slot) - expect(alts[k - lag])) < 1e-6, (lag,)
    b.reset()
    first = b.build(state(alt=7000.0), state(lat_ft=8000.0))
    assert abs(own_block(first, 0) - expect(7000.0)) < 1e-6


def test_slots():
    b = ob.ObservationBuilder()
    own = state()
    enemies = [("e1", state(lat_ft=9000.0)), ("e2", state(lon_ft=12000.0)), ("e3", state(lat_ft=-3000.0))]
    friends = [("f1", state(lon_ft=-800.0, alt=10100.0))]
    vec = b.build(own, state(lat_ft=5000.0), extra_enemies=enemies, friends=friends)
    tail = vec[-(2 * 22 + 2 * 10 + 5):]
    assert np.any(tail[:22] != 0) and np.any(tail[22:44] != 0)  # enemy 3 is dropped (2 slots)
    assert np.any(tail[44:54] != 0) and np.all(tail[54:64] == 0)  # one friend only
    assert list(tail[64:]) == [1.0, 1.0, 1.0, 1.0, 0.0]
    # Friend directly to the left, 800 ft: los_y < 0 (body y points right).
    assert tail[44 + ob.FRIEND_NAMES.index("los_y")] < -0.9


def test_v1_matches_original_env():
    """obs_version="v1" must reproduce the original env's 28-dim observation exactly, and
    stack 4 frames like SuperSuit's frame_stack_v1 (zeros at reset, oldest first)."""
    from tasks.dogfight.dogfight import SelfPlayDogfightEnv as OldEnv
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv as NewEnv

    old = OldEnv(render_mode="none", dummy_opponent=True, info_mode="episode")
    new = NewEnv(render_mode="none", dummy_opponent=True, info_mode="episode", obs_version="v1", use_rudder=False)
    assert new.observation_spaces["agent_1"].shape == (112,)
    rng = np.random.default_rng(1)
    for seed in (3, 4):
        np.random.seed(seed)
        o_old, _ = old.reset()
        np.random.seed(seed)
        o_new, _ = new.reset()
        frames = [o_old["agent_1"]]
        stacked = o_new["agent_1"]
        assert np.allclose(stacked[-28:], frames[-1], atol=1e-6)
        assert np.all(stacked[:84] == 0.0), "stack must start with zero frames"
        for _ in range(12):
            a = rng.uniform(-1, 1, 3).astype(np.float32)
            o_old, *_ = old.step({"agent_1": a})
            o_new, *_ = new.step({"agent_1": a})
            frames.append(o_old["agent_1"])
            stacked = o_new["agent_1"]
            expect = np.concatenate(([np.zeros(28, np.float32)] * 4 + frames)[-4:])
            assert np.allclose(stacked, expect, atol=1e-6), np.abs(stacked - expect).max()


def test_legacy_builders_match_original_env():
    """The 140 / 168-dim legacy temporal stacks reproduce the original env's use_temporal_stack
    observation exactly (including the t-100 / t-50 lags once the history is long enough)."""
    from tasks.dogfight.dogfight import SelfPlayDogfightEnv as OldEnv
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv as NewEnv

    for dim, lags in ob.LEGACY_LAGS.items():
        old = OldEnv(render_mode="none", dummy_opponent=True, info_mode="episode",
                     stack_size=1, use_temporal_stack=True, temporal_stack_lags=lags)
        new = NewEnv(render_mode="none", dummy_opponent=True, info_mode="episode",
                     obs_version="v1", use_rudder=False, legacy_obs={"agent_1": dim})
        np.random.seed(11)
        o_old, _ = old.reset()
        np.random.seed(11)
        o_new, _ = new.reset()
        assert o_new["agent_1"].shape == (dim,)
        assert np.allclose(o_new["agent_1"], o_old["agent_1"], atol=1e-6)
        a = np.array([0.0, 0.0, 0.5], dtype=np.float32)
        for k in range(130):
            o_old, _, t1, _, _ = old.step({"agent_1": a})
            o_new, _, t2, _, _ = new.step({"agent_1": a})
            assert "agent_1" in o_old and "agent_1" in o_new, f"episode ended at step {k}"
            assert np.allclose(o_new["agent_1"], o_old["agent_1"], atol=1e-6), (dim, k)


def test_legacy_opponent_in_league_env():
    """An original-observation checkpoint (.zip) as the league opponent: the env builds its 140-dim
    observation, per episode, and the match runs. Skipped without the anchor files."""
    import shutil
    import tempfile

    anchor = Path(__file__).parent / "watch_ckpts/anchors/E1233_12.3.3_45M.zip"
    if not anchor.exists():
        print("   (skipped: no anchor zip)")
        return
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv

    pool = tempfile.mkdtemp()
    shutil.copy(anchor, f"{pool}/snap_000000000000.zip")
    env = SelfPlayDogfightEnv(render_mode="none", league_pool_dir=pool, symmetric_wez=True, scripted_prob=0.0)
    np.random.seed(2)
    o, _ = env.reset()
    assert o["agent_1"].shape == (ob.obs_dim(),)
    builder = env._obs_builders["agent_2"]
    assert getattr(builder, "legacy", False) and builder.dim == 140
    steps = 0
    for _ in range(60):
        o, *_ = env.step({"agent_1": np.zeros(4, dtype=np.float32)})
        steps += 1
        if "agent_1" not in o:
            break
    assert len(env._obs_builders["agent_2"]._hist) >= min(steps, 50), "the legacy observation was built every step"
    shutil.rmtree(pool, ignore_errors=True)


def test_tracking_steps_to_win():
    """tracking_steps_to_win decides the kill: with 16 (the original `> 15` rule) a counter that is
    at 20 and decays to 19 still wins, with 32 it does not; the default is 16."""
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv

    outcomes = {}
    for n in (16, 32):
        env = SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, info_mode="episode",
                                  ic_mode="neutral", tracking_steps_to_win=n)
        assert env.tracking_steps_to_win == n
        np.random.seed(3)
        env.reset()
        env.tracking_time["agent_1"] = 20  # far from the target: decays to 19 this step
        _, _, terms, _, _ = env.step({"agent_1": np.zeros(4, dtype=np.float32)})
        outcomes[n] = bool(terms["agent_1"])
    assert outcomes == {16: True, 32: False}, outcomes
    assert SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True).tracking_steps_to_win == 16


def test_nose_geometry_and_v3_features():
    """v3: ATA / AA come from the noses (not the velocity vectors) and two tanh(angle / 8 deg)
    features are appended to every enemy block."""
    own = state()
    own["v_ned"] = 600.0 * np.array([np.cos(np.radians(10.0)), np.sin(np.radians(10.0)), 0.0])  # velocity 10 deg off the nose
    tgt = state(lat_ft=6000.0, psi=0.0)  # dead ahead of the nose, flying away
    g_vel, g_nose = ob.geometry(own, tgt), ob.geometry(own, tgt, nose=True)
    assert abs(np.degrees(g_vel["ata"]) - 10.0) < 1e-6 and abs(g_nose["ata"]) < 1e-9
    assert abs(g_nose["aa"]) < 1e-9
    tgt = state(lat_ft=6000.0, psi=np.pi)  # head-on: its nose points back at us
    g = ob.geometry(own, tgt, nose=True)
    assert abs(g["aa"] - np.pi) < 1e-9
    tgt = state(lat_ft=6000.0, psi=np.radians(170.0))  # its nose is 10 deg off us
    g = ob.geometry(own, tgt, nose=True)
    f = ob.enemy_features(own, tgt, g, None, DT, fine=True)
    assert len(f) == ob.ENEMY_DIM_V3 == 24 and ob.enemy_dim("v2") == 22
    assert abs(f[-2] - 0.0) < 1e-9 and abs(f[-1] - np.tanh(np.radians(10.0) / np.radians(8.0))) < 1e-9
    assert ob.obs_dim(version="v3") == ob.obs_dim() + 2 * (len(ob.DEFAULT_LAGS) + ob.N_EXTRA_ENEMIES)
    b = ob.ObservationBuilder(version="v3")
    assert b.build(state(), state(lat_ft=6000.0)).shape == (ob.obs_dim(version="v3"),)


def test_engagement_rules_v2_shaping():
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv as E

    # danger: 0 beyond 30 deg, -4 at 6, -12 at 0, linear between
    assert E.v2_danger(45.0) == 0.0 and E.v2_danger(30.0) == 0.0
    assert abs(E.v2_danger(18.0) + 2.0) < 1e-9 and abs(E.v2_danger(6.0) + 4.0) < 1e-9
    assert abs(E.v2_danger(3.0) + 8.0) < 1e-9 and abs(E.v2_danger(0.0) + 12.0) < 1e-9
    # WEZ reward: opponent ramp (0 below 10 deg, full from 20) x aim term (cone 8..14, guidance 3..0)
    assert abs(E.v2_wez_reward(3.0 - 1e-9, 25.0) - 8.0) < 1e-6 and abs(E.v2_wez_reward(2.0, 25.0) - 10.0) < 1e-9
    assert abs(E.v2_wez_reward(1.0, 25.0) - 12.0) < 1e-9 and abs(E.v2_wez_reward(0.0, 25.0) - 14.0) < 1e-9
    assert abs(E.v2_wez_reward(0.0, 15.0) - 7.0) < 1e-9 and E.v2_wez_reward(0.0, 10.0) == 0.0 and E.v2_wez_reward(0.0, 3.0) == 0.0
    assert abs(E.v2_wez_reward(3.0, 25.0) - 3.0) < 1e-9 and abs(E.v2_wez_reward(11.5, 25.0) - 1.5) < 1e-9
    assert E.v2_wez_reward(20.0, 25.0) == 0.0 and E.v2_wez_reward(40.0, 25.0) == 0.0


def test_opp_lock_deg():
    """opp_lock_deg moves both the kill gate and the WEZ reward ramp (width 10 deg); default 10."""
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv as E

    assert E.v2_wez_reward(0.0, 45.0, 45.0, 55.0) == 0.0 and abs(E.v2_wez_reward(0.0, 50.0, 45.0, 55.0) - 7.0) < 1e-9
    assert abs(E.v2_wez_reward(0.0, 55.0, 45.0, 55.0) - 14.0) < 1e-9 and E.v2_wez_reward(0.0, 30.0, 45.0, 55.0) == 0.0
    env = E(render_mode="none", dummy_opponent=True, engagement_rules="v2")
    assert env.opp_lock_deg == 10.0 and env.opp_ramp_end_deg == 20.0
    env = E(render_mode="none", dummy_opponent=True, engagement_rules="v2", opp_lock_deg=45)
    assert env.opp_lock_deg == 45.0 and env.opp_ramp_end_deg == 55.0


def test_proximity_all_aspects():
    """The 200-500 ft proximity term: by default only while the opponent's ATA < 90 deg, with
    proximity_all_aspects also from behind (opponent ATA ~180 deg); never outside 200-500 ft."""
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv as E

    behind, ahead = np.radians(170.0), np.radians(20.0)
    assert E.proximity_close_severity(350.0, ahead) == 0.5 and E.proximity_close_severity(350.0, behind) == 0.0
    assert E.proximity_close_severity(350.0, behind, True) == 0.5 and E.proximity_close_severity(200.0, behind, True) == 1.0
    assert E.proximity_close_severity(500.0, behind, True) == 0.0 and E.proximity_close_severity(150.0, behind, True) == 0.0
    assert E(render_mode="none", dummy_opponent=True).proximity_all_aspects is False
    assert E(render_mode="none", dummy_opponent=True, proximity_all_aspects=True).proximity_all_aspects is True


def test_cpa_severity():
    """Closest-point-of-approach risk: tail overtake straight at the target (no offset) vs with a lateral
    offset, diverging, beyond the onset, a wide miss, and no relative motion."""
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv as E

    v = (-290.0, 0.0, 0.0)  # closing at 290 ft/s along north
    assert E.cpa_severity((1500.0, 0.0, 0.0), v) == 0.0  # t_cpa 5.17 s, beyond the 5 s onset
    t = 900.0 / 290.0; f = ((5.0 - t) / 5.0) ** 2
    assert abs(E.cpa_severity((900.0, 0.0, 0.0), v) - f) < 1e-9  # dead ahead: d_cpa 0 -> g = 1
    assert abs(E.cpa_severity((900.0, 300.0, 0.0), v) - f * (800.0 - 300.0) / 600.0) < 1e-9  # 300 ft miss
    assert E.cpa_severity((900.0, 1000.0, 0.0), v) == 0.0  # misses by 1000 ft
    assert E.cpa_severity((900.0, 0.0, 0.0), (290.0, 0.0, 0.0)) == 0.0  # diverging
    assert E.cpa_severity((900.0, 0.0, 0.0), (0.0, 0.0, 0.0)) == 0.0  # no relative motion
    assert E(render_mode="none", dummy_opponent=True).collision_risk == "ttc"
    assert E(render_mode="none", dummy_opponent=True, collision_risk="cpa").collision_risk == "cpa"


def test_exp24_proximity_distances():
    """Exp 24 shifts the proximity band (500 -> 200 ft) and the CPA warning (800 -> 200 ft miss) by -150 ft for its
    50 ft collision: the env defaults stay the old distances, the shifted ones keep the widths (300 / 600 ft)."""
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv as E

    old = E(render_mode="none", dummy_opponent=True)
    assert (old.proximity_inner_ft, old.proximity_outer_ft, old.cpa_full_ft, old.cpa_zero_ft) == (200.0, 500.0, 200.0, 800.0)
    new = E(render_mode="none", dummy_opponent=True, proximity_inner_ft=50, proximity_outer_ft=350, cpa_full_ft=50, cpa_zero_ft=650)
    sev = [new.proximity_close_severity(d, 0.0, True, new.proximity_inner_ft, new.proximity_outer_ft) for d in (40.0, 50.0, 200.0, 350.0)]
    assert sev == [0.0, 1.0, 0.5, 0.0], sev
    v = (-290.0, 0.0, 0.0)
    f = ((5.0 - 900.0 / 290.0) / 5.0) ** 2
    assert abs(new.cpa_severity((900.0, 300.0, 0.0), v, new.cpa_full_ft, new.cpa_zero_ft) - f * (650.0 - 300.0) / 600.0) < 1e-9
    assert abs(new.cpa_severity((900.0, 40.0, 0.0), v, new.cpa_full_ft, new.cpa_zero_ft) - f) < 1e-9  # inside 50 ft: full
    assert new.cpa_severity((900.0, 700.0, 0.0), v, new.cpa_full_ft, new.cpa_zero_ft) == 0.0
    try:
        E(render_mode="none", dummy_opponent=True, proximity_inner_ft=400, proximity_outer_ft=350)
        raise AssertionError("inner >= outer must be rejected")
    except ValueError:
        pass


def test_collision_radius_swept():
    """collision_radius_ft: the closest approach between the two step ends counts, so a 1600 ft/s head-on pass
    (107 ft per step) is not skipped; 40 ft abeam collides, 60 ft does not; None keeps < 200 ft at the step end."""
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv as E

    def passes(radius, miss_ft):
        env = E(render_mode="none", dummy_opponent=True, collision_radius_ft=radius)
        env.prev_dist = 1.0  # mid-episode
        env._prev_rel_ft = np.array([60.0, miss_ft, 0.0])
        rel = np.array([-47.0, miss_ft, 0.0])  # passed through the closest point inside this step
        return env._collision_check(rel, float(np.linalg.norm(rel)))

    assert passes(50.0, 40.0) and not passes(50.0, 60.0)
    assert passes(None, 150.0) and not passes(None, 250.0)


def test_exp24_lock_allows_head_on():
    """Exp 24's 5 deg lock: our nose on the opponent (ATA 0) with its nose 10 deg off us earns the WEZ reward (Exp 20's
    45 deg lock gave 0); inside 5 deg it is still blocked. 5 deg > the 3 deg kill cone keeps a mutual kill impossible."""
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv as E

    assert E.v2_wez_reward(0.0, 10.0, 45.0, 55.0) == 0.0
    assert E.v2_wez_reward(0.0, 10.0, 5.0, 15.0) > 0.0 and E.v2_wez_reward(0.0, 4.0, 5.0, 15.0) == 0.0
    env = E(render_mode="none", dummy_opponent=True, engagement_rules="v2", opp_lock_deg=5)
    assert (env.opp_lock_deg, env.opp_ramp_end_deg) == (5.0, 15.0) and env.opp_lock_deg > env.KILL_CONE_DEG


def test_engagement_rules_v2_env_smoke():
    """A v2 / v3 env runs, keeps the legacy (velocity-based) cache next to the nose-based one, and
    the default rules stay v1."""
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv

    assert SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True).engagement_rules == "v1"
    env = SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, info_mode="episode", ic_mode="offensive",
                              obs_version="v3", engagement_rules="v2", tracking_steps_to_win=5)
    np.random.seed(4)
    o, _ = env.reset()
    assert o["agent_1"].shape == (ob.obs_dim(version="v3"),)
    for _ in range(40):
        o, r, terms, truncs, _ = env.step({"agent_1": np.array([0.0, 0.0, 0.5, 0.0], dtype=np.float32)})
        assert np.all(np.isfinite(o["agent_1"])) and np.isfinite(r["agent_1"])
        if "agent_1" not in o or any(terms.values()):
            break
    c = env._step_cache["agent_1"]
    assert {"ata_rad", "aa_rad", "ata_n_rad", "opp_ata_n_rad", "dist_ft"} <= set(c)
    assert np.degrees(c["ata_n_rad"]) < 40.0  # offensive start: the opponent is ahead of the nose


def test_eval_report_format_and_activation():
    """The eval_advanced-style report parses with the (copied) summarize_results, and an SB3 zip's
    activation is read from its own data."""
    import tempfile

    from tasks.dogfight_sf_scratch import eval_report as er
    from tasks.dogfight_sf_scratch import summarize_results as sr

    m = {k: 1.5 for k in er.METRIC_FIELDS}
    cells = [{"target_label": "T", "opponent_label": o, "ic": ic, "counts": {"victory": 3, "collision": 1}, "metrics": m}
             for o in ("bot_straight", "pool/ppo_dogfight_5_steps") for ic in er.IC_ORDER]
    path = tempfile.mkdtemp() + "/T.txt"
    er.write_report(path, "T", cells, ["bot_straight"], ["pool/ppo_dogfight_5_steps"])
    text = open(path, encoding="utf-8").read()
    assert "BÖLÜM 1" in text and "Rakip Havuzu: pool" in text and "Rakip Checkpoint: ppo_dogfight_5_steps" in text
    agg = sr.parse_section(text.split("BÖLÜM 2")[1])
    assert agg["TOPLAM"]["win"] == 12 and agg["TOPLAM"]["collision"] == 4


def test_action_bound_penalty():
    """The wrapper penalises only the raw action beyond +-1 on aileron / elevator / rudder (not the
    throttle), identically to a clipped action otherwise, and logs saturation stats."""
    from tasks.dogfight_sf_scratch.env_wrapper import DogfightSFEnv

    kw = dict(dummy_opponent=True)
    rewards = {}
    for label, raw in (("clipped", [1.0, -1.0, 0.0, 0.5]), ("over", [1.5, -1.2, 0.0, 0.5]), ("thr", [1.0, -1.0, 3.0, 0.5])):
        env = DogfightSFEnv(dict(kw), seed=7, action_bound_penalty=0.1)
        np.random.seed(7)
        env.reset()
        np.random.seed(8)
        _, r, *_ = env.step(np.array(raw, dtype=np.float32))
        rewards[label] = (r, env._ep_penalty)
    # same executed (clipped) action -> same physics: the reward differs by exactly the penalty
    assert abs(rewards["clipped"][1]) < 1e-9
    assert abs(rewards["over"][1] - 0.1 * (0.5**2 + 0.2**2)) < 1e-6
    assert abs(rewards["clipped"][0] - rewards["over"][0] - rewards["over"][1]) < 1e-5
    assert rewards["thr"][1] == 0.0, "no penalty on the throttle channel"
    off = DogfightSFEnv(dict(kw), seed=7, action_bound_penalty=0.0)
    np.random.seed(7); off.reset(); np.random.seed(8)
    _, r_off, *_ = off.step(np.array([1.5, -1.2, 0.0, 0.5], dtype=np.float32))
    assert abs(r_off - rewards["clipped"][0]) < 1e-5, "c=0 leaves the reward untouched"


def test_rudder_action_and_observation():
    """use_rudder adds a 4th action channel; its (actuator-lagged) command shows up in the
    observation's `rud` input and moves the aircraft; use_rudder=False keeps the 3-dim interface."""
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv

    i_rud = (len(ob.DEFAULT_LAGS) - 1) * ob.OWN_DIM + ob.OWN_NAMES.index("rud")  # newest own frame
    i_r = (len(ob.DEFAULT_LAGS) - 1) * ob.OWN_DIM + ob.OWN_NAMES.index("norm_r")
    i_beta = (len(ob.DEFAULT_LAGS) - 1) * ob.OWN_DIM + ob.OWN_NAMES.index("norm_beta")

    def run(use_rudder, rudder):
        env = SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, info_mode="episode",
                                  use_rudder=use_rudder)
        np.random.seed(5)
        o, _ = env.reset()
        dim = 4 if use_rudder else 3
        assert env.action_space("agent_1").shape == (dim,)
        trace = []
        for _ in range(20):
            a = np.zeros(dim, dtype=np.float32)
            a[2] = 0.5
            if use_rudder:
                a[3] = rudder
            o, *_ = env.step({"agent_1": a})
            trace.append(o["agent_1"])
        return np.array(trace)

    base, pos, neg = run(True, 0.0), run(True, 1.0), run(True, -1.0)
    assert np.all(base[:, i_rud] == 0.0)
    # Actuator lag alpha=0.25: after n steps the commanded rudder is 1 - 0.75**n.
    assert np.allclose(pos[:, i_rud], [1 - 0.75 ** n for n in range(1, 21)], atol=1e-5)
    assert np.allclose(neg[:, i_rud], -pos[:, i_rud], atol=1e-5)
    # The rudder acts on the aircraft: sideslip / yaw rate differ from the centred run, with opposite signs.
    d_pos = (pos[-1, [i_r, i_beta]] - base[-1, [i_r, i_beta]])
    d_neg = (neg[-1, [i_r, i_beta]] - base[-1, [i_r, i_beta]])
    assert np.abs(d_pos).max() > 1e-3 and np.all(d_pos * d_neg <= 0.0), (d_pos, d_neg)
    assert np.all(run(False, 0.0)[:, i_rud] == 0.0)


def test_early_exit_win_check():
    from tasks.dogfight_sf_scratch.bot_eval import all_won

    cell = lambda w, n: {"counts": {"victory": w, "truncation": n - w} if n > w else {"victory": w}}
    assert all_won([cell(10, 10), cell(10, 10)]) == (True, 1.0)
    passed, rate = all_won([cell(10, 10), cell(9, 10)])
    assert not passed and abs(rate - 0.95) < 1e-9
    assert all_won([cell(9, 10)], min_win_rate=0.9)[0]
    assert all_won([]) == (False, 0.0)


def rollout_stats(episodes=6, steps=400):
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv

    env = SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, info_mode="episode", opponent_behavior="mixed")
    clipped = np.zeros(ob.OWN_DIM + ob.ENEMY_DIM)
    total = 0
    rng = np.random.default_rng(0)
    own_raw, tgt_raw = [], []
    orig_own, orig_clean = ob.own_features, ob._clean

    for ep in range(episodes):
        env.reset(seed=ep)
        for _ in range(steps):
            action = np.clip(rng.normal(0.0, 0.3, 3), -1, 1).astype(np.float32)
            obs, _, term, trunc, _ = env.step({"agent_1": action})
            if "agent_1" not in obs:
                break
            hist = env._obs_builders["agent_1"]
            frame = np.concatenate([hist._own_hist[-1], hist._tgt_hist[-1]])
            clipped += (np.abs(frame) >= 1.0 - 1e-9)
            total += 1
            if term.get("agent_1") or trunc.get("agent_1"):
                break
    names = ob.OWN_NAMES + ob.ENEMY_NAMES
    print(f"{total} frames; share of frames at the +-1 clip per feature (>1%):")
    for n, c in zip(names, clipped / max(total, 1)):
        if c > 0.01:
            print(f"  {n:16s} {c:.3f}")


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    if "--stats" in sys.argv:
        rollout_stats()


if __name__ == "__main__":
    main()
