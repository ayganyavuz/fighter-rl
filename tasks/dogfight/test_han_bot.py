"""Tests of the Han et al. decision-tree opponent (plain asserts, no pytest needed).

    python -m tasks.dogfight.test_han_bot [name ...]      # all tests, or the named ones

Pure parts (decision tree on synthetic states, initial conditions, Mach -> CAS) and the JSBSim
side (alpha / roll loops on the fly-by-wire F-16, a complete split-S, env integration, the
guarantee that the old scripted bots and `mixed` are untouched).
"""
import sys
import traceback

import jsbsim
import numpy as np

from tasks.dogfight import han_bot as hb
from tasks.dogfight.dogfight import SelfPlayDogfightEnv

jsbsim.FGJSBBase().debug_lvl = 0


def _state(height_m=5000.0, mach=0.8, gs=250.0, heading=(1.0, 0.0, 0.0), north_m=0.0, east_m=0.0, vd=0.0):
    lat = 37.619 * np.pi / 180 + north_m / hb.FT / hb.R_FT
    lon = -122.3749 * np.pi / 180 + east_m / hb.FT / (hb.R_FT * np.cos(37.619 * np.pi / 180))
    return {"lat": lat, "lon": lon, "alt_ft": height_m / hb.FT, "height_m": height_m, "mach": mach, "gs": gs, "vd": vd,
            "heading": np.array(heading, dtype=float)}


def _fdm(lat_off_m=0.0, lon_off_m=0.0, alt_ft=15000.0, mach=0.6, yaw=0.0):
    f = jsbsim.FGFDMExec(None)
    f.load_model("f16")
    f.set_dt(1.0 / 60.0)
    f["ic/lat-geod-deg"] = 37.619 + np.degrees(lat_off_m / hb.FT / hb.R_FT)
    f["ic/long-gc-deg"] = -122.3749 + np.degrees(lon_off_m / hb.FT / (hb.R_FT * np.cos(np.radians(37.619))))
    f["ic/h-sl-ft"] = alt_ft
    f["ic/vc-kts"] = hb.mach_to_cas_kts(mach, alt_ft)
    f["ic/theta-deg"] = 0.0
    f["ic/phi-deg"] = 0.0
    f["ic/psi-true-deg"] = yaw
    f["propulsion/engine[0]/set-running"] = 1
    f.run_ic()
    f["fcs/gear-cmd-norm"] = 0.0
    return f


def _fly(fdm, bot, fn, seconds):
    """Close the bot's low-level loops for `seconds` at 15 Hz; fn(me) -> (alpha_des, roll_des)."""
    rows = []
    for k in range(int(seconds * 15)):
        me = hb.read_state(fdm)
        a_des, r_des = fn(me)
        fdm["fcs/elevator-cmd-norm"] = bot._elevator(me, a_des)
        fdm["fcs/aileron-cmd-norm"] = bot._aileron(me, r_des)
        fdm["fcs/rudder-cmd-norm"] = bot._rudder(me)
        fdm["fcs/throttle-cmd-norm[0]"] = 1.0
        for _ in range(4):
            fdm.run()
        rows.append((me["alpha"], me["nz"], np.degrees(me["phi"]), me["alt_ft"]))
    return np.array(rows)


# ----------------------------------------------------------------------------- pure parts
def test_strategy_branches():
    st = hb.Strategy(True, True, True)
    tgt = _state(height_m=5000.0, north_m=2000.0)  # 2 km ahead (north), flying north: tail-on for us
    assert st.process(_state(height_m=900.0), tgt) == hb.CLIMB
    assert st.process(_state(mach=0.25), tgt) == hb.STRAIGHT
    assert hb.Strategy(False, True, True).process(_state(height_m=900.0), tgt) != hb.CLIMB  # protection off
    # close, nose on target: attitude tracking; nose 60 deg off: position tracking
    assert st.process(_state(), tgt) == hb.ATTITUDE
    off = _state(heading=(np.cos(np.radians(60)), np.sin(np.radians(60)), 0.0))
    assert st.process(off, tgt) == hb.POSITION
    # far (> 3000 m): position tracking
    assert st.process(_state(), _state(north_m=6000.0)) == hb.POSITION
    # escape: target behind us (south), pointing at us (heading north), we are higher -> lopping, lower -> split-S
    behind_high = _state(height_m=5000.0)
    behind_tgt = _state(height_m=4000.0, north_m=-1500.0)
    assert st.process(behind_high, behind_tgt) == hb.LOPPING
    assert st.process(_state(height_m=4000.0), _state(height_m=5000.0, north_m=-1500.0)) == hb.SPLIT_S
    assert hb.Strategy(True, False, True).process(behind_high, behind_tgt) in (hb.POSITION, hb.ATTITUDE)
    # yo-yo: far, nose within 30 deg, aspect 30..60: low yo-yo if slower, high if faster
    far_tgt = _state(north_m=5000.0, heading=(np.cos(np.radians(45)), np.sin(np.radians(45)), 0.0), gs=200.0)
    assert st.process(_state(gs=150.0), far_tgt) == hb.LOW_YOYO
    assert st.process(_state(gs=300.0), far_tgt) == hb.HIGH_YOYO
    assert hb.Strategy(True, True, False).process(_state(gs=300.0), far_tgt) == hb.POSITION


def test_height_protection_at_1500_m():
    tgt = _state(north_m=2000.0)
    st = hb.Strategy(True, True, True)
    assert hb.H_PROTECT_M == 1500.0
    assert st.process(_state(height_m=1400.0), tgt) == hb.CLIMB
    assert st.process(_state(height_m=1600.0), tgt) != hb.CLIMB
    assert hb.Strategy(False, True, True).process(_state(height_m=1400.0), tgt) != hb.CLIMB  # SP off: no protection


def test_commitment_hold():
    """Lopping / split-S / yo-yo stay selected for hold_steps even if the tree stops asking for them."""
    bot = hb.HanBot(True, True, True, hold_steps=15)
    behind_tgt = _state(height_m=4000.0, north_m=-1500.0)
    me = _state(height_m=5000.0)
    assert bot.select(me, behind_tgt) == hb.LOPPING
    bot.mode = hb.LOPPING
    free = _state(height_m=5000.0, north_m=6000.0)  # target now far ahead: the tree says position tracking
    for _ in range(14):
        assert bot.select(me, free) == hb.LOPPING
    assert bot.select(me, free) == hb.POSITION


def test_initial_conditions():
    rng = np.random.RandomState(0)
    for _ in range(300):
        ics = hb.sample_han_ics(rng)
        for a in ("agent_1", "agent_2"):
            ic = ics[a]
            assert 10000.0 - 1 <= ic["alt"] <= 20000.0 + 1  # shared with our training distribution
            assert 0.5 - 1e-9 <= ic["mach"] <= 0.9 + 1e-9 and ic["pitch"] == 0.0 and ic["roll"] == 0.0
            assert 0.0 <= ic["yaw"] < 360.0
        n = (ics["agent_1"]["lat"] - ics["agent_2"]["lat"]) * np.pi / 180 * hb.R_FT * hb.FT
        assert abs(n) <= 6000.0 + 1e-6  # both within +-3 km of the origin
        e = (ics["agent_1"]["long"] - ics["agent_2"]["long"]) * np.pi / 180 * hb.R_FT * hb.FT * np.cos(np.radians(37.619))
        assert abs(e) <= 6000.0 + 1e-6
        d = np.sqrt(n * n + e * e + ((ics["agent_1"]["alt"] - ics["agent_2"]["alt"]) * hb.FT) ** 2)
        assert d > hb.HAN_MIN_SEP_M  # no start closer than our closest structured training start (7283 ft)
    # the paper's own ranges are still reachable through the parameters
    full = [hb.sample_han_ics(rng, min_sep_m=500.0, mach_range=(0.3, 0.9), alt_range_m=(3000.0, 8000.0))
            for _ in range(400)]
    assert min(i["agent_1"]["mach"] for i in full) < 0.35 and max(i["agent_1"]["alt"] for i in full) > 24000.0
    # same seed -> same draw (paired evaluation)
    a, b = hb.sample_han_ics(np.random.RandomState(5)), hb.sample_han_ics(np.random.RandomState(5))
    assert a == b


def test_mach_to_cas_matches_jsbsim():
    for alt, mach in ((10000.0, 0.9), (26000.0, 0.3), (20000.0, 0.6), (5000.0, 0.5)):
        f = _fdm(alt_ft=alt, mach=mach)
        assert abs(f["velocities/mach"] - mach) < 0.01, (alt, mach, f["velocities/mach"])


def test_behavior_parsing():
    assert hb.parse_behavior("han_101") == (True, False, True)
    for bad in ("han_11", "han_112", "han_abc", "hanb_111"):
        try:
            hb.parse_behavior(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


# ------------------------------------------------------------------------------ jsbsim side
def test_alpha_loop_tracks_without_oscillation():
    for alt, mach in ((20000.0, 0.5), (10000.0, 0.4)):
        for a_des in (5.0, 10.0):
            bot = hb.HanBot()
            r = _fly(_fdm(alt_ft=alt, mach=mach), bot, lambda me: (a_des, 0.0), 5.0)
            tail = r[-30:, 0]
            assert abs(tail.mean() - a_des) < 1.5, (alt, mach, a_des, tail.mean())
            assert tail.std() < 0.5, (alt, mach, a_des, tail.std())
            assert r[:, 1].max() <= hb.NZ_LIMIT + 1.0


def test_alpha_loop_g_limit_at_high_dynamic_pressure():
    bot = hb.HanBot()
    r = _fly(_fdm(alt_ft=5000.0, mach=0.95), bot, lambda me: (20.0, 0.0), 4.0)
    assert r[:, 1].max() < 10.6, r[:, 1].max()  # the 9 -> 10.5 g fade keeps a full pull command from running away


def test_roll_loop_reaches_target():
    bot = hb.HanBot()
    r = _fly(_fdm(), bot, lambda me: (3.0, 90.0), 5.0)
    assert abs(r[-1, 2] - 90.0) < 8.0, r[-1, 2]
    bot = hb.HanBot()
    r = _fly(_fdm(), bot, lambda me: (3.0, -120.0), 6.0)
    assert abs(r[-1, 2] - (-120.0)) < 10.0, r[-1, 2]


def test_split_s_is_flown_and_recoverable_from_altitude():
    """Target behind and above the bot at 25000 ft: the split-S is selected, flown (roll to inverted,
    pull through the vertical), and the bot is still controlled and high above the ground afterwards.
    (As in the authors' code the maneuver is dropped when the tree picks another mode, so it does not
    always run to stage 3.)"""
    me_f = _fdm(0.0, 0.0, 25000.0, 0.8)
    tg_f = _fdm(-1500.0, 0.0, 26500.0, 0.8)
    bot = hb.HanBot(True, True, True)
    seen_split, min_alt, max_nz = False, 1e9, 0.0
    for k in range(25 * 15):
        me, tg = hb.read_state(me_f), hb.read_state(tg_f)
        c = bot.step(me, tg)
        seen_split |= c["mode"] == hb.SPLIT_S
        me_f["fcs/elevator-cmd-norm"] = c["elevator"]
        me_f["fcs/aileron-cmd-norm"] = c["aileron"]
        me_f["fcs/rudder-cmd-norm"] = c["rudder"]
        me_f["fcs/throttle-cmd-norm[0]"] = c["throttle"]
        tg_f["fcs/elevator-cmd-norm"] = -0.1
        tg_f["fcs/throttle-cmd-norm[0]"] = 0.6
        for _ in range(4):
            me_f.run()
            tg_f.run()
        min_alt = min(min_alt, me["alt_ft"])
        max_nz = max(max_nz, me["nz"])
    assert seen_split and not bot.sp_stage1, (seen_split, bot.sp_stage1)  # got inverted (stage 1 done)
    assert min_alt > 8000.0, min_alt
    assert max_nz < 9.5, max_nz


# ---------------------------------------------------------------------------------- env side
def _env(behavior):
    return SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, opponent_behavior=behavior,
                               stack_size=1, use_temporal_stack=True, temporal_stack_lags=(100, 50, 3, 2, 1, 0))


def test_env_runs_han_bot_with_paper_ics():
    env = _env("han_111")
    env.ic_mode = "han"
    np.random.seed(3)
    env.reset()
    assert env._han_bot is not None
    f1, f2 = env.fdms["agent_1"], env.fdms["agent_2"]
    assert 0.29 <= f1["velocities/mach"] <= 0.91 and 0.29 <= f2["velocities/mach"] <= 0.91
    assert 9000.0 < f2["position/h-sl-ft"] < 27000.0
    for _ in range(150):
        _, _, terms, truncs, _ = env.step({"agent_1": np.zeros(3, dtype=np.float32)})
        if any(terms.values()) or any(truncs.values()):
            break
    assert env._han_last["mode"] in hb.MODE_NAMES and sum(env._han_bot.mode_counts.values()) > 0
    env.close()


def test_same_seed_same_episode():
    def trace(seed):
        env = _env("han_110")
        env.ic_mode = "han"
        np.random.seed(seed)
        env.reset()
        out = []
        for _ in range(60):
            env.step({"agent_1": np.zeros(3, dtype=np.float32)})
            out.append((env.fdms["agent_2"]["position/h-sl-ft"], env.fdms["agent_2"]["attitude/phi-rad"]))
        env.close()
        return out

    assert trace(11) == trace(11) and trace(11) != trace(12)


def test_bot_can_kill_with_symmetric_wez():
    """Target 2000 ft ahead of the bot, same heading and speed: with symmetric_wez the bot holds the
    WEZ for 16 steps and the learner is defeated; without it nobody can score (the old scripted bots)."""
    def ics():
        base = dict(alt=15000.0, vc=hb.mach_to_cas_kts(0.6, 15000.0), pitch=0.0, roll=0.0, yaw=0.0, long=-122.3749)
        return {"agent_1": dict(base, lat=37.619 + np.degrees(2000.0 / hb.R_FT)), "agent_2": dict(base, lat=37.619)}

    out = {}
    for sym in (True, False):
        env = _env("han_000")
        env.symmetric_wez = sym
        env._get_initial_conditions = ics
        env.reset()
        done, last = False, None
        for t in range(120):
            _, _, terms, truncs, infos = env.step({"agent_1": np.array([0.0, -0.1, 0.2], dtype=np.float32)})
            rc = infos.get("agent_1", {}).get("reward_components")
            if rc:
                last = rc
            if any(terms.values()) or any(truncs.values()):
                break
        out[sym] = (last.get("defeat_penalty", 0.0) < 0.0, t)
        env.close()
    assert out[True][0] and out[True][1] < 100, out
    assert not out[False][0], out


def test_mutual_lock_stalls_the_bots_counter_too():
    """Head-on, both aimed at each other inside the WEZ range: the learner's counter is blocked by the face-shot
    rule, so the bot's must be as well (otherwise the bot wins every mutual lock). Both aircraft level, 2500 ft apart."""
    def ics():
        base = dict(alt=15000.0, vc=hb.mach_to_cas_kts(0.6, 15000.0), pitch=0.0, roll=0.0, long=-122.3749)
        return {"agent_1": dict(base, yaw=0.0, lat=37.619),
                "agent_2": dict(base, yaw=180.0, lat=37.619 + np.degrees(2500.0 / hb.R_FT))}

    env = _env("han_000")
    env.symmetric_wez = True
    env._get_initial_conditions = ics
    env.reset()
    defeated, bot_max = False, 0
    for t in range(12):
        _, _, terms, truncs, infos = env.step({"agent_1": np.array([0.0, -0.1, 0.2], dtype=np.float32)})
        bot_max = max(bot_max, env._opp_tracking_time)
        rc = infos.get("agent_1", {}).get("reward_components", {})
        defeated |= rc.get("defeat_penalty", 0.0) < 0.0
        if any(terms.values()) or any(truncs.values()):
            break
    env.close()
    assert not defeated and bot_max <= 2, (defeated, bot_max)  # blocked while we also have it in our cone


def test_old_bots_and_mixed_untouched():
    assert SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS == (
        "straight", "weaving", "defensive", "aggressive", "jinking", "break_extend")
    for b in ("straight", "break_extend", "mixed"):
        env = _env(b)
        env.reset()
        assert env._han_bot is None
        assert not hb.is_han(env._active_opponent_behavior)
        env.close()
    try:
        _env("han_2")
    except ValueError:
        pass
    else:
        raise AssertionError("bad han name accepted")


def test_eval_seed_independent_of_target_and_variant():
    from tasks.dogfight.eval_han import episode_seed

    assert episode_seed(1, 3) == episode_seed(1, 3) and episode_seed(1, 3) != episode_seed(1, 4)


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


def main(names):
    todo = [t for t in TESTS if not names or t.__name__ in names or t.__name__[5:] in names]
    failed = 0
    for t in todo:
        try:
            t()
            print(f"PASS {t.__name__}", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL {t.__name__}", flush=True)
            traceback.print_exc()
    print(f"{len(todo) - failed}/{len(todo)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)
