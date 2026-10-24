"""Checks for kill_rule "area" (Exp 24.3): the presented-area table, the kill counter increments, the scaled WEZ
reward / danger penalty, the mutual-kill outcome bucket and that kill_rule "steps" is unchanged. Plain asserts:

    .venv/bin/python -m tasks.dogfight_sf_scratch.test_area_kill
"""

import numpy as np

from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.episode_metrics import flatten_episode_summary
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.presented_area import max_area_m2, planform_area_m2, presented_area_body, presented_area_m2

NOSE, SIDE, TOP = 5.02, 25.37, 50.72


def test_table_values():
    for u, want in (([1, 0, 0], NOSE), ([-1, 0, 0], NOSE), ([0, 1, 0], SIDE), ([0, -1, 0], SIDE),
                    ([0, 0, 1], TOP), ([0, 0, -1], TOP)):
        assert abs(presented_area_body(u) - want) < 0.05, (u, presented_area_body(u))
    assert abs(planform_area_m2() - TOP) < 0.05 and TOP <= max_area_m2() < 1.01 * TOP
    # u and -u see the same silhouette (two separately rasterised table cells: within ~3%)
    rng = np.random.default_rng(0)
    for u in rng.normal(size=(200, 3)):
        a, b = presented_area_body(u), presented_area_body(-u)
        assert abs(a - b) / max(a, b) < 0.03, (u, a, b)
        assert NOSE - 0.05 <= a <= 1.01 * TOP


def test_world_attitude():
    # level, heading north: from straight above / ahead / the east side
    assert abs(presented_area_m2(0.0, 0.0, 0.0, [0, 0, 1]) - TOP) < 0.05
    assert abs(presented_area_m2(0.0, 0.0, 0.0, [-1, 0, 0]) - NOSE) < 0.05
    assert abs(presented_area_m2(0.0, 0.0, 0.0, [0, -1, 0]) - SIDE) < 0.05
    # banked 90 deg right: a viewer on the east side sees the planform (a turning target shows its top / belly)
    assert abs(presented_area_m2(np.pi / 2, 0.0, 0.0, [0, -1, 0]) - TOP) < 0.05
    # heading east: the viewer east of it is nose-on
    assert abs(presented_area_m2(0.0, 0.0, np.pi / 2, [0, -1, 0]) - NOSE) < 0.05


def _env(kill_rule):
    env = SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, opponent_behavior="straight",
                              engagement_rules="v2", obs_version="v3", opp_lock_deg=0.0, kill_rule=kill_rule,
                              tracking_steps_to_win=5)
    env.ic_mode = "neutral"
    env.reset()
    return env


def _g(area_opp, area_own, ata_deg=1.0, opp_ata_deg=90.0):
    return {"ata_rad": np.radians(ata_deg), "opp_ata_rad": np.radians(opp_ata_deg), "in_rng": True,
            "area_opp": area_opp, "area_own": area_own}


def test_counter_increments():
    env = _env("area")
    env.tracking_time["agent_1"] = 0.0
    for _ in range(4):
        env._wez_danger_reward("agent_1", _g(1.0, 1.0), 2000.0, 0.0)  # planform: +1 per step
    assert abs(env.tracking_time["agent_1"] - 4.0) < 1e-9
    env._wez_danger_reward("agent_1", _g(SIDE / TOP, 1.0), 2000.0, 0.0)  # side: +0.5
    assert abs(env.tracking_time["agent_1"] - 4.5) < 1e-3
    env._wez_danger_reward("agent_1", _g(1.0, 1.0, ata_deg=10.0), 2000.0, 0.0)  # out of the cone: -1
    assert abs(env.tracking_time["agent_1"] - 3.5) < 1e-3
    # steps needed per presented area: planform 5, side 10, nose-on ~51
    for u, steps in (([0, 0, 1], 5), ([0, 1, 0], 10), ([1, 0, 0], 51)):
        area = presented_area_body(u)
        env.tracking_time["agent_1"] = 0.0
        n = 0
        while env.tracking_time["agent_1"] < env.tracking_steps_to_win - 1e-9:
            env._wez_danger_reward("agent_1", _g(area / env.kill_area_ref_m2, 1.0), 2000.0, 0.0)
            n += 1
        assert n == steps, (area, n)


def test_reward_scaling():
    env = _env("area")
    full = env._wez_danger_reward("agent_1", _g(1.0, 1.0, ata_deg=1.0, opp_ata_deg=1.0), 2000.0, 0.0)
    half = env._wez_danger_reward("agent_1", _g(0.5, 0.25, ata_deg=1.0, opp_ata_deg=1.0), 2000.0, 0.0)
    rc_wez = env.v2_wez_reward(1.0, 1.0, 0.0, 0.0) * env.reward_weights["wez_reward"]
    danger = env.v2_danger(1.0) * env.reward_weights.get("danger_penalty", 0.0)
    assert abs(full - (rc_wez + danger)) < 1e-9 and abs(half - (0.5 * rc_wez + 0.25 * danger)) < 1e-9
    # no lock ramp: full WEZ reward even with the opponent's nose on us
    assert env.v2_wez_reward(1.0, 0.5, 0.0, 0.0) == env.v2_wez_reward(1.0, 90.0, 0.0, 0.0) > 0


def test_steps_rule_unchanged():
    env = _env("steps")
    assert not hasattr(env, "kill_area_ref_m2") or env.kill_rule == "steps"
    env.tracking_time["agent_1"] = 0
    env._wez_danger_reward("agent_1", _g(1.0, 1.0), 2000.0, 0.0)
    assert env.tracking_time["agent_1"] == 1
    # the geometry carries neutral fractions, so the shaping is the old one
    env.step({"agent_1": np.array([0.0, 0.0, 0.5, 0.0], dtype=np.float32)})
    g = env._pair_geometry("agent_1", "agent_2", 10000.0)
    assert g["area_opp"] == 1.0 and g["area_own"] == 1.0
    # the 5 deg lock keeps its 10 deg ramp under "steps"
    env5 = SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, engagement_rules="v2", opp_lock_deg=5)
    assert (env5.opp_lock_deg, env5.opp_ramp_end_deg) == (5.0, 15.0)


def test_area_episode_runs():
    env = _env("area")
    np.random.seed(1)
    env.reset()
    for _ in range(300):
        _, _, te, tr, infos = env.step({"agent_1": np.random.uniform(-1, 1, 4).astype(np.float32)})
        g = env._pair_geometry("agent_1", "agent_2", 10000.0)
        assert NOSE / TOP - 0.01 <= g["area_opp"] <= 1.01
        if any(te.values()) or any(tr.values()):
            break


def test_mutual_kill_bucket():
    summary = {k: 0.0 for k in ("avg_distance_ft", "avg_energy", "avg_tracking_time", "time_jsbsim_ms",
                                "time_reward_ms", "time_obs_ms")}
    summary["reward_sums"] = {"mutual_kill": 1.0}
    summary["ic_mode"] = "neutral"
    out = flatten_episode_summary(summary)
    assert out["outcome/mutual_kill"] == 1.0 and out["winrate/overall"] == 0.0 and out["outcome/truncation"] == 0.0
    assert out["outcome/ic_neutral_mutual_kill"] == 1.0


def test_configs():
    for stage in ("1_1_straight", "1_2_mixed", "1_4_stage4"):
        new = load_experiment_config(f"exp24_3_stage{stage}", eval_only=True)
        old = load_experiment_config(f"exp24_2_stage{stage}", eval_only=True)
        assert new.kill_rule == "area" and new.opp_lock_deg == 0 and new.kill_area_ref_m2 is None
        assert old.kill_rule == "steps" and old.opp_lock_deg == 5


def test_area_needs_v2():
    for kw in ({"engagement_rules": "v1"}, {"engagement_rules": "v2", "han_rules": True}):
        try:
            SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, kill_rule="area", **kw)
        except ValueError:
            continue
        raise AssertionError(kw)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
