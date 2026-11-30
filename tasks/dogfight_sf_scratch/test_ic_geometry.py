"""Tests of the Exp 24.9 start geometry (ic_geometry). Run from the repository root:
    python -m tasks.dogfight_sf_scratch.test_ic_geometry
"""
import tempfile
from pathlib import Path

import numpy as np
import yaml

from tasks.dogfight_sf_scratch import rollback_eval, rollback_runner
from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.experiment_config import CONFIG_DIR, load_experiment_config

GEOMETRY = dict(dist_ft=[7000, 20000], neutral_dist_ft=[10000, 20000], heading_deg=20, position_angle_deg=30)
ARMS = ["exp24_9a_stage1_4_plain", "exp24_9b_stage1_4_pfsp", "exp24_9c_stage1_4_switch",
        "exp24_9d_stage1_4_pfsp_switch", "exp24_9e_stage1_4_pfsp_switch_rollback"]
FT = SelfPlayDogfightEnv.FT_PER_DEG_LAT


class _Starts:
    """Just what _get_initial_conditions reads (no JSBSim)."""
    def __init__(self, mode, geometry):
        self.ic_mode, self.ic_geometry = mode, geometry
        self.sim_agents = ["agent_1", "agent_2"]
        self.IC_ENERGY_SPREAD, self.FT_PER_DEG_LAT = SelfPlayDogfightEnv.IC_ENERGY_SPREAD, FT

    def draw(self):
        return SelfPlayDogfightEnv._get_initial_conditions(self)


def relative(ics):
    """(range ft, bearing of agent_2 from agent_1 in deg, -180..180)"""
    a, b = ics["agent_1"], ics["agent_2"]
    north = (b["lat"] - a["lat"]) * FT
    east = (b["long"] - a["long"]) * FT * np.cos(np.radians(a["lat"]))
    return float(np.hypot(north, east)), float(np.degrees(np.arctan2(east, north)))


def off(angle, base):
    return (angle - base + 180.0) % 360.0 - 180.0


def test_without_ic_geometry_the_starts_are_the_fixed_ones():
    for mode, lat_1, lat_2, heading_2 in (("neutral", -0.02, 0.02, 180.0), ("offensive", -0.02, 0.0, 0.0),
                                          ("defensive", 0.0, -0.02, 0.0)):
        np.random.seed(3)
        for _ in range(200):
            ics = _Starts(mode, None).draw()
            assert np.isclose(ics["agent_1"]["lat"], 37.6190 + lat_1) and np.isclose(ics["agent_2"]["lat"], 37.6190 + lat_2)
            assert ics["agent_1"]["long"] == ics["agent_2"]["long"] == -122.3749
            assert abs(ics["agent_1"]["yaw"]) <= 15.0 and abs(ics["agent_2"]["yaw"] - heading_2) <= 15.0


def test_the_random_ranges_angles_and_headings_of_every_start_set():
    for mode, lo, hi, side, heading_2 in (("neutral", 10000, 20000, 0.0, 180.0), ("offensive", 7000, 20000, 0.0, 0.0),
                                          ("defensive", 7000, 20000, 180.0, 0.0)):
        np.random.seed(5)
        draws = [_Starts(mode, GEOMETRY).draw() for _ in range(3000)]
        dist, bearing = np.array([relative(d) for d in draws]).T
        angle = off(bearing, side)
        assert lo - 1 <= dist.min() < lo + 200 and hi - 200 < dist.max() <= hi + 1, (mode, dist.min(), dist.max())
        assert -30.01 <= angle.min() < -29 and 29 < angle.max() <= 30.01, (mode, angle.min(), angle.max())
        for agent, base in (("agent_1", 0.0), ("agent_2", heading_2)):
            h = off(np.array([d[agent]["yaw"] for d in draws]), base)
            assert -20.0 <= h.min() < -19 and 19 < h.max() <= 20.0, (mode, agent, h.min(), h.max())


def test_a_real_env_resets_with_the_geometry():
    env = SelfPlayDogfightEnv(render_mode="none", ic_geometry=GEOMETRY)
    env.ic_mode = "defensive"
    np.random.seed(11)
    seen = []
    for _ in range(5):
        env.reset()
        ics = {a: {"lat": env.fdms[a]["position/lat-geod-deg"], "long": env.fdms[a]["position/long-gc-deg"]}
               for a in ("agent_1", "agent_2")}
        seen.append(relative(ics))
    env.close()
    assert all(6900 <= d <= 20100 and abs(off(b, 180.0)) <= 30.5 for d, b in seen), seen
    assert len({round(d) for d, _ in seen}) > 1


def test_bad_geometries_are_rejected():
    raw = yaml.safe_load((CONFIG_DIR / "exp24_9_eval_wide.yaml").read_text(encoding="utf-8"))
    for bad in (dict(GEOMETRY, dist_ft=[20000, 7000]), dict(GEOMETRY, position_angle_deg=120), {"dist_ft": [7000, 8000]},
                dict(GEOMETRY, extra=1)):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(yaml.safe_dump(dict(raw, ic_geometry=bad)), encoding="utf-8")
            try:
                load_experiment_config(str(path), eval_only=True)
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad}")


def test_the_five_arms_share_everything_but_their_own_blocks():
    raw = {n: yaml.safe_load((CONFIG_DIR / f"{n}.yaml").read_text(encoding="utf-8")) for n in ARMS}
    own = {"pfsp", "switching", "rollback"}
    common = lambda n: {k: v for k, v in raw[n].items() if k not in own | {"name", "notes"}}
    assert all(common(n) == common(ARMS[0]) for n in ARMS)
    assert [sorted(own & set(raw[n])) for n in ARMS] == [[], ["pfsp"], ["switching"], ["pfsp", "switching"],
                                                        ["pfsp", "rollback", "switching"]]
    assert raw[ARMS[0]]["ic_geometry"] == GEOMETRY and raw[ARMS[0]]["ic_mixed_weights"] == [0.35, 0.15, 0.25, 0.25]
    assert raw[ARMS[0]]["scripted_prob"] == 0.25 and "anchor_min_share" not in raw[ARMS[1]]["pfsp"]
    assert raw[ARMS[1]]["pfsp"] == raw[ARMS[3]]["pfsp"] == raw[ARMS[4]]["pfsp"]
    assert raw[ARMS[2]]["switching"] == raw[ARMS[3]]["switching"] == raw[ARMS[4]]["switching"]
    with tempfile.TemporaryDirectory() as tmp:  # every arm loads (a stand-in for the start policy)
        start = Path(tmp) / "start.pt"
        start.write_bytes(b"x")
        for n in ARMS:
            path = Path(tmp) / f"{n}.yaml"
            path.write_text(yaml.safe_dump(dict(raw[n], init_from_checkpoint=str(start))), encoding="utf-8")
            assert load_experiment_config(str(path)).ic_geometry == GEOMETRY


def test_the_wide_eval_config_is_the_x3_config_with_the_geometry():
    read = lambda n: yaml.safe_load((CONFIG_DIR / f"{n}.yaml").read_text(encoding="utf-8"))
    old, wide = read("exp24_3_stage1_4_stage4"), read("exp24_9_eval_wide")
    assert {k for k in set(old) | set(wide) if old.get(k) != wide.get(k)} == {"name", "ic_geometry"}
    assert load_experiment_config("exp24_9_eval_wide", eval_only=True).ic_geometry == GEOMETRY
    assert load_experiment_config("exp24_3_stage1_4_stage4", eval_only=True).ic_geometry is None


def test_the_rollback_arm_scores_on_the_wide_starts_with_its_held_out_opponents():
    r = yaml.safe_load((CONFIG_DIR / f"{ARMS[4]}.yaml").read_text(encoding="utf-8"))["rollback"]
    assert r["eval_config"] == "exp24_9_eval_wide" and r["defensive_weight"] == 1.5 and r["threshold"] == 2.0
    assert list(r["holdouts"]) == ["E24.4b-final", "E24.7-final"]
    assert not any("e22" in p.lower() or "24_8" in p for p in r["holdouts"].values())
    assert len(rollback_eval.build_groups(list(r["holdouts"]), r["defensive_weight"])) == 10


def test_exp24_9f_is_24_9e_with_threshold_0_and_a_500m_budget():
    read = lambda n: yaml.safe_load((CONFIG_DIR / f"{n}.yaml").read_text(encoding="utf-8"))
    e, f = read(ARMS[4]), read("exp24_9f_stage1_4_pfsp_switch_rollback_t0")
    assert {k for k in set(e) | set(f) if e.get(k) != f.get(k)} == {"name", "notes", "rollback"}
    r, s = e["rollback"], f["rollback"]
    assert {k for k in set(r) | set(s) if r.get(k) != s.get(k)} == {"threshold", "max_total_steps"}
    assert s["threshold"] == 0.0 and s["max_total_steps"] == 500_000_000
    params = rollback_runner.make_params(s, f["league_snapshot_freq"], f["total_timesteps"], 0)
    assert (params.threshold, params.end_step, params.max_total_slices) == (0.0, 20, 100)


def test_the_gamma_arms_are_24_9a_with_only_gamma_changed():
    read = lambda n: yaml.safe_load((CONFIG_DIR / f"{n}.yaml").read_text(encoding="utf-8"))
    a = read(ARMS[0])
    for tag, gamma in (("g996", 0.996), ("g999", 0.999)):
        name = f"exp24_9a_{tag}_stage1_4_plain"
        c = read(name)
        assert {k for k in set(a) | set(c) if a.get(k) != c.get(k)} == {"name", "notes", "gamma"}
        assert c["gamma"] == gamma and a["gamma"] == 0.99 and c["name"] == name
        assert load_experiment_config(name, eval_only=True).gamma == gamma


def test_exp24_9f_g996_is_24_9f_with_only_gamma_changed():
    read = lambda n: yaml.safe_load((CONFIG_DIR / f"{n}.yaml").read_text(encoding="utf-8"))
    name = "exp24_9f_g996_stage1_4_pfsp_switch_rollback_t0"
    f, g = read("exp24_9f_stage1_4_pfsp_switch_rollback_t0"), read(name)
    assert {k for k in set(f) | set(g) if f.get(k) != g.get(k)} == {"name", "notes", "gamma"}
    assert g["gamma"] == 0.996 and g["name"] == name
    assert load_experiment_config(name, eval_only=True).gamma == 0.996


def test_exp24_9f_c1_is_24_9f_with_only_consecutive_changed():
    read = lambda n: yaml.safe_load((CONFIG_DIR / f"{n}.yaml").read_text(encoding="utf-8"))
    name = "exp24_9f_c1_stage1_4_pfsp_switch_rollback_t0"
    f, c = read("exp24_9f_stage1_4_pfsp_switch_rollback_t0"), read(name)
    assert {k for k in set(f) | set(c) if f.get(k) != c.get(k)} == {"name", "notes", "rollback"}
    assert {k for k in set(f["rollback"]) | set(c["rollback"]) if f["rollback"].get(k) != c["rollback"].get(k)} == {"consecutive"}
    assert c["name"] == name
    params = rollback_runner.make_params(c["rollback"], c["league_snapshot_freq"], c["total_timesteps"], 0)
    assert (params.consecutive, params.threshold, params.end_step, params.max_total_slices) == (1, 0.0, 20, 100)


def test_exp24_9f_c1s1_is_24_9f_c1_under_another_name():
    read = lambda n: yaml.safe_load((CONFIG_DIR / f"{n}.yaml").read_text(encoding="utf-8"))
    name = "exp24_9f_c1s1_stage1_4_pfsp_switch_rollback_t0"
    c, s = read("exp24_9f_c1_stage1_4_pfsp_switch_rollback_t0"), read(name)
    assert {k for k in set(c) | set(s) if c.get(k) != s.get(k)} == {"name", "notes"}
    assert s["name"] == name


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print("PASS", n)
    print(f"{len(tests)}/{len(tests)} passed")
