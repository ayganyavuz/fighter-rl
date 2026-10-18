"""Checks for the state-level sensor noise of the v2 / v3 observation (sensors.StateSensorModel). Plain asserts:

    python -m tasks.dogfight_sf_scratch.test_state_sensors
"""

import numpy as np

from tasks.dogfight_sf_scratch.observation import ObservationBuilder, geometry
from tasks.dogfight_sf_scratch.sensors import COMMAND_KEYS, STATE_STD, StateSensorModel


def _state(alt=15000.0, lat=0.0, lon=0.0, psi=0.0, theta=0.02, phi=0.1, speed_kts=420.0, climb=0.0):
    vt = speed_kts * 1.68781
    v_ned = np.array([vt * np.cos(psi), vt * np.sin(psi), -climb])
    return {
        "alt": alt, "lat": lat, "lon": lon, "vc_kts": speed_kts, "vt_fps": vt, "mach": 0.65,
        "phi": phi, "theta": theta, "psi": psi, "p": 0.05, "q": 0.01, "r": 0.0, "hdot": climb,
        "alpha": 0.05, "beta": 0.0, "nz": 1.0, "qbar": 700.0, "thrust": 12000.0,
        "elev": 0.1, "ail": -0.2, "rud": 0.0, "thr": 0.7, "v_ned": v_ned,
    }


def _pair(range_ft=3000.0, bearing_deg=0.0, theta=0.02):
    """own flying north, the target `range_ft` ahead (rotated by bearing_deg) and level with us"""
    own = _state(theta=theta)
    b = np.radians(bearing_deg)
    tgt = _state(lat=range_ft * np.cos(b) / 20925000.0, lon=range_ft * np.sin(b) / 20925000.0, psi=np.pi)
    return own, tgt


def test_inactive_is_identity():
    m = StateSensorModel()
    own, tgt = _pair()
    o, t = m.apply(own, tgt)
    assert o is own and t is tgt and not m.active
    m.reset(0.0, 0.0, 0)
    assert m.apply(own, tgt)[0] is own


def test_delay_reports_the_past_and_commands_stay_current():
    m = StateSensorModel()
    m.reset(0.0, 0.0, 2)
    seen = []
    for k in range(6):
        own, tgt = _pair()
        own["alt"] = 10000.0 + 100.0 * k
        own["elev"] = 0.01 * k
        tgt["alt"] = 20000.0 + 100.0 * k
        o, t = m.apply(own, tgt)
        seen.append((o["alt"], round(t["alt"] - o["alt"]), o["elev"]))
    # delayed by 2 steps (the first frame stands in until the buffer is full); the command echo is current
    assert [round(s[0]) for s in seen] == [10000, 10000, 10000, 10100, 10200, 10300], seen
    assert all(abs(s[2] - 0.01 * k) < 1e-12 for k, s in enumerate(seen))
    # the relative altitude is the delayed one too (10000 ft above us, constant here)
    assert all(s[1] == 10000 for s in seen), seen


def test_noise_level_and_zero_mean():
    eps = 0.05
    m = StateSensorModel(rho=0.0)
    m.reset(eps, 0.0, 0)
    own, tgt = _pair()
    phis, thetas, speeds, alts = [], [], [], []
    for _ in range(20000):
        o, _t = m.apply(own, tgt)
        phis.append(np.degrees(o["phi"] - own["phi"]))
        thetas.append(np.degrees(o["theta"] - own["theta"]))
        speeds.append(o["vc_kts"] / own["vc_kts"] - 1.0)
        alts.append(o["alt"] - own["alt"])
    for name, x, key in (("phi", phis, "phi_deg"), ("theta", thetas, "theta_deg"), ("speed", speeds, "speed_rel"),
                         ("alt", alts, "alt_ft")):
        want = eps * STATE_STD[key]
        assert abs(np.std(x) / want - 1.0) < 0.03, (name, np.std(x), want)
        assert abs(np.mean(x)) < 0.03 * want, (name, np.mean(x))


def test_bias_is_constant_within_an_episode_and_redrawn_per_episode():
    m = StateSensorModel(rho=0.0)
    m.reset(0.0, 0.05, 0)
    own, tgt = _pair()
    offs = [m.apply(own, tgt)[0]["phi"] - own["phi"] for _ in range(5)]
    assert np.ptp(offs) < 1e-12 and abs(offs[0]) > 0.0
    m.reset(0.0, 0.05, 0)
    assert abs(m.apply(own, tgt)[0]["phi"] - own["phi"] - offs[0]) > 1e-9
    # bias sigma over many episodes = beta * std
    draws = []
    for _ in range(4000):
        m.reset(0.0, 0.05, 0)
        draws.append(np.degrees(m.apply(own, tgt)[0]["theta"] - own["theta"]))
    assert abs(np.std(draws) / (0.05 * STATE_STD["theta_deg"]) - 1.0) < 0.05


def test_ata_error_comes_from_the_body_frame_measurement_only():
    """The target direction is measured in our body frame, so our own attitude noise must not change the ATA."""
    own, tgt = _pair(range_ft=3000.0, bearing_deg=2.0)
    true_ata = geometry(own, tgt, nose=True)["ata"]
    std = {k: 0.0 for k in STATE_STD}
    for k in ("phi_deg", "theta_deg", "psi_deg"):
        std[k] = STATE_STD[k]  # attitude noise only
    m = StateSensorModel(std)
    m.reset(0.05, 0.0, 0)
    for _ in range(50):
        o, t = m.apply(own, tgt)
        assert abs(geometry(o, t, nose=True)["ata"] - true_ata) < 1e-9
    # with the line-of-sight noise on, the ATA error is that of the radar: ~0.7 deg per axis
    m = StateSensorModel({k: (STATE_STD[k] if k == "los_deg" else 0.0) for k in STATE_STD}, rho=0.0)
    m.reset(0.05, 0.0, 0)
    own0, tgt0 = _pair(range_ft=3000.0, bearing_deg=0.0, theta=0.0)  # nose level, target dead ahead: true ATA = 0
    atas = []
    for _ in range(8000):
        o, t = m.apply(own0, tgt0)
        atas.append(np.degrees(geometry(o, t, nose=True)["ata"]))
    want = 0.05 * STATE_STD["los_deg"] * np.sqrt(2.0)  # two perpendicular axes
    assert abs(np.sqrt(np.mean(np.square(atas))) - want) < 0.05 * want + 0.01, (np.sqrt(np.mean(np.square(atas))), want)


def test_noise_is_correlated_over_time_by_default():
    from tasks.dogfight_sf_scratch.sensors import SENSOR_RHO

    m = StateSensorModel()
    assert m.rho == SENSOR_RHO > 0.0
    m.reset(0.1, 0.0, 0)
    own, tgt = _pair()
    x = np.array([m.apply(own, tgt)[0]["alt"] - own["alt"] for _ in range(40000)])
    r1 = np.corrcoef(x[:-1], x[1:])[0, 1]
    assert abs(r1 - SENSOR_RHO) < 0.02, r1                      # lag-1 correlation = rho
    assert abs(x.std() / (0.1 * STATE_STD["alt_ft"]) - 1.0) < 0.1  # the stationary sigma is eps * std


def test_range_noise_is_relative():
    m = StateSensorModel({k: (STATE_STD[k] if k == "range_rel" else 0.0) for k in STATE_STD}, rho=0.0)
    m.reset(0.05, 0.0, 0)
    for rng_ft in (1000.0, 3000.0):
        own, tgt = _pair(range_ft=rng_ft)
        d = [geometry(*m.apply(own, tgt), nose=True)["dist"] for _ in range(8000)]
        assert abs(np.std(d) / (rng_ft * 0.05 * STATE_STD["range_rel"]) - 1.0) < 0.05, (rng_ft, np.std(d))
        assert abs(np.mean(d) / rng_ft - 1.0) < 0.002


def test_observation_stays_finite_and_changes():
    b = ObservationBuilder(version="v3")
    b_noisy = ObservationBuilder(version="v3")
    m = StateSensorModel()
    m.reset(0.05, 0.05, 1)
    own, tgt = _pair(range_ft=2500.0, bearing_deg=1.0)
    clean = noisy = None
    for _ in range(12):
        clean = b.build(own, tgt)
        noisy = b_noisy.build(*m.apply(own, tgt))
    assert clean.shape == noisy.shape == (308,)
    assert np.all(np.isfinite(noisy)) and np.abs(noisy).max() <= 1.0
    assert not np.allclose(clean, noisy)


def test_env_regression_and_noisy_observation():
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv

    def run(override):
        env = SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, opponent_behavior="straight",
                                  obs_version="v3", temporal_stack_lags=(100, 50, 2, 1, 0), noise_override=override)
        np.random.seed(7)
        obs, _ = env.reset()
        out = [np.array(obs["agent_1"])]
        for _ in range(20):
            obs, *_ = env.step({"agent_1": np.array([0.0, 0.0, 0.5, 0.0], dtype=np.float32)})
            out.append(np.array(obs["agent_1"]))
        env.close()
        return np.array(out)

    clean = run(None)
    assert clean.shape == (21, 308)
    # a plan with every noise level at zero is the clean env, bit for bit
    zero = run({"agent_1": {"sensor_eps": 0.0, "sensor_beta": 0.0, "delay": 0}})
    assert np.array_equal(clean, zero)
    noisy = run({"agent_1": {"sensor_eps": 0.05, "sensor_beta": 0.05, "delay": 1}})
    assert noisy.shape == clean.shape and np.all(np.isfinite(noisy)) and not np.allclose(noisy, clean)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)}/{len(tests)} passed")
