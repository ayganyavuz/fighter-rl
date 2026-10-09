"""Stage 5 noise / disturbance tests (plain asserts, no pytest needed).

    python -m tasks.dogfight.test_noise [name ...]      # all tests, or the named ones

Covers the pure sampling logic (schedule tables, mode matrices, pool groups), the
sensor and control models' statistics, and the JSBSim side (wind vector, independent
turbulence realisations, low-altitude continuity). The "noise off == old behaviour,
bit-for-bit" guarantee was checked against trajectories recorded from the pre-change
code (dummy, league and two-agent envs, fixed seed); here only its structural parts
are asserted (identity, no RNG draws while inactive).
"""
import io
import contextlib
import os
import sys
import tempfile
import traceback

import numpy as np

from tasks.dogfight.disturbances import W20_FPS, apply_turbulence
from tasks.dogfight.noise_config import (
    KTS_TO_FPS,
    NoiseConfig,
    opponent_group,
    plan_from_override,
    sample_episode_plan,
    stage_probs,
)
from tasks.dogfight.sensors import (
    CHANNEL_NAMES,
    COMMAND_CHANNELS,
    STD_VECTOR,
    ControlNoiseModel,
    SensorModel,
)

CFG = NoiseConfig()
CMD_IDX = [CHANNEL_NAMES.index(c) for c in COMMAND_CHANNELS]
NOISY_IDX = [i for i in range(28) if i not in CMD_IDX]


def _close(a, b, rel=0.0, abs_=0.0):
    return abs(a - b) <= max(abs_, rel * abs(b))


# ---------------------------------------------------------------- pure logic
def test_stage_tables():
    sev = lambda s: stage_probs(s, CFG.severity_stage_steps, CFG.severity_weights)
    assert np.allclose(sev(0), [1.0])
    assert np.allclose(sev(8_000_000), [0.6, 0.4])
    assert np.allclose(sev(16_000_000), [0.3 / 0.7, 0.2 / 0.7, 0.2 / 0.7])
    assert np.allclose(sev(23_000_000), [1 / 3, 2 / 9, 2 / 9, 2 / 9])
    assert np.allclose(sev(30_000_000), [0.30, 0.20, 0.20, 0.20, 0.10])
    assert np.allclose(sev(90_000_000), [0.30, 0.20, 0.20, 0.20, 0.10])
    dly = lambda s: stage_probs(s, CFG.delay_stage_steps, CFG.delay_weights)
    assert np.allclose(dly(0), [1.0])
    assert np.allclose(dly(9_999_999), [1.0])
    assert np.allclose(dly(10_000_000), [0.4 / 0.75, 0.35 / 0.75])
    assert np.allclose(dly(25_000_000), [0.40, 0.35, 0.25])


def test_config_validation():
    for bad in (dict(severity_weights=(1.0, 0.0)), dict(delay_weights=(0.5, 0.5)),
                dict(ramp_steps=0), dict(mode_probs={"legacy": (1, 0, 0)}),
                dict(mode_probs={"legacy": (0.5, 0.5, 0.5), "ramp": (1, 0, 0), "mature": (1, 0, 0)})):
        try:
            NoiseConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"NoiseConfig accepted invalid {bad}")
    assert NoiseConfig.from_dict({}).to_dict() == CFG.to_dict()
    assert NoiseConfig.from_dict(CFG) is CFG


def test_opponent_groups():
    r = CFG.ramp_steps
    assert opponent_group("/x/snap_legacy_run_ckpt.zip", r) == "legacy"
    assert opponent_group("/x/snap_000000000000.zip", r) == "legacy"
    assert opponent_group("/x/snap_000004999936.zip", r) == "ramp"
    assert opponent_group("/x/snap_000029999616.zip", r) == "ramp"
    assert opponent_group("/x/snap_000034999552.zip", r) == "mature"
    assert opponent_group("C:\\x\\snap_000034999552.pt", r) == "mature"


def test_plan_sampling():
    np.random.seed(1)
    n = 6000
    steps = 40_000_000  # past the ramp: full levels
    for group, probs in CFG.mode_probs.items():
        modes = [sample_episode_plan(CFG, steps, group, False).mode for _ in range(n)]
        for mode, p in zip(("clean", "learner_noisy", "both_noisy"), probs):
            f = modes.count(mode) / n
            assert abs(f - p) < 4 * np.sqrt(p * (1 - p) / n) + 1e-9, (group, mode, f, p)
    scripted = [sample_episode_plan(CFG, steps, "none", True).mode for _ in range(n)]
    f = scripted.count("scripted_noisy") / n
    assert abs(f - CFG.scripted_noisy_prob) < 4 * np.sqrt(0.625 * 0.375 / n)

    # Clean episodes switch everything off, incl. wind/turbulence.
    plans = [sample_episode_plan(CFG, steps, "mature", False) for _ in range(2000)]
    for p in plans:
        if p.mode == "clean":
            assert p.agents == {} and p.wind_ned_fps == (0.0, 0.0) and p.severity == 0
        else:
            assert "agent_1" in p.agents
            assert ("agent_2" in p.agents) == (p.mode == "both_noisy")
        for an in p.agents.values():
            assert 0 <= an.sensor_eps <= CFG.sensor_eps_max and 0 <= an.sensor_beta <= CFG.sensor_beta_max
            assert 0 <= an.ctrl_bias <= CFG.ctrl_bias_max and 0 <= an.ctrl_noise <= CFG.ctrl_noise_max
            assert an.delay in (0, 1, 2)
        assert p.severity in range(5)
    # Ramp start: every level is zero.
    for _ in range(300):
        p = sample_episode_plan(CFG, 0, "legacy", False)
        assert p.severity == 0 and p.wind_ned_fps == (0.0, 0.0)
        assert all(not a.noisy for a in p.agents.values())
    # Mid-ramp: bounds scale with the ramp fraction (15M of 30M = half).
    mid = [sample_episode_plan(CFG, 15_000_000, "ramp", False) for _ in range(3000)]
    assert max(a.sensor_eps for p in mid for a in p.agents.values()) <= 0.05 + 1e-12
    assert max(p.severity for p in mid) <= 2
    # Wind: components N(0, s*sigma): overall rms below the sigma_max, above zero.
    wind = np.array([p.wind_ned_fps for p in plans if p.mode != "clean"])
    rms = np.sqrt((wind ** 2).mean()) / KTS_TO_FPS
    assert 0.4 * CFG.wind_sigma_kts_max < rms < CFG.wind_sigma_kts_max, rms


def test_override_plan():
    p = plan_from_override({"agent_1": {"sensor_eps": 0.2, "delay": 1}, "severity": 3, "wind_ned_fps": (10.0, -5.0)})
    assert p.mode == "override" and p.agents["agent_1"].delay == 1 and "agent_2" not in p.agents
    assert p.wind_ned_fps == (10.0, -5.0) and p.severity == 3
    assert plan_from_override({}).mode == "clean"


# ------------------------------------------------------------ sensor / control
def test_sensor_identity_when_inactive():
    m = SensorModel()
    frame = np.linspace(-1, 1, 28).astype(np.float32)
    state = np.random.get_state()[1].copy()
    assert m.apply(frame) is frame
    m.reset(0.0, 0.0, 0)
    assert m.apply(frame) is frame
    assert np.array_equal(np.random.get_state()[1], state), "inactive model drew random numbers"
    c = ControlNoiseModel()
    a = np.array([0.1, -0.2, 0.3])
    assert c.apply(a) is a


def test_sensor_noise_statistics():
    np.random.seed(2)
    eps = 0.1
    m = SensorModel()
    m.reset(eps, 0.0, 0)
    frame = np.zeros(28, dtype=np.float32)
    frame[CMD_IDX] = [0.3, -0.2, 0.1, 0.9]
    out = np.array([m.apply(frame) for _ in range(40_000)])
    for i in NOISY_IDX:
        assert _close(out[:, i].std(), eps * STD_VECTOR[i], rel=0.03), (CHANNEL_NAMES[i], out[:, i].std())
        assert abs(out[:, i].mean()) < 0.05 * eps * STD_VECTOR[i] + 1e-4
    assert np.array_equal(out[:, CMD_IDX], np.tile(frame[CMD_IDX], (len(out), 1))), "command channels were touched"
    assert out.dtype == np.float32 and np.abs(out).max() <= 1.0


def test_sensor_bias_statistics():
    np.random.seed(3)
    beta = 0.1
    m = SensorModel()
    frame = np.zeros(28, dtype=np.float32)
    biases = []
    for _ in range(4000):
        m.reset(0.0, beta, 0)
        a, b = m.apply(frame), m.apply(frame)
        assert np.array_equal(a, b), "bias must be constant within an episode (no per-step noise)"
        biases.append(a.astype(np.float64))
    biases = np.array(biases)
    for i in NOISY_IDX:
        assert _close(biases[:, i].std(), beta * STD_VECTOR[i], rel=0.05), (CHANNEL_NAMES[i], biases[:, i].std())
    assert np.all(biases[:, CMD_IDX] == frame[CMD_IDX])


def test_sensor_delay():
    np.random.seed(4)
    d = 2
    m = SensorModel()
    m.reset(0.0, 0.0, d)
    vc = CHANNEL_NAMES.index("vc")
    frames = []
    for t in range(12):
        f = np.zeros(28, dtype=np.float32)
        f[vc] = t / 20.0
        f[CMD_IDX] = t / 30.0  # command channels must stay current (undelayed)
        frames.append(f)
        out = m.apply(f)
        expected = frames[max(t - d, 0)][vc]
        assert np.isclose(out[vc], expected), (t, out[vc], expected)
        assert np.allclose(out[CMD_IDX], f[CMD_IDX])
    m.reset(0.0, 0.0, d)  # new episode: the buffer starts over
    f = np.zeros(28, dtype=np.float32)
    f[vc] = 0.77
    assert np.isclose(m.apply(f)[vc], 0.77)


def test_control_noise_statistics():
    np.random.seed(5)
    c = ControlNoiseModel()
    c.reset(0.05, 0.05)
    a = np.zeros(3)
    out = np.array([c.apply(a) for _ in range(30_000)])
    assert np.allclose(out.mean(0), c.bias, atol=0.002)
    assert np.allclose(out.std(0), 0.05, rtol=0.03)
    biases = []
    for _ in range(5000):
        c.reset(0.05, 0.0)
        biases.append(c.apply(a))
    assert np.allclose(np.array(biases).std(0), 0.05, rtol=0.05)
    c.reset(0.0, 0.5)
    assert np.abs(c.apply(np.array([1.0, -1.0, 0.9]))).max() <= 1.0


# ------------------------------------------------------------------ JSBSim side
def _make_fdm(alt=15000.0, wind=None, severity=0, seed=None, w20=None):
    import jsbsim

    with contextlib.redirect_stdout(io.StringIO()):
        f = jsbsim.FGFDMExec(None)
        f.load_model("f16")
        f.set_dt(1 / 60)
        f["ic/lat-geod-deg"] = 37.619
        f["ic/long-gc-deg"] = -122.3749
        f["ic/h-sl-ft"] = alt
        f["ic/vc-kts"] = 400
        f["ic/theta-deg"] = 0
        f["ic/phi-deg"] = 0
        f["ic/psi-true-deg"] = 0
        f["propulsion/engine[0]/set-running"] = 1
        if wind is not None:
            from tasks.dogfight.disturbances import apply_wind_ic

            apply_wind_ic(f, *wind)
        if severity:
            apply_turbulence(f, severity, seed if seed is not None else 1)
            if w20 is not None:
                f["atmosphere/turbulence/milspec/windspeed_at_20ft_AGL-fps"] = w20
        f.run_ic()
    return f


def _turb_series(f, alt, secs=25):
    out = []
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(int(secs * 60)):
            f["position/h-sl-ft"] = alt
            f.run()
            if i > 600:
                out.append([f["atmosphere/turb-north-fps"], f["atmosphere/turb-east-fps"], f["atmosphere/turb-down-fps"]])
    return np.array(out)


def test_wind_vector():
    for wn, we in [(40.0, 0.0), (0.0, 40.0), (-25.0, 30.0), (-30.0, -20.0)]:
        f = _make_fdm(wind=(wn, we))
        assert _close(f["atmosphere/total-wind-north-fps"], wn, abs_=0.05), (wn, we)
        assert _close(f["atmosphere/total-wind-east-fps"], we, abs_=0.05), (wn, we)
        # IC speed is ground speed: the inertial velocity is unchanged, airspeed shifts.
        assert _close(f["velocities/v-north-fps"], 826.0, abs_=3.0)
    f0 = _make_fdm()
    assert f0["atmosphere/total-wind-north-fps"] == 0.0


def test_turbulence_seeds_independent():
    a = _turb_series(_make_fdm(severity=3, seed=11), 15000)
    b = _turb_series(_make_fdm(severity=3, seed=22), 15000)
    c = _turb_series(_make_fdm(severity=3, seed=11), 15000)
    assert np.allclose(a, c), "same seed must reproduce the realisation"
    assert abs(np.corrcoef(a[:, 0], b[:, 0])[0, 1]) < 0.3
    assert a.std() > 2.0  # severity 3 at 15k ft is ~4 ft/s


def test_turbulence_levels_and_low_altitude():
    sigma = lambda alt, sev, w20=None: _turb_series(_make_fdm(alt, severity=sev, seed=7, w20=w20), alt).std(0).mean()
    # severity ordering at a typical altitude
    s = [sigma(10000, k) for k in (1, 2, 3, 4)]
    assert s[0] < s[1] < s[2] < s[3], s
    assert 3.0 < s[2] < 7.5 and 5.0 < s[3] < 10.5, s
    # W20 has no effect above ~2000 ft (same seed -> identical series) ...
    hi_mapped = _turb_series(_make_fdm(15000, severity=4, seed=9), 15000)
    hi_zero = _turb_series(_make_fdm(15000, severity=4, seed=9, w20=0.0), 15000)
    assert np.allclose(hi_mapped, hi_zero)
    # ... and with the mapped W20 the turbulence no longer fades below 2000 ft.
    for sev in (3, 4):
        ref = sigma(2500, sev)
        lo = sigma(1500, sev)
        zero = sigma(1500, sev, w20=0.0)
        assert lo > 0.7 * ref, (sev, lo, ref)
        assert lo > zero, (sev, lo, zero)
    assert set(W20_FPS) == set(range(7))


# --------------------------------------------------------------------- env side
def _make_env(**kw):
    from tasks.dogfight.dogfight import SelfPlayDogfightEnv

    return SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, opponent_behavior="straight",
                               stack_size=1, ic_mode="neutral", info_mode="full", **kw)


def test_env_noise_off_draws_nothing():
    np.random.seed(6)
    env = _make_env()
    env._pre_reset()
    state = np.random.get_state()[1].copy()
    env._pre_reset()
    assert np.array_equal(np.random.get_state()[1], state)
    assert env._noise_plan is None and not env._pre_decided
    obs, _ = env.reset()
    assert all(not m.active for m in env._sensor_models.values())
    assert all(not m.active for m in env._ctrl_models.values())
    env.close()


def test_env_sensor_noise():
    np.random.seed(7)
    eps, beta = 0.1, 0.1
    env = _make_env(noise_override={"agent_1": {"sensor_eps": eps, "sensor_beta": beta}})
    env.reset()
    model = env._sensor_models["agent_1"]
    assert model.active and not env._sensor_models["agent_2"].active
    diffs = []
    for _ in range(300):
        env.step({"agent_1": np.zeros(3)})
        noisy = env._get_obs("agent_1")
        model.active = False
        clean = env._get_obs("agent_1")
        model.active = True
        diffs.append(noisy.astype(np.float64) - clean)
    diffs = np.array(diffs)
    for i in NOISY_IDX:
        sig = eps * STD_VECTOR[i]
        if not np.any(np.abs(diffs[:, i]) > 0):
            raise AssertionError(f"channel {CHANNEL_NAMES[i]} untouched")
        # mean offset ~ this episode's bias, residual spread ~ sigma (clip aside)
        assert abs(diffs[:, i].mean() - model.bias[i]) < 0.35 * sig + 1e-3, CHANNEL_NAMES[i]
        resid = diffs[:, i] - diffs[:, i].mean()
        if np.abs(noisy[i]) < 0.9:
            assert 0.8 * sig < resid.std() < 1.2 * sig, (CHANNEL_NAMES[i], resid.std(), sig)
    assert np.all(diffs[:, CMD_IDX] == 0), "command channels must be clean"
    env.close()


def test_env_sensor_noise_enters_history():
    """The lagged frames of the temporal stack must be the noisy readings."""
    np.random.seed(8)
    env = _make_env(use_temporal_stack=True, temporal_stack_lags=(100, 50, 3, 2, 1, 0),
                    noise_override={"agent_1": {"sensor_eps": 0.2}})
    env.reset()
    for _ in range(5):
        obs, *_ = env.step({"agent_1": np.zeros(3)})
    o = obs["agent_1"]
    # frames t-3 and t-2 differ only by noise (state barely moves in 1 step)
    f3, f2 = o[56:84], o[84:112]
    assert np.abs(f3 - f2)[NOISY_IDX].max() > 0.0
    env.close()


def test_env_control_noise():
    np.random.seed(9)
    env = _make_env(noise_override={"agent_1": {"ctrl_bias": 0.05, "ctrl_noise": 0.05}})
    env.reset()
    model = env._ctrl_models["agent_1"]
    assert model.active and np.any(model.bias != 0)
    applied = []
    for _ in range(400):
        env.step({"agent_1": np.zeros(3)})
        applied.append(np.array(env._actual_actions["agent_1"], dtype=np.float64))
    applied = np.array(applied)[50:]  # past the actuator-lag filter's transient
    assert np.allclose(applied.mean(0), model.bias, atol=0.02), (applied.mean(0), model.bias)
    # the noise passes through the lag filter (alpha 0.25 -> std ~ 0.05 * sqrt(0.25/1.75))
    assert 0.5 * 0.05 * np.sqrt(0.25 / 1.75) < applied.std(0).min()
    env.close()


def test_env_wind_and_turbulence_shared_and_independent():
    np.random.seed(10)
    env = _make_env(noise_override={"wind_ned_fps": (30.0, -20.0), "severity": 4})
    env.reset()
    f1, f2 = env.fdms["agent_1"], env.fdms["agent_2"]
    for f in (f1, f2):
        assert _close(f["atmosphere/total-wind-north-fps"], 30.0, abs_=0.1)
        assert _close(f["atmosphere/total-wind-east-fps"], -20.0, abs_=0.1)
    s1, s2 = [], []
    for _ in range(500):
        env.step({"agent_1": np.zeros(3)})
        s1.append(f1["atmosphere/turb-north-fps"])
        s2.append(f2["atmosphere/turb-north-fps"])
    s1, s2 = np.array(s1[100:]), np.array(s2[100:])
    assert s1.std() > 1.0 and s2.std() > 1.0
    assert abs(np.corrcoef(s1, s2)[0, 1]) < 0.3, "aircraft must see independent turbulence"
    env.close()
    # a fresh episode must not replay the same realisation (the series are strongly
    # autocorrelated, so compare seeds/series directly and only loosely by correlation)
    env = _make_env(noise_override={"severity": 4})
    runs, seeds = [], []
    for _ in range(3):
        env.reset()
        f = env.fdms["agent_1"]
        seeds.append(f["atmosphere/randomseed"])
        run = []
        for _ in range(500):  # open-loop flight diverges (NaN) after ~700 steps
            env.step({"agent_1": np.zeros(3)})
            run.append(f["atmosphere/turb-north-fps"])
        runs.append(np.array(run[100:]))
    assert len(set(seeds)) == 3, seeds
    assert all(np.isfinite(r).all() for r in runs)
    for i in range(3):
        for j in range(i + 1, 3):
            assert not np.allclose(runs[i], runs[j]), "episodes replayed the same turbulence"
    env.close()


def test_env_clean_plan_disables_everything():
    np.random.seed(11)
    cfg = NoiseConfig(mode_probs={g: (1.0, 0.0, 0.0) for g in ("legacy", "ramp", "mature")}, scripted_noisy_prob=0.0)
    env = _make_env(noise_cfg=cfg)
    env.noise_steps = 40_000_000
    env.reset()
    f = env.fdms["agent_1"]
    assert env._noise_plan.mode == "scripted_clean"
    assert abs(f["atmosphere/total-wind-north-fps"]) < 1e-6 and abs(f["atmosphere/total-wind-east-fps"]) < 1e-6
    assert f["atmosphere/turbulence/milspec/severity"] == 0.0
    assert all(not m.active for m in env._sensor_models.values())
    env.close()


def test_env_league_group_assignment():
    """_pre_reset picks the opponent and the plan before the FDMs exist; check the
    scripted rate, pool-group split and per-group mode matrix (no FDMs/policies needed)."""
    from tasks.dogfight.dogfight import SelfPlayDogfightEnv

    np.random.seed(12)
    with tempfile.TemporaryDirectory() as pool:
        for name in ("snap_000000000000.zip", "snap_legacy_a.zip", "snap_000009999872.zip", "snap_000039999488.zip"):
            open(os.path.join(pool, name), "w").close()
        env = SelfPlayDogfightEnv(render_mode="none", league_pool_dir=pool, stack_size=1, noise_cfg=NoiseConfig())
        env.noise_steps = 40_000_000
        n = 12_000
        tally = {}
        scripted = 0
        for _ in range(n):
            env._pre_reset()
            plan = env._noise_plan
            if env._pending_scripted:
                scripted += 1
                assert plan.opp_group == "scripted" and env._pending_opp_path is None
                continue
            tally.setdefault(plan.opp_group, []).append(plan.mode)
            assert opponent_group(env._pending_opp_path, CFG.ramp_steps) == plan.opp_group
        assert abs(scripted / n - 0.08) < 4 * np.sqrt(0.08 * 0.92 / n)
        non = n - scripted
        for group, share in (("legacy", 0.5), ("ramp", 0.25), ("mature", 0.25)):
            modes = tally[group]
            assert abs(len(modes) / non - share) < 0.02, (group, len(modes) / non)
            for mode, p in zip(("clean", "learner_noisy", "both_noisy"), CFG.mode_probs[group]):
                f = modes.count(mode) / len(modes)
                assert abs(f - p) < 4 * np.sqrt(p * (1 - p) / len(modes)) + 1e-9, (group, mode, f, p)
        env.close()


def test_summary_metrics():
    from tasks.dogfight.episode_metrics import flatten_episode_summary

    summary = {
        "avg_distance_ft": 1.0, "avg_energy": 1.0, "avg_tracking_time": 1.0, "time_jsbsim_ms": 1.0,
        "time_reward_ms": 1.0, "time_obs_ms": 1.0, "reward_sums": {"victory_reward": 100.0},
        "ic_mode": "neutral", "noise_mode": "both_noisy", "opp_group": "mature", "noise_progress": 1e7,
        "noise_eps": 0.05, "noise_severity": 3.0,
    }
    out = flatten_episode_summary(summary)
    assert out["winrate/noise_both_noisy"] == 1.0 and out["winrate/opp_mature_both_noisy"] == 1.0
    assert out["noise/eps"] == 0.05 and out["noise/severity"] == 3.0
    summary.pop("noise_mode")
    assert not any(k.startswith(("noise/", "winrate/noise_")) for k in flatten_episode_summary(summary))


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
