"""Checks for the AMLB opponent (aml_bot.py). Plain asserts:

    .venv/bin/python -m tasks.dogfight_sf_scratch.test_aml
"""

import numpy as np

from tasks.dogfight_sf_scratch.aml_bot import AMLB, MODES
from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.eval_han import make_env
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.test_han import _play

FT_PER_DEG = 20925000.0 * np.pi / 180.0


def _fdm(north_ft=0.0, east_ft=0.0, alt=15000.0, v=(800.0, 0.0, 0.0), phi=0.0, theta=0.0, psi=0.0, mach=0.8):
    """A stand-in for a JSBSim FDM: the properties aml_bot.read_fdm reads."""
    lat = np.radians(37.0) + north_ft / 20925000.0
    lon = np.radians(-122.0) + east_ft / (20925000.0 * np.cos(np.radians(37.0)))
    return {"position/lat-geod-rad": lat, "position/long-gc-rad": lon, "position/h-sl-ft": alt,
            "velocities/v-north-fps": v[0], "velocities/v-east-fps": v[1], "velocities/v-down-fps": v[2],
            "attitude/phi-rad": phi, "attitude/pitch-rad": theta, "attitude/psi-rad": psi,
            "velocities/mach": mach, "velocities/vc-kts": 400.0, "accelerations/Nz": 1.0}


def _mode(me, opp, floor_ft=0.0):
    bot = AMLB(floor_ft=floor_ft)
    bot.step(me, opp)
    return MODES[bot.mode]


def test_training_never_sees_aml():
    assert "aml_b" not in SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS


def test_regions():
    """Figure 3-2 of CR-4160: the steering law by line-of-sight angle and angle-off."""
    north = (800.0, 0.0, 0.0)
    # opponent 3000 ft ahead flying away: lambda 0, eps 0 -> pointing algorithm
    assert _mode(_fdm(v=north), _fdm(north_ft=3000.0, v=north)) == "pointing"
    # opponent ahead, crossing at 90 deg: lambda 0, eps 90 -> pure pursuit (lambda <= 90 - eps)
    assert _mode(_fdm(v=north), _fdm(north_ft=3000.0, v=(0.0, 800.0, 0.0))) in ("intercept", "negative_g")
    # opponent abeam at 60 deg, flying across our nose: lag pursuit region (90 <= lambda + eps <= 180)
    m = _mode(_fdm(v=north), _fdm(north_ft=3000.0 * np.cos(np.radians(60)), east_ft=3000.0 * np.sin(np.radians(60)),
                                  v=(0.0, -800.0, 0.0)))
    assert m in ("lag", "intercept"), m
    # opponent on our tail, pointing at us: lambda 180, eps 180 -> tail-chase evasion
    assert _mode(_fdm(v=north), _fdm(north_ft=-3000.0, v=north)) == "tail_chase_evasion"


def test_bfm_selection():
    """SELCTB (bfm_prob 1): head-on -> climb; attacker on the beam, co-altitude within 6000 ft -> diving overshoot;
    attacker on the beam and higher -> vertical overshoot; plain AMLB never takes a BFM."""
    north = (800.0, 0.0, 0.0)

    def mode(me, opp, bfm=True):
        bot = AMLB(floor_ft=1000.0, bfm=bfm, bfm_prob=1.0)
        bot.step(me, opp)
        return MODES[bot.mode]

    head_on = (_fdm(alt=20000.0, v=north), _fdm(north_ft=6000.0, alt=20000.0, v=(-800.0, 0.0, 0.0)))
    assert mode(*head_on) == "bfm_climb"
    assert mode(*head_on, bfm=False) != "bfm_climb"
    # attacker 4000 ft abeam (lambda 90), pointing at us (eps ~180)
    beam = _fdm(east_ft=4000.0, alt=20000.0, v=(0.0, -800.0, 0.0))
    assert mode(_fdm(alt=20000.0, v=north), beam) == "bfm_diving_overshoot"
    assert mode(_fdm(alt=20000.0, v=north), _fdm(east_ft=4000.0, alt=23000.0, v=(0.0, -800.0, 0.0))) == "bfm_vertical_overshoot"
    # too low for the diving overshoot: no BFM there
    assert not mode(_fdm(alt=8000.0, v=north), _fdm(east_ft=4000.0, alt=8000.0, v=(0.0, -800.0, 0.0))).startswith("bfm")


def test_dive_recovery():
    """Diving 60 deg at 3000 ft above the floor (table: ~55 deg at M 0.8): recovery, wings level and max g up."""
    me = _fdm(alt=3000.0 + 1000.0, v=(400.0, 0.0, 693.0), theta=np.radians(-60.0))
    bot = AMLB(floor_ft=1000.0)
    bot.step(me, _fdm(north_ft=20000.0))
    assert MODES[bot.mode] == "dive_recovery_start" and bot.rho == 0.0 and bot.glev == 1.0
    # the same dive at 15000 ft above the floor needs no recovery
    bot = AMLB(floor_ft=1000.0)
    bot.step(_fdm(alt=16000.0, v=(400.0, 0.0, 693.0), theta=np.radians(-60.0)), _fdm(north_ft=20000.0))
    assert not MODES[bot.mode].startswith("dive_recovery")


def test_kills_a_passive_target():
    """AMLB behind a level, idle target shoots it down with our kill rule (symmetric_wez)."""
    cfg = load_experiment_config("exp21_stage1_4_stage4", eval_only=True)
    env = make_env(cfg, "aml_b", "v2")
    env.ic_mode = "defensive"
    outs = [_play(env, s)[0] for s in range(4)]
    assert outs.count("defeat") == len(outs), outs
    print(f"  {outs}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
