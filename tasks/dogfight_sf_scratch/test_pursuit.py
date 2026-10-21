"""Checks for the pure / lead pursuit bots (pursuit_bot.py) and bot_wez (Exp 24). Plain asserts:

    .venv/bin/python -m tasks.dogfight_sf_scratch.test_pursuit
"""

import numpy as np

from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.pursuit_bot import LEAD_SWITCH_FT, PursuitBot, lead_time_s
from tasks.dogfight_sf_scratch.test_aml import _fdm
from tasks.dogfight_sf_scratch.test_han import _play


def _env(behavior, bot_wez=True):
    """A bot episode with the Exp 24 Stage 1.2 rules; the bot starts behind agent_1 (DEFENSIVE)."""
    cfg = load_experiment_config("exp24_stage1_2_mixed", eval_only=True)
    env = SelfPlayDogfightEnv(
        render_mode="none", reward_weights=cfg.reward_weights, dummy_opponent=True, opponent_behavior=behavior,
        offensive_gate_outer_ft=cfg.offensive_gate_outer_ft, offensive_gate_span_ft=cfg.offensive_gate_span_ft,
        temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version, use_rudder=cfg.use_rudder,
        tracking_steps_to_win=cfg.tracking_steps_to_win, engagement_rules=cfg.engagement_rules,
        opp_lock_deg=cfg.opp_lock_deg, proximity_all_aspects=cfg.proximity_all_aspects, collision_risk=cfg.collision_risk,
        collision_radius_ft=cfg.collision_radius_ft, scripted_behaviors=cfg.scripted_behaviors, bot_wez=bot_wez,
    )
    env.ic_mode = "defensive"
    return env


def test_default_bot_set_unchanged():
    """Old configs keep the six scripted bots for "mixed" and no bot kills; the pursuit bots are opt-in."""
    env = SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True)
    assert env.scripted_behaviors == SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS and len(env.scripted_behaviors) == 6
    assert not set(SelfPlayDogfightEnv.PURSUIT_BEHAVIORS) & set(SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS)
    assert env.bot_wez is False
    assert load_experiment_config("exp21_stage1_2_mixed", eval_only=True).scripted_behaviors is None
    try:
        SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, scripted_behaviors=["aml_b"])
        raise AssertionError("eval-only bots must not enter the training mix")
    except ValueError:
        pass


def test_lead_point():
    """lead_pursuit aims ahead of a crossing target beyond 5000 ft and at the target inside it; pure_pursuit never leads."""
    north = (800.0, 0.0, 0.0)
    me = _fdm(v=north)
    far = _fdm(north_ft=8000.0, v=(0.0, 800.0, 0.0))  # crossing left to right, 8000 ft ahead
    near = _fdm(north_ft=4000.0, v=(0.0, 800.0, 0.0))
    lead, pure = PursuitBot(lead=True), PursuitBot(lead=False)
    aim, leading = lead.aim_point(read(me), read(far))
    assert leading and abs(aim[1] - lead_time_s(8000.0) * 800.0) < 1.0 and aim[1] > 0.0  # aims to the right of it
    for bot, opp in ((lead, near), (pure, far), (pure, near)):
        aim, leading = bot.aim_point(read(me), read(opp))
        assert not leading and abs(aim[1]) < 1.0
    assert lead_time_s(LEAD_SWITCH_FT) == lead_time_s(1e6) == 1.5  # 3000 ft/s reaches the 1.5 s cap at 4500 ft


def read(fdm):
    from tasks.dogfight_sf_scratch.aml_bot import read_fdm

    return read_fdm(fdm)


def test_env_flies_the_tuned_lead_bot():
    from tasks.dogfight_sf_scratch.pursuit_bot import TUNED

    env = _env("lead_pursuit")
    np.random.seed(0)
    env.reset()
    bot = env._aml_bot
    assert bot.lead and bot.switch_ft == TUNED["lead_pursuit"]["switch_ft"] == 10000.0 and bot.g_frac == 1.0
    env = _env("pure_pursuit")
    np.random.seed(0)
    env.reset()
    assert not env._aml_bot.lead and env._aml_bot.g_frac is None


def test_bots_win_with_bot_wez():
    """With bot_wez both pursuit bots behind a level, idle target score the kill; without it the same episode never
    ends in a defeat. (The six old bots get the same kill rule but hold their altitude and rarely point their nose
    within 3 deg of us: the straight bot flies past this target.)"""
    for behavior in ("pure_pursuit", "lead_pursuit"):
        outs = [_play(_env(behavior), s)[0] for s in range(3)]
        assert outs.count("defeat") == len(outs), (behavior, outs)
        print(f"  {behavior}: {outs}")
    outs = [_play(_env("pure_pursuit", bot_wez=False), s)[0] for s in range(2)]
    assert "defeat" not in outs, outs


def test_mixed_draws_pursuit_bots():
    env = _env("mixed")
    seen = set()
    for s in range(60):
        np.random.seed(s)
        env.reset()
        seen.add(env._active_opponent_behavior)
        assert (env._aml_bot is not None) == (env._active_opponent_behavior in SelfPlayDogfightEnv.PURSUIT_BEHAVIORS)
    assert seen == set(env.scripted_behaviors), seen


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
