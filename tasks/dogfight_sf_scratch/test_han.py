"""Checks for the Han et al. bot in the scratch env (eval_han.py). Plain asserts:

    .venv/bin/python -m tasks.dogfight_sf_scratch.test_han
"""

import numpy as np

from tasks.dogfight.han_bot import HAN_VARIANTS
from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.eval_han import make_env
from tasks.dogfight_sf_scratch.eval_matchups import classify
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config


def _level_idle(fdm):
    """Wings level, nose slightly up, idle throttle: a slow, passive target (the bot caps itself at Mach 0.9 and
    cannot catch a level target at cruise throttle)."""
    return np.array([np.clip(-2.0 * fdm["attitude/phi-rad"], -1, 1), np.clip(3.0 * fdm["attitude/pitch-rad"] - 0.1, -1, 1),
                     -1.0, 0.0], dtype=np.float32)


def _play(env, seed):
    np.random.seed(seed)
    env.reset()
    last = None
    for _ in range(3000):
        obs, _, te, tr, infos = env.step({"agent_1": _level_idle(env.fdms["agent_1"])})
        if infos.get("agent_1", {}).get("reward_components"):
            last = infos["agent_1"]
        if any(te.values()) or any(tr.values()):
            break
    return classify(last["reward_components"], None), env


def test_training_never_sees_han():
    assert not set(HAN_VARIANTS) & set(SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS)


def test_bot_kills_a_passive_target():
    """The bot scores kills with our rule (symmetric_wez) under both rule sets: a level-flying agent_1
    that starts with the bot behind it is shot down. Without symmetric_wez it is not."""
    cfg = load_experiment_config("exp21_stage1_4_stage4", eval_only=True)
    for rules in ("v2", "v1"):
        env = make_env(cfg, "han_111", rules)
        env.ic_mode = "defensive"
        outs = [_play(env, s)[0] for s in range(4)]
        assert outs.count("defeat") == len(outs), (rules, outs)
        print(f"  {rules}: {outs}")
    env.symmetric_wez = False
    out, env = _play(env, 0)
    assert out != "defeat", out
    assert sum(env._han_bot.mode_counts.values()) > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
