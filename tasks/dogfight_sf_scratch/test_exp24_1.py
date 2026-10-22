"""Checks for the Exp 24.1 changes: truncation penalty, weighted bot draws, the per-bot early-exit gate, the
collision outcome bucket. Plain asserts:

    .venv/bin/python -m tasks.dogfight_sf_scratch.test_exp24_1
"""

import numpy as np

from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.episode_metrics import flatten_episode_summary
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config


def _run_to_end(env, seed=0):
    np.random.seed(seed)
    env.reset()
    hold = np.array([0.0, 0.0, 0.5, 0.0], dtype=np.float32)
    for _ in range(5000):
        _, _, te, tr, infos = env.step({"agent_1": hold})
        if infos.get("agent_1", {}).get("reward_components"):
            last = infos["agent_1"]["reward_components"]
        if any(te.values()) or any(tr.values()):
            return dict(last), te["agent_1"], tr["agent_1"]
    raise AssertionError("no end")


def _timeout_env(weights):
    # A far-away opponent that cannot reach us in 6 s: the episode ends by time
    env = SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, opponent_behavior="straight",
                              reward_weights=weights, episode_time_s=6.0, engagement_rules="v2", obs_version="v3")
    env.ic_mode = "neutral"
    return env


def test_truncation_penalty():
    base = dict(SelfPlayDogfightEnv.DEFAULT_REWARD_WEIGHTS)
    rc, te, tr = _run_to_end(_timeout_env(base))
    assert tr and not te and rc["truncation_penalty"] == 0.0  # default weight 0: the old reward
    rc, te, tr = _run_to_end(_timeout_env(dict(base, truncation_penalty=1.0)))
    assert tr and rc["truncation_penalty"] == -100.0, rc["truncation_penalty"]


def test_old_configs_keep_their_reward():
    cfg = load_experiment_config("exp24_stage1_2_mixed", eval_only=True)
    assert cfg.reward_weights["truncation_penalty"] == 0.0 and cfg.scripted_weights is None and cfg.scripted_prob is None
    new = load_experiment_config("exp24_1_stage1_2_mixed", eval_only=True)
    w = new.reward_weights
    assert w["truncation_penalty"] == 1.0 and w["collision_penalty"] == 4.0
    # a full 180 s timeout: time penalty + truncation penalty = a defeat
    assert abs(-0.025 * w["time_penalty"] * 2700 - 100.0 * w["truncation_penalty"] + 100.0 * w["defeat_penalty"]) < 0.01
    assert new.early_exit["min_bot_win_rate"] == 0.90
    s14 = load_experiment_config("exp24_1_stage1_4_stage4", eval_only=True)
    assert s14.scripted_prob == 0.15 and s14.scripted_weights == [1, 1, 1, 1, 1, 1, 6, 6]


def test_weighted_bot_draws():
    cfg = load_experiment_config("exp24_1_stage1_2_mixed", eval_only=True)
    env = SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True, opponent_behavior="mixed",
                              scripted_behaviors=cfg.scripted_behaviors, scripted_weights=cfg.scripted_weights)
    assert np.allclose(env.scripted_probs, [1 / 18] * 6 + [1 / 3] * 2)
    np.random.seed(0)
    draws = [str(np.random.choice(env.scripted_behaviors, p=env.scripted_probs)) for _ in range(9000)]
    for bot, p in zip(env.scripted_behaviors, env.scripted_probs):
        assert abs(draws.count(bot) / 9000 - p) < 0.02, (bot, draws.count(bot))
    assert SelfPlayDogfightEnv(render_mode="none", dummy_opponent=True).scripted_probs is None


def test_per_bot_gate():
    from tasks.dogfight_sf_scratch.bot_eval import all_won

    def cell(bot, wins, n=10):
        return {"opponent_label": f"bot_{bot}", "counts": {"victory": wins, "defeat": n - wins}}

    cells = [cell("straight", 10), cell("straight", 10), cell("lead_pursuit", 9), cell("lead_pursuit", 8)]
    assert all_won(cells, 0.9)[0]  # pooled 37/40
    assert not all_won(cells, 0.9, min_bot_win_rate=0.9)[0]  # lead_pursuit 17/20 = 85%
    assert all_won(cells[:2] + [cell("lead_pursuit", 9), cell("lead_pursuit", 9)], 0.9, min_bot_win_rate=0.9)[0]


def test_collision_outcome_bucket():
    def summary(**rw):
        return {"reward_sums": rw, "avg_distance_ft": 0, "avg_energy": 0, "avg_tracking_time": 0,
                "time_jsbsim_ms": 0, "time_reward_ms": 0, "time_obs_ms": 0}

    out = flatten_episode_summary(summary(collision_penalty=-300.0))
    assert out["outcome/collision"] == 1.0 and out["outcome/truncation"] == 0.0
    out = flatten_episode_summary(summary(time_penalty=-10.0))
    assert out["outcome/truncation"] == 1.0 and out["outcome/collision"] == 0.0


def test_eval_collision_radius():
    """Exp 24.2 trains at 200 ft and evaluates at 50 ft: the training env gets collision_radius_ft, every
    evaluation (eval_matchups, eval_han, watch) eval_radius_ft(); configs without the key evaluate as they train."""
    cfg = load_experiment_config("exp24_2_stage1_2_mixed", eval_only=True)
    assert (cfg.collision_radius_ft, cfg.eval_radius_ft()) == (200.0, 50.0)
    assert load_experiment_config("exp24_1_stage1_2_mixed", eval_only=True).eval_radius_ft() == 50.0
    assert load_experiment_config("exp21_stage1_4_stage4", eval_only=True).eval_radius_ft() is None
    from pathlib import Path

    here = Path(__file__).parent
    for name in ("eval_matchups.py", "eval_han.py", "watch.py"):  # read, not imported: watch.py needs the Rerun venv
        assert "eval_radius_ft()" in (here / name).read_text(), name


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
