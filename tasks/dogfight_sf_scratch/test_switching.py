"""Switching episodes (SelfPlayDogfightEnv.switch_prob, Exp 24.4): the opponent changes in the middle of an episode. Plain asserts:

    python -m tasks.dogfight_sf_scratch.test_switching

The old behaviour with switching off (the same episodes, step for step, as the env before it existed) was checked once against
`git show HEAD:tasks/dogfight_sf_scratch/dogfight.py` (SELFPLAY_DESIGN.md, section 11); here the invariants that keep it so.
"""
import os
import shutil
import tempfile
from contextlib import contextmanager

import numpy as np

from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config

T = "tasks/dogfight_sf_scratch/eval_pool/targets"
CONFIG = "exp23_2_stage5_e22_weighted"  # v2 rules, observation v3, bot_wez, the pursuit bots; its policy files exist in the repo
OLD_BOTS = SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS


@contextmanager
def _pool(n=3):
    """A pool dir of n snapshots (two different policies) and a function that builds an env on it."""
    cfg = load_experiment_config(CONFIG)
    with tempfile.TemporaryDirectory() as tmp:
        pool = os.path.join(tmp, "run", "opponent_pool")
        os.makedirs(pool)
        for i in range(n):
            shutil.copy(f"{T}/{'e21_s14' if i % 2 == 0 else 'e22_100M'}.pt", os.path.join(pool, f"snap_{i * 5_000_000:012d}.pt"))

        def make(**extra):
            kw = dict(render_mode="none", info_mode="episode", reward_weights=cfg.reward_weights, league_pool_dir=pool,
                      symmetric_wez=True, temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version,
                      use_rudder=cfg.use_rudder, engagement_rules=cfg.engagement_rules, opp_lock_deg=cfg.opp_lock_deg,
                      tracking_steps_to_win=cfg.tracking_steps_to_win, collision_risk=cfg.collision_risk,
                      scripted_behaviors=cfg.scripted_behaviors, scripted_weights=cfg.scripted_weights, bot_wez=True,
                      ic_mode="mixed", scripted_prob=0.0)
            kw.update(extra)
            return SelfPlayDogfightEnv(**kw)
        yield make


def _fly(env, steps):
    """Reset and fly straight for `steps` (or until the episode ends); yields the env after each step."""
    env.reset()
    zero = {"agent_1": np.zeros(env.action_dim, dtype=np.float32)}
    for _ in range(steps):
        _, _, terms, truncs, _ = env.step(zero)
        yield env
        if any(terms.values()) or any(truncs.values()):
            return


def test_off_by_default_changes_nothing():
    with _pool() as make:
        np.random.seed(11)
        a = make()
        a.reset()
        state_a = np.random.get_state()[1].copy()
        np.random.seed(11)
        b = make(switch_prob=0.0)
        b.reset()
        assert (state_a == np.random.get_state()[1]).all()  # no random number is drawn for switching
        for env in (a, b):
            assert env._switch_next_t is None and env._switch_count == 0
            for _ in _fly(env, 20):
                assert env._switch_next_t is None and env._switch_count == 0


def test_policy_to_policy_keeps_the_observation_history():
    with _pool() as make:
        np.random.seed(1)
        env = make(switch_prob=1.0, switch_other_s=(1.0, 1.0))  # a 1 s segment: a change every 15 steps
        paths, hist, builders = [], [], set()
        for e in _fly(env, 60):
            paths.append(e._opp_path)
            hist.append(len(e._obs_builders["agent_2"]._own_hist))
            builders.add(id(e._obs_builders["agent_2"]))
        assert len(paths) == 60 and env._switch_count >= 3, env._switch_count  # ~4 changes in 4 s
        changes = [(x, y) for x, y in zip(paths, paths[1:]) if x != y]
        assert len(changes) == env._switch_count and all(x != y for x, y in changes)  # every change is a different file
        assert len(builders) == 1 and hist == list(range(1, 61))  # one builder, its history never reset by a change


def test_bots_and_policies_alternate_with_their_own_state():
    with _pool() as make:
        np.random.seed(0)
        env = make(switch_prob=1.0, scripted_prob=0.5, switch_bot_s=(1.0, 1.0), switch_other_s=(1.0, 1.0))
        seen = set()
        for episode in range(4):
            prev = None
            for step, e in enumerate(_fly(env, 200), start=1):
                scripted = e._is_mixed_league_scripted
                if scripted:
                    behavior = e._active_opponent_behavior
                    assert behavior in e.scripted_behaviors and e._opp_path is None
                    assert (e._aml_bot is not None) == (behavior in e.PURSUIT_BEHAVIORS)
                else:
                    assert e._opp_policy is not None and e._opp_path is not None and e._aml_bot is None
                # one observation per step in a bot segment as well (it follows the fight), so the history is whole after it
                assert len(e._obs_builders["agent_2"]._own_hist) == min(step, 100)
                kind = "bot" if scripted else "pool"
                if prev is not None and kind != prev:
                    seen.add((prev, kind))
                    if kind == "bot":  # the bot's altitude hold starts from where the opponent is now
                        assert abs(e._scripted_state["alt_target"] - e.fdms["agent_2"]["position/h-sl-ft"]) < 500.0
                prev = kind
        assert seen == {("pool", "bot"), ("bot", "pool")}, seen


def test_segment_lengths_follow_the_kind_of_opponent():
    with _pool() as make:
        np.random.seed(5)
        env = make(switch_prob=1.0, scripted_prob=0.5, switch_bot_s=(2.0, 3.0), switch_other_s=(10.0, 11.0))
        env.reset()
        kinds, changed = set(), 0
        for _ in range(300):
            before = env._opponent_key()
            env._switch_opponent()  # no stepping: the sim clock stays at 0
            changed += env._opponent_key() != before
            old_bot = env._is_mixed_league_scripted and env._active_opponent_behavior in OLD_BOTS
            lo, hi = (2.0, 3.0) if old_bot else (10.0, 11.0)
            assert lo <= env._switch_next_t - env.fdms["agent_1"].get_sim_time() <= hi
            kinds.add("old bot" if old_bot else "other")
        assert kinds == {"old bot", "other"} and changed >= 290  # a fresh draw that is not the opponent flying now
        assert env._switch_count == 300


def test_share_of_switching_episodes():
    with _pool() as make:
        np.random.seed(2)
        env = make(switch_prob=0.5)
        env.reset()
        n = sum(env._schedule_switch() is None and env._switch_next_t is not None for _ in range(2000))
        assert 880 < n < 1120, n  # about half
        first = []
        for _ in range(200):
            env._schedule_switch()
            if env._switch_next_t is not None:
                first.append(env._switch_next_t)
        assert min(first) >= 30.0 and max(first) <= 80.0  # the first opponent is a pool snapshot here (scripted_prob 0)


def test_episode_summary_tells_the_story():
    with _pool() as make:
        np.random.seed(3)
        for switch_prob, expect in ((1.0, True), (0.0, None)):
            env = make(switch_prob=switch_prob, switch_other_s=(1.0, 1.0), episode_time_s=3.0)
            env.reset()
            zero = {"agent_1": np.zeros(env.action_dim, dtype=np.float32)}
            summary = None
            for _ in range(200):
                _, _, terms, truncs, infos = env.step(zero)
                if "episode_summary" in infos.get("agent_1", {}):
                    summary = infos["agent_1"]["episode_summary"]
                    break
            assert summary is not None and summary["start_opponent"] == "pool"
            if expect:
                assert summary["switching"] == 1.0 and summary["opp_switches"] >= 1.0
            else:
                assert "switching" not in summary and "opp_switches" not in summary  # older runs log what they logged


def test_bad_arguments_are_refused():
    with _pool() as make:
        for bad in ({"switch_prob": 1.5}, {"switch_prob": 0.5, "switch_bot_s": (20.0, 5.0)},
                    {"switch_prob": 0.5, "switch_other_s": (0.0, 5.0)}, {"switch_prob": 0.5, "league_pool_dir": ""}):
            try:
                make(**bad)
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad}")


def test_the_mixed_start_shares_can_be_set():
    from collections import Counter

    with _pool() as make:
        np.random.seed(4)
        default = make(ic_mode="mixed")
        assert default.ic_mixed_weights == SelfPlayDogfightEnv.IC_MIXED_WEIGHTS  # unchanged unless asked for
        env = make(ic_mode="mixed", ic_mixed_weights=(0.35, 0.10, 0.15, 0.40))
        n = Counter()
        for _ in range(4000):
            env._get_initial_conditions()
            n[env._active_ic_mode] += 1
        want = dict(zip(SelfPlayDogfightEnv.IC_MIXED_MODES, (0.35, 0.10, 0.15, 0.40)))
        assert all(abs(n[k] / 4000 - v) < 0.03 for k, v in want.items()), n
        for bad in ((0.5, 0.2, 0.2, 0.2), (0.35, 0.10, 0.15), (1.2, -0.1, -0.1, 0.0)):
            try:
                make(ic_mode="mixed", ic_mixed_weights=bad)
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)}/{len(tests)} passed")
