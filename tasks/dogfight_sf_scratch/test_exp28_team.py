"""Exp 28: the red teams (no zeroed policy as a team of two or more, team anchors as they are, earlier stages in the
league), the clean-win count of eval_team and the four stage configs.

    python -m tasks.dogfight_sf_scratch.test_exp28_team
"""
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from tasks.dogfight_sf_scratch import eval_team, team_dogfight
from tasks.dogfight_sf_scratch.team_dogfight import TeamDogfightEnv

CONFIG_DIR = Path(__file__).parent / "configs"
TARGETS = "tasks/dogfight_sf_scratch/eval_pool/targets/"


def _read(name):
    return yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def _sampler(n_red, own=(), history=(), single=(), team=(), mix=None):
    """A TeamDogfightEnv with only what _sample_red_policy needs (no flight model, no files): returns the drawn
    (path, how it was loaded)."""
    env = TeamDogfightEnv.__new__(TeamDogfightEnv)
    env.n_red, env.red = n_red, [f"agent_{i + 2}" for i in range(n_red)]
    env.league_pool_dir = "pool" if own else ""
    env._list_opponent_paths = lambda: list(own)
    env.red_anchor_paths, env.red_single_anchor_paths, env.red_team_anchor_paths = (), tuple(single), tuple(team)
    env.red_history_pools = [list(g) for g in history]
    env.red_mix = np.array(mix, dtype=float)
    env.temporal_stack_lags = [0]
    env._obs_builders = {}
    env._builder_for_policy = lambda policy: None
    load, zero = team_dogfight._load_opponent_policy, team_dogfight.load_team_anchor
    team_dogfight._load_opponent_policy = lambda p: "as is"
    team_dogfight.load_team_anchor = lambda p, lags: "zeroed"

    def draw():
        env._sample_red_policy()
        return env._red_policy_path, env._red_policy

    def restore():
        team_dogfight._load_opponent_policy, team_dogfight.load_team_anchor = load, zero

    return draw, restore


def test_two_reds_never_fly_a_zeroed_anchor():
    np.random.seed(0)
    for n_red, expected in ((1, {("v1", "zeroed"), ("team", "as is")}), (2, {("team", "as is")}),
                            (3, {("team", "as is")})):
        draw, restore = _sampler(n_red, single=["v1"], team=["team"], mix=[0, 1, 0])
        try:
            assert {draw() for _ in range(200)} == expected, n_red
        finally:
            restore()


def test_earlier_stages_are_drawn_with_the_stage_number_squared():
    np.random.seed(0)
    snap0 = os.path.join("t3", "snap_000000000000.pt")  # the end of stage 2
    own = [snap0, os.path.join("t3", "snap_000005000000.pt")]
    history = [["t1/a", "t1/b"], ["t2/a"]]
    draw, restore = _sampler(2, own=own, history=history, mix=[1, 0, 0])
    try:
        n = 20000
        c = Counter(draw()[0] for _ in range(n))
        share = lambda *p: sum(c[x] for x in p) / n
        assert abs(share("t1/a", "t1/b") - 1 / 14) < 0.01 and abs(c["t1/a"] - c["t1/b"]) / n < 0.01
        assert abs(share("t2/a", snap0) - 4 / 14) < 0.015 and abs(share(own[1]) - 9 / 14) < 0.015
    finally:
        restore()
    # before the stage's own first snapshot its share goes to the others, 1 : 4
    draw, restore = _sampler(2, own=[snap0], history=history, mix=[1, 0, 0])
    try:
        c = Counter(draw()[0] for _ in range(10000))
        assert abs((c["t1/a"] + c["t1/b"]) / 10000 - 1 / 5) < 0.015 and abs((c["t2/a"] + c[snap0]) / 10000 - 4 / 5) < 0.015
    finally:
        restore()


def test_history_pools_skip_snap_0_and_must_not_be_empty():
    d = tempfile.mkdtemp()
    try:
        for step in (0, 5000000, 10000000):
            Path(d, f"snap_{step:012d}.pt").write_bytes(b"")
        pools = TeamDogfightEnv._history_pools([d], "pool")
        assert [os.path.basename(p) for p in pools[0]] == ["snap_000005000000.pt", "snap_000010000000.pt"]
        assert TeamDogfightEnv._history_pools((), "") == []
        for bad in (([os.path.join(d, "missing")], "pool"), ([d], "")):
            try:
                TeamDogfightEnv._history_pools(*bad)
            except (FileNotFoundError, ValueError):
                pass
            else:
                raise AssertionError(f"accepted {bad}")
    finally:
        shutil.rmtree(d)


def test_eval_team_red_modes_and_clean_win():
    seen = []

    class Fake:
        def __init__(self, **kw):
            seen.append(kw)

    class Cfg:
        team, eval_radius_ft = {}, staticmethod(lambda: 50.0)

        def __getattr__(self, name):
            return None

    real, eval_team.TeamDogfightEnv = eval_team.TeamDogfightEnv, Fake
    try:
        eval_team.make_env(Cfg(), "2v2", "formation", "a.pt")
        eval_team.make_env(Cfg(), "2v2", "formation", "b.pt:team")
    finally:
        eval_team.TeamDogfightEnv = real
    assert seen[0]["red_anchor_paths"] == ["a.pt"] and "red_team_anchor_paths" not in seen[0]
    assert seen[1]["red_team_anchor_paths"] == ["b.pt"] and "red_anchor_paths" not in seen[1]
    cells = [{"n": 10, "outcomes": {"win": 6}, "red_coll_wins": 2, "red_coll_episodes": 3},
             {"n": 10, "outcomes": {"win": 4}, "red_coll_wins": 0, "red_coll_episodes": 0}]
    assert eval_team._clean_win(cells) == (50.0, 40.0, 15.0)
    assert eval_team._clean_win([{"n": 10, "outcomes": {}}]) is None and eval_team._clean_win([]) is None


def test_the_stage_configs_are_exp25_with_the_new_red_teams():
    if not (CONFIG_DIR / "exp28_team_t1.yaml").exists():
        print("skip: no exp28 configs yet")
        return
    mix = {1: (0.55, 0.30, 0.15), 2: (0.625, 0.25, 0.125), 3: (0.70, 0.20, 0.10), 4: (0.775, 0.15, 0.075)}
    for k in range(1, 5):
        old, new = _read(f"exp25_team_t{k}"), _read(f"exp28_team_t{k}")
        assert {key for key in set(old) | set(new) if old.get(key) != new.get(key)} == {
            "name", "notes", "team"} | ({"init_from_checkpoint"} if k == 1 or old["init_from_checkpoint"] != new[
            "init_from_checkpoint"] else set()), k
        a, b = old["team"], new["team"]
        assert {key for key in set(a) | set(b) if a.get(key) != b.get(key)} <= {
            "zero_team_inputs", "red_mix", "red_anchor_paths", "red_single_anchor_paths", "red_team_anchor_paths",
            "red_history"}, k
        assert tuple(b["red_mix"][x] for x in ("league", "anchors", "bots")) == mix[k]
        assert abs(sum(b["red_mix"].values()) - 1.0) < 1e-9
        assert "red_anchor_paths" not in b and b["zero_team_inputs"] is (k == 1)
        assert b["red_single_anchor_paths"] == [f"{TARGETS}{n}.pt" for n in ("e24_3_s14_50M", "e24_2_s14_final",
                                                                            "e21_s14")]
        assert b["red_team_anchor_paths"] == [f"{TARGETS}{n}.pt" for n in ("e22_100M", "e25_t3_final", "e25_t4_final")]
        assert b.get("red_history", []) == [f"tasks/dogfight_sf_scratch/train_dir/exp28_team_t{i}/opponent_pool"
                                            for i in range(1, k)]
        if k == 1:
            assert "exp24_9f_c1s1" in new["init_from_checkpoint"]
            assert all(s.endswith("v1") for s in b["scenarios"])  # one red only: the zeroed snap_0 has nobody to see
        else:
            assert new["init_from_checkpoint"] == f"tasks/dogfight_sf_scratch/train_dir/exp28_team_t{k - 1}/final_policy.pt"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
