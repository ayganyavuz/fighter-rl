"""Exp 28: the red teams (no zeroed policy as a team of two or more, team anchors as they are, earlier stages in the
league), the clean-win count of eval_team, shared damage, the multi-enemy reward terms and the four stage configs.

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
from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.team_dogfight import TeamDogfightEnv
from tasks.dogfight_sf_scratch.test_exp25_team import _AlwaysInCone, _kwargs
from tasks.dogfight_sf_scratch.test_team_dogfight import _env_kwargs, _pool_dir, _rollout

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


class _Areas(_AlwaysInCone):
    """_AlwaysInCone with chosen presented areas per (shooter, target); 1.0 elsewhere."""
    areas = {}

    def _pair_geometry(self, a, b, d):
        g = super()._pair_geometry(a, b, d)
        g["area_opp"] = self.areas.get((a, b), 1.0)
        return g


class _NoseOnUs(_AlwaysInCone):
    """Every enemy's nose on us (the danger penalty at its maximum)."""

    def _pair_geometry(self, a, b, d):
        g = super()._pair_geometry(a, b, d)
        g.update(opp_ata_rad=0.0, aa_rad=np.pi)
        return g


class _OnTheirTail(_AlwaysInCone):
    """Every enemy seen from behind (the full WEZ reward)."""

    def _pair_geometry(self, a, b, d):
        g = super()._pair_geometry(a, b, d)
        g["aa_rad"] = 0.0
        return g


def _steps(cls, nb, nr, n, areas=None, **over):
    """n steps of a head-on formation start; returns the env and every step's reward components of the blues."""
    pool, path = _pool_dir()
    env = cls(n_blue=nb, n_red=nr, red_pool_dir=pool, red_anchor_paths=[path], episode_time_s=30.0,
              **{**_kwargs(), "collision_radius_ft": 1.0, "ic_mix": {"formation": 1.0}, **over})
    env.areas = areas or {}
    np.random.seed(3)
    env.ic_mode = "neutral"
    env.reset()
    hold = np.array([0.0, 0.0, 0.5, 0.0], dtype=np.float32)
    comps = []
    for _ in range(n):
        if not env.agents:
            break
        env.step({a: hold for a in env.agents})
        comps.append({a: dict(env.reward_components[a]) for a in env.blue})
    return env, comps


def test_damage_adds_up_and_decays_in_proportion():
    env = TeamDogfightEnv.__new__(TeamDogfightEnv)
    env._kill_ctr = {("a", "x"): 0, ("b", "x"): 0}
    assert env._add_damage("x", ["a", "b"], {"a": 1.0}) == 1.0
    assert env._add_damage("x", ["a", "b"], {"a": 1.0, "b": 0.5}) == 2.5  # a 2, b 0.5
    assert abs(env._add_damage("x", ["a", "b"], {}) - 1.5) < 1e-9  # -1 in all, not -1 each
    assert abs(env._kill_ctr[("a", "x")] - 1.2) < 1e-9 and abs(env._kill_ctr[("b", "x")] - 0.3) < 1e-9
    parts = env._take_damage("x", ["a", "b"])
    assert abs(parts["a"] - 0.8) < 1e-9 and abs(parts["b"] - 0.2) < 1e-9 and sum(env._kill_ctr.values()) == 0
    env._kill_ctr[("a", "x")] = 3.0  # one shooter: the per-pair rule
    assert env._add_damage("x", ["a", "b"], {}) == 2.0
    assert TeamDogfightEnv._worst_plus([], 0.5) == 0.0
    assert TeamDogfightEnv._worst_plus([-3.0, -8.0], 0.5) == -9.5
    assert TeamDogfightEnv._worst_plus([-3.0, -8.0], 0.0) == -8.0


def test_two_blues_add_up_and_split_the_victory_reward():
    env, comps = _steps(_AlwaysInCone, 2, 1, 10, shared_damage=True)
    assert len(comps) == 3, len(comps)  # 2 per step, 5 to kill (a counter per pair takes 5 steps)
    st = env.team_stats
    assert st["blue_kills"] == 1 and st["blue_shared_kills"] == 1 and st["red_kills"] == 0, st
    for a in env.blue:
        assert abs(comps[-1][a]["victory_reward"] - 150.0) < 1e-9 and comps[-1][a]["team_reward"] == 100.0, comps[-1][a]


def test_small_and_no_contribution():
    r = "agent_4"  # 3v1: agent_3 does a small part (topped up to the team share), then none at all
    env, comps = _steps(_Areas, 3, 1, 10, areas={("agent_3", r): 0.2}, shared_damage=True)
    c = comps[-1]["agent_3"]
    assert abs(c["victory_reward"] - 300.0 * 0.2 / 2.2) < 1e-9, c
    assert abs(c["victory_reward"] + c["team_reward"] - 100.0 - 50.0) < 1e-9, c  # 100 = the win bonus
    env, comps = _steps(_Areas, 3, 1, 10, areas={("agent_3", r): 0.0}, shared_damage=True)
    c = comps[-1]["agent_3"]
    assert c["victory_reward"] == 0.0 and c["team_reward"] == 150.0, c


def test_tie_with_shared_damage():
    # 1v1: both reach the threshold in the same step
    env, _ = _steps(_AlwaysInCone, 1, 1, 10, shared_damage=True)
    st = env.team_stats
    assert st["mutual_kills"] == 1 and st["blue_kills"] == 0 and st["red_kills"] == 0, st
    assert st["blue_lost"] == 1 and st["red_lost"] == 1, st
    # 2v1: the red, shot down by both in step 3, completes its damage on agent_1 only: agent_1 ties and loses its
    # part, agent_2 keeps its own
    areas = {("agent_3", "agent_1"): 2.0, ("agent_3", "agent_2"): 0.0}
    env, comps = _steps(_Areas, 2, 1, 10, areas=areas, shared_damage=True)
    st = env.team_stats
    assert st["mutual_kills"] == 1 and st["blue_kills"] == 1 and st["red_kills"] == 0 and st["blue_lost"] == 1, st
    a, b = comps[-1]["agent_1"], comps[-1]["agent_2"]
    assert a["victory_reward"] == 0.0 and a["defeat_penalty"] == 0.0, a
    assert abs(b["victory_reward"] - 150.0) < 1e-9 and b["team_reward"] == -50.0 + 100.0, b
    # both blues tie: nobody has a kill
    env, _ = _steps(_Areas, 2, 1, 10, areas={("agent_3", "agent_1"): 2.0, ("agent_3", "agent_2"): 2.0},
                    shared_damage=True)
    st = env.team_stats
    assert st["mutual_kills"] == 2 and st["blue_kills"] == 0 and st["red_kills"] == 0 and st["blue_lost"] == 2, st


def test_two_reds_add_up_on_a_blue():
    env, comps = _steps(_Areas, 1, 2, 10, areas={("agent_1", "agent_2"): 0.0, ("agent_1", "agent_3"): 0.0},
                        shared_damage=True)
    st = env.team_stats
    assert len(comps) == 3 and st["red_kills"] == 1 and st["red_shared_kills"] == 1 and st["blue_lost"] == 1, st
    assert comps[-1]["agent_1"]["defeat_penalty"] == -300.0


def test_the_other_enemies_in_danger_and_wez_reward():
    for cls, key, over, factor in ((_NoseOnUs, "danger_penalty", {"danger_others": 0.5}, 1.5),
                                   (_OnTheirTail, "wez_reward", {"offtarget_wez": 0.25}, 1.25)):
        _, one = _steps(cls, 1, 2, 1)
        _, more = _steps(cls, 1, 2, 1, **over)
        base = one[0]["agent_1"][key]
        assert base != 0.0 and abs(more[0]["agent_1"][key] - factor * base) < 1e-9, (key, base, more[0]["agent_1"][key])


def test_shared_damage_changes_nothing_in_1v1(seeds=(0, 1, 2, 3, 4, 5)):
    pool, path = _pool_dir()
    policy = team_dogfight._load_opponent_policy(path)
    kw = _env_kwargs()
    ref = SelfPlayDogfightEnv(league_pool_dir=pool, **kw)
    team = TeamDogfightEnv(n_blue=1, n_red=1, red_pool_dir=pool, compat_1v1=True, team_kill_share=0.0,
                           team_death_share=0.0, team_win_bonus=0.0, episode_time_s=180.0, shared_damage=True,
                           offtarget_wez=0.25, danger_others=0.5, proximity_others=0.25, **kw)
    for seed in seeds:
        a, b = _rollout(ref, policy, seed), _rollout(team, policy, seed)
        assert len(a) == len(b), (seed, len(a), len(b))
        for t, (sa, sb) in enumerate(zip(a[1:], b[1:]), start=1):
            assert abs(sa[0] - sb[0]) < 1e-9 and sa[1:3] == sb[1:3], (seed, t, sa[:3], sb[:3])
            assert all(abs(sa[3][k] - sb[3][k]) < 1e-9 for k in sa[3]), (seed, t)


def test_the_starts_have_the_1v1_geometry():
    """Pairs and formations: offensive / defensive 7000-20000 ft, the opponent within 30 deg of our twelve / six
    o'clock; pair neutrals 10000-20000 ft, formation neutrals as before; mode shares 35 / 15 / 25 / 25."""
    env, _ = _steps(TeamDogfightEnv, 1, 1, 0, ic_noise=None)
    modes = Counter()
    original = env._start_offset

    def recorded(mode, dist):
        fwd, right = original(mode, dist)
        modes[mode] += 1
        lo, hi = (7000.0, 20000.0) if mode != "neutral" else bounds["neutral"]
        assert lo <= dist <= hi and abs(np.hypot(fwd, right) - dist) < 1e-6, (mode, dist)
        angle = np.degrees(np.arctan2(abs(right), -fwd if mode == "defensive" else fwd))
        assert angle <= 30.0 + 1e-6, (mode, angle)
        return fwd, right

    env._start_offset = recorded
    env.ic_mode = "mixed"
    np.random.seed(0)
    for bounds, draw in (({"neutral": (10000.0, 20000.0)}, env._pair_ics),
                         ({"neutral": env.neutral_sep_ft}, env._formation_ics)):
        modes.clear()
        for _ in range(4000):
            draw()
        share = {m: n / 4000 for m, n in modes.items()}
        assert all(abs(share[m] - w) < 0.03 for m, w in (("offensive", 0.15), ("neutral", 0.25), ("defensive", 0.25))), share
    # the red formation really is where the offset says: 1v1, defensive, about astern
    env.ic_mode = "defensive"
    for _ in range(50):
        ics = env._formation_ics()
        north = (ics["agent_2"]["lat"] - ics["agent_1"]["lat"]) * team_dogfight.FT_PER_DEG
        east = (ics["agent_2"]["long"] - ics["agent_1"]["long"]) * team_dogfight.FT_PER_DEG * np.cos(np.radians(37.619))
        assert north < 0 and np.degrees(np.arctan2(abs(east), -north)) < 31.0, (north, east)
    big, _ = _steps(TeamDogfightEnv, 4, 4, 0)
    big.formation_style, big.ic_mode = "tactical", "mixed"  # the commander's formation starts
    for _ in range(50):
        assert set(big._formation_ics()) == set(big.sim_agents)


def test_formations_stay_together_and_the_others_do_not():
    """A formation: the same heading (+-3 deg) and about the same altitude and speed (+-3%) within a team, the teams
    turned and set apart from each other; the formation-less random layout: every aircraft for itself."""
    env, _ = _steps(TeamDogfightEnv, 3, 3, 0)
    assert env.ic_noise is not None and env.ic_mix[0] == 1.0
    turn = lambda yaw, ref: (yaw - ref + 180.0) % 360.0 - 180.0
    np.random.seed(0)
    for mode in ("neutral", "offensive", "defensive", "random"):
        env.ic_mode = mode
        team_turns, spreads = [], []
        for _ in range(200):
            ics = env._get_initial_conditions()
            for team in (env.blue, env.red):
                yaw = [turn(ics[a]["yaw"], ics[team[0]]["yaw"]) for a in team]
                alt, vc = [ics[a]["alt"] for a in team], [ics[a]["vc"] for a in team]
                spreads.append((max(yaw) - min(yaw), max(alt) / min(alt), max(vc) / min(vc)))
            team_turns.append(turn(ics[env.blue[0]]["yaw"], 0.0))
        yaw, alt, vc = (max(s[i] for s in spreads) for i in range(3))
        if mode == "random":
            assert yaw > 90.0 and alt > 1.3 and vc > 1.3, (yaw, alt, vc)
        else:
            assert yaw <= 6.0 + 1e-6 and alt <= 1.03 / 0.97 + 1e-6 and vc <= 1.03 / 0.97 + 1e-6, (mode, yaw, alt, vc)
            spread = env.ic_noise["yaw_deg"]
            assert max(np.abs(team_turns)) <= spread + 3.0 and np.std(team_turns) > spread / 3.0, (mode, team_turns[:5])


def test_pincer_starts():
    """The middle aircraft, its 2 or 3 attackers behind it (within 110 deg of its tail, 7000-20000 ft, nose on it) in
    the three layouts; who can be in the middle per scenario; 1v1 falls back to mixed pairings."""
    wrap = lambda x: (x + 180.0) % 360.0 - 180.0
    np.random.seed(1)
    for (nb, nr), sides in (((3, 3), {"blue", "red"}), ((2, 1), {"red"}), ((1, 2), {"blue"}), ((3, 1), {"red"})):
        env, _ = _steps(TeamDogfightEnv, nb, nr, 0, ic_noise=None, ic_mix={"pincer": 1.0})
        seen, layouts = set(), Counter()
        for _ in range(300):
            ics = env._get_initial_conditions()
            p = env._pincer
            mid, att = p["middle"], p["attackers"]
            seen.add(env.team[mid])
            layouts[p["layout"]] += 1
            assert env._active_ic_kind == "pincer" and len(att) in (2, 3)
            xy = {a: np.array([(ic["lat"] - 37.619) * team_dogfight.FT_PER_DEG,
                               (ic["long"] + 122.3749) * team_dogfight.FT_PER_DEG * np.cos(np.radians(37.619))])
                  for a, ic in ics.items()}
            tail = {}
            for a in att:
                d = xy[a] - xy[mid]
                compass = np.degrees(np.arctan2(d[1], d[0]))
                tail[a] = wrap(compass - ics[mid]["yaw"] - 180.0)
                assert abs(tail[a]) <= 110.0 + 1e-6 and 7000.0 - 1 <= np.hypot(*d) <= 20000.0 + 1, (tail[a], np.hypot(*d))
                assert abs(wrap(ics[a]["yaw"] - compass - 180.0)) < 1e-6  # nose on the middle aircraft
            t = sorted(tail[a] for a in att)
            if p["layout"] == "two":
                assert 50.0 - 1e-6 <= t[1] - t[0], t
            elif p["layout"] == "spread":
                assert min(np.diff(t)) >= 50.0 - 1e-6, t
            else:
                pair = sorted(tail[a] for a in att[:2])
                assert pair[1] - pair[0] <= 20.0 + 1e-6 and abs(tail[att[2]] - sum(pair) / 2) >= 70.0 - 1e-6, t
        assert seen == sides, ((nb, nr), seen)
        assert set(layouts) == ({"two", "spread", "2+1"} if nb == 3 else {"two"}), ((nb, nr), layouts)
    env, _ = _steps(TeamDogfightEnv, 1, 1, 0, ic_mix={"pincer": 1.0})
    env._get_initial_conditions()
    assert env._active_ic_kind == "pairs"


def test_a_new_target_comes_with_its_own_history():
    """After a target change the own and target blocks are what a builder that had followed the new target all along
    gives (no copies of the current frame, the own frames kept), and the lag-100 frame really is from 100 steps ago."""
    from tasks.dogfight_sf_scratch.observation import OWN_DIM, ObservationBuilder, enemy_dim
    pool, path = _pool_dir()
    policy = team_dogfight._load_opponent_policy(path)
    env = TeamDogfightEnv(n_blue=2, n_red=2, red_pool_dir=pool, red_anchor_paths=[path], episode_time_s=60.0,
                          **{**_kwargs(), "ic_mix": {"formation": 1.0}})
    env.retarget_s = (1000.0, 1000.0)  # no timed change: the test makes its own
    a = "agent_1"
    for seed in range(20):
        np.random.seed(seed)
        env.ic_mode = "neutral"
        obs, _ = env.reset()
        for _ in range(130):
            if not env.agents:
                break
            obs, *_ = env.step({b: policy.predict(obs[b], deterministic=True)[0] for b in env.agents})
        if a in env.agents and all(r in env._alive for r in env.red):
            break
    else:
        raise AssertionError("no episode with everybody alive after 130 steps")
    new = next(r for r in env.red if r != env._targets[a])
    current = env._state_hist.pop()  # as inside a step: the retarget comes before the step's states are recorded
    ref = ObservationBuilder(env.temporal_stack_lags, dt=env.substeps / env.sim_rate_hz, version="v3")
    for s in env._state_hist:
        ref.build(s[a], s[new])
    want = ref.build(current[a], current[new])
    env._on_target_change(a, new)
    env._targets[a] = new
    got = env._get_obs(a)
    n_lags, width = len(env.temporal_stack_lags), OWN_DIM + enemy_dim("v3")
    assert np.allclose(got[:width * n_lags], want[:width * n_lags], atol=1e-6)
    tgt = got[OWN_DIM * n_lags:width * n_lags].reshape(n_lags, -1)
    assert not np.allclose(tgt[0], tgt[-1]), "the lag-100 target frame is a copy of the current one"


def test_the_stage_configs_are_exp25_with_the_new_red_teams():
    if not (CONFIG_DIR / "exp28_team_t1.yaml").exists():
        print("skip: no exp28 configs yet")
        return
    mix = {1: (0.55, 0.30, 0.15), 2: (0.625, 0.25, 0.125), 3: (0.70, 0.20, 0.10), 4: (0.775, 0.15, 0.075)}
    for k in range(1, 5):
        old, new = _read(f"exp25_team_t{k}"), _read(f"exp28_team_t{k}")
        rw_old, rw_new = old["reward_weights"], new["reward_weights"]
        assert {key for key in set(rw_old) | set(rw_new) if rw_old.get(key) != rw_new.get(key)} == {"time_penalty"}, k
        assert abs(rw_new["time_penalty"] - 0.4 * rw_old["time_penalty"]) < 1e-5, k
        assert {key for key in set(old) | set(new) if old.get(key) != new.get(key)} == {
            "name", "notes", "team", "reward_weights"} | ({"init_from_checkpoint"} if k == 1 or old["init_from_checkpoint"] != new[
            "init_from_checkpoint"] else set()), k
        a, b = old["team"], new["team"]
        assert {key for key in set(a) | set(b) if a.get(key) != b.get(key)} <= {
            "zero_team_inputs", "red_mix", "red_anchor_paths", "red_single_anchor_paths", "red_team_anchor_paths",
            "red_history", "shared_damage", "offtarget_wez", "danger_others", "proximity_others", "ic_noise", "ic_mix"} | ({"scenarios"} if k >= 3 else set()), k
        assert abs(b["scenarios"]["1v1"] - {1: 0.2, 2: 0.1, 3: 0.1, 4: 0.125}[k]) < 1e-9, k
        assert abs(sum(b["scenarios"].values()) - 1.0) < 1e-3, k
        assert b["ic_mix"] == {"formation": 0.4, "pairs": 0.3, "energy": 0.2, "pincer": 0.1}, k
        assert b["ic_noise"] == {**a["ic_noise"], "yaw_deg": 20.0}, k
        assert (b["shared_damage"], b["offtarget_wez"], b["danger_others"], b["proximity_others"]) == (True, 0.25, 0.5,
                                                                                                      0.25), k
        assert tuple(b["red_mix"][x] for x in ("league", "anchors", "bots")) == mix[k]
        assert abs(sum(b["red_mix"].values()) - 1.0) < 1e-9
        assert "red_anchor_paths" not in b and b["zero_team_inputs"] is (k == 1)
        runs = "tasks/dogfight_sf_scratch/train_dir/"
        assert b["red_single_anchor_paths"] == [
            f"{runs}exp24_9f_c1s1_stage1_4_pfsp_switch_rollback_t0/final_policy.pt",
            f"{runs}exp24_9f_stage1_4_pfsp_switch_rollback_t0/final_policy.pt",
            f"{TARGETS}e24_3_s14_50M.pt", f"{TARGETS}e21_s14.pt"], k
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
