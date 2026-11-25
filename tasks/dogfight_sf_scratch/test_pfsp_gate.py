"""PFSP gate (pfsp_gate.py, Exp 24.4), the weights behind it and the Exp 24.4 configs, without Sample Factory. Plain asserts:

    python -m tasks.dogfight_sf_scratch.test_pfsp_gate
"""
import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import yaml

from tasks.dogfight_sf_scratch import pfsp_eval, pool_weights
from tasks.dogfight_sf_scratch.experiment_config import (
    CONFIG_DIR, PFSP_DEFAULTS, PFSP_KEYS, DogfightExperimentConfig, load_experiment_config)
from tasks.dogfight_sf_scratch.pfsp_gate import (
    BOT_GROUPS, DEFAULTS, IC_MIX, INIT_NAME, LEARNER_START, PfspGate, bot_jobs, bot_rates, bot_score, eval_command,
    split_episodes, win_counts)

T = "tasks/dogfight_sf_scratch/eval_pool/targets"


# ---------------------------------------------------------------------------------------------------------------- fakes
def _spec_of(cmd):
    return json.load(open(cmd[cmd.index("--spec") + 1], encoding="utf-8"))


def _write_results(cmd, rate_of):
    """What pfsp_eval would write: for every job the wins are round(rate * episodes), the rest are timeouts."""
    spec, out = _spec_of(cmd), cmd[cmd.index("--out") + 1]
    with open(out, "w", encoding="utf-8") as f:
        for job in spec["jobs"]:
            wins = round(rate_of(job["target"], job["opponent"]) * sum(job["episodes"].values()))
            for ic, n in job["episodes"].items():
                w = min(n, wins)
                wins -= w
                f.write(json.dumps({"target": job["target"], "opponent": job["opponent"], "ic": ic,
                                    "counts": {"victory": w, "truncation": n - w}}) + "\n")


class FakeProc:
    def __init__(self, busy_polls=1, code=0):
        self.busy, self.code, self.returncode = busy_polls, code, None

    def poll(self):
        if self.busy > 0:
            self.busy -= 1
            return None
        self.returncode = self.code
        return self.code

    def wait(self):
        self.busy = 0
        return self.poll()


def _gate(tmp, rate_of, code=0, busy=1, **params):
    launched = []

    def launch(cmd, stdout=None, stderr=None):
        launched.append(cmd)
        if code == 0:
            _write_results(cmd, rate_of)
        return FakeProc(busy, code)

    def run(cmd, stdout=None):
        launched.append(cmd)
        if code == 0:
            _write_results(cmd, rate_of)
        return SimpleNamespace(returncode=code)

    logs = []
    pool = os.path.join(tmp, "opponent_pool")
    os.makedirs(pool, exist_ok=True)
    gate = PfspGate(tmp, "exp24_3_stage1_4_stage4", pool, os.path.join(tmp, "pool_weights.json"), 4, params=params or None,
                    launch=launch, run=run, log=logs.append)
    return gate, launched, logs


def _stage(gate, steps):
    label = f"snap_{steps:012d}"
    staged = os.path.join(gate.staging_dir, label + ".pt")
    pool = os.path.join(gate.pool_dir, label + ".pt")
    open(staged, "wb").write(b"x")
    return label, staged, pool


def _rates(bots, members=None, default=0.5):
    """rate_of(target, opponent): bots[target][group] against a bot, members[(target, opponent)] against anyone else."""
    group_of = {b: g for g, bs in BOT_GROUPS.items() for b in bs}

    def rate_of(target, opponent):
        if opponent.startswith("bot_"):
            return bots[target][group_of[opponent[4:]]]
        return (members or {}).get((target, opponent), default)
    return rate_of


# ---------------------------------------------------------------------------------------------------------------- tests
def test_episode_split_follows_the_training_mix():
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv

    assert IC_MIX == dict(zip(SelfPlayDogfightEnv.IC_MIXED_MODES, SelfPlayDogfightEnv.IC_MIXED_WEIGHTS))  # no drift
    assert split_episodes(60) == {"random": 33, "offensive": 6, "neutral": 9, "defensive": 12}
    assert split_episodes(100) == {"random": 55, "offensive": 10, "neutral": 15, "defensive": 20}
    assert split_episodes(17) == {"random": 9, "offensive": 2, "neutral": 3, "defensive": 3}  # the six old bots, 17 each
    assert all(sum(split_episodes(n).values()) == n for n in range(1, 301))


def test_bot_jobs_are_three_groups_of_about_100():
    jobs = bot_jobs("cp", "cp.pt", 100)
    assert [j["opponent"] for j in jobs][:2] == ["bot_pure_pursuit", "bot_lead_pursuit"] and len(jobs) == 8
    n = {j["opponent"]: sum(j["episodes"].values()) for j in jobs}
    assert n["bot_pure_pursuit"] == 100 and n["bot_lead_pursuit"] == 100 and sum(v for k, v in n.items() if k not in
        ("bot_pure_pursuit", "bot_lead_pursuit")) == 102  # 6 x 17
    assert all(j["opponent_path"] == "bot:" + j["opponent"][4:] for j in jobs)


def test_pfsp_weight_and_the_cap():
    f = pool_weights.pfsp_weight
    assert abs(f(0.5) - 0.25) < 1e-12 and f(0.0) == 1.0 and f(1.0) == 0.02 and f(0.9) == 0.02 and abs(f(0.85) - 0.0225) < 1e-12
    assert abs(f(0.5, power=1.0) - 0.5) < 1e-12
    # the cap: max(25%, 1 / n): fewer than 4 members cannot meet 25%, they are uniform
    assert pool_weights.share_cap(3, 0.25) == 1 / 3 and pool_weights.share_cap(4, 0.25) == 0.25
    assert pool_weights.share_cap(5, 0.25) == 0.25 and pool_weights.share_cap(20, 0.25) == 0.25
    even = {f"m{i}": 0.1 for i in range(10)}
    assert pool_weights.cap_shares(even, 0.25) == even  # nobody over: untouched
    runaway = {"a": 0.9, "b": 0.05, "c": 0.05}
    capped = pool_weights.cap_shares(runaway, 0.25)  # 3 members: the cap is 1/3, uniform
    assert all(abs(v - 1 / 3) < 1e-9 for v in capped.values())
    four = pool_weights.cap_shares({"a": 0.6, "b": 0.2, "c": 0.1, "d": 0.1}, 0.25)  # 4 members: exactly uniform
    assert all(abs(v - 0.25) < 1e-9 for v in four.values())
    five = pool_weights.cap_shares({"a": 0.6, "b": 0.2, "c": 0.1, "d": 0.05, "e": 0.05}, 0.25)  # 5: at most 25% each
    assert max(five.values()) <= 0.25 + 1e-9 and abs(sum(five.values()) - 1) < 1e-9 and five["a"] == 0.25
    big = {f"m{i}": 0.02 for i in range(10)}
    big["x"] = 0.8
    capped = pool_weights.cap_shares(big, 0.25)  # 11 members: cap 25%, the 55% excess goes to the others in proportion
    assert abs(capped["x"] - 0.25) < 1e-9 and abs(sum(capped.values()) - 1) < 1e-9 and capped["m0"] > 0.02
    cascade = {"a": 0.5, "b": 0.3, **{f"s{i}": 0.025 for i in range(8)}}  # taking the excess pushes b over the cap too
    capped = pool_weights.cap_shares(cascade, 0.25)
    assert abs(capped["a"] - 0.25) < 1e-9 and abs(capped["b"] - 0.25) < 1e-9 and abs(sum(capped.values()) - 1) < 1e-9
    assert pool_weights.mixture([(0.5, {"a": 1.0, "b": 0.0}), (0.5, {"a": 0.0, "b": 1.0})]) == {"a": 0.5, "b": 0.5}
    assert pool_weights.normalised({"a": 0.0, "b": 0.0}) == {"a": 0.5, "b": 0.5}


def test_the_design_example_numbers():
    """A worked 7-member pool (the example of the design discussion): bot scores and the learner's p -> the final shares."""
    with tempfile.TemporaryDirectory() as tmp:
        gate, _, _ = _gate(tmp, lambda t, o: 0.5)
        bot = [0.62, 0.80, 0.90, 0.72, 0.78, 0.88, 0.92]
        p = [0.80, 0.55, 0.60, 0.85, 0.70, 0.40, 0.50]
        gate.members = {f"m{i + 1}.pt": {"bot": b, "p": q} for i, (b, q) in enumerate(zip(bot, p))}
        probs, detail = gate.weights()
        want = [0.0309, 0.1556, 0.1990, 0.0229, 0.0915, 0.25, 0.25]
        assert all(abs(probs[f"m{i + 1}.pt"] - w) < 1e-3 for i, w in enumerate(want)), probs
        assert abs(sum(probs.values()) - 1.0) < 1e-9
        assert abs(detail["m1.pt"]["w_bot"] - 0.02) < 1e-12 and abs(detail["m3.pt"]["w_pfsp"] - 0.16) < 1e-12
        # a new member whose bot score is below the base still gets a share through P_PFSP (its p starts at 0.5)
        gate.members["m8.pt"] = {"bot": 0.60, "p": 0.5}
        probs, _ = gate.weights()
        assert 0.08 < probs["m8.pt"] < 0.2, probs["m8.pt"]
        # a member without a bot score gets the median bot weight
        gate.members["m8.pt"]["bot"] = None
        _, detail = gate.weights()
        assert 0.02 <= detail["m8.pt"]["w_bot"] <= 0.22


def test_first_round_scores_the_seeds_and_the_learner_start():
    with tempfile.TemporaryDirectory() as tmp:
        bots = {INIT_NAME: {"pure": 0.9, "lead": 0.6, "scripted": 1.0}, "snap_legacy_e22.pt": {"pure": 0.6, "lead": 0.3, "scripted": 1.0},
                "snap_legacy_e24.pt": {"pure": 1.0, "lead": 0.9, "scripted": 1.0}}
        rate_of = _rates(bots, members={(LEARNER_START, INIT_NAME): 0.30, (LEARNER_START, "snap_legacy_e22.pt"): 0.80,
                                        (LEARNER_START, "snap_legacy_e24.pt"): 0.50})
        gate, launched, logs = _gate(tmp, rate_of)
        res = gate.check(["x/e22.pt", "x/e24.pt", "x/init.pt"], workers=64, exempt=["x/init.pt"])
        assert len(launched) == 1 and launched[0][launched[0].index("--workers") + 1] == "64"  # one evaluation, every core
        spec = _spec_of(launched[0])
        assert len(spec["jobs"]) == 3 * 8 + 3 and spec["config"] == "exp24_3_stage1_4_stage4" and spec["seed"] == 20261017
        member_jobs = [j for j in spec["jobs"] if j["target"] == LEARNER_START]
        assert {j["opponent"] for j in member_jobs} == {INIT_NAME, "snap_legacy_e22.pt", "snap_legacy_e24.pt"}
        assert all(j["target_path"] == "x/init.pt" and sum(j["episodes"].values()) == 60 for j in member_jobs)
        assert {j["opponent_path"] for j in member_jobs} == {"x/init.pt", "x/e22.pt", "x/e24.pt"}  # the files as they are now
        assert res["x/e22.pt"][1] and abs(res["x/e22.pt"][0] - (0.6 + 0.3 + 1.0) / 3) < 0.01
        assert abs(res["x/e24.pt"][0] - (1.0 + 0.9 + 1.0) / 3) < 0.01
        m = gate.members
        assert set(m) == {INIT_NAME, "snap_legacy_e22.pt", "snap_legacy_e24.pt"}
        assert abs(m["snap_legacy_e22.pt"]["p"] - (0.5 * 0.80 + 0.5 * 0.5)) < 0.01  # blended with the prior
        w = json.load(open(gate.weights_file))
        assert abs(sum(w.values()) - 1.0) < 1e-9 and set(w) == set(m)
        assert all(abs(v - 1 / 3) < 1e-9 for v in w.values())  # three members cannot meet a 25% cap: uniform for now
        st = json.load(open(gate.state_path))  # the numbers behind it are there all the same: e24 stronger and harder
        assert st["snap_legacy_e24.pt"]["w_bot"] > st["snap_legacy_e22.pt"]["w_bot"] and st["snap_legacy_e24.pt"]["w_pfsp"] > st["snap_legacy_e22.pt"]["w_pfsp"]
        recs = [json.loads(line) for line in open(gate.record_path)]
        assert [r["kind"] for r in recs] == ["seed"] * 3 and all(r["note"] == "ok" for r in recs)
        assert any("effective pool size" in line for line in logs)
        try:
            gate.check(["x/e22.pt"], exempt=[])
        except ValueError:
            pass
        else:
            raise AssertionError("check() without the learner's start policy")


def test_first_round_with_the_learner_start_alone():
    """No extra seeds (Exp 24.4): the pool is the learner's own start policy, which plays the bots and itself."""
    with tempfile.TemporaryDirectory() as tmp:
        bots = {INIT_NAME: {"pure": 0.9, "lead": 0.8, "scripted": 1.0}, "snap_000005000000": {"pure": 0.9, "lead": 0.9, "scripted": 0.9}}
        gate, launched, _ = _gate(tmp, _rates(bots, members={(LEARNER_START, INIT_NAME): 0.30}))
        res = gate.check(["x/init.pt"], workers=64, exempt=["x/init.pt"])
        spec = _spec_of(launched[0])
        assert len(spec["jobs"]) == 8 + 1 and res == {"x/init.pt": (res["x/init.pt"][0], True)}
        assert abs(res["x/init.pt"][0] - 0.9) < 0.01 and set(gate.members) == {INIT_NAME}
        assert abs(gate.members[INIT_NAME]["p"] - (0.5 * 0.30 + 0.5 * 0.5)) < 0.01
        assert json.load(open(gate.weights_file)) == {INIT_NAME: 1.0}  # a pool of one: every episode against it
        # the first snapshot joins a pool of one: two members are uniform (a 25% cap cannot be met by fewer than four)
        gate.submit(*_stage(gate, 5_000_000))
        gate.poll()
        gate.poll()
        assert set(gate.members) == {INIT_NAME, "snap_000005000000.pt"}
        assert all(abs(v - 0.5) < 1e-9 for v in json.load(open(gate.weights_file)).values())


def test_snapshots_are_measured_blended_and_admitted_in_turn():
    with tempfile.TemporaryDirectory() as tmp:
        bots = {"snap_000005000000": {"pure": 0.9, "lead": 0.9, "scripted": 0.9}, "snap_000010000000": {"pure": 0.5, "lead": 0.5, "scripted": 0.5}}
        rate_of = _rates(bots, members={("snap_000005000000", "snap_legacy_e22.pt"): 0.4, ("snap_000005000000", INIT_NAME): 0.2,
                                        ("snap_000010000000", "snap_000005000000.pt"): 0.9})
        gate, launched, logs = _gate(tmp, rate_of)
        gate.members = {INIT_NAME: {"bot": 0.9, "p": 0.5}, "snap_legacy_e22.pt": {"bot": 0.8, "p": 0.5}}
        a, b = _stage(gate, 5_000_000), _stage(gate, 10_000_000)
        gate.submit(*a)
        gate.submit(*b)
        assert len(launched) == 1 and len(gate.queue) == 1  # one evaluation at a time
        first = _spec_of(launched[0])
        assert len(first["jobs"]) == 8 + 2 and {j["opponent"] for j in first["jobs"] if not j["opponent"].startswith("bot_")} == \
            {INIT_NAME, "snap_legacy_e22.pt"}
        assert gate.poll() == []  # still running
        assert gate.poll() == [(a[0], True)]
        assert os.path.exists(a[2]) and not os.path.exists(a[1])  # moved into the pool
        m = gate.members
        assert abs(m["snap_legacy_e22.pt"]["p"] - (0.5 * 0.4 + 0.5 * 0.5)) < 0.01 and abs(m[INIT_NAME]["p"] - (0.5 * 0.2 + 0.5 * 0.5)) < 0.01
        assert abs(m["snap_000005000000.pt"]["bot"] - 0.9) < 0.01 and m["snap_000005000000.pt"]["p"] == 0.5  # new: prior p
        assert len(launched) == 2  # the queued one started and sees the first snapshot as an opponent
        second = _spec_of(launched[1])
        assert {j["opponent"] for j in second["jobs"] if not j["opponent"].startswith("bot_")} == \
            {INIT_NAME, "snap_legacy_e22.pt", "snap_000005000000.pt"}
        assert gate.poll() == [] and gate.poll() == [(b[0], True)]
        assert abs(m["snap_000005000000.pt"]["p"] - (0.5 * 0.9 + 0.5 * 0.5)) < 0.01  # second round on the first snapshot
        w = json.load(open(gate.weights_file))
        assert len(w) == 4 and abs(sum(w.values()) - 1.0) < 1e-9
        recs = [json.loads(line) for line in open(gate.record_path)]
        assert [r["label"] for r in recs] == [a[0], b[0]] and all(r["note"] == "ok" and "seconds" in r for r in recs)


def test_a_broken_evaluation_admits_and_changes_nothing_else():
    with tempfile.TemporaryDirectory() as tmp:
        gate, _, logs = _gate(tmp, lambda t, o: 0.5, code=1)
        gate.members = {INIT_NAME: {"bot": 0.9, "p": 0.3}}
        label, staged, pool = _stage(gate, 5_000_000)
        gate.submit(label, staged, pool)
        gate.poll()
        assert gate.poll() == [(label, True)] and os.path.exists(pool)  # fail-open
        assert gate.members[INIT_NAME]["p"] == 0.3 and gate.members[os.path.basename(pool)]["bot"] is None
        assert any("failed" in m for m in logs)
        w = json.load(open(gate.weights_file))
        assert set(w) == {INIT_NAME, os.path.basename(pool)} and w[os.path.basename(pool)] > 0
        assert json.loads(open(gate.record_path).readline())["bot"] is None


def test_incomplete_results_count_as_not_measured():
    with tempfile.TemporaryDirectory() as tmp:
        gate, _, _ = _gate(tmp, lambda t, o: 0.5)
        out = os.path.join(tmp, "x.jsonl")
        open(out, "w").write(json.dumps({"target": "a", "opponent": "bot_pure_pursuit", "ic": "random",
                                         "counts": {"victory": 3, "truncation": 1, "opp_crash": 1, "collision": 5}}) + "\n")
        c = win_counts(out)
        assert c == {("a", "bot_pure_pursuit"): (4, 10)}  # victory + the opponent's crash; a collision is no win
        assert bot_score(bot_rates(c, "a", 100)) is None  # one group, a few episodes: no score
        assert gate._measured(c, "a", ["bot_pure_pursuit"]) == {}


def test_finish_decides_the_running_one_and_admits_the_queue():
    with tempfile.TemporaryDirectory() as tmp:
        gate, _, _ = _gate(tmp, lambda t, o: 0.5, busy=5)
        gate.members = {INIT_NAME: {"bot": 0.9, "p": 0.5}}
        a, b = _stage(gate, 5_000_000), _stage(gate, 10_000_000)
        gate.submit(*a)
        gate.submit(*b)
        gate.finish()
        assert os.path.exists(a[2]) and os.path.exists(b[2]) and gate.queue == []
        assert gate.members["snap_000010000000.pt"]["bot"] is None  # admitted unevaluated
        assert set(json.load(open(gate.weights_file))) == set(gate.members)


def test_anchor_share_follows_max_of_min_share_and_one_over_n():
    from tasks.dogfight_sf_scratch.pool_weights import anchor_share
    assert [round(anchor_share(n, 0.20), 4) for n in (1, 2, 3, 4, 5, 6, 20)] == [1.0, 0.5, 0.3333, 0.25, 0.2, 0.2, 0.2]


def _anchored_gate(tmp, names, **params):
    gate, _, _ = _gate(tmp, lambda t, o: 0.5, **params)
    bots = [0.95, 0.9, 0.97, 0.99, 0.93, 0.96]
    gate.members = {INIT_NAME: {"bot": 0.9, "p": 0.8}}
    for i, n in enumerate(names):
        gate.members[n] = {"bot": bots[i % len(bots)], "p": 0.3 + 0.1 * (i % 5)}
    return gate


def test_the_anchor_keeps_its_share_and_the_snapshots_share_the_rest():
    with tempfile.TemporaryDirectory() as tmp:
        snaps = [f"snap_{i * 5_000_000:012d}.pt" for i in range(1, 20)]
        for k, expect in ((0, 1.0), (1, 0.5), (2, 1 / 3), (3, 0.25), (4, 0.2), (19, 0.2)):
            gate = _anchored_gate(tmp, snaps[:k], anchor_min_share=0.20)
            probs, detail = gate.weights()
            assert abs(probs[INIT_NAME] - expect) < 1e-9 and abs(sum(probs.values()) - 1.0) < 1e-9, (k, probs[INIT_NAME])
            if k:  # the snapshots: PFSP weights and the cap inside their slice, nothing above 25% of it
                rest = {n: v for n, v in probs.items() if n != INIT_NAME}
                assert max(rest.values()) <= (1.0 - expect) * max(0.25, 1.0 / k) + 1e-9
                assert abs(sum(rest.values()) - (1.0 - expect)) < 1e-9
        # the anchor's own bot score and p do not move its share
        gate.members[INIT_NAME].update(bot=0.2, p=0.99)
        assert abs(gate.weights()[0][INIT_NAME] - 0.2) < 1e-9
        # without the key nothing changes: the start policy is a member like the others
        plain = _anchored_gate(tmp, snaps[:4])
        assert plain.p["anchor_min_share"] is None and plain.weights()[0][INIT_NAME] < 0.4


def test_unknown_parameters_are_refused():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _gate(tmp, lambda t, o: 0.5, foo=1)
        except ValueError:
            return
        raise AssertionError("accepted an unknown pfsp key")


def test_eval_tasks():
    spec = {"config": "c", "seed": 7, "collision_radius_ft": 50, "jobs": [
        {"target": "t", "target_path": "t.pt", "opponent": "o", "opponent_path": "o.pt", "episodes": split_episodes(60)},
        {"target": "t", "target_path": "t.pt", "opponent": "bot_x", "opponent_path": "bot:x", "episodes": {"random": 0, "neutral": 5}}]}
    tasks = pfsp_eval.build_tasks(spec)
    assert len(tasks) == 5 and [t[0][4] for t in tasks] == [33, 12, 9, 6, 5]  # biggest cells first, empty ones dropped
    task, meta = tasks[0]
    assert task[:4] == ("c", "t.pt", "o.pt", "random") and meta == ("t", "o", "random")
    assert task[6] == {"paired": True, "seed": 7, "collision_radius_ft": 50}  # the same starts for every opponent
    assert tasks[-1][0][2] == "bot:x" and len({t[0][5] for t in tasks}) == 5
    assert set(PFSP_DEFAULTS) == set(DEFAULTS) and set(PFSP_KEYS) == set(DEFAULTS) | {"workers"}
    assert PFSP_DEFAULTS == DEFAULTS


def test_metrics_split_by_start_opponent_and_switching():
    from tasks.dogfight_sf_scratch.episode_metrics import flatten_episode_summary

    base = {k: 0.0 for k in ("avg_distance_ft", "avg_energy", "avg_tracking_time", "time_jsbsim_ms", "time_reward_ms", "time_obs_ms")}
    summary = dict(base, reward_sums={"victory_reward": 300.0}, ic_mode="defensive", start_opponent="bot", switching=1.0, opp_switches=3.0)
    out = flatten_episode_summary(summary)
    assert out["winrate/start_bot"] == 1.0 and out["winrate/switch_on"] == 1.0 and out["metrics/opp_switches"] == 3.0
    assert "winrate/switch_off" not in out
    out = flatten_episode_summary(dict(summary, reward_sums={"truncation_penalty": -100.0}, start_opponent="pool", switching=0.0))
    assert out["winrate/start_pool"] == 0.0 and out["outcome/start_pool_truncation"] == 1.0 and out["outcome/switch_off_truncation"] == 1.0
    assert "metrics/opp_switches" not in out
    plain = flatten_episode_summary(dict(base, reward_sums={}, ic_mode="random"))  # older runs: no new keys
    assert not any("start_" in k or "switch" in k for k in plain)


def _raw(name):
    return yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())


def test_the_three_runs_differ_from_stage_1_4_only_in_their_own_keys():
    """A (PFSP), B (switching), C (both) are the E24.3 Stage 1.4 config plus their own blocks, nothing else: the pool of all three
    starts with the learner's own start policy alone (no league_extra_seeds)."""
    base = _raw("exp24_3_stage1_4_stage4")
    names = {"a": "exp24_4a_stage1_4_pfsp", "b": "exp24_4b_stage1_4_switch", "c": "exp24_4c_stage1_4_pfsp_switch"}
    diff = lambda raw: {k for k in set(raw) | set(base) if raw.get(k) != base.get(k)}
    a, b, c = (_raw(names[k]) for k in "abc")
    assert diff(a) == {"name", "notes", "pfsp"}
    assert diff(b) == {"name", "notes", "switching"}
    assert diff(c) == {"name", "notes", "pfsp", "switching"}
    assert "league_extra_seeds" not in base and all("league_extra_seeds" not in raw for raw in (a, b, c))
    assert a["name"] == names["a"] and b["name"] == names["b"] and c["name"] == names["c"]
    assert a["pfsp"] == c["pfsp"] and b["switching"] == c["switching"]
    assert a["pfsp"]["mix_bot"] == 0.5 and a["pfsp"]["bot_base"] == 0.7 and a["pfsp"]["episodes"] == 60 and a["pfsp"]["max_share"] == 0.25
    assert b["switching"] == {"prob": 0.5, "bot_s": [5, 20], "other_s": [30, 80]}
    for raw in (a, b, c):  # the bot layer of Stage 1.4: 15%, 5 / 5 / 5
        assert raw["scripted_prob"] == 0.15 and raw["scripted_weights"] == [1, 1, 1, 1, 1, 1, 6, 6] and raw["league"]
        assert raw["league_snapshot_freq"] == 5_000_000 and raw["total_timesteps"] == 100_000_000 and "noise" not in raw


def test_the_configs_validate():
    """Everything but the file that only exists on the cluster (the Stage 1.2 final, stood in for by another policy)."""
    stand_in = f"{T}/e22_100M.pt"
    for name in ("exp24_4a_stage1_4_pfsp", "exp24_4b_stage1_4_switch", "exp24_4c_stage1_4_pfsp_switch"):
        raw = _raw(name)
        raw.update(init_from_checkpoint=stand_in)
        raw["activation_fn"] = {"relu": __import__("torch").nn.ReLU}[raw["activation_fn"]]
        cfg = DogfightExperimentConfig(**raw)
        assert (cfg.pfsp is not None) == name.endswith(("pfsp", "pfsp_switch")) and (cfg.switching is not None) == ("switch" in name)
    base = _raw("exp24_4c_stage1_4_pfsp_switch")
    base.update(init_from_checkpoint=stand_in)
    base["activation_fn"] = __import__("torch").nn.ReLU
    for bad in ({"pfsp": {"foo": 1}}, {"pfsp": {"mix_bot": 1.5}}, {"pfsp": {"power": 0}}, {"pfsp": {"max_share": 0}},
                {"pool_gate": {"min_win": 0.0}}, {"switching": {"prob": 0.0}}, {"switching": {"prob": 0.5, "bot_s": [20, 5]}},
                {"switching": {"prob": 0.5, "foo": 1}}, {"league": False, "symmetric_wez": False, "pfsp": None, "switching": None,
                                                         "league_extra_seeds": [], "pool_gate": {"min_win": 0.0}}):
        try:
            DogfightExperimentConfig(**{**base, **bad})
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_the_second_round_changes_only_its_dose():
    """Exp 24.5a = 24.4a with a sharper draw (power 4, P_bot's share 0.2), 24.5b = 24.4b with more switching (75%, 20-40 s): nothing else."""
    a4, a5 = _raw("exp24_4a_stage1_4_pfsp"), _raw("exp24_5a_stage1_4_pfsp_sharp")
    b4, b5 = _raw("exp24_4b_stage1_4_switch"), _raw("exp24_5b_stage1_4_switch_strong")
    diff = lambda x, y: {k for k in set(x) | set(y) if x.get(k) != y.get(k)}
    assert diff(a4, a5) == {"name", "notes", "pfsp"} and diff(a4["pfsp"], a5["pfsp"]) == {"power", "mix_bot"}
    assert (a5["pfsp"]["power"], a5["pfsp"]["mix_bot"]) == (4.0, 0.2)
    assert diff(b4, b5) == {"name", "notes", "switching"} and b5["switching"] == {"prob": 0.75, "bot_s": [5, 20], "other_s": [20, 40]}
    for raw in (a5, b5):
        raw.update(init_from_checkpoint=f"{T}/e22_100M.pt")
        raw["activation_fn"] = __import__("torch").nn.ReLU
        DogfightExperimentConfig(**raw)
    with tempfile.TemporaryDirectory() as tmp:  # the sharper draw really is sharper on the same pool, and still a distribution
        members = {f"m{i}.pt": {"bot": 0.9, "p": 0.3 + 0.025 * i} for i in range(20)}
        spread = {}
        for name, params in (("24.4a", {}), ("24.5a", a5["pfsp"])):
            gate, _, _ = _gate(tmp, lambda t, o: 0.5, **{k: v for k, v in params.items() if k != "workers"})
            gate.members = members
            probs, _ = gate.weights()
            spread[name] = max(probs.values()) / min(probs.values())
            assert abs(sum(probs.values()) - 1.0) < 1e-9
        assert spread["24.5a"] > 2 * spread["24.4a"], spread


def test_exp24_6_is_24_4c_plus_the_two_levers():
    """Exp 24.6 = 24.4c (PFSP + switching) with 35% bots (80% of them pursuit bots) and 40% defensive starts: nothing else."""
    c4, c6 = _raw("exp24_4c_stage1_4_pfsp_switch"), _raw("exp24_6_stage1_4_combined")
    diff = {k for k in set(c4) | set(c6) if c4.get(k) != c6.get(k)}
    assert diff == {"name", "notes", "scripted_prob", "scripted_weights", "ic_mixed_weights"}
    assert c6["pfsp"] == c4["pfsp"] and c6["switching"] == c4["switching"]
    assert c6["scripted_prob"] == 0.35 and c6["ic_mixed_weights"] == [0.35, 0.10, 0.15, 0.40]
    w = c6["scripted_weights"]
    share = lambda i: c6["scripted_prob"] * w[i] / sum(w)  # bot order: six old bots, pure, lead
    assert abs(share(6) - 0.14) < 1e-9 and abs(share(7) - 0.14) < 1e-9 and abs(sum(share(i) for i in range(6)) - 0.07) < 1e-9
    c6["init_from_checkpoint"] = f"{T}/e22_100M.pt"
    c6["activation_fn"] = __import__("torch").nn.ReLU
    DogfightExperimentConfig(**c6)
    for bad in ({"ic_mixed_weights": [0.5, 0.2, 0.2, 0.2]}, {"ic_mixed_weights": [0.35, 0.10, 0.15]}, {"ic_mode": "random"},
                {"ic_mixed_weights": [1.2, -0.1, -0.1, 0.0]}):
        try:
            DogfightExperimentConfig(**{**c6, **bad})
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_exp24_7_is_24_6_plus_a_smaller_bot_share_and_the_anchor():
    """Exp 24.7 = Exp 24.6 with 25% bots (10% pure + 10% lead + 5% old) and pfsp.anchor_min_share 0.20: nothing else."""
    c6, c7 = _raw("exp24_6_stage1_4_combined"), _raw("exp24_7_stage1_4_anchored")
    diff = {k for k in set(c6) | set(c7) if c6.get(k) != c7.get(k)}
    assert diff == {"name", "notes", "scripted_prob", "pfsp"}
    assert c7["pfsp"] == {**c6["pfsp"], "anchor_min_share": 0.20} and c7["switching"] == c6["switching"]
    assert c7["scripted_weights"] == c6["scripted_weights"] and c7["ic_mixed_weights"] == c6["ic_mixed_weights"]
    w = c7["scripted_weights"]
    share = lambda i: c7["scripted_prob"] * w[i] / sum(w)
    assert abs(share(6) - 0.10) < 1e-9 and abs(share(7) - 0.10) < 1e-9 and abs(sum(share(i) for i in range(6)) - 0.05) < 1e-9
    assert abs((1 - c7["scripted_prob"]) * 0.20 - 0.15) < 1e-9  # 15% of all episodes from n >= 5
    c7["init_from_checkpoint"] = f"{T}/e22_100M.pt"
    c7["activation_fn"] = __import__("torch").nn.ReLU
    DogfightExperimentConfig(**c7)
    for bad in (0.0, 1.0, -0.1):
        try:
            DogfightExperimentConfig(**{**c7, "pfsp": {**c7["pfsp"], "anchor_min_share": bad}})
        except ValueError:
            continue
        raise AssertionError(f"accepted anchor_min_share {bad}")


def test_every_league_config_loads_for_the_evaluations():
    """The gate rounds, the bot evaluations and eval_matchups load the training config with eval_only=True (the league keys dropped): a
    key that is validated against league mode must be dropped with it (Exp 24.6.2's first run failed there, silently, in every round)."""
    for path in sorted(CONFIG_DIR.glob("exp24_[4567]*.yaml")):
        load_experiment_config(path.stem, eval_only=True)


def test_real_evaluation_end_to_end():
    """The real pfsp_eval subprocess on three tiny matchups: the command, the spec, the results and their parsing."""
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [{"target": "e21", "target_path": f"{T}/e21_s14.pt", "opponent": "e22", "opponent_path": f"{T}/e22_100M.pt",
                 "episodes": {"random": 1}},
                {"target": "e21", "target_path": f"{T}/e21_s14.pt", "opponent": "bot_pure_pursuit", "opponent_path": "bot:pure_pursuit",
                 "episodes": {"defensive": 1}},
                {"target": "e21", "target_path": f"{T}/e21_s14.pt", "opponent": "bot_straight", "opponent_path": "bot:straight",
                 "episodes": {"neutral": 1}}]
        spec_path, out_path = os.path.join(tmp, "s.json"), os.path.join(tmp, "r.jsonl")
        json.dump({"config": "exp23_2_stage5_e22_weighted", "seed": 3, "episode_time_s": 12, "jobs": jobs}, open(spec_path, "w"))
        subprocess.run(eval_command(spec_path, out_path, 2), check=True, stdout=subprocess.DEVNULL)
        counts = win_counts(out_path)
        assert set(counts) == {("e21", "e22"), ("e21", "bot_pure_pursuit"), ("e21", "bot_straight")}
        assert all(n == 1 for _, n in counts.values())


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)}/{len(tests)} passed")
