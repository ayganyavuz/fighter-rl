"""Exp 29: the team rollback rules and controller, the new team rewards and telemetry, switching red teams, the PFSP draw and
gate of the team runs, the team score and the four stage configs.

    python -m tasks.dogfight_sf_scratch.test_exp29_team
"""
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from tasks.dogfight_sf_scratch import pool_weights
from tasks.dogfight_sf_scratch.team_dogfight import TeamDogfightEnv
from tasks.dogfight_sf_scratch.team_pfsp_gate import TeamPfspGate, split_kinds, team_jobs, win_counts
from tasks.dogfight_sf_scratch.team_rollback_eval import c1_score, group_of
from tasks.dogfight_sf_scratch.team_rollback_policy import TeamRollbackEngine, TeamRollbackParams
from tasks.dogfight_sf_scratch.team_rollback_runner import TeamRollbackController
from tasks.dogfight_sf_scratch.test_exp28_team import _Areas, _steps

CONFIG_DIR = Path(__file__).parent / "configs"


def _engine(team_top=(42, 43, 44), v1_top=(70, 71, 72)):
    e = TeamRollbackEngine(TeamRollbackParams())
    e.init_references(team_top[0], v1_top[0])
    e.team_good, e.v1_good = list(team_top), list(v1_top)
    e.start_stage(1)
    return e


def test_the_report_example():
    """TEAM_CHANGES_EXP28.md section 9.8, decision by decision."""
    e = _engine()
    expect = [(1, 46, 69, "continue", 44.333, 71.0), (2, 45, 71, "continue", 45.0, 71.333), (3, 47, 66, "rollback", None, None),
              (3, 45, 72, "continue", 45.333, 71.667), (4, 52, 66, "rollback", None, None), (4, 51, 67, "continue", 47.333, 71.667),
              (5, 47, 72, "rollback", None, None), (5, 48, 68, "rollback", None, None), (5, 46, 73, "rollback", None, None),
              (5, 47, 70, "stage_end", None, None)]
    deltas = []
    for step, team, v1, kind, t_ref, v_ref in expect:
        d = e.on_eval(step, team, v1)
        assert d.kind == kind, (step, team, v1, d.kind, d.reason)
        if kind == "rollback":
            deltas.append(d.delta)
            assert d.from_step == step - 1
        if t_ref is not None:
            assert abs(e.team_reference() - t_ref) < 1e-3 and abs(e.v1_reference() - v_ref) < 1e-3, (step, e.team_reference(),
                                                                                                    e.v1_reference())
    assert deltas == [0.0, 0.0, 0.0, 0.2, 0.4]  # 3 and 4 got past their first retry; at 5 the raises go up
    assert (e.best.step, e.best.team) == (4, 51)


def test_the_first_slice_is_never_skipped():
    e = _engine()
    scores = [(40, 72), (41, 74), (46, 60), (42, 73)]  # all below the team reference 43, one fails the 1v1 floor too
    decisions = [e.on_eval(1, t, v) for t, v in scores]
    assert [d.kind for d in decisions] == ["rollback", "rollback", "rollback", "forced"]
    assert [d.from_step for d in decisions[:3]] == [0, 0, 0]  # back to the stage's start
    # none passes rule 1; among those passing rule 2 (v1 >= 71 - 0) the highest team: attempt 3 (42 / 73)
    assert decisions[-1].from_attempt == 3 and decisions[-1].from_step == 1
    assert e.best is None and e.team_good == [42, 43, 44]  # a forced slice joins nothing
    d = e.on_eval(2, 44, 72)  # the next slice goes back to the normal rules, rolling back to the forced point
    assert d.kind == "continue" and e.target == (d.attempt, 2)


def test_the_output_is_the_last_accepted_slice():
    """Exp 29 T2 on: the stage's output is its last accepted slice, not the highest team score (the luckiest measurement)."""
    e = _engine()
    assert e.output() is None
    assert e.on_eval(1, 60, 72).kind == "continue"
    d = e.on_eval(2, 50, 72)
    assert d.kind == "continue", d.reason
    assert (e.best.step, e.output().step, e.output().team) == (1, 2, 50)
    e.on_eval(3, 40, 72)  # rejected: the output stays
    assert e.output().step == 2


def test_the_1v1_rule_and_its_cap():
    e = _engine()
    assert e.v1_floor(43) == 71.0 and e.v1_floor(46) == 68.0 and e.v1_floor(60) == 66.0 and e.v1_floor(40) == 71.0


def test_references_carry_over_and_the_state_round_trips():
    e = _engine()
    e.on_eval(1, 50, 72)
    e.start_stage(2)
    assert e.best is None and e.target == (None, 0) and 50 in e.team_good
    again = TeamRollbackEngine.from_dict(json.loads(json.dumps(e.to_dict())))
    assert again.to_dict() == e.to_dict()


def test_the_controller_over_two_stages():
    tmp = tempfile.mkdtemp()
    try:
        runs = [os.path.join(tmp, f"t{k}") for k in (1, 2)]
        calls = []
        scores = iter([(40, 70),  # T0
                       (42, 70), (40, 70), (43, 70), (44, 70),  # stage 0: slice 2 rolled back once
                       (46, 71), (40, 71), (40, 71), (40, 71), (40, 71)])  # stage 1: slice 2 stuck -> stage_end

        def train_fn(stage, step, attempt, seed, resume, init_from):
            calls.append(("train", stage, step, attempt, resume))
            d = os.path.join(runs[stage], "rollback", "store", f"a{attempt:02d}_s{step:03d}")
            os.makedirs(d, exist_ok=True)
            Path(d, "snapshot.pt").write_bytes(b"x")

        import tasks.dogfight_sf_scratch.team_rollback_runner as runner
        save = runner.store.save_slice
        runner.store.save_slice = lambda run_dir, attempt, step: step * 5_000_000
        try:
            ctl = TeamRollbackController(
                os.path.join(tmp, "cur"), runs, TeamRollbackParams(slices=3), train_fn,
                eval_fn=lambda stage, spec, path, tag: (*next(scores), {}),
                restore_fn=lambda stage, a, s, delta: calls.append(("restore", stage, a, s, delta)),
                reset_fn=lambda stage, a, delta: calls.append(("reset", stage, a, delta)),
                finish_fn=lambda stage, engine: calls.append(("finish", stage, engine.output() and engine.output().step)),
                t0_spec="t0:zero", log=lambda m: None)
            assert ctl.run() == 0
        finally:
            runner.store.save_slice = save
        finishes = [c for c in calls if c[0] == "finish"]
        assert finishes == [("finish", 0, 3), ("finish", 1, 1)], finishes
        assert ("restore", 0, 0, 1, 0.0) in calls  # stage 0's slice 2 rolled back to slice 1
        assert [c for c in calls if c[0] == "restore" and c[1] == 1] == [("restore", 1, 0, 1, 0.0), ("restore", 1, 0, 1, 0.2),
                                                                        ("restore", 1, 0, 1, 0.4)]
        assert ctl.state["finished"]
    finally:
        shutil.rmtree(tmp)


def test_outnumbered_kills_and_outnumbering_losses():
    # 1v2, the blue in both reds' cones, the reds harmless: both reds go down at slice 5 while 1v2, x1.5 each
    areas = {("agent_2", "agent_1"): 0.0, ("agent_3", "agent_1"): 0.0}
    for slope, expect in ((0.0, 600.0), (0.5, 900.0)):
        env, comps = _steps(_Areas, 1, 2, 10, areas=areas, outnumbered_kill_slope=slope, outnumbered_kill_max=2.0)
        assert abs(comps[-1]["agent_1"]["victory_reward"] - expect) < 1e-6, (slope, comps[-1]["agent_1"])
    # 3v1, the red only in reach of agent_1, the blues harmless: agent_1 goes down while 3v1, the others pay x3
    areas = {(b, "agent_4"): 0.0 for b in ("agent_1", "agent_2", "agent_3")}
    areas.update({("agent_4", "agent_2"): 0.0, ("agent_4", "agent_3"): 0.0})
    for scale, expect in ((False, -50.0), (True, -150.0)):
        env, comps = _steps(_Areas, 3, 1, 10, areas=areas, outnumbering_loss_scale=scale)
        loss_step = next(c for c in comps if c["agent_1"]["defeat_penalty"] < 0)
        assert abs(loss_step["agent_2"]["team_reward"] - expect) < 1e-6, (scale, loss_step["agent_2"])


def test_no_time_penalty_while_outnumbered():
    for free, zero in ((False, False), (True, True)):
        env, comps = _steps(TeamDogfightEnv, 1, 3, 1, outnumbered_time_free=free)
        assert (comps[0]["agent_1"]["time_penalty"] == 0.0) is zero
    env, comps = _steps(TeamDogfightEnv, 3, 1, 1, outnumbered_time_free=True)
    assert comps[0]["agent_1"]["time_penalty"] < 0.0  # outnumbering: as before


def test_the_breakdown_adds_up():
    env, comps = _steps(TeamDogfightEnv, 3, 3, 300, reward_breakdown=True, danger_others=0.25, proximity_others=0.25)
    for c in comps:
        for a, r in c.items():
            assert abs(r["danger_worst"] + r["danger_others"] - r["danger_penalty"]) < 1e-9
            assert abs(r["proximity_enemy"] + r["proximity_friend"] - r["proximity_penalty"]) < 1e-9


def test_switching_redraws_the_red_team():
    env, _ = _steps(TeamDogfightEnv, 2, 2, 0, switch_prob=1.0, switch_bot_s=(0.5, 0.5), switch_other_s=(0.5, 0.5),
                    red_mix={"anchors": 0.5, "bots": 0.5}, scripted_behaviors=["straight", "pure_pursuit"],
                    scripted_weights=None)
    np.random.seed(2)
    keys, switches = set(), 0
    for _ in range(4):
        env.reset()
        hold = np.array([0.0, 0.0, 0.5, 0.0], dtype=np.float32)
        for _ in range(60):
            if not env.agents:
                break
            env.step({a: hold for a in env.agents})
            keys.add(env._red_key())
        switches += env.team_stats["red_switches"]
    assert switches >= 4 and len(keys) >= 2, (switches, keys)
    env, _ = _steps(TeamDogfightEnv, 2, 2, 0)
    for _ in range(3):
        env.reset()
        assert env._red_switch_t is None  # off by default: no draw for it


def test_the_league_follows_the_pool_weights():
    tmp = tempfile.mkdtemp()
    try:
        own = [os.path.join(tmp, f"snap_{i:012d}.pt") for i in range(3)]
        path = os.path.join(tmp, "pool_weights.json")
        pool_weights.write_weights(path, {"snap_000000000000.pt": 0.1, "snap_000000000001.pt": 0.1, "snap_000000000002.pt": 0.8})
        env = TeamDogfightEnv.__new__(TeamDogfightEnv)
        env._pool_weights_path, env.red_history_pools = path, []
        np.random.seed(0)
        c = Counter(os.path.basename(env._sample_league_path(own)) for _ in range(5000))
        assert abs(c["snap_000000000002.pt"] / 5000 - 0.8) < 0.03, c
    finally:
        shutil.rmtree(tmp)


def test_the_team_gate_jobs_strength_and_base():
    assert split_kinds(10, {"formation": 0.4, "pairs": 0.3, "energy": 0.2, "pincer": 0.1}, "3v3") == \
        {"formation": 4, "pairs": 3, "energy": 2, "pincer": 1}
    assert "pincer" not in split_kinds(10, {"formation": 0.4, "pincer": 0.6}, "1v1")
    tmp = tempfile.mkdtemp()
    try:
        pool = os.path.join(tmp, "opponent_pool")
        os.makedirs(pool)
        params = {"strength_anchors": ["a/x.pt", "a/y.pt"], "strength_scenarios": ["2v2", "3v3"], "strength_episodes": 5,
                  "scenarios": ["2v2", "1v2"], "episodes": 10, "base_policy": "c1s1.pt"}
        written = []

        def run(cmd, **kw):  # the first round: the T0 base, the seed's strength, the learner start against it
            spec = json.load(open(cmd[cmd.index("--spec") + 1], encoding="utf-8"))
            out = cmd[cmd.index("--out") + 1]
            with open(out, "w", encoding="utf-8") as f:
                for j in spec["jobs"]:
                    win = {"t0_base": 0.4}.get(j["target"], 0.6)
                    f.write(json.dumps({"target": j["target"], "opponent": j["opponent"], "scenario": j["scenario"],
                                        "kind": j["kind"], "n": j["episodes"], "counts": {"win": round(win * j["episodes"])},
                                        "sums": {}}) + "\n")
            written.append(spec)

            class R:
                returncode = 0
            return R()

        gate = TeamPfspGate(tmp, "cfg", pool, os.path.join(tmp, "pool_weights.json"), 2, params=params,
                            ic_mix={"formation": 1.0}, init_path="init.pt", run=run, log=lambda m: None)
        gate.check(["init.pt"], exempt=["init.pt"])
        jobs = written[0]["jobs"]
        assert {j["target_spec"] for j in jobs if j["target"] == "t0_base"} == {"c1s1.pt:zero"}
        assert {j["target_spec"] for j in jobs if j["target"] == "snap_000000000000.pt"} == {os.path.join(pool, "snap_000000000000.pt")}
        assert {j["red_spec"] for j in jobs if j["target"] == "learner_start"} == {os.path.join(pool, "snap_000000000000.pt") + ":team"}
        assert sum(j["episodes"] for j in jobs if j["target"] == "learner_start") >= 10
        assert abs(gate.base - 0.4) < 1e-9 and abs(gate.members["snap_000000000000.pt"]["bot"] - 0.6) < 1e-9
        assert abs(gate._strength_weight(0.6) - 0.2) < 1e-9 and gate._strength_weight(0.3) == 0.02
        assert json.load(open(os.path.join(tmp, "pfsp_base.json")))["base"] == gate.base
        lines = [{"target": "s", "opponent": "m", "n": 5, "counts": {"win": 2}}, {"target": "s", "opponent": "m", "n": 5,
                                                                                    "counts": {"win": 3}}]
        assert win_counts(lines) == {("s", "m"): (5, 10)}
        assert len(team_jobs("s", "p", "m", "q:team", ["2v2", "1v2"], 5, {"formation": 0.6, "pairs": 0.4})) == 4
    finally:
        shutil.rmtree(tmp)


def test_the_team_score():
    def line(sc, n, win, timeout, lost):
        return {"scenario": sc, "n": n, "counts": {"win": win, "timeout": timeout}, "sums": {"blue_lost": lost}}
    lines = [line("3v1", 10, 10, 0, 10),  # 100 - 0 - 100 * 10 / 30 = 66.7
             line("2v2", 10, 6, 1, 9), line("3v3", 10, 5, 0, 12),  # 50 and 50 -> even 50
             line("1v3", 10, 1, 1, 9)]  # 0
    score, detail = c1_score(lines)
    assert abs(detail["scenarios"]["3v1"] - 200 / 3) < 1e-9 and detail["groups"]["even"] == 50.0
    assert abs(score - (200 / 3 + 50 + 0) / 3) < 1e-9
    assert c1_score(lines, outnumbering_loss=False)[1]["scenarios"]["3v1"] == 100.0
    assert [group_of(s) for s in ("3v2", "2v2", "2v3")] == ["outnumbering", "even", "outnumbered"]


def test_the_pool_history_leaves_out_the_start_policy():
    from tasks.dogfight_sf_scratch.train import copy_pool_history
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        files = {"exp_t1": {"snap_000000000000.pt": b"t0", "snap_000005000000.pt": b"a", "snap_000010000000.pt": b"out1"},
                 "exp_t2": {"snap_000000000000.pt": b"out1", "snap_000005000000.pt": b"b", "snap_legacy_x.pt": b"a",
                            "snap_000010000000.pt": b"out2"}}
        for stage, snaps in files.items():
            (root / stage / "opponent_pool").mkdir(parents=True)
            for name, data in snaps.items():
                (root / stage / "opponent_pool" / name).write_bytes(data)
        dirs = [str(root / s / "opponent_pool") for s in files]
        start = root / "rollback_best.pt"  # the T3 start: T2's output, a copy of one of T2's snapshots
        start.write_bytes(b"out2")
        names = lambda paths: sorted(os.path.basename(p) for p in paths)
        assert names(copy_pool_history(dirs, str(root / "h1"), skip=str(start))) == [
            "exp_t1_snap_000005000000.pt", "exp_t1_snap_000010000000.pt", "exp_t2_snap_000005000000.pt"]
        start.write_bytes(b"out1")  # T2 accepted nothing: the T3 start is T1's output, in T1's pool
        assert names(copy_pool_history(dirs, str(root / "h2"), skip=str(start))) == [
            "exp_t1_snap_000005000000.pt", "exp_t2_snap_000005000000.pt", "exp_t2_snap_000010000000.pt"]
        assert len(copy_pool_history(dirs, str(root / "h3"))) == 4  # no skip: every snapshot, as before


def test_the_stage_configs():
    from tasks.dogfight_sf_scratch import experiment_config
    exists = Path.exists
    Path.exists = lambda self: True if self.suffix == ".pt" else exists(self)  # the checkpoints live on the cluster
    try:
        for k in range(1, 5):
            cfg = experiment_config.load_experiment_config(f"exp29_team_t{k}")
            old = yaml.safe_load((CONFIG_DIR / f"exp28_team_t{k}.yaml").read_text(encoding="utf-8")) \
                if (CONFIG_DIR / f"exp28_team_t{k}.yaml").exists() else None
            t = cfg.team
            assert cfg.lr == 0.00015 and cfg.total_timesteps == 25_000_000 and cfg.reward_weights["out_of_bounds_penalty"] == 2.0
            assert t["danger_others"] == 0.25 and t["switch_prob"] == 0.4 and t["outnumbered_time_free"] is True
            assert t["outnumbering_loss_scale"] is True and (t["outnumbered_kill_slope"], t["outnumbered_kill_max"]) == (0.5, 2.0)
            assert "red_history" not in t and t.get("pool_history", []) == [
                f"tasks/dogfight_sf_scratch/train_dir/exp29_team_t{i}/opponent_pool" for i in range(1, k)]
            assert t["zero_team_inputs"] is (k == 1)
            assert cfg.init_from_checkpoint.endswith("c1s1_stage1_4_pfsp_switch_rollback_t0/final_policy.pt" if k == 1 else
                                                     f"exp29_team_t{k - 1}/rollback_best.pt")
            training = set(t["red_team_anchor_paths"]) | set(t["red_single_anchor_paths"])
            r = cfg.team_rollback
            evaluation = {v.split(":")[0] for v in r["c1"]["reds"].values()} | set(r["c2"]["holdouts"].values())
            assert not training & evaluation, training & evaluation  # nobody is both trained against and judged by
            assert cfg.pfsp["strength_anchors"] == t["red_team_anchor_paths"]
            if old is not None:
                assert t["scenarios"] == old["team"]["scenarios"] and t["ic_mix"] == old["team"]["ic_mix"]
    finally:
        Path.exists = exists


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
