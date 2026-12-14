"""Exp 30: the team rollback with two start sets (each set against its own references), 10 attempts per slice, every slice
forced instead of stage_end, the three stage configs.

    python -m tasks.dogfight_sf_scratch.test_exp30_team
"""
import json
import os
import shutil
import tempfile
from pathlib import Path

import yaml

from tasks.dogfight_sf_scratch import rollback_eval
from tasks.dogfight_sf_scratch.team_rollback_policy import TeamRollbackEngine, TeamRollbackParams
from tasks.dogfight_sf_scratch.team_rollback_runner import TeamRollbackController

CONFIG_DIR = Path(__file__).parent / "configs"
DELTAS = (0.0, 0.0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.3)


def _engine(a=(50, 40), b=(40, 30)):
    """T0 at (team, 1v1) a on set A and b on set B: set B systematically 10 points harder."""
    e = TeamRollbackEngine(TeamRollbackParams(max_rollbacks=9, deltas=DELTAS, two_sets=True))
    e.init_references(*a, *b)
    e.start_stage(0)
    return e


def test_each_set_against_its_own_references():
    e = _engine()
    assert e.passes_a(52, 40) and not e.passes_a(49, 40)
    d = e.on_eval(1, 52, 40, 42, 30)  # B 10 points lower than A, as T0: still a pass on B's own scale
    assert d.kind == "continue", d.reason
    assert e.team_good == [50, 52] and e.team_good_b == [40, 42] and e.v1_good_b == [30, 30]
    assert e.team_reference("a") == 51 and e.team_reference("b") == 41
    s = e.output()
    assert (s.team, s.v1, s.team_b, s.v1_b) == (52, 40, 42, 30)


def test_a_pass_and_b_fail_is_a_rollback():
    e = _engine()
    d = e.on_eval(1, 55, 40, 39, 30)  # lucky on A, below T0 on B
    assert d.kind == "rollback" and d.reason.startswith("team below its reference on set B"), d.reason
    assert e.team_good == [50] and e.team_good_b == [40] and e.accepted == []  # nothing joins a reference
    d = e.on_eval(1, 55, 40, 45, 20)  # the 1v1 fails on B (floor 30 - min(5, 45 - 40) = 25)
    assert d.kind == "rollback" and "1v1 below its floor on set B" in d.reason, d.reason


def test_b_goes_with_exactly_the_a_passes():
    e = _engine()
    for args in ((1, 49, 40, 45, 30), (1, 55, 40)):  # B for an A failure / no B for an A pass
        try:
            e.on_eval(*args)
        except ValueError:
            continue
        raise AssertionError(args)
    one = TeamRollbackEngine(TeamRollbackParams())
    one.init_references(50, 40)
    try:
        one.on_eval(1, 55, 40, 45, 30)
    except ValueError:
        pass
    else:
        raise AssertionError("B scores without two_sets")


def test_ten_attempts_then_forced_or_stage_end():
    e = _engine()
    decisions = [e.on_eval(1, 45, 40) for _ in range(10)]  # every attempt fails on A
    assert [d.kind for d in decisions] == ["rollback"] * 9 + ["forced"]
    assert tuple(d.delta for d in decisions[:9]) == DELTAS
    assert [d.seed for d in decisions[:9]] == list(range(1, 10))
    assert e.on_eval(2, 52, 40, 42, 30).kind == "continue"
    decisions = [e.on_eval(3, 45, 40) for _ in range(10)]
    assert [d.kind for d in decisions] == ["rollback"] * 9 + ["stage_end"]
    assert all(d.from_step == 2 for d in decisions[:9])


def test_every_slice_forced_and_the_output_stays_the_last_accepted():
    e = TeamRollbackEngine(TeamRollbackParams(max_rollbacks=9, deltas=DELTAS, two_sets=True, forced_every_slice=True))
    e.init_references(50, 40, 40, 30)
    e.start_stage(0)
    assert e.on_eval(1, 52, 40, 42, 30).kind == "continue"
    decisions = [e.on_eval(2, 45, 40) for _ in range(10)]  # slice 2 stuck: forced, not stage_end
    assert [d.kind for d in decisions] == ["rollback"] * 9 + ["forced"]
    assert all(d.from_step == 1 for d in decisions[:9]) and decisions[-1].from_step == 2
    assert "slice 2" in decisions[-1].reason and e.target == (decisions[-1].from_attempt, 2)
    assert e.on_eval(3, 46, 40).kind == "rollback" and e.on_eval(3, 46, 40).from_step == 2  # back to the forced point
    for _ in range(8):
        e.on_eval(3, 46, 40)
    assert e.on_eval(4, 53, 40, 43, 30).kind == "continue"  # slice 4 after the forced slices 2 and 3
    decisions = [e.on_eval(5, 45, 40) for _ in range(10)]
    assert decisions[-1].kind == "stage_done" and "last slice (forced)" in decisions[-1].reason
    assert (e.output().step, e.output().team) == (4, 53)  # a forced slice is never the output
    assert e.team_good == [50, 52, 53] and e.team_good_b == [40, 42, 43]


def test_the_state_round_trips_and_exp29_states_load():
    e = _engine()
    e.on_eval(1, 52, 40, 42, 30)
    again = TeamRollbackEngine.from_dict(json.loads(json.dumps(e.to_dict())))
    assert again.to_dict() == e.to_dict() and again.p.two_sets
    old = TeamRollbackEngine(TeamRollbackParams())
    old.init_references(41.4, 39.1)
    d = old.to_dict()
    for k in ("team_good_b", "v1_good_b"):
        d.pop(k)
    d["params"].pop("two_sets")
    d["params"].pop("forced_every_slice")
    loaded = TeamRollbackEngine.from_dict(d)  # an Exp 29 state.json
    assert not loaded.p.two_sets and loaded.team_good_b == [] and loaded.team_reference() == 41.4


def test_the_controller_measures_set_b_only_after_an_a_pass():
    tmp = tempfile.mkdtemp()
    try:
        runs = [os.path.join(tmp, "t1")]
        calls = []
        scores_a = iter([(50, 40),  # T0
                         (49, 40),  # slice 1, attempt 0: fails on A, no B
                         (52, 40),  # attempt 1: passes on A ...
                         (53, 40),  # attempt 2: passes on A
                         (54, 40)])  # slice 2
        scores_b = iter([(40, 30),  # T0
                         (39, 30),  # attempt 1 ... fails on B: rollback
                         (41, 30),  # attempt 2: passes on B
                         (42, 30)])  # slice 2

        def eval_fn(stage, spec, path, tag, which="a"):
            calls.append((which, tag))
            return (*next(scores_a if which == "a" else scores_b), {})

        def train_fn(stage, step, attempt, seed, resume, init_from):
            d = os.path.join(runs[stage], "rollback", "store", f"a{attempt:02d}_s{step:03d}")
            os.makedirs(d, exist_ok=True)
            Path(d, "snapshot.pt").write_bytes(b"x")

        import tasks.dogfight_sf_scratch.team_rollback_runner as runner
        save = runner.store.save_slice
        runner.store.save_slice = lambda run_dir, attempt, step: step * 5_000_000
        try:
            ctl = TeamRollbackController(
                os.path.join(tmp, "cur"), runs, TeamRollbackParams(slices=2, max_rollbacks=9, deltas=DELTAS, two_sets=True),
                train_fn, eval_fn, restore_fn=lambda *a: None, reset_fn=lambda *a: None,
                finish_fn=lambda stage, engine: calls.append(("finish", engine.output().attempt, engine.output().step)),
                t0_spec="t0:zero", log=lambda m: None)
            assert ctl.run() == 0
        finally:
            runner.store.save_slice = save
        assert calls == [("a", "t0"), ("b", "t0_b"),
                         ("a", "s0_a00_s01"),
                         ("a", "s0_a01_s01"), ("b", "s0_a01_s01_b"),
                         ("a", "s0_a02_s01"), ("b", "s0_a02_s01_b"),
                         ("a", "s0_a02_s02"), ("b", "s0_a02_s02_b"),
                         ("finish", 2, 2)], calls
        log = [json.loads(line) for line in open(os.path.join(tmp, "cur", "log.jsonl"), encoding="utf-8")]
        assert log[0]["team_b"] == 40 and "details_b" in log[0]
        evals = [r for r in log if r["kind"] == "eval"]
        assert [r["decision"] for r in evals] == ["rollback", "rollback", "continue", "stage_done"]
        assert "details_b" not in evals[0] and evals[1]["info"]["team_b"] == 39
        assert ctl.engine.team_good_b == [40, 41, 42] and ctl.engine.team_good == [50, 53, 54]
    finally:
        shutil.rmtree(tmp)


def test_the_1v1_evaluation_takes_a_seed():
    cmd = rollback_eval.eval_command("cfg", "p.pt", "s.pt", "o.json", 10, 4)
    assert cmd[cmd.index("--seed") + 1] == str(rollback_eval.EVAL_SEED)
    cmd = rollback_eval.eval_command("cfg", "p.pt", "s.pt", "o.json", 10, 4, seed=123)
    assert cmd[cmd.index("--seed") + 1] == "123"


def test_the_stage_configs():
    from tasks.dogfight_sf_scratch import experiment_config
    exists = Path.exists
    Path.exists = lambda self: True if self.suffix == ".pt" else exists(self)  # the checkpoints live on the cluster
    try:
        assert not (CONFIG_DIR / "exp30_team_t4.yaml").exists()  # no T4 (section 10)
        for k in range(1, 4):
            cfg = experiment_config.load_experiment_config(f"exp30_team_t{k}")
            old = experiment_config.load_experiment_config(f"exp29_team_t{k}")
            t, r = cfg.team, cfg.team_rollback
            assert r["max_rollbacks"] == 9 and tuple(r["deltas"]) == DELTAS and r["top_k"] == 3
            assert r["forced_every_slice"] is True and old.team_rollback.get("forced_every_slice") is None
            assert (r["c1"]["seed"], r["c2"]["seed"]) == (20261213, rollback_eval.EVAL_SEED)  # set A: Exp 29's
            seeds_b = (r["c1"]["seed_b"], r["c2"]["seed_b"])
            assert len(set(seeds_b) | {20261213, 20261017, 20261026, 20261214}) == 6  # B: new, never the final evaluation's
            assert set(r["c1"]["reds"]) == {"E25T4", "E28T2b", "E28T1@30M", "X29T1", "X29T2", "X29T3"}
            assert set(r["c2"]["holdouts"]) == {"c1s1", "E24.4b-final", "E24.7-final", "E28T2b", "X29T3"}
            training = set(t["red_team_anchor_paths"]) | set(t["red_single_anchor_paths"]) | set(cfg.pfsp["strength_anchors"])
            evaluation = {v.split(":")[0] for v in r["c1"]["reds"].values()} | set(r["c2"]["holdouts"].values())
            assert not training & evaluation, training & evaluation
            assert cfg.init_from_checkpoint == (old.init_from_checkpoint if k == 1 else
                                                f"tasks/dogfight_sf_scratch/train_dir/exp30_team_t{k - 1}/rollback_best.pt")
            assert t.get("pool_history", []) == [f"tasks/dogfight_sf_scratch/train_dir/exp30_team_t{i}/opponent_pool"
                                                 for i in range(1, k)]
            # everything else as Exp 29: scenario ratios, rewards, league, PFSP, switching, learning rate
            same_team = {key: v for key, v in t.items() if key != "pool_history"}
            assert same_team == {key: v for key, v in old.team.items() if key != "pool_history"}
            assert cfg.reward_weights == old.reward_weights and cfg.lr == old.lr and cfg.pfsp == old.pfsp
            assert cfg.total_timesteps == old.total_timesteps and cfg.league_snapshot_freq == old.league_snapshot_freq
            raw = yaml.safe_load((CONFIG_DIR / f"exp30_team_t{k}.yaml").read_text(encoding="utf-8"))
            assert raw["name"] == f"exp30_team_t{k}"
    finally:
        Path.exists = exists


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
