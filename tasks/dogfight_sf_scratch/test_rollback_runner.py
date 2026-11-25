"""The step store, the evaluation score and the controller loop of the sliced rollback training (rollback_store.py,
rollback_eval.py, rollback_runner.py, Exp 24.8). Plain asserts, no Sample Factory (training and evaluation are faked):

    python -m tasks.dogfight_sf_scratch.test_rollback_runner
"""
import glob
import json
import os
import tempfile

import torch

from tasks.dogfight_sf_scratch import rollback_eval, rollback_store as store
from tasks.dogfight_sf_scratch.rollback_policy import RollbackParams
from tasks.dogfight_sf_scratch.rollback_runner import EXIT_RESUBMIT, RollbackController

LOG_STD0 = [-1.0, -1.2, -0.5, -0.4]
STEP_ENV = 5_242_880


def _near(a, b):
    return len(a) == len(b) and all(abs(x - y) < 1e-6 for x, y in zip(a, b))


# ---------------------------------------------------------------------- log_std
def test_the_log_std_raise_is_capped_per_dimension_and_never_lowers():
    got = store.capped_raise([-1.21, -1.43, -0.7, -0.49, -0.39], 0.4)
    assert _near(got, [-0.81, -1.03, -0.6, -0.49, -0.39]), got  # raised / raised / stops at the cap / already wider: untouched
    assert store.capped_raise([-1.0, -0.2], 0.0) == [-1.0, -0.2]
    assert store.capped_raise([-1.0], 0.2, cap=-0.9) == [-0.9]


def test_raise_log_std_rewrites_only_the_log_std_of_a_checkpoint():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "checkpoint_000000001_100.pth")
        w = torch.randn(3, 3)
        torch.save({"model": {"net.log_std": torch.tensor(LOG_STD0), "net.w": w}, "env_steps": 100, "opt": {"a": 1}}, path)
        assert store.raise_log_std(path, 0.0) is None
        old, new = store.raise_log_std(path, 0.2)
        ck = torch.load(path, weights_only=False)
        assert _near(old, LOG_STD0) and _near(new, [-0.8, -1.0, -0.5, -0.4]) and _near(ck["model"]["net.log_std"].tolist(), new)
        assert torch.equal(ck["model"]["net.w"], w) and ck["env_steps"] == 100 and ck["opt"] == {"a": 1}
        assert not os.path.exists(path + ".tmp")


# ---------------------------------------------------------------------- the score
def _cell(opponent, ic, victory, truncation, defeat=0):
    return {"opponent_label": opponent, "ic": ic, "counts": {"victory": victory, "truncation": truncation, "defeat": defeat}}


def _bot_cells(opponent, win, timeout):
    """four start sets of a bot: (random, neutral, offensive) win / timeout as given, the defensive one a different rate"""
    return [_cell(opponent, ic, win, timeout, 100 - win - timeout) for ic in ("random", "neutral", "offensive")]


def test_the_score_is_the_weighted_mean_of_win_minus_timeout_over_the_groups():
    cells = [_cell("S1.2-start", "random", 90, 5, 5), _cell("S1.2-start", "neutral", 80, 10, 10),   # equal: 85 win, 7.5 T
             _cell("S1.2-start", "defensive", 20, 40, 40),                                          # defensive: 20 / 40
             _cell("S1.2-start", "offensive", 100, 0),                                              # in no group
             _cell("E22@100", "random", 0, 100, 0)]                                                 # never counted
    cells += _bot_cells("bot_pure_pursuit", 90, 10) + [_cell("bot_pure_pursuit", "defensive", 60, 30, 10)]
    cells += _bot_cells("bot_lead_pursuit", 80, 20) + [_cell("bot_lead_pursuit", "defensive", 50, 40, 10)]
    score, rates = rollback_eval.rollback_score(cells)
    assert abs(rates["S12_equal"]["win"] - 85.0) < 1e-9 and abs(rates["S12_equal"]["timeout"] - 7.5) < 1e-9
    assert rates["S12_equal"]["n"] == 200 and rates["S12_defensive"]["n"] == 100 and rates["pure_equal"]["n"] == 300
    assert set(rates) == {"S12_equal", "S12_defensive", "pure_equal", "pure_defensive", "lead_equal", "lead_defensive"}
    dw = rollback_eval.DEFENSIVE_WEIGHT
    assert dw == 1.5
    parts = [(1, 85 - 7.5), (dw, 20 - 40), (1, 90 - 10), (dw, 60 - 30), (1, 80 - 20), (dw, 50 - 40)]  # weight 1 equal, dw defensive
    assert abs(score - sum(w * v for w, v in parts) / sum(w for w, _ in parts)) < 1e-9
    try:
        rollback_eval.rollback_score(cells[:3])
    except ValueError:
        pass
    else:
        raise AssertionError("a missing group must not give a score")


def test_the_held_out_opponents_add_an_equal_and_a_defensive_group_each():
    groups = rollback_eval.build_groups(["H1", "H2"], defensive_weight=3.0)
    assert [g for g in groups if g.startswith("H:")] == ["H:H1_equal", "H:H1_defensive", "H:H2_equal", "H:H2_defensive"]
    assert groups["H:H1_equal"] == ("H1", ("random", "neutral"), 1.0) and groups["H:H2_defensive"] == ("H2", ("defensive",), 3.0)
    assert groups["pure_equal"][1] == ("random", "neutral", "offensive") and groups["lead_defensive"][2] == 3.0
    cells = [_cell("S1.2-start", ic, 50, 10, 40) for ic in ("random", "neutral", "defensive")]
    cells += [_cell(b, ic, 90, 10) for b in ("bot_pure_pursuit", "bot_lead_pursuit") for ic in ("random", "neutral", "offensive", "defensive")]
    cells += [_cell(h, ic, w, t, 100 - w - t) for h, w, t in (("H1", 70, 20), ("H2", 50, 10)) for ic in ("random", "neutral", "defensive")]
    cells += [_cell("H1", "offensive", 100, 0)]  # never played in a real run, and in no group
    score, rates = rollback_eval.rollback_score(cells, groups)
    assert rates["H:H1_equal"]["n"] == 200 and abs(rates["H:H1_equal"]["win"] - 70.0) < 1e-9 and rates["H:H2_defensive"]["weight"] == 3.0
    total_w = 5 * (1 + 3)  # S12, pure, lead, H1, H2: an equal group (1) and a defensive group (3) each
    val = lambda g: rates[g]["win"] - rates[g]["timeout"]
    expect = sum(rates[g]["weight"] * val(g) for g in rates) / total_w
    assert abs(score - expect) < 1e-9
    try:
        rollback_eval.rollback_score(cells[:-6], groups)  # the held-out opponents were not evaluated: no score
    except ValueError:
        pass
    else:
        raise AssertionError("a missing held-out opponent must not give a score")


def test_the_eval_command_is_the_x3_protocol_without_the_offensive_start_policy_cell():
    cmd = rollback_eval.eval_command("cfg", "snap.pt", "start.pt", "out.json", 100, 64)
    joined = " ".join(cmd)
    for part in ("--episodes 100", "--procs 64", "--seed 20261017", "--paired", "--collision-radius-ft 50", "--no-self",
                 "--only-bots pure_pursuit lead_pursuit", "--skip-cell S1.2-start:offensive", "S1.2-start=start.pt",
                 "policy=snap.pt"):
        assert part in joined, part
    assert "E22" not in joined and joined.count("--skip-cell") == 1


def test_the_eval_command_with_held_out_opponents_plays_them_without_the_offensive_starts():
    cmd = rollback_eval.eval_command("cfg", "snap.pt", "start.pt", "out.json", 150, 100, {"A@1M": "a.pt", "B@2M": "b.pt"})
    joined = " ".join(cmd)
    assert "--opponents S1.2-start=start.pt A@1M=a.pt B@2M=b.pt --only-bots" in joined and "--episodes 150" in joined
    skips = [cmd[i + 1] for i, c in enumerate(cmd) if c == "--skip-cell"]
    assert skips == ["S1.2-start:offensive", "A@1M:offensive", "B@2M:offensive"], skips


# ---------------------------------------------------------------------- the store
def _fake_slice(run_dir, attempt, step, log_std=None):
    """What a finished slice leaves in the run dir (a stand-in for Sample Factory and the PFSP gate)."""
    env = step * STEP_ENV
    ckpt_dir, pool, staging = store.checkpoint_dir(run_dir), store.pool_dir(run_dir), store.staging_dir(run_dir)
    for d in (ckpt_dir, pool, staging):
        os.makedirs(d, exist_ok=True)
    prev = store.latest_checkpoint(ckpt_dir)
    if log_std is None:
        log_std = torch.load(prev, weights_only=False)["model"]["net.log_std"].tolist() if prev else LOG_STD0
    for old in glob.glob(os.path.join(ckpt_dir, "*.pth")):
        os.remove(old)
    torch.save({"model": {"net.log_std": torch.tensor(log_std)}, "env_steps": env},
               os.path.join(ckpt_dir, f"checkpoint_{step:09d}_{env}.pth"))
    for staged in glob.glob(os.path.join(staging, "snap_*.pt")):  # the gate admits the last slice's snapshot
        os.replace(staged, os.path.join(pool, os.path.basename(staged)))
    if not os.path.exists(os.path.join(pool, "snap_000000000000.pt")):
        open(os.path.join(pool, "snap_000000000000.pt"), "w").write("anchor")
    with open(os.path.join(staging, f"snap_{env:012d}.pt"), "w") as f:
        f.write(f"{attempt}-{step}")
    members = {os.path.basename(p): {"bot": 0.9, "p": 0.5} for p in glob.glob(os.path.join(pool, "snap_*.pt"))}
    with open(store.state_path(run_dir), "w") as f:
        json.dump(members, f)


def _listing(run_dir):
    return {k: sorted(os.path.basename(p) for p in glob.glob(os.path.join(run_dir, k, "*"))) for k in
            ("checkpoint_p0", "opponent_pool", "pool_staging")}


def test_save_and_restore_bring_back_the_run_state_and_raise_the_log_std_on_a_copy():
    with tempfile.TemporaryDirectory() as run_dir:
        _fake_slice(run_dir, 0, 1)
        _fake_slice(run_dir, 0, 2)
        env = store.save_slice(run_dir, 0, 2)
        assert env == 2 * STEP_ENV
        meta = json.load(open(os.path.join(store.store_path(run_dir, 0, 2), "meta.json")))
        assert meta["env_steps"] == env and store.snapshot_path(run_dir, 0, 2).endswith("snapshot.pt")
        assert open(store.snapshot_path(run_dir, 0, 2)).read() == "0-2"
        saved = _listing(run_dir)
        state_json = open(store.state_path(run_dir)).read()
        _fake_slice(run_dir, 1, 3)  # the run moves on: another checkpoint, a staged snapshot, a bigger pool
        _fake_slice(run_dir, 1, 4)
        assert _listing(run_dir) != saved
        result = store.restore(run_dir, 0, 2, delta=0.2)
        assert _listing(run_dir) == saved and open(store.state_path(run_dir)).read() == state_json
        assert result["env_steps"] == env and _near(result["log_std"][1], [-0.8, -1.0, -0.5, -0.4])
        ck = store.latest_checkpoint(store.checkpoint_dir(run_dir))
        assert _near(torch.load(ck, weights_only=False)["model"]["net.log_std"].tolist(), [-0.8, -1.0, -0.5, -0.4])
        stored = glob.glob(os.path.join(store.store_path(run_dir, 0, 2), "checkpoint", "*.pth"))[0]
        assert _near(torch.load(stored, weights_only=False)["model"]["net.log_std"].tolist(), LOG_STD0)  # the stored one is untouched
        store.restore(run_dir, 0, 2)  # restoring twice is fine, and without a delta nothing is changed
        ck = store.latest_checkpoint(store.checkpoint_dir(run_dir))
        assert _near(torch.load(ck, weights_only=False)["model"]["net.log_std"].tolist(), LOG_STD0)
        try:
            store.restore(run_dir, 9, 9)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("restored a state that was never stored")


# ---------------------------------------------------------------------- the controller
SCORES = {  # (attempt, step) -> score; the stuck-at-6-and-7 story of the design, threshold 5 (reference 74 after step 5)
    **{(0, s): v for s, v in zip(range(1, 8), (70, 72, 74, 73, 75, 60, 58))},
    (1, 6): 68, (1, 7): 66, (2, 6): 55, (2, 7): 50, (3, 6): 62, (3, 7): 57, (4, 7): 70, (4, 8): 71,
}


class _World:
    """Fake training and evaluation, recording what the controller asked for."""

    def __init__(self, run_dir, crash=None):
        self.run_dir, self.crash = run_dir, dict(crash or {})
        self.calls, self.seen, self.evals = [], {}, 0
        if not os.path.isdir(store.pool_dir(run_dir)):  # a fresh run dir: the pool with the anchor, a step-0 checkpoint
            _fake_slice(run_dir, 0, 0)
            for p in glob.glob(os.path.join(store.staging_dir(run_dir), "*")):
                os.remove(p)

    def train(self, step, attempt, seed, resume):
        self._maybe_crash("train")
        ck = store.latest_checkpoint(store.checkpoint_dir(self.run_dir))
        self.seen[(attempt, step)] = torch.load(ck, weights_only=False)["model"]["net.log_std"].tolist()
        self.calls.append((step, attempt, seed, resume))
        _fake_slice(self.run_dir, attempt, step)

    def evaluate(self, snapshot, step, attempt):
        self._maybe_crash("eval")
        assert open(snapshot).read() == f"{attempt}-{step}"
        return float(SCORES[(attempt, step)]), {"pure": {"win": 90.0, "timeout": 5.0}}

    def _maybe_crash(self, what):
        key = what + "_n"
        self.__dict__[key] = self.__dict__.get(key, 0) + 1
        if self.crash.get(what) == self.__dict__[key]:
            raise RuntimeError(f"simulated crash in {what} #{self.__dict__[key]}")


def _params(**kw):
    return RollbackParams(**{"threshold": 5, "end_step": 8, "max_total_slices": 50, "base_seed": 50, **kw})


def _log(run_dir):
    with open(os.path.join(run_dir, "rollback", "log.jsonl")) as f:
        return [json.loads(line) for line in f]


def _run(run_dir, crash=None, **kw):
    world = _World(run_dir, crash)
    controller = RollbackController(run_dir, _params(), world.train, world.evaluate, log=lambda m: None, **kw)
    return world, controller.run()


EXPECTED_KINDS = (["continue"] * 6 + ["rollback"]  # attempt 0, steps 1-7
                  + ["continue", "rollback", "continue", "rollback", "continue", "forced"]  # attempts 1, 2, 3 at steps 6, 7
                  + ["continue", "stop"])  # attempt 4, steps 7, 8


def test_the_controller_runs_the_design_scenario_end_to_end():
    with tempfile.TemporaryDirectory() as run_dir:
        world, code = _run(run_dir)
        assert code == 0
        ev = [r for r in _log(run_dir) if r["kind"] == "eval"]
        assert [r["decision"] for r in ev] == EXPECTED_KINDS, [r["decision"] for r in ev]
        assert [(c[0], c[1], c[2]) for c in world.calls] == (
            [(s, 0, 50) for s in range(1, 8)] + [(6, 1, 51), (7, 1, 51), (6, 2, 52), (7, 2, 52), (6, 3, 53), (7, 3, 53),
                                                 (7, 4, 54), (8, 4, 54)])
        assert [c[3] for c in world.calls] == [False] + [True] * (len(world.calls) - 1)  # only the very first slice is a fresh start
        # the rollbacks restore step 5 of attempt 0: log_std +0 / +0.2 / +0.4 (capped at -0.6, -0.5 and -0.4 stay)
        assert _near(world.seen[(1, 6)], LOG_STD0) and _near(world.seen[(2, 6)], [-0.8, -1.0, -0.5, -0.4])
        assert _near(world.seen[(3, 6)], [-0.6, -0.8, -0.5, -0.4])
        # the forced continuation starts from attempt 1 at step 6 (68 beat 60, 55, 62), no raise
        assert _near(world.seen[(4, 7)], LOG_STD0)
        restores = [r for r in _log(run_dir) if r["kind"] == "restore"]
        assert [(r["decision"], r["from_attempt"], r["from_step"], r["new_attempt"], r["seed"]) for r in restores] == [
            ("rollback", 0, 5, 1, 51), ("rollback", 0, 5, 2, 52), ("rollback", 0, 5, 3, 53), ("forced", 1, 6, 4, 54)]
        # the pool of the forced start has the snapshots up to step 5 of attempt 0 and the staged one of attempt 1, step 6
        summary = json.load(open(os.path.join(run_dir, "rollback_summary.json")))
        assert summary["best"]["score"] == 75.0 and summary["best"]["step"] == 5 and summary["best"]["attempt"] == 0
        assert open(os.path.join(run_dir, "rollback_best.pt")).read() == "0-5"
        assert [(p["attempt"], p["step"]) for p in summary["path"]][-3:] == [(1, 6), (4, 7), (4, 8)]


def test_a_killed_controller_continues_where_it_stopped_and_ends_as_a_clean_run():
    with tempfile.TemporaryDirectory() as clean_dir, tempfile.TemporaryDirectory() as run_dir:
        clean_world, _ = _run(clean_dir)
        kinds = [r["decision"] for r in _log(clean_dir) if r["kind"] == "eval"]
        resumed_calls, killed = [], 0
        for crash in ({"eval": 6}, {"train": 5}, {"eval": 2}, None):  # three kills at different places, then a clean finish
            world = _World(run_dir, crash)
            controller = RollbackController(run_dir, _params(), world.train, world.evaluate, log=lambda m: None)
            try:
                assert controller.run() == 0
            except RuntimeError:
                killed += 1
            resumed_calls += world.calls
        assert killed == 3
        # no slice is trained twice because of a kill after it was trained, none is skipped
        assert resumed_calls == clean_world.calls, (resumed_calls, clean_world.calls)
        assert [r["decision"] for r in _log(run_dir) if r["kind"] == "eval"] == kinds
        assert os.path.exists(os.path.join(run_dir, "rollback_summary.json"))
        state = json.load(open(os.path.join(run_dir, "rollback", "state.json")))
        assert state["finished"] and state["pending"] is None
        assert resumed_calls[-1] == clean_world.calls[-1]


def test_the_controller_leaves_with_the_resubmit_code_when_the_next_slice_does_not_fit():
    with tempfile.TemporaryDirectory() as run_dir:
        world, code = _run(run_dir, budget_s=0.0)
        assert code == EXIT_RESUBMIT and len(world.calls) == 1
        world2, code2 = _run(run_dir)  # started again: continues with slice 2, not slice 1
        assert code2 == 0 and world2.calls[0][0] == 2


def test_every_slice_and_attempt_gets_its_own_environment_seed():
    from tasks.dogfight_sf_scratch.rollback_runner import slice_seed

    seeds = {(a, s): slice_seed(100 + a, s) for a in range(60) for s in range(1, 61)}
    assert len(set(seeds.values())) == len(seeds)  # no two (attempt, slice) share a seed
    assert slice_seed(100, 1) == 200 and slice_seed(101, 1) == 201 and slice_seed(100, 2) == 300
    assert max(seeds.values()) * 100003 < 2**32  # the longest possible run (60 slices, 60 attempts) fits
    assert slice_seed(0, 1) != slice_seed(0, 2)  # the same attempt seed, a different slice: a different stream
    try:
        slice_seed(100_000, 20)  # 102,000 * 100003 does not fit numpy's seed range
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a seed that overflows numpy's range")


def test_exp24_8_is_exp24_7_plus_the_rollback_block():
    import yaml

    from tasks.dogfight_sf_scratch.experiment_config import ROLLBACK_DEFAULTS
    from tasks.dogfight_sf_scratch.rollback_runner import make_params

    cfg_dir = os.path.join(os.path.dirname(__file__), "configs")
    load = lambda n: yaml.safe_load(open(os.path.join(cfg_dir, n + ".yaml"), encoding="utf-8"))
    a, b = load("exp24_7_stage1_4_anchored"), load("exp24_8_stage1_4_rollback")
    assert set(b) - set(a) == {"rollback"} and set(a) <= set(b)
    assert {k for k in a if a[k] != b[k]} == {"name", "notes"}
    assert set(b["rollback"]) <= set(ROLLBACK_DEFAULTS)
    params = make_params({**ROLLBACK_DEFAULTS, **b["rollback"]}, b["league_snapshot_freq"], b["total_timesteps"], 0)
    assert (params.end_step, params.max_total_slices, params.threshold, params.deltas) == (20, 60, 5.0, (0.0, 0.2, 0.4))


def test_exp24_8_3_is_exp24_8_with_threshold_2_150_episodes_and_the_held_out_opponents():
    import yaml

    from tasks.dogfight_sf_scratch.experiment_config import ROLLBACK_DEFAULTS, load_experiment_config
    from tasks.dogfight_sf_scratch.rollback_runner import make_params

    cfg_dir = os.path.join(os.path.dirname(__file__), "configs")
    load = lambda n: yaml.safe_load(open(os.path.join(cfg_dir, n + ".yaml"), encoding="utf-8"))
    a, b = load("exp24_8_stage1_4_rollback"), load("exp24_8_3_stage1_4_rollback_holdout")
    assert set(a) == set(b) and {k for k in a if a[k] != b[k]} == {"name", "notes", "rollback"}
    assert {k for k in b["rollback"] if a["rollback"].get(k) != b["rollback"][k]} == {
        "threshold", "eval_episodes", "defensive_weight", "holdouts"}
    r = {**ROLLBACK_DEFAULTS, **b["rollback"]}
    params = make_params(r, b["league_snapshot_freq"], b["total_timesteps"], 0)
    assert (params.threshold, params.end_step, params.max_total_slices) == (2.0, 20, 60)
    assert r["eval_episodes"] == 150 and r["defensive_weight"] == 1.5 and set(r["holdouts"]) == {"S6@65M", "E24.7@85M"}
    with tempfile.TemporaryDirectory() as d:  # the warm-start checkpoint of the real config is not on every machine
        ckpt = os.path.join(d, "final_policy.pt")
        open(ckpt, "wb").close()

        def load_with(rollback):
            path = os.path.join(d, "cfg.yaml")
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump({**b, "init_from_checkpoint": ckpt, "rollback": rollback}, f)
            return load_experiment_config(path)

        assert load_with(b["rollback"]).rollback["holdouts"] == b["rollback"]["holdouts"]  # validates the rollback block
        for bad in ({"holdouts": {"a:b": "x.pt"}}, {"holdouts": ["x.pt"]}, {"defensive_weight": 0}):
            try:
                load_with({**b["rollback"], **bad})
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)}/{len(tests)} passed")
