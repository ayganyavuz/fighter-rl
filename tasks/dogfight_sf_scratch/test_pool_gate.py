"""Pool gate (pool_gate.py, Exp 23.1) without Sample Factory. Plain asserts:

    python -m tasks.dogfight_sf_scratch.test_pool_gate
"""
import json
import os
import tempfile
from types import SimpleNamespace

from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.pool_gate import IC_EPISODES, PoolGate, expected_episodes, gate_spec, win_counts

N = expected_episodes()  # 8 variants x 100 starts
T = "tasks/dogfight_sf_scratch/eval_pool/targets"


def _write_results(cmd, rates):
    """What `eval_han run` would write for the spec of `cmd`: every episode a win or a timeout, by the label's rate."""
    spec = json.load(open(cmd[cmd.index("--spec") + 1], encoding="utf-8"))
    out = cmd[cmd.index("--out") + 1]
    with open(out, "w", encoding="utf-8") as f:
        for label in spec["targets"]:
            wins = round(rates[label] * N)
            eps = [["victory" if i < wins else "truncation", 100, 0, 0, 0, 0, [], 0, 0, 0] for i in range(N)]
            f.write(json.dumps({"target": label, "variant": "all", "ic": "mixed", "eps": eps}) + "\n")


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


def _gate(tmp, rates, code=0, busy=1, min_win=0.60):
    launched = []

    def launch(cmd, stdout=None, stderr=None):
        launched.append(cmd)
        if code == 0:
            _write_results(cmd, rates)
        return FakeProc(busy, code)

    def run(cmd, stdout=None):
        launched.append(cmd)
        if code == 0:
            _write_results(cmd, rates)
        return SimpleNamespace(returncode=code)

    logs = []
    return PoolGate(tmp, "exp23_1_stage5_e22_gate", min_win, 4, launch=launch, run=run, log=logs.append), launched, logs


def _stage(gate, steps):
    label = f"snap_{steps:012d}"
    staged = os.path.join(gate.staging_dir, label + ".pt")
    pool = os.path.join(gate.run_dir, "opponent_pool", label + ".pt")
    os.makedirs(os.path.dirname(pool), exist_ok=True)
    open(staged, "wb").write(b"x")
    return label, staged, pool


def test_spec_is_the_training_rules_clean_env():
    spec = gate_spec("cfg", {"a": "a.pt"})
    assert spec["engagement_rules"] == "v2" and spec["collision_radius_ft"] == 50.0
    assert not {"noise_levels", "opp_lock_deg", "episode_time_s", "snapshot_s"} & set(spec)  # lock on, 180 s, no noise
    assert len(spec["variants"]) == 8 and sum(spec["ic_episodes"].values()) == 100 and N == 800
    assert spec["ic_episodes"] == IC_EPISODES


def test_snapshot_passes_or_is_rejected_by_the_threshold():
    with tempfile.TemporaryDirectory() as tmp:
        gate, launched, _ = _gate(tmp, {"snap_000005000000": 0.60, "snap_000010000000": 0.599})
        for steps in (5_000_000, 10_000_000):
            gate.submit(*_stage(gate, steps))
        assert len(launched) == 1 and len(gate.queue) == 1  # one evaluation at a time
        assert gate.poll() == []  # still running
        assert gate.poll() == [("snap_000005000000", True)]  # exactly 60% passes
        assert os.path.exists(os.path.join(tmp, "opponent_pool", "snap_000005000000.pt"))
        assert len(launched) == 2  # the queued one started
        gate.poll()
        assert gate.poll() == [("snap_000010000000", False)]
        assert os.path.exists(os.path.join(tmp, "pool_rejected", "snap_000010000000.pt"))
        assert not os.path.exists(os.path.join(tmp, "opponent_pool", "snap_000010000000.pt"))
        assert not os.listdir(gate.staging_dir)
        rec = [json.loads(line) for line in open(os.path.join(tmp, "pool_gate.jsonl"))]
        assert [(r["label"], r["admitted"]) for r in rec] == [("snap_000005000000", True), ("snap_000010000000", False)]


def test_a_broken_evaluation_admits_the_snapshot():
    with tempfile.TemporaryDirectory() as tmp:
        gate, _, logs = _gate(tmp, {}, code=1)
        label, staged, pool = _stage(gate, 5_000_000)
        gate.submit(label, staged, pool)
        gate.poll()
        assert gate.poll() == [(label, True)] and os.path.exists(pool)  # fail-open: the pool behaves as before the gate
        assert any("failed" in m for m in logs)
        assert json.loads(open(os.path.join(tmp, "pool_gate.jsonl")).readline())["win"] is None


def test_incomplete_results_admit():
    with tempfile.TemporaryDirectory() as tmp:
        gate, _, _ = _gate(tmp, {})
        out = os.path.join(tmp, "x.jsonl")
        open(out, "w").write(json.dumps({"target": "a", "variant": "v", "ic": "i", "eps": [["victory"]] * 10}) + "\n")
        assert win_counts(out) == {"a": (10, 10)}
        assert gate._decide("a", out)[:2] == (None, True)


def test_seed_check_rejects_weak_seeds_and_exempts_the_init():
    with tempfile.TemporaryDirectory() as tmp:
        gate, launched, _ = _gate(tmp, {"strong": 0.75, "mid": 0.55, "weak": 0.40, "init_weak": 0.30})
        gate.seed_min_win = 0.50  # the seeds' own bar (the snapshots' stays 0.60)
        assert gate.min_win == 0.60
        res = gate.check(["p/strong.pt", "p/mid.pt", "p/weak.pt", "p/init_weak.pt"], workers=64, exempt=["p/init_weak.pt"])
        assert res["p/strong.pt"] == (0.75, True) and res["p/weak.pt"] == (0.40, False)
        assert res["p/mid.pt"] == (0.55, True)  # between the two bars: a seed passes, a snapshot would not
        assert res["p/init_weak.pt"] == (0.30, True)  # scored, always admitted
        assert launched[0][launched[0].index("--workers") + 1] == "64" and len(launched) == 1  # one evaluation for all
        recs = [json.loads(line) for line in open(os.path.join(tmp, "pool_gate.jsonl"))]
        assert all(r["kind"] == "seed" for r in recs) and [r["exempt"] for r in recs] == [False, False, False, True]
        assert all(r["min_win"] == 0.50 for r in recs)


def test_finish_decides_the_running_one_and_admits_the_queue():
    with tempfile.TemporaryDirectory() as tmp:
        gate, _, _ = _gate(tmp, {"snap_000005000000": 0.2}, busy=5)
        a, b = _stage(gate, 5_000_000), _stage(gate, 10_000_000)
        gate.submit(*a)
        gate.submit(*b)
        gate.finish()
        assert os.path.exists(os.path.join(tmp, "pool_rejected", "snap_000005000000.pt"))  # decided: 20% < 60%
        assert os.path.exists(b[2]) and gate.queue == []  # training over: admitted unevaluated


def test_config():
    cfg = load_experiment_config("exp23_1_stage5_e22_gate")
    assert cfg.pool_gate == {"min_win": 0.60, "seed_min_win": 0.50} and cfg.league and cfg.noise is not None
    assert cfg.reward_weights["truncation_penalty"] == 1.0  # Exp 23.1 also prices timeouts (-100)
    assert load_experiment_config("exp23_stage5_e22").reward_weights.get("truncation_penalty", 0.0) == 0.0  # Exp 23 unchanged
    assert load_experiment_config("exp23_1_stage5_e22_gate", eval_only=True).pool_gate is None
    base = load_experiment_config("exp23_stage5_e22")
    for bad in ({"min_win": 0.6, "foo": 1}, {"min_win": 0.0}, {"min_win": 1.5}, {}, {"min_win": 0.6, "seed_min_win": 0.0}):
        try:
            type(cfg)(**{**cfg.__dict__, "pool_gate": bad})
        except ValueError:
            continue
        raise AssertionError(f"accepted pool_gate {bad}")
    assert base.pool_gate is None  # the other configs are unchanged


def test_real_evaluation_end_to_end():
    """The real eval_han subprocess on one policy: wiring of the command, the spec and the parsing (8 episodes)."""
    with tempfile.TemporaryDirectory() as tmp:
        gate = PoolGate(tmp, "exp23_1_stage5_e22_gate", 0.0, 4, ic_episodes={"random": 1}, log=lambda m: None)
        res = gate.check([f"{T}/e22_100M.pt"], workers=4)
        rate, admitted = res[f"{T}/e22_100M.pt"]
        assert rate is not None and 0.0 <= rate <= 1.0 and admitted, res
        assert win_counts(os.path.join(gate.work_dir, "seeds.jsonl"))["e22_100M"][1] == 8


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)}/{len(tests)} passed")
