"""Pool gate (pool_gate.py, Exp 23.1) without Sample Factory. Plain asserts:

    python -m tasks.dogfight_sf_scratch.test_pool_gate
"""
import json
import os
import shutil
import tempfile
from collections import Counter
from types import SimpleNamespace

from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch import pool_weights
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


def _gate(tmp, rates, code=0, busy=1, min_win=0.60, weighting=None):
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
    return (PoolGate(tmp, "exp23_1_stage5_e22_gate", min_win, 4, launch=launch, run=run, log=logs.append, weighting=weighting,
                     weights_file=os.path.join(tmp, "pool_weights.json") if weighting else None), launched, logs)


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


def test_weights_follow_the_scores():
    assert abs(pool_weights.weight_of(0.78) - 0.28) < 1e-9 and abs(pool_weights.weight_of(0.61) - 0.11) < 1e-9
    assert abs(pool_weights.weight_of(0.52) - 0.02) < 1e-9 and pool_weights.weight_of(0.30) == 0.02  # the floor: rarely, not never
    with tempfile.TemporaryDirectory() as tmp:
        gate, _, logs = _gate(tmp, {"strong": 0.78, "mid": 0.55, "snap_000005000000": 0.70, "snap_000010000000": 0.40, "init": 0.746},
                              weighting={"base": 0.5, "floor": 0.02})
        gate.seed_min_win = 0.50
        gate.check(["p/strong.pt", "p/mid.pt", "p/init.pt"], exempt=["p/init.pt"])
        w = json.load(open(gate.weights_file))
        assert set(w) == {"snap_legacy_strong.pt", "snap_legacy_mid.pt", "snap_000000000000.pt"}  # the pool file names
        assert abs(w["snap_legacy_strong.pt"] - 0.28) < 1e-9 and abs(w["snap_legacy_mid.pt"] - 0.05) < 1e-9
        for steps in (5_000_000, 10_000_000):
            gate.submit(*_stage(gate, steps))
        for _ in range(6):
            gate.poll()
        w = json.load(open(gate.weights_file))
        assert abs(w["snap_000005000000.pt"] - 0.20) < 1e-9  # 70% admitted: weight 0.2
        assert "snap_000010000000.pt" not in w  # 40% < 60%: rejected, never in the pool, no weight
        assert any("effective pool size" in m for m in logs)
    with tempfile.TemporaryDirectory() as tmp:  # weighting off: no file, the old behaviour
        gate, _, _ = _gate(tmp, {"a": 0.7})
        gate.check(["p/a.pt"])
        assert not os.path.exists(os.path.join(tmp, "pool_weights.json"))


def test_sampling_follows_the_weights():
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        paths = [os.path.join(tmp, n) for n in ("snap_a.pt", "snap_b.pt", "snap_c.pt")]
        wf = os.path.join(tmp, "pool_weights.json")
        assert pool_weights.probabilities(paths, {}) is None  # no weights: uniform
        np.random.seed(0)
        assert {pool_weights.choose(paths, wf) for _ in range(30)} <= set(paths)  # missing file: uniform, no crash
        pool_weights.write_weights(wf, {"snap_a.pt": 0.28, "snap_b.pt": 0.11})  # c has no weight: the median of the others
        p = pool_weights.probabilities(paths, pool_weights.read_weights(wf))
        assert abs(p[2] - (0.195 / (0.28 + 0.11 + 0.195))) < 1e-9
        np.random.seed(1)
        n = Counter(os.path.basename(pool_weights.choose(paths, wf)) for _ in range(6000))
        assert abs(n["snap_a.pt"] / 6000 - p[0]) < 0.03 and n["snap_a.pt"] > 1.8 * n["snap_b.pt"], n
        pool_weights.write_weights(wf, {"snap_a.pt": 0.0, "snap_b.pt": 1.0, "snap_c.pt": 0.0})  # the file changes: re-read
        assert {os.path.basename(pool_weights.choose(paths, wf)) for _ in range(20)} == {"snap_b.pt"}
        assert abs(pool_weights.effective_size([0.25] * 4) - 4.0) < 1e-9 and pool_weights.effective_size([1.0, 0.0]) == 1.0


def test_env_draws_the_opponent_with_the_weights():
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv

    cfg = load_experiment_config("exp23_2_stage5_e22_weighted")
    with tempfile.TemporaryDirectory() as tmp:
        pool = os.path.join(tmp, "run", "opponent_pool")
        os.makedirs(pool)
        for name in ("snap_000000000000.pt", "snap_000005000000.pt"):
            shutil.copy(f"{T}/e21_s14.pt", os.path.join(pool, name))
        wf = pool_weights.weights_path(pool)
        assert wf == os.path.join(tmp, "run", "pool_weights.json")
        pool_weights.write_weights(wf, {"snap_000000000000.pt": 0.01, "snap_000005000000.pt": 0.99})
        kw = dict(render_mode="none", info_mode="episode", reward_weights=cfg.reward_weights, league_pool_dir=pool, symmetric_wez=True,
                  temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version, use_rudder=cfg.use_rudder)
        env = SelfPlayDogfightEnv(pool_weights_path=wf, **kw)
        n = Counter(os.path.basename(env._pick_opponent(env._list_opponent_paths())) for _ in range(400))
        assert n["snap_000005000000.pt"] > 380, n  # the 99%-weight opponent
        env.close()
        plain = SelfPlayDogfightEnv(**kw)  # no weights path: uniform
        n = Counter(os.path.basename(plain._pick_opponent(plain._list_opponent_paths())) for _ in range(400))
        assert 120 < n["snap_000005000000.pt"] < 280, n
        plain.close()


def test_config():
    cfg = load_experiment_config("exp23_1_stage5_e22_gate")
    assert cfg.pool_gate == {"min_win": 0.60, "seed_min_win": 0.50} and cfg.league and cfg.noise is not None
    assert cfg.reward_weights["truncation_penalty"] == 1.0  # Exp 23.1 also prices timeouts (-100)
    assert load_experiment_config("exp23_stage5_e22").reward_weights.get("truncation_penalty", 0.0) == 0.0  # Exp 23 unchanged
    assert load_experiment_config("exp23_1_stage5_e22_gate", eval_only=True).pool_gate is None
    w = load_experiment_config("exp23_2_stage5_e22_weighted")  # Exp 23.2: weighting + the attacking bots
    assert w.pool_gate["weighting"] == {"base": 0.5, "floor": 0.02}
    assert w.pool_gate["min_win"] == 0.0 and w.pool_gate["seed_min_win"] == 0.0  # nobody rejected: the score only weights
    assert w.bot_wez and "pure_pursuit" in w.scripted_behaviors and w.scripted_weights == [1, 1, 1, 1, 1, 1, 6, 6]
    assert w.noise["scripted_prob"] == 0.20 and w.reward_weights["truncation_penalty"] == 1.0
    import torch  # a seed whose first layer is not the learner's observation width crashes the env workers
    from tasks.dogfight_sf_scratch.observation import obs_dim
    want = obs_dim(w.temporal_stack_lags, w.obs_version)
    for path in [w.init_from_checkpoint, *w.league_extra_seeds]:
        sd = torch.load(path, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        width = next(v.shape[1] for k, v in sd.items() if k.endswith("policy_net.0.weight"))
        assert width == want, f"{path}: observation width {width}, the learner's is {want}"
    try:
        type(w)(**{**w.__dict__, "pool_gate": {"min_win": 0.6, "weighting": {"floor": 0.0}}})
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a zero floor")
    base = load_experiment_config("exp23_stage5_e22")
    for bad in ({"min_win": 0.6, "foo": 1}, {"min_win": -0.1}, {"min_win": 1.5}, {}, {"min_win": 0.6, "seed_min_win": -0.1}):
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
