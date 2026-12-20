"""Exp 33: noise in the team env (plans, sensors, controls, wind), the noisy team evaluation, the rollback rules over clean and
noisy scores, the KL anchor and the config. No Sample Factory needed (the learner is a stand-in).

    python -m tasks.dogfight_sf_scratch.test_exp33_noise
"""
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tasks.dogfight_sf_scratch import anchor_kl, experiment_config, rollback_eval, team_pfsp_eval
from tasks.dogfight_sf_scratch.noise_config import NoiseConfig, noise_presets, sample_team_plan, team_plan_from_override
from tasks.dogfight_sf_scratch.observation import read_state, relative_ned
from tasks.dogfight_sf_scratch.policy_net import load_policy
from tasks.dogfight_sf_scratch.sensors import TeamSensorModel
from tasks.dogfight_sf_scratch.team_dogfight import TeamDogfightEnv
from tasks.dogfight_sf_scratch.team_rollback_eval import combine
from tasks.dogfight_sf_scratch.team_rollback_policy import TeamRollbackEngine, TeamRollbackParams
from tasks.dogfight_sf_scratch.team_rollback_runner import TeamRollbackController
from tasks.dogfight_sf_scratch.test_exp28_team import _steps

T = "tasks/dogfight_sf_scratch/eval_pool/targets"
TEAM_POLICY = f"{T}/e25_t3_final.pt"
PRESET = "eval_train_b05"
HOLD = np.array([0.0, 0.0, 0.5, 0.0], dtype=np.float32)


def _override(**kw):
    return {**noise_presets()[PRESET], **kw}


def _cfg(name):
    exists = Path.exists
    Path.exists = lambda self: True if self.suffix == ".pt" else exists(self)  # the checkpoints live on the cluster
    try:
        return experiment_config.load_experiment_config(name)
    finally:
        Path.exists = exists


# ---------------------------------------------------------------------- plans
def test_the_team_plans():
    cfg = NoiseConfig.from_dict(_cfg("exp33_team_t3_noise").noise)
    blue, red = ["agent_1", "agent_2"], ["agent_3", "agent_4", "agent_5"]
    np.random.seed(0)
    plans = [sample_team_plan(cfg, 50_000_000, blue, red) for _ in range(4000)]
    modes = Counter(p.mode for p in plans)
    for mode, share in zip(("clean", "learner_noisy", "both_noisy"), cfg.team_mode_probs):
        assert abs(modes[mode] / 4000 - share) < 0.03, modes
    for p in plans:
        assert set(p.agents) == {"clean": set(), "learner_noisy": set(blue), "both_noisy": set(blue + red)}[p.mode]
        assert len({id(p.agents[a]) for a in blue if a in p.agents}) <= 1  # one level per team
        if p.mode == "clean":
            assert p.severity == 0 and p.wind_kts == 0.0
    noisy = [p for p in plans if p.mode != "clean"]
    assert max(p.agent("agent_1").sensor_eps for p in noisy) <= 0.1 and max(p.agent("agent_1").sensor_beta for p in noisy) <= 0.05
    assert {p.agent("agent_1").delay for p in noisy} == {0, 1, 2} and {p.severity for p in noisy} == {0, 1, 2, 3, 4}
    start = [sample_team_plan(cfg, 0, blue, red) for _ in range(200)]
    assert not any(n.noisy for p in start for n in p.agents.values()) and all(p.severity == 0 for p in start)


def test_the_override_covers_the_blue_team_only():
    plan = team_plan_from_override(_override(), ["agent_1", "agent_2"], ["agent_3"])  # agent_2 is a blue here
    assert set(plan.agents) == {"agent_1", "agent_2"} and plan.agent("agent_2").sensor_beta == 0.05 and plan.severity == 4


# ---------------------------------------------------------------------- sensors
def _measured_env(nb=2, nr=2, **over):
    env, _ = _steps(TeamDogfightEnv, nb, nr, 0, noise_override=_override(), **over)
    return env


def test_every_aircraft_has_its_own_lasting_error():
    env = _measured_env(2, 3)
    own = read_state(env.fdms["agent_1"])
    others = {a: read_state(env.fdms[a]) for a in ("agent_2", "agent_3", "agent_4")}
    np.random.seed(1)
    m = TeamSensorModel(history=5)
    assert m.apply(own, others)[1] is others and len(m.history) == 0  # inactive: identity
    m.reset(0.0, 0.1, 0)  # bias only: constant over the episode
    a, b = m.apply(own, others), m.apply(own, {"agent_3": others["agent_3"]})
    c = m.apply(own, others)  # agent_2 was out of sight for a step
    for k in others:
        assert np.allclose(relative_ned(a[0], a[1][k]), relative_ned(c[0], c[1][k]))
    assert np.allclose(relative_ned(a[0], a[1]["agent_3"]), relative_ned(b[0], b[1]["agent_3"]))
    ratio = {k: np.linalg.norm(relative_ned(a[0], a[1][k])) / np.linalg.norm(relative_ned(own, others[k])) for k in others}
    assert len({round(r, 9) for r in ratio.values()}) == 3 and all(0.9 < r < 1.1 for r in ratio.values()), ratio
    assert all(a[0][k] == own[k] for k in ("elev", "ail", "rud", "thr")) and a[0]["alt"] != own["alt"]
    assert len(m.history) == 3


def test_the_delay_reports_old_states():
    m = TeamSensorModel(history=5)
    m.reset(0.0, 0.0, 2)
    env, _ = _steps(TeamDogfightEnv, 2, 2, 0)
    seen = []
    for _ in range(5):
        own, others = read_state(env.fdms["agent_1"]), {"agent_3": read_state(env.fdms["agent_3"])}
        seen.append((own, others))
        mo, mt = m.apply(own, others)
        old = seen[max(0, len(seen) - 3)]
        assert mo["alt"] == old[0]["alt"] and abs(mt["agent_3"]["alt"] - old[1]["agent_3"]["alt"]) < 1e-6
        env.step({a: HOLD for a in env.agents})


def test_a_new_target_rebuilds_from_the_measurements():
    env = _measured_env(1, 2)
    for _ in range(8):
        env.step({a: HOLD for a in env.agents})
    got = []
    builder = env._obs_builders["agent_1"]
    builder.retarget = lambda past: got.append(list(past))
    new = next(r for r in env.red if r != env._targets["agent_1"])
    env._on_target_change("agent_1", new)
    hist = list(env._sensor_models["agent_1"].history)
    assert len(got[0]) == len(hist) == 9  # the reset and 8 steps
    assert all(g[0] is h[0] and g[1] is h[1][new] for g, h in zip(got[0], hist))
    true = [s for s in env._state_hist]
    assert got[0][-1][0]["alt"] != true[-1]["agent_1"]["alt"]


def test_noise_reaches_the_observation_and_not_the_rules():
    """Same start, sensor noise only, fixed actions: the observations differ, the flight and the rewards do not."""
    quiet = {"agent_1": {"sensor_eps": 0.1, "sensor_beta": 0.05, "delay": 2}}
    runs = []
    for override in (None, quiet):
        env, _ = _steps(TeamDogfightEnv, 2, 2, 0, red_mix={"bots": 1.0}, scripted_behaviors=["straight"],
                        scripted_weights=None, target_mix=(1.0, 0.0, 0.0), **({} if override is None else {"noise_override": override}))
        env._retarget_at = {a: 1e9 for a in env.sim_agents}
        trace = []
        for _ in range(40):
            obs, rew, *_ = env.step({a: HOLD for a in env.agents})
            trace.append((obs["agent_1"].copy(), rew["agent_1"], env.fdms["agent_1"]["position/h-sl-ft"]))
        runs.append(trace)
    assert all(a[1] == b[1] and a[2] == b[2] for a, b in zip(*runs))
    assert all(not np.array_equal(a[0], b[0]) for a, b in zip(*runs))


def test_control_noise_moves_both_teams():
    ctrl = {"ctrl_bias": 0.05, "ctrl_noise": 0.05}
    env, _ = _steps(TeamDogfightEnv, 2, 1, 0, noise_override={"agent_1": ctrl, "agent_2": ctrl}, red_mix={"anchors": 1.0})
    calls = Counter()
    perturb = env._perturb_action
    env._perturb_action = lambda a, x: calls.update([a]) or perturb(a, x)
    env.step({a: HOLD for a in env.agents})
    assert calls == {"agent_1": 1, "agent_2": 1, "agent_3": 1}
    assert all(env._ctrl_models[a].active for a in env.sim_agents)


def test_noisy_training_episodes_run():
    """Ramp position from the progress file, every red kind, switching, several sizes; finite observations throughout."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "noise_progress.txt")
        Path(path).write_text("50000000")
        noise = _cfg("exp33_team_t3_noise").noise
        policy, modes, switches = load_policy(TEAM_POLICY), Counter(), 0
        for nb, nr in ((1, 2), (3, 3), (3, 1)):
            env, _ = _steps(TeamDogfightEnv, nb, nr, 0, noise_cfg=noise, noise_progress_path=path, info_mode="episode",
                            switch_prob=1.0, switch_bot_s=(1.0, 2.0), switch_other_s=(1.0, 2.0),
                            red_team_anchor_paths=[TEAM_POLICY], red_mix={"anchors": 0.5, "bots": 0.5}, scripted_weights=None,
                            scripted_behaviors=["straight", "pure_pursuit"], retarget_s=(0.5, 1.0))
            for _ in range(6):
                obs, _ = env.reset()
                modes[env._noise_plan.mode] += 1
                summary = None
                for _ in range(120):
                    if not env.agents:
                        break
                    obs, rew, _, _, infos = env.step({a: policy.predict(obs[a], deterministic=True)[0] for a in env.agents})
                    assert all(np.isfinite(o).all() and np.abs(o).max() <= 1.0 for o in obs.values()) and np.isfinite(list(rew.values())).all()
                    summary = next((i["episode_summary"] for i in infos.values() if "episode_summary" in i), summary)
                switches += env.team_stats["red_switches"]
                assert summary is None or summary["noise_mode"] == env._noise_plan.mode
        assert len(modes) == 3 and switches > 5, (modes, switches)


# ---------------------------------------------------------------------- evaluation
def test_the_noisy_evaluation_meets_the_same_starts():
    from tasks.dogfight_sf_scratch import eval_team
    starts = {}
    make_env = eval_team.make_env
    for noise in (None, PRESET):
        log = starts.setdefault(noise, [])

        def spy(*a):
            env = make_env(*a)
            env.episode_time_s = 2.0
            ics = env._get_initial_conditions
            env._get_initial_conditions = lambda: log.append(ics()) or log[-1]
            return env
        eval_team.make_env = spy
        load = eval_team.load_experiment_config
        eval_team.load_experiment_config = _cfg
        try:
            task = ("exp33_team_t3_noise", TEAM_POLICY, f"{T}/e25_t4_final.pt:team", "2v2", "pairs", 3, 7)
            cell = eval_team.run_cell(task if noise is None else (*task, False, noise))
        finally:
            eval_team.make_env, eval_team.load_experiment_config = make_env, load
        assert cell["n"] == 3 and cell.get("noise") == noise
    assert len(starts[None]) == 3 and starts[None] == starts[PRESET]


def test_the_noise_reaches_both_evaluations():
    spec = {"config": "c", "seed": 1, "jobs": [{"target_spec": "p", "red_spec": "r", "scenario": "2v2", "kind": "pairs", "episodes": 2}]}
    assert team_pfsp_eval.build_tasks(spec)[0][0] == ("c", "p", "r", "2v2", "pairs", 2, 1)
    assert team_pfsp_eval.build_tasks({**spec, "noise": PRESET})[0][0][7:] == (False, PRESET)
    cmd = rollback_eval.eval_command("cfg", "s.pt", "start.pt", "o.json", 10, 2, noise=PRESET)
    assert cmd[cmd.index("--noise-levels") + 1] == PRESET
    assert "--noise-levels" not in rollback_eval.eval_command("cfg", "s.pt", "start.pt", "o.json", 10, 2)


# ---------------------------------------------------------------------- rules
def _parts(tc, tn, vc=45.0, vn=35.0):
    return combine((tc, vc), (tn, vn))


def _engine(**kw):
    e = TeamRollbackEngine(TeamRollbackParams(**{"slices": 10, "forced_every_slice": True, "noisy_drop": 1.0, "clean_drop": 5.0, **kw}))
    e.init_references(*_parts(60, 40))
    e.start_stage(0)
    return e


def test_the_acceptance_rules():
    cases = [((60, 40), "continue", ""), ((61, 39), "continue", ""),  # noisy -1 paid for by clean +1
             ((63, 38.9), "rollback", "noisy team below"), ((59, 40), "rollback", "team below its reference"),
             ((55, 46), "continue", ""), ((54.9, 46), "rollback", "clean team below"),
             ((60, 40, 39, 41), "rollback", "clean 1v1 below"), ((60, 40, 45, 34), "rollback", "1v1 below its floor")]
    for scores, kind, why in cases:
        d = _engine().on_eval(1, *_parts(*scores))
        assert d.kind == kind and why in d.reason, (scores, d.kind, d.reason)
    try:
        _engine().on_eval(1, 60, 40)
        raise AssertionError("parts are needed")
    except ValueError:
        pass


def test_the_team_drop():
    for scores, kind in (((59, 39), "continue"), ((58.8, 39.1), "rollback"), ((59, 39, 44, 34), "rollback")):  # mean 49 / 48.95 / 1v1 39
        d = _engine(team_drop=1.0).on_eval(1, *_parts(*scores))
        assert d.kind == kind and d.info["team_floor"] == 49.0, (scores, d)
    e = _engine(team_drop=1.0)
    for step in range(1, 9):  # always 1 below: the bar settles, it does not slide down with every slice
        mean = e.team_reference() - 1.0
        if e.on_eval(step, *_parts(60, 2 * mean - 60)).kind != "continue":
            break
    assert e.team_reference() > 48.9, e.team_good


def test_every_slice_goes_on_from_its_best_attempt():
    e = _engine()
    assert e.on_eval(1, *_parts(62, 42)).kind == "continue"
    ref = e.team_reference()
    tries = [(58, 41), (50, 49.9), (59, 41), (57, 41)]  # the second has the highest noisy score, but clean fell by 10
    ds = [e.on_eval(2, *_parts(*t)) for t in tries]
    assert [d.kind for d in ds] == ["rollback"] * 3 + ["forced"] and [d.delta for d in ds[:3]] == [0.0, 0.2, 0.4]
    assert all((d.from_attempt, d.from_step) == (0, 1) for d in ds[:3])
    assert (ds[-1].from_attempt, ds[-1].from_step) == (2, 2)  # 59 / 41
    assert e.team_reference() == ref and e.output().step == 1  # a forced slice moves neither the bar nor the output
    ds = [e.on_eval(3, *_parts(*t)) for t in [(40, 41), (48, 41), (30, 41), (20, 41)]]  # nobody passes the guards
    assert all((d.from_attempt, d.from_step) == (2, 2) for d in ds[:3])  # back to the forced point
    assert ds[-1].kind == "forced" and ds[-1].from_attempt == ds[0].attempt  # the second attempt, the highest of all
    again = TeamRollbackEngine.from_dict(json.loads(json.dumps(e.to_dict())))
    assert again.to_dict() == e.to_dict() and again.start_clean == [60.0, 45.0]
    e = _engine(slices=1)
    assert [e.on_eval(1, *_parts(50, 30)).kind for _ in range(4)][-1] == "stage_done" and e.output() is None and e.target[1] == 1


def test_an_exp29_state_still_loads():
    e = TeamRollbackEngine(TeamRollbackParams())
    e.init_references(42, 70)
    d = e.to_dict()
    for k in ("noisy_good", "start_clean"):
        d.pop(k)
    for k in ("forced_every_slice", "noisy_drop", "clean_drop"):
        d["params"].pop(k)
    assert TeamRollbackEngine.from_dict(d).on_eval(1, 43, 70).kind == "continue"


def test_the_controller_passes_the_parts_on_and_resumes():
    import tasks.dogfight_sf_scratch.team_rollback_runner as runner
    tmp = tempfile.mkdtemp()
    save = runner.store.save_slice
    runner.store.save_slice = lambda run_dir, attempt, step: step * 5_000_000
    try:
        run = os.path.join(tmp, "run")
        scores = iter([(60, 40), (61, 41), (50, 30), (50, 31), (50, 33), (50, 32), (62, 42)])
        calls, left = [], [4]

        def train_fn(stage, step, attempt, seed, resume, init_from):
            if left[0] == 0:
                raise KeyboardInterrupt
            left[0] -= 1
            calls.append((step, attempt))
            d = os.path.join(run, "rollback", "store", f"a{attempt:02d}_s{step:03d}")
            os.makedirs(d, exist_ok=True)
            Path(d, "snapshot.pt").write_bytes(b"x")

        def eval_fn(stage, spec, path, tag):
            team, v1, parts = _parts(*next(scores))
            return team, v1, {"parts": parts}

        def controller():
            return TeamRollbackController(os.path.join(tmp, "cur"), [run], TeamRollbackParams(
                slices=3, forced_every_slice=True, noisy_drop=1.0, clean_drop=5.0), train_fn, eval_fn,
                restore_fn=lambda *a: calls.append(("restore", *a)), reset_fn=lambda *a: None,
                finish_fn=lambda stage, e: calls.append(("finish", e.output().step, e.target)), t0_spec="t0", log=lambda m: None)
        try:
            controller().run()
            raise AssertionError("not interrupted")
        except KeyboardInterrupt:
            pass
        left[0] = 10
        assert controller().run() == 0  # the killed job goes on
        assert ("restore", 0, 2, 2, 0.0) in calls, calls  # slice 2 forced from attempt 2 (50 / 33)
        assert calls[-1] == ("finish", 3, (4, 3)), calls
    finally:
        runner.store.save_slice = save
        shutil.rmtree(tmp)


def test_the_final_model_is_the_last_slice():
    import tasks.dogfight_sf_scratch.team_rollback_runner as runner
    e = _engine(slices=2)
    e.on_eval(1, *_parts(62, 42))
    assert [e.on_eval(2, *_parts(*t)).kind for t in [(58, 41), (50, 49.9), (59, 41), (57, 41)]][-1] == "stage_done"
    assert e.output().step == 1 and e.target == (2, 2)  # accepted: slice 1; the last slice forced from attempt 2
    tmp = tempfile.mkdtemp()
    try:
        for attempt, step in ((0, 1), (1, 2), (2, 2), (3, 2), (0, 2)):
            d = runner.store.store_path(tmp, attempt, step)
            os.makedirs(d)
            with open(os.path.join(d, "snapshot.pt"), "w") as f:
                f.write(f"{attempt} {step}")
        with open(os.path.join(tmp, "final_policy.pt"), "w") as f:
            f.write("3 2")  # train.py's: the last attempt trained
        with open(runner.write_final(tmp, *e.target)) as f:
            assert f.read() == "2 2"
    finally:
        shutil.rmtree(tmp)


# ---------------------------------------------------------------------- the final evaluation
def test_the_both_sides_preset():
    p = noise_presets()
    one, both = p[PRESET], p[f"{PRESET}_both"]
    assert {k: v for k, v in both.items() if k != "agent_2"} == one and both["agent_2"] == one["agent_1"]
    plan = team_plan_from_override(dict(both), ["agent_1", "agent_2"], ["agent_3"])
    assert set(plan.agents) == {"agent_1", "agent_2", "agent_3"}


def test_the_final_evaluation():
    from tasks.dogfight_sf_scratch import exp33_eval
    rates = {("T3", "clean"): 6, ("final", "clean"): 6, ("T3", PRESET): 4, ("final", PRESET): 5}  # wins of 10
    cells = [{"target_label": t, "condition": c, "red_label": r, "scenario": sc, "kind": k, "n": 10,
              "outcomes": {"win": w, "loss": 10 - w}, "sums": {}}
             for (t, c), w in rates.items() for r in ("a", "b") for sc in exp33_eval.SCENARIOS for k in ("formation", "pairs")]
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "team.jsonl")
        with open(path, "w") as f:
            f.write("".join(json.dumps(c) + "\n" for c in cells) + '{"target_label": "T3", "cond')  # killed while writing
        back = exp33_eval.read_cells(path)
        assert len(back) == len(cells)
        d, e = exp33_eval.difference([c for c in cells if c["condition"] == PRESET], "final", "T3")
        assert abs(d - 10.0) < 1e-9 and e < 1e-9
        with open(os.path.join(tmp, "v1.json"), "w") as f:
            g = {"x": {"win": 50.0, "timeout": 5.0}}
            json.dump({"clean": {"T3": {"score": 50.0, "groups": g}, "final": {"score": 44.0, "groups": g}}}, f)

        class Args:
            out = tmp
        exp33_eval.report(Args)
        with open(os.path.join(tmp, "report.md"), encoding="utf-8") as f:
            text = f.read()
        assert "| (a) noisy team score at least +3 | +10.0 +- 0.0 | yes |" in text
        assert "| (b) clean team score at most -3 | +0.0 +- 0.0 | yes |" in text
        assert "| (b) clean 1v1 score at most -3 | -6.0 | **no** |" in text
        exp33_eval.check_settings(tmp, {"episodes": 10})
        exp33_eval.check_settings(tmp, {"episodes": 10})
        try:
            exp33_eval.check_settings(tmp, {"episodes": 5})
            raise AssertionError("other settings must not mix")
        except SystemExit:
            pass
    finally:
        shutil.rmtree(tmp)


# ---------------------------------------------------------------------- the KL anchor
def test_the_kl():
    a, b = torch.randn(7, 4), torch.randn(7, 4)
    la, lb = torch.randn(4) * 0.3, torch.randn(4) * 0.3
    N = torch.distributions.Normal
    want = torch.distributions.kl_divergence(N(a, la.exp()), N(b, lb.exp())).sum(-1)
    assert torch.allclose(anchor_kl.gaussian_kl(a, la, b, lb), want, atol=1e-5)


def test_the_anchor_term():
    anchor = anchor_kl.AnchorKL(TEAM_POLICY, 0.02)
    net = load_policy(TEAM_POLICY)
    obs = torch.rand(64, net.arch["obs_dim"]) * 2 - 1
    assert float(anchor.kl(obs, net.action_mean(obs), net.log_std).detach()) < 1e-9  # 0 at the start
    with torch.no_grad():
        net.action_net.bias += 0.2
    valids = torch.zeros(64, dtype=torch.bool)
    valids[:10] = True

    class D:
        means, log_std = net.action_mean(obs), net.log_std.expand(64, 4)

    class Learner:  # Sample Factory's learner, as far as the patch sees it
        def _calculate_losses(self, mb, num_invalids):
            return D, 1.0, 2.0, None, 0.0, 3.0, {"x": 1}

        def _record_summaries(self, v):
            return {"loss": 0.0}

    class MB:
        normalized_obs = {"obs": obs}
    MB.valids = valids
    anchor_kl.install(Learner, anchor)
    patched = Learner._calculate_losses
    anchor_kl.install(Learner, anchor)  # once only
    assert Learner._calculate_losses is patched
    lrn = Learner()
    out = lrn._calculate_losses(MB, 54)
    want = float(anchor.kl(obs[:10], net.action_mean(obs[:10]), net.log_std).detach())
    assert want > 0.01 and abs(float(out[4].detach()) - 0.02 * want) < 1e-6 and out[1:4] == (1.0, 2.0, None) and out[5:] == (3.0, {"x": 1})
    assert abs(lrn._record_summaries(None)["anchor_kl"] - want) < 1e-5
    out[4].backward()
    assert net.action_net.bias.grad.min() > 0  # pulls the shifted means back
    assert all(p.grad is None for p in anchor.net.parameters()) and all(p.grad is None for n, p in net.named_parameters() if "value" in n)


# ---------------------------------------------------------------------- the config
def test_the_config():
    cfg, old = _cfg("exp33_team_t3_noise"), _cfg("exp29_team_t3")
    start = "tasks/dogfight_sf_scratch/train_dir/exp29_team_t3/rollback_best.pt"
    r = {**experiment_config.TEAM_ROLLBACK_DEFAULTS, **cfg.team_rollback}
    assert cfg.init_from_checkpoint == r["t0_policy"] == cfg.anchor_kl["policy"] == start and r["t0_zero"] is False
    assert cfg.team["zero_team_inputs"] is False and cfg.lr == 5e-5 and cfg.reset_log_std is None and r["slices"] * cfg.league_snapshot_freq == cfg.total_timesteps == 50_000_000
    assert r["team_drop"] == 1.0 and r["forced_every_slice"] and (r["noisy_drop"], r["clean_drop"], r["max_rollbacks"]) == (1.0, 5.0, 3)
    same = ("red_mix", "switch_prob", "switch_bot_s", "switch_other_s", "red_team_anchor_paths")
    assert all(cfg.team[k] == old.team[k] for k in same) and cfg.pfsp == old.pfsp and cfg.reward_weights == old.reward_weights
    sc = cfg.team["scenarios"]
    assert len(sc) == 9 and sc["1v1"] == sc["3v3"] == 0.3 and abs(sum(sc.values()) - 1) < 1e-3
    assert len({w for k, w in sc.items() if k not in ("1v1", "3v3")}) == 1  # the other seven equally
    assert r["c2"] == old.team_rollback["c2"] and r["c1"]["reds"] == old.team_rollback["c1"]["reds"]
    n, p = NoiseConfig.from_dict(cfg.noise), noise_presets()[r["noise_preset"]]
    a = p["agent_1"]  # evaluated at the training maxima
    assert (a["sensor_eps"], a["sensor_beta"], a["ctrl_bias"], a["ctrl_noise"], a["delay"], p["wind_sigma_kts"], p["severity"]) == (
        n.sensor_eps_max, n.sensor_beta_max, n.ctrl_bias_max, n.ctrl_noise_max, 2, n.wind_sigma_kts_max, 4)
    assert n.ramp_steps == 40_000_000 and all(s % cfg.league_snapshot_freq == 0 for s in n.delay_stage_steps + n.severity_stage_steps)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name, flush=True)
