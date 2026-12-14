"""The team curriculum with rollbacks (Exp 29, TEAM_CHANGES_EXP28.md section 9): the controller over all stages.

    python -m tasks.dogfight_sf_scratch.team_rollback_runner exp29_team_t1 exp29_team_t2 exp29_team_t3 exp29_team_t4 \\
        --curriculum exp29_team --num-workers 64 ...
    python -m tasks.dogfight_sf_scratch.team_rollback_runner exp30_team_t1 exp30_team_t2 exp30_team_t3 \\
        --curriculum exp30_team --num-workers 64 ...

Every stage config has the team, pfsp and team_rollback blocks; the stage's run dir is train_dir/<stage config name> (the
next stage's init_from_checkpoint is <previous stage>/rollback_best.pt, its pool_history the earlier stages' pools). Before
the first stage T0 (team_rollback.t0_policy, team inputs zeroed) is evaluated once: the references start from its scores.

Per slice (league_snapshot_freq env steps): train.py --sliced (--resume after the first; a rollback to the stage's start
trains afresh, with --init-from a log_std-raised copy of the init policy) trains it and stages its snapshot; the state goes into
the step store (rollback_store); c1 (team) and c2 (1v1) evaluate the snapshot on all cores (team_rollback_eval); the engine
(team_rollback_policy) decides; a rollback restores a stored state. At the end of a stage the state of its last accepted (or
forced) slice is restored, the staged snapshot joins the pool, and the stage's last accepted slice is written as
rollback_best.pt (none accepted: the stage before's, at the first stage T0 zeroed).

Two start sets (Exp 30, TEAM_CHANGES_EXP28.md section 10): when c1 and c2 have a `seed_b`, T0 is evaluated on both sets, and
a slice that passes on set A (the c1 / c2 `seed`) is evaluated again on set B before the engine decides.

State in train_dir/<curriculum>/state.json after every step (a killed job continues when started again with the same
arguments); --budget-s leaves cleanly with exit code 3 (submit it again). Log: train_dir/<curriculum>/log.jsonl.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time

from tasks.dogfight_sf_scratch import rollback_store as store
from tasks.dogfight_sf_scratch.rollback_runner import slice_seed
from tasks.dogfight_sf_scratch.team_rollback_policy import TeamRollbackEngine, TeamRollbackParams

EXIT_RESUBMIT = 3


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def reset_run_dir(run_dir):
    """A rollback to the stage's start: the run dir as before its first slice (the step store and the logs stay)."""
    for d in (store.checkpoint_dir(run_dir), store.pool_dir(run_dir), store.staging_dir(run_dir)):
        if os.path.isdir(d):
            shutil.rmtree(d)
    for f in (store.state_path(run_dir), os.path.join(run_dir, "pool_weights.json")):
        if os.path.exists(f):
            os.remove(f)


def raised_start(init_path, out_path, delta, cap):
    """A copy of the init policy with its log_std raised (capped per dimension); returns out_path."""
    import torch
    from tasks.dogfight_sf_scratch.policy_net import load_policy
    policy = load_policy(init_path)
    with torch.no_grad():
        values = store.capped_raise([float(v) for v in policy.log_std.tolist()], delta, cap)
        policy.log_std.copy_(torch.tensor(values, dtype=policy.log_std.dtype))
    policy.save_pt(out_path)
    return out_path


class TeamRollbackController:
    """train_fn(stage, step, attempt, seed, resume, init_from), eval_fn(stage, policy_spec, policy_path, tag) -> (team, v1,
    details), finish_fn(stage, engine) are injected so the loop is testable without Sample Factory. restore_fn(stage, attempt,
    step, delta) and reset_fn(stage, attempt, delta) -> init_from restore the run dir. Two sets (params.two_sets): eval_fn is
    also called with which="b" for set B."""

    def __init__(self, cur_dir, stages, params, train_fn, eval_fn, restore_fn, reset_fn, finish_fn, t0_spec, budget_s=None,
                 log=print):
        self.dir, self.stages, self.params = cur_dir, list(stages), params
        self.train_fn, self.eval_fn, self.restore_fn, self.reset_fn, self.finish_fn = train_fn, eval_fn, restore_fn, reset_fn, finish_fn
        self.t0_spec, self.budget_s, self.log = t0_spec, budget_s, log
        self.state_file, self.log_file = os.path.join(cur_dir, "state.json"), os.path.join(cur_dir, "log.jsonl")
        os.makedirs(cur_dir, exist_ok=True)
        if os.path.exists(self.state_file):
            with open(self.state_file, encoding="utf-8") as f:
                self.state = json.load(f)
            self.engine = TeamRollbackEngine.from_dict(self.state["engine"])
            self.log(f"[team_rollback] continuing: stage {self.state['stage']}, step {self.state['next_step']}")
        else:
            self.engine = TeamRollbackEngine(params)
            self.state = {"t0": None, "stage": 0, "next_step": 1, "seed": None, "started": False, "init_from": None,
                          "trained": False, "eval": None, "eval_b": None, "pending": None, "finished": False,
                          "engine": self.engine.to_dict()}
            self._save()

    def _save(self):
        self.state["engine"] = self.engine.to_dict()
        _write_json(self.state_file, self.state)

    def _record(self, **rec):
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}) + "\n")

    # ------------------------------------------------------------------ the loop
    def run(self):
        st = self.state
        if st["t0"] is None:
            team, v1, details = self.eval_fn(None, self.t0_spec, None, "t0")
            b = {}
            if self.engine.p.two_sets:
                team_b, v1_b, details_b = self.eval_fn(None, self.t0_spec, None, "t0_b", which="b")
                b = {"team_b": team_b, "v1_b": v1_b, "details_b": details_b}
            st["t0"] = {"team": team, "v1": v1, **{k: v for k, v in b.items() if k != "details_b"}}
            self.engine.init_references(team, v1, b.get("team_b"), b.get("v1_b"))
            self.engine.start_stage(0)
            st["seed"] = self.engine.seed_of(0)
            self._save()
            self._record(kind="t0", team=team, v1=v1, details=details, **b)
            self.log(f"[team_rollback] T0: team {team:.1f}, 1v1 {v1:.1f}"
                     + (f"; set B: team {b['team_b']:.1f}, 1v1 {b['v1_b']:.1f}" if b else ""))
        t0, longest = time.time(), 0.0
        while not st["finished"]:
            if st["pending"] is None:
                if self.budget_s is not None and longest > 0 and time.time() - t0 + 1.3 * longest > self.budget_s:
                    self.log(f"[team_rollback] leaving: the next slice (~{longest:.0f} s) does not fit the budget")
                    return EXIT_RESUBMIT
                t_slice = time.time()
                self._slice()
                longest = max(longest, time.time() - t_slice)
            self._apply()
        return 0

    def _slice(self):
        st, stage = self.state, self.state["stage"]
        step, attempt = st["next_step"], self.engine.attempt
        if not st["trained"]:
            self.log(f"[team_rollback] stage {stage} attempt {attempt}: training slice {step} (seed {st['seed']}, "
                     f"resume {st['started']})")
            self.train_fn(stage, step, attempt, st["seed"], st["started"], st["init_from"])
            st["env_steps"] = store.save_slice(self.stages[stage], attempt, step)
            st["trained"], st["started"], st["init_from"] = True, True, None
            self._save()
        if st["eval"] is None:
            snapshot = store.snapshot_path(self.stages[stage], attempt, step)
            if snapshot is None:
                raise FileNotFoundError(f"stage {stage} slice {step} attempt {attempt} staged no snapshot")
            team, v1, details = self.eval_fn(stage, snapshot, snapshot, f"s{stage}_a{attempt:02d}_s{step:02d}")
            st["eval"] = {"team": team, "v1": v1, "details": details}
            self._save()
        team, v1 = st["eval"]["team"], st["eval"]["v1"]
        if self.engine.p.two_sets and self.engine.passes_a(team, v1) and st.get("eval_b") is None:
            snapshot = store.snapshot_path(self.stages[stage], attempt, step)
            team_b, v1_b, details_b = self.eval_fn(stage, snapshot, snapshot, f"s{stage}_a{attempt:02d}_s{step:02d}_b",
                                                   which="b")
            st["eval_b"] = {"team": team_b, "v1": v1_b, "details": details_b}
            self._save()
        eb = st.get("eval_b")
        decision = self.engine.on_eval(step, team, v1, *((eb["team"], eb["v1"]) if eb else ()))
        st["pending"] = {"decision": dataclasses.asdict(decision), "step": step, "attempt": attempt}
        details = st["eval"]["details"]
        details_b = None if eb is None else eb["details"]
        st["trained"], st["eval"], st["eval_b"] = False, None, None
        self._save()
        self._record(kind="eval", stage=stage, attempt=attempt, step=step, env_steps=st.get("env_steps"),
                     decision=decision.kind, reason=decision.reason, info=decision.info, details=details,
                     **({} if details_b is None else {"details_b": details_b}))
        i = decision.info
        b = (f"; set B: team {i['team_b']:.1f} (ref {i['team_ref_b']:.1f}), 1v1 {i['v1_b']:.1f} (floor {i['v1_floor_b']:.1f})"
             if "team_b" in i else "")
        self.log(f"[team_rollback] stage {stage} attempt {attempt} slice {step}: team {i['team']:.1f} (ref {i['team_ref']:.1f}), "
                 f"1v1 {i['v1']:.1f} (floor {i['v1_floor']:.1f}){b} -> {decision.kind}: {decision.reason}")

    def _apply(self):
        st, stage = self.state, self.state["stage"]
        d, step = st["pending"]["decision"], st["pending"]["step"]
        if d["kind"] == "continue":
            st["next_step"] = step + 1
        elif d["kind"] in ("rollback", "forced"):
            if d["from_step"] == 0:
                st["init_from"] = self.reset_fn(stage, d["attempt"], d["delta"])
                st["started"] = False
            else:
                self.restore_fn(stage, d["from_attempt"], d["from_step"], d["delta"])
                st["started"] = True
            st["seed"], st["next_step"] = d["seed"], d["from_step"] + 1
            self._record(kind="restore", stage=stage, decision=d["kind"], from_attempt=d["from_attempt"],
                         from_step=d["from_step"], new_attempt=d["attempt"], seed=d["seed"], delta=d["delta"])
        else:  # stage_done | stage_end
            self.finish_fn(stage, self.engine)
            out = self.engine.output()
            self._record(kind="stage", stage=stage, end=d["kind"], best=None if out is None else dataclasses.asdict(out),
                         best_team=None if self.engine.best is None else dataclasses.asdict(self.engine.best),
                         accepted=len(self.engine.accepted))
            if stage + 1 >= len(self.stages):
                st["finished"] = True
            else:
                self.engine.start_stage(stage + 1)
                st.update(stage=stage + 1, next_step=1, seed=self.engine.seed_of(0), started=False, init_from=None)
        st["pending"] = None
        self._save()


# ---------------------------------------------------------------------- the real train / eval / restore
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help="the stage configs, in order")
    ap.add_argument("--curriculum", required=True, help="name of the curriculum's state dir under --train-dir")
    ap.add_argument("--train-dir", default="tasks/dogfight_sf_scratch/train_dir")
    ap.add_argument("--num-workers", type=int, default=64)
    ap.add_argument("--learner-threads", type=int, default=32)
    ap.add_argument("--inference-threads", type=int, default=4)
    ap.add_argument("--gate-procs", type=int, default=16, help="processes of the PFSP gate during a slice")
    ap.add_argument("--eval-procs", type=int, default=100, help="processes of the slice evaluations (nothing else runs then)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--budget-s", type=float, default=None)
    args = ap.parse_args()

    from tasks.dogfight_sf_scratch.experiment_config import TEAM_ROLLBACK_DEFAULTS, load_experiment_config
    from tasks.dogfight_sf_scratch.team_rollback_eval import run_c1, run_c2

    cfgs = [load_experiment_config(c, eval_only=False) if i == 0 else None for i, c in enumerate(args.configs)]
    first = cfgs[0]
    if first.team_rollback is None:
        raise SystemExit(f"{args.configs[0]} has no team_rollback block")
    r = {**TEAM_ROLLBACK_DEFAULTS, **first.team_rollback}
    params = TeamRollbackParams(slices=r["slices"], max_rollbacks=r["max_rollbacks"], deltas=tuple(r["deltas"]),
                                top_k=r["top_k"], max_v1_drop=r["max_v1_drop"], base_seed=args.seed,
                                two_sets="seed_b" in r["c1"], forced_every_slice=bool(r["forced_every_slice"]))
    run_dirs = [os.path.join(args.train_dir, os.path.splitext(os.path.basename(c))[0]) for c in args.configs]
    cur_dir = os.path.join(args.train_dir, args.curriculum)
    eval_dir = os.path.join(cur_dir, "eval")

    def cfg_of(stage):
        return load_experiment_config(args.configs[stage])

    def train_fn(stage, step, attempt, seed, resume, init_from):
        freq = cfg_of(stage).league_snapshot_freq
        cmd = [sys.executable, "-u", "-m", "tasks.dogfight_sf_scratch.train", args.configs[stage],
               "--run-name", os.path.basename(run_dirs[stage]), "--train-dir", args.train_dir,
               "--num-workers", str(args.num_workers), "--no-async-rl", "--learner-threads", str(args.learner_threads),
               "--inference-threads", str(args.inference_threads), "--eval-procs", str(args.gate_procs),
               "--eval-every-steps", "0", "--sliced", "--seed", str(slice_seed(seed, step)), "--total-steps", str(step * freq)]
        if resume:
            cmd.append("--resume")
        if init_from:
            cmd += ["--init-from", init_from]
        if args.wandb:
            cmd.append("--wandb")
        subprocess.run(cmd, check=True)

    def eval_fn(stage, spec, path, tag, which="a"):
        cfg = first if stage is None else cfg_of(stage)
        config = args.configs[0] if stage is None else args.configs[stage]
        seed1, seed2 = (None, None) if which == "a" else (r["c1"]["seed_b"], r["c2"]["seed_b"])
        team, team_detail = run_c1(config, spec, r["c1"], cfg.team.get("ic_mix") or {"formation": 1.0}, eval_dir, tag,
                                   args.eval_procs, seed=seed1)
        v1, v1_detail = run_c2(path or r["t0_policy"], r["c2"], eval_dir, tag, args.eval_procs, seed=seed2)
        return team, v1, {"c1": team_detail, "c2": v1_detail}

    def restore_fn(stage, attempt, step, delta):
        store.restore(run_dirs[stage], attempt, step, delta, r["log_std_cap"])

    def reset_fn(stage, attempt, delta):
        reset_run_dir(run_dirs[stage])
        if not delta:
            return None
        cfg = cfg_of(stage)
        return raised_start(cfg.init_from_checkpoint, os.path.join(run_dirs[stage], f"start_policy_a{attempt:02d}.pt"),
                            delta, r["log_std_cap"])

    def finish_fn(stage, engine):
        run_dir = run_dirs[stage]
        attempt, step = engine.target
        if step:  # the last accepted (or forced) slice: its pool, its snapshot joins it
            store.restore(run_dir, attempt, step, 0.0, r["log_std_cap"])
            for name in os.listdir(store.staging_dir(run_dir)):
                os.replace(os.path.join(store.staging_dir(run_dir), name), os.path.join(store.pool_dir(run_dir), name))
        best_out = os.path.join(run_dir, "rollback_best.pt")
        out = engine.output()  # the last accepted slice (not the highest team score: the luckiest of noisy measurements)
        if out is not None:
            shutil.copy2(store.snapshot_path(run_dir, out.attempt, out.step), best_out)
            source = f"stage {stage} attempt {out.attempt} slice {out.step} (the last accepted)"
        elif stage > 0:
            shutil.copy2(os.path.join(run_dirs[stage - 1], "rollback_best.pt"), best_out)
            source = "the stage before (nothing accepted)"
        else:
            from tasks.dogfight_sf_scratch.observation import DEFAULT_LAGS
            from tasks.dogfight_sf_scratch.policy_net import load_policy
            from tasks.dogfight_sf_scratch.team_dogfight import team_start_policy
            team_start_policy(load_policy(r["t0_policy"]), cfg_of(stage).temporal_stack_lags or DEFAULT_LAGS).save_pt(best_out)
            source = "T0 zeroed (nothing accepted)"
        _write_json(os.path.join(run_dir, "rollback_summary.json"),
                    {"best": None if out is None else dataclasses.asdict(out), "best_source": source,
                     "best_team": None if engine.best is None else dataclasses.asdict(engine.best),
                     "accepted": [dataclasses.asdict(s) for s in engine.accepted], "team_reference": engine.team_reference(),
                     "v1_reference": engine.v1_reference(),
                     **({"team_reference_b": engine.team_reference("b"), "v1_reference_b": engine.v1_reference("b")}
                        if engine.p.two_sets else {})})
        print(f"[team_rollback] stage {stage} done: rollback_best.pt = {source}", flush=True)

    controller = TeamRollbackController(cur_dir, run_dirs, params, train_fn, eval_fn, restore_fn, reset_fn, finish_fn,
                                        t0_spec=r["t0_policy"] + ":zero", budget_s=args.budget_s,
                                        log=lambda m: print(m, flush=True))
    sys.exit(controller.run())


if __name__ == "__main__":
    main()
