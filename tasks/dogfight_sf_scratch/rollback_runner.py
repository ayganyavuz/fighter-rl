"""Sliced league training with rollbacks (Exp 24.8, ROLLBACK_DESIGN.md): the controller.

One slice = league_snapshot_freq env steps. Per slice: train.py --sliced (--resume after the first) trains up to the slice
boundary and stages the slice's snapshot; the state is saved into the step store (rollback_store); all cores then evaluate the
snapshot (rollback_eval: the Stage 1.2 start policy and the two pursuit bots); RollbackEngine turns the score into a decision;
a rollback / forced continuation restores a stored state (new seed, the log_std raise) and the next slice trains from there.

    python -m tasks.dogfight_sf_scratch.rollback_runner <config> --run-name <name> --num-workers 64 ...

The state file <run_dir>/rollback/state.json is written after every step of the loop (trained, evaluated, decided, applied), so
a killed job continues where it stopped when started again with the same arguments. --budget-s makes the controller leave
cleanly (exit code 3: submit it again) when the next slice would not fit into the job's time limit.
Outputs: rollback/log.jsonl (one line per evaluation and decision), rollback_summary.json and rollback_best.pt at the end.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import time

from tasks.dogfight_sf_scratch import rollback_eval, rollback_store as store
from tasks.dogfight_sf_scratch.rollback_policy import RollbackEngine, RollbackParams

EXIT_RESUBMIT = 3


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def slice_seed(attempt_seed, step):
    """The --seed of train.py for one slice. The environments seed numpy at construction with seed * 100003 + env id, and every
    slice is a new process: the same --seed would replay the same starts and opponent draws at the start of every slice (a
    continuous run never repeats them). Attempts differ by their own seed (base + attempt number; a run trains at most
    max_total_slices slices, 100 at most (Exp 24.9f), so at most 100 attempts), slices by 100 * step; with 100 * 100 + a base of a few hundred
    the seeds stay far below numpy's limit (2**32 / 100003 = 42,948)."""
    seed = attempt_seed + 100 * step
    if seed < 0 or seed * 100003 + 1024 >= 2**32:  # numpy's seed range, with room for the env ids
        raise ValueError(f"seed {attempt_seed} at slice {step} gives {seed}, too large for the environment seeds")
    return seed


def make_params(rollback_cfg, snapshot_freq, total_timesteps, base_seed=0):
    """RollbackParams from the config's rollback block (experiment_config.ROLLBACK_DEFAULTS filled in)."""
    r = rollback_cfg
    return RollbackParams(threshold=r["threshold"], consecutive=r["consecutive"], max_rollbacks=r["max_rollbacks"],
                          deltas=tuple(r["deltas"]), top_k=r["top_k"], end_step=math.ceil(total_timesteps / snapshot_freq),
                          max_total_slices=int(r["max_total_steps"] // snapshot_freq), base_seed=base_seed)


class RollbackController:
    """train_fn(step, attempt, seed, resume) trains one slice; eval_fn(snapshot_path, step, attempt) -> (score, group rates).
    Both are injected so the loop is testable without Sample Factory."""

    def __init__(self, run_dir, params, train_fn, eval_fn, log_std_cap=store.CAP_LOG_STD, budget_s=None, log=print):
        self.run_dir, self.params, self.train_fn, self.eval_fn = run_dir, params, train_fn, eval_fn
        self.cap, self.budget_s, self.log = log_std_cap, budget_s, log
        self.dir = os.path.join(run_dir, "rollback")
        self.state_file = os.path.join(self.dir, "state.json")
        self.log_file = os.path.join(self.dir, "log.jsonl")
        os.makedirs(self.dir, exist_ok=True)
        if os.path.exists(self.state_file):
            with open(self.state_file, encoding="utf-8") as f:
                self.state = json.load(f)
            self.engine = RollbackEngine.from_dict(self.state["engine"])
            self.log(f"[rollback] continuing from {self.state_file}: next step {self.state['next_step']}, "
                     f"attempt {self.engine.attempt}")
        else:
            self.engine = RollbackEngine(params)
            self.state = {"next_step": 1, "seed": params.base_seed, "started": False, "trained": False, "eval": None,
                          "pending": None, "finished": False, "engine": self.engine.to_dict()}
            self._save()

    # ------------------------------------------------------------------ helpers
    def _save(self):
        _write_json(self.state_file, self.state)

    def _record(self, **rec):
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}) + "\n")

    def env_steps_of(self, attempt, step):
        with open(os.path.join(store.store_path(self.run_dir, attempt, step), "meta.json"), encoding="utf-8") as f:
            return json.load(f)["env_steps"]

    # ------------------------------------------------------------------ the loop
    def run(self):
        """Returns 0 when training is over, EXIT_RESUBMIT when it left for lack of time."""
        t0, longest = time.time(), 0.0
        while not self.state["finished"]:
            if self.state["pending"] is None:
                if self.budget_s is not None and time.time() - t0 + 1.3 * longest > self.budget_s and longest > 0:
                    self.log(f"[rollback] leaving: the next slice (~{longest:.0f} s) does not fit the budget; start it again")
                    return EXIT_RESUBMIT
                t_slice = time.time()
                self._slice()
                longest = max(longest, time.time() - t_slice)
            self._apply()
        self._finish()
        return 0

    def _slice(self):
        st = self.state
        step, attempt = st["next_step"], self.engine.attempt
        if not st["trained"]:
            self.log(f"[rollback] attempt {attempt}: training slice {step} (seed {st['seed']}, resume {st['started']})")
            self.train_fn(step, attempt, st["seed"], st["started"])
            st["env_steps"] = store.save_slice(self.run_dir, attempt, step)
            st["trained"], st["started"] = True, True
            self._save()
        if st["eval"] is None:
            snapshot = store.snapshot_path(self.run_dir, attempt, step)
            if snapshot is None:
                raise FileNotFoundError(f"slice {step} of attempt {attempt} staged no snapshot")
            score, rates = self.eval_fn(snapshot, step, attempt)
            st["eval"] = {"score": score, "rates": rates}
            self._save()
        decision = self.engine.on_eval(step, st["eval"]["score"])
        st["pending"] = {"decision": dataclasses.asdict(decision), "step": step, "attempt": attempt}
        st["engine"] = self.engine.to_dict()
        rates = st["eval"]["rates"]
        st["trained"], st["eval"] = False, None
        self._save()  # engine state, decision and "not trained" together: a crash after this applies the decision
        self._record(kind="eval", attempt=attempt, step=step, env_steps=st["env_steps"], score=decision.info["score"],
                     reference=decision.info["reference"], diff=decision.info["diff"], bad=decision.info["bad"],
                     bad_run=decision.info["bad_run"], rates=rates, decision=decision.kind, reason=decision.reason,
                     info=decision.info)
        self.log(f"[rollback] attempt {attempt} slice {step}: score {decision.info['score']:.1f} "
                 f"(reference {decision.info['reference']}, bad={decision.info['bad']}) -> {decision.kind} {decision.reason}")

    def _apply(self):
        st = self.state
        d, step = st["pending"]["decision"], st["pending"]["step"]
        if d["kind"] in ("rollback", "forced"):
            result = store.restore(self.run_dir, d["from_attempt"], d["from_step"], d["delta"], self.cap)
            st["seed"], st["next_step"], st["started"] = d["seed"], d["from_step"] + 1, True
            self._record(kind="restore", decision=d["kind"], from_attempt=d["from_attempt"], from_step=d["from_step"],
                         new_attempt=d["attempt"], seed=d["seed"], delta=d["delta"], env_steps=result["env_steps"],
                         log_std=result["log_std"])
            self.log(f"[rollback] {d['kind']}: restored attempt {d['from_attempt']} step {d['from_step']} "
                     f"({result['env_steps']} env steps), seed {d['seed']}, log_std delta {d['delta']} -> {result['log_std']}")
        elif d["kind"] == "continue":
            st["next_step"] = step + 1
        else:  # stop
            st["finished"] = True
        st["pending"] = None
        self._save()

    def _finish(self):
        best = self.engine.best()
        summary = {"slices_trained": self.engine.slices_run, "final_attempt": self.engine.attempt, "best": None,
                   "path": [dataclasses.asdict(e) for e in self.engine.lineage]}
        if best is not None:
            src = store.snapshot_path(self.run_dir, best.attempt, best.step)
            summary["best"] = {**dataclasses.asdict(best), "env_steps": self.env_steps_of(best.attempt, best.step)}
            if src:
                shutil.copy2(src, os.path.join(self.run_dir, "rollback_best.pt"))
        _write_json(os.path.join(self.run_dir, "rollback_summary.json"), summary)
        self.log(f"[rollback] done: {self.engine.slices_run} slices trained, best {summary['best']}")


# ---------------------------------------------------------------------- the real train / eval
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="experiment yaml with a rollback block")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--train-dir", default="tasks/dogfight_sf_scratch/train_dir")
    ap.add_argument("--num-workers", type=int, default=64)
    ap.add_argument("--learner-threads", type=int, default=32)
    ap.add_argument("--inference-threads", type=int, default=4)
    ap.add_argument("--gate-procs", type=int, default=16, help="processes of the PFSP gate's evaluation during a slice (--eval-procs)")
    ap.add_argument("--eval-procs", type=int, default=100, help="processes of the slice evaluation (nothing else runs then)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the first attempt; attempt n trains with seed + n")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--budget-s", type=float, default=None, help="leave with exit code 3 when the next slice would not fit")
    args = ap.parse_args()

    from tasks.dogfight_sf_scratch.experiment_config import ROLLBACK_DEFAULTS, load_experiment_config

    cfg = load_experiment_config(args.config)
    if cfg.rollback is None:
        raise SystemExit(f"{args.config} has no rollback block")
    r = {**ROLLBACK_DEFAULTS, **cfg.rollback}
    freq = cfg.league_snapshot_freq
    params = make_params(r, freq, cfg.total_timesteps, args.seed)
    run_dir = os.path.join(args.train_dir, args.run_name)

    def train_fn(step, attempt, seed, resume):
        cmd = [sys.executable, "-u", "-m", "tasks.dogfight_sf_scratch.train", args.config, "--run-name", args.run_name,
               "--train-dir", args.train_dir, "--num-workers", str(args.num_workers), "--no-async-rl",
               "--learner-threads", str(args.learner_threads), "--inference-threads", str(args.inference_threads),
               "--eval-procs", str(args.gate_procs), "--eval-every-steps", "0", "--sliced",
               "--seed", str(slice_seed(seed, step)), "--total-steps", str(step * freq)]
        if resume:
            cmd.append("--resume")
        if args.wandb:
            cmd.append("--wandb")
        subprocess.run(cmd, check=True)

    holdouts = dict(r["holdouts"])
    missing = [p for p in holdouts.values() if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"held-out opponents not found: {missing}")
    groups = rollback_eval.build_groups(list(holdouts), r["defensive_weight"])

    def eval_fn(snapshot, step, attempt):
        out = os.path.join(run_dir, "rollback", "eval", f"a{attempt:02d}_s{step:03d}.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        start = os.path.join(store.pool_dir(run_dir), "snap_000000000000.pt")
        subprocess.run(rollback_eval.eval_command(r["eval_config"], snapshot, start, out, r["eval_episodes"], args.eval_procs,
                                                  holdouts), check=True)
        with open(out, encoding="utf-8") as f:
            cells = json.load(f)["cells"]
        return rollback_eval.rollback_score(cells, groups)

    controller = RollbackController(run_dir, params, train_fn, eval_fn, log_std_cap=r["log_std_cap"], budget_s=args.budget_s,
                                    log=lambda m: print(m, flush=True))
    sys.exit(controller.run())


if __name__ == "__main__":
    main()
