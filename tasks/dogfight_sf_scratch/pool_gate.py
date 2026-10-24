"""Pool gate (Exp 23.1): a league snapshot joins the opponent pool only if it beats the Han decision tree often enough.

No Sample Factory import (unit-tested anywhere, test_pool_gate.py); league.LeagueSnapshotObserver drives it.

  * A new snapshot is exported into <run_dir>/pool_staging/ (env workers never see it), `eval_han run` plays it in the
    background (clean env, the TRAINING rules: v2, opponent lock on, 50 ft collisions, 180 s; 8 Han variants x 100
    starts, the same paired starts for every snapshot, so the scores are comparable over the run), and when the result
    is in it moves to the pool (win rate >= min_win) or to <run_dir>/pool_rejected/ (kept for evaluation).
  * The warm-start / league_extra_seeds opponents get the same test once before training (`check`, blocking, with
    every core idle); the ones that fail are not put into the pool. The init policy is only scored (it is the
    learner's own start and always in the pool).
  * One evaluation at a time (queue). If an evaluation cannot be run or read the snapshot is ADMITTED, loudly: a broken
    gate must not starve the pool (it then behaves as before the gate).
  * Every decision is appended to <run_dir>/pool_gate.jsonl.

Win = victory + the bot's crash, over every episode of the 8 variants (collision and timeout count as no win).
"""

import json
import os
import subprocess
import sys

from tasks.dogfight.eval_han import VARIANTS
from tasks.dogfight_sf_scratch import pool_weights

WIN = ("victory", "opp_crash")
SEED_BASE = 20261017  # the base of the Exp 23 grids: the same starts as the bridge results
IC_EPISODES = {"han": 40, "random": 30, "neutral": 10, "offensive": 10, "defensive": 10}
COLLISION_RADIUS_FT = 50.0


def gate_spec(config_name, targets, ic_episodes=None, collision_radius_ft=COLLISION_RADIUS_FT):
    """An eval_han spec: clean env, the config's own rules (opponent lock on, 180 s), v2, 50 ft collisions."""
    return {"config": config_name, "engagement_rules": "v2", "collision_radius_ft": collision_radius_ft,
            "ic_episodes": dict(ic_episodes or IC_EPISODES), "seed_base": SEED_BASE, "targets": dict(targets),
            "variants": list(VARIANTS)}


def expected_episodes(ic_episodes=None):
    return len(VARIANTS) * sum((ic_episodes or IC_EPISODES).values())


def win_counts(jsonl_path):
    """{target label: (wins, episodes)} from an eval_han results file."""
    out = {}
    if not os.path.exists(jsonl_path):
        return out
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            w, n = out.get(r["target"], (0, 0))
            out[r["target"]] = (w + sum(1 for e in r["eps"] if e[0] in WIN), n + len(r["eps"]))
    return out


def eval_command(spec_path, out_path, workers):
    return [sys.executable, "-m", "tasks.dogfight_sf_scratch.eval_han", "run", "--spec", spec_path, "--out", out_path,
            "--workers", str(workers)]


class PoolGate:
    def __init__(self, run_dir, config_name, min_win, workers, ic_episodes=None, launch=subprocess.Popen,
                 run=subprocess.run, log=print, seed_min_win=None, weighting=None, weights_file=None):
        self.run_dir = run_dir
        self.config_name = config_name
        self.min_win = float(min_win)
        # the pre-training test of the seed opponents (their job in the league is variety, not strength): default min_win
        self.seed_min_win = self.min_win if seed_min_win is None else float(seed_min_win)
        self.workers = int(workers)
        self.ic_episodes = dict(ic_episodes or IC_EPISODES)
        self.launch, self.run, self.log = launch, run, log
        self.work_dir = os.path.join(run_dir, "pool_gate")
        self.staging_dir = os.path.join(run_dir, "pool_staging")
        self.rejected_dir = os.path.join(run_dir, "pool_rejected")
        self.record_path = os.path.join(run_dir, "pool_gate.jsonl")
        for d in (self.work_dir, self.staging_dir, self.rejected_dir):
            os.makedirs(d, exist_ok=True)
        # Exp 23.2 weighted sampling: {"base": 0.5, "floor": 0.02} -> the pool file's weight is max(win - base, floor), written to
        # weights_file (pool_weights.py) for the env workers; None = every pool file is drawn uniformly.
        self.weighting = dict(weighting) if weighting else None
        self.weights_file = weights_file
        self.weights = {}  # pool file name -> weight
        self.queue = []  # (label, staged path, pool path)
        self.running = None  # (process, label, staged path, pool path, out jsonl)
        self.closing = False  # set by finish()

    # ------------------------------------------------------------------ helpers
    def _prepare(self, targets, tag):
        spec_path = os.path.join(self.work_dir, f"{tag}.json")
        out_path = os.path.join(self.work_dir, f"{tag}.jsonl")
        if os.path.exists(out_path):
            os.remove(out_path)  # a stale file would be resumed by eval_han (finished cells are skipped)
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump(gate_spec(self.config_name, targets, self.ic_episodes), f, indent=1)
        return spec_path, out_path

    def _record(self, **rec):
        with open(self.record_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def _decide(self, label, out_path, min_win=None):
        """(win rate or None, admitted, reason) from a finished evaluation's results file."""
        wins, n = win_counts(out_path).get(label, (0, 0))
        if n < expected_episodes(self.ic_episodes):
            return None, True, f"evaluation incomplete ({n}/{expected_episodes(self.ic_episodes)} episodes): admitted"
        rate = wins / n
        return rate, rate >= (self.min_win if min_win is None else min_win), "ok"

    def _set_weight(self, pool_name, rate):
        """Weight of a pool file from its win rate (None, an unscored admission: the median of the others)."""
        if self.weighting is None or self.weights_file is None:
            return
        base, floor = self.weighting.get("base", 0.5), self.weighting.get("floor", 0.02)
        if rate is None:
            others = list(self.weights.values())
            self.weights[pool_name] = float(sorted(others)[len(others) // 2]) if others else floor
        else:
            self.weights[pool_name] = pool_weights.weight_of(rate, base, floor)
        pool_weights.write_weights(self.weights_file, self.weights)
        p = [w / sum(self.weights.values()) for w in self.weights.values()]
        self.log(f"[pool_gate] sampling weights: {len(p)} opponents, effective pool size {pool_weights.effective_size(p):.1f}")

    # ------------------------------------------------------------------ pre-training check of the seed opponents
    def check(self, paths, workers=None, exempt=()):
        """Blocking: score every policy in `paths` (a single evaluation). Returns {path: (win rate or None, admitted)};
        the paths in `exempt` are scored but always admitted."""
        labels = {os.path.splitext(os.path.basename(p))[0]: p for p in paths}
        spec_path, out_path = self._prepare(labels, "seeds")
        code = self.run(eval_command(spec_path, out_path, workers or self.workers), stdout=subprocess.DEVNULL).returncode
        result = {}
        for label, path in labels.items():
            rate, admitted, reason = (self._decide(label, out_path, self.seed_min_win) if code == 0
                                      else (None, True, f"evaluation failed (exit {code}): admitted"))
            if path in exempt:
                admitted = True
            result[path] = (rate, admitted)
            if admitted:  # the init policy is the pool's step-0 snapshot, a seed opponent snap_legacy_<name>
                self._set_weight("snap_000000000000.pt" if path in exempt else f"snap_legacy_{label}.pt", rate)
            self._record(kind="seed", label=label, path=path, win=rate, min_win=self.seed_min_win, admitted=admitted,
                         exempt=path in exempt, note=reason)
            self.log(f"[pool_gate] seed {label}: win {'n/a' if rate is None else f'{100 * rate:.1f}%'} -> "
                     f"{'admitted' if admitted else 'REJECTED'} ({reason})")
        return result

    # ------------------------------------------------------------------ snapshots during training
    def submit(self, label, staged_path, pool_path):
        self.queue.append((label, staged_path, pool_path))
        self._start_next()

    def _start_next(self):
        if self.closing or self.running is not None or not self.queue:
            return
        label, staged, pool = self.queue.pop(0)
        spec_path, out_path = self._prepare({label: staged}, label)
        with open(os.path.join(self.work_dir, f"{label}.log"), "w") as log_file:  # the child keeps its own copy
            proc = self.launch(eval_command(spec_path, out_path, self.workers), stdout=subprocess.DEVNULL,
                               stderr=log_file)
        self.running = (proc, label, staged, pool, out_path)
        self.log(f"[pool_gate] evaluating {label} on {self.workers} workers")

    def poll(self):
        """Call every training step: finish the running evaluation if it is done and start the next one. Returns the
        (label, admitted) decisions made by this call."""
        decisions = []
        if self.running is not None and self.running[0].poll() is not None:
            proc, label, staged, pool, out_path = self.running
            self.running = None
            if proc.returncode == 0:
                rate, admitted, reason = self._decide(label, out_path)
            else:
                rate, admitted, reason = None, True, f"evaluation failed (exit {proc.returncode}): admitted"
            target = pool if admitted else os.path.join(self.rejected_dir, os.path.basename(staged))
            os.replace(staged, target)
            if admitted:
                self._set_weight(os.path.basename(pool), rate)
            self._record(kind="snapshot", label=label, win=rate, min_win=self.min_win, admitted=admitted, note=reason)
            self.log(f"[pool_gate] {label}: win {'n/a' if rate is None else f'{100 * rate:.1f}%'} -> "
                     f"{'ADDED to the pool' if admitted else 'REJECTED (kept in pool_rejected)'} ({reason})")
            decisions.append((label, admitted))
            self._start_next()
        return decisions

    def finish(self):
        """After training: wait for the running evaluation and decide it; queued snapshots are admitted unevaluated
        (training is over, they only feed the run's evaluation checkpoints)."""
        self.closing = True  # poll() must not start the next queued evaluation
        if self.running is not None:
            self.running[0].wait()
            self.poll()
        for label, staged, pool in self.queue:
            os.replace(staged, pool)
            self._set_weight(os.path.basename(pool), None)
            self._record(kind="snapshot", label=label, win=None, min_win=self.min_win, admitted=True,
                         note="training ended before the evaluation: admitted")
        self.queue = []
