"""Periodic evaluation against the six scripted bots, logged to Weights & Biases.

Every `every_steps` env steps the observer picks the first league/policy snapshot at or
past the boundary and plays it against all bots in a background `eval_matchups`
subprocess (so training is not blocked), then logs win / defeat / crash / timeout rates
under `eval/*` with `eval/env_steps` as the x axis. `run_final_eval` does the same
synchronously for the finished run.

wandb is optional: without an active run (`--wandb` not given) the metrics only go to
the log and to <run_dir>/bot_eval/eval_<steps>.json.
"""

import glob
import json
import os
import re
import subprocess
import sys
from collections import Counter

from sample_factory.algo.runners.runner import AlgoObserver, Runner
from sample_factory.utils.utils import log

_RATE_KEYS = (("win", "victory"), ("defeat", "defeat"), ("timeout", "truncation"))


def _rates(counts):
    n = sum(counts.values())
    if n == 0:
        return {}
    out = {name: counts[key] / n for name, key in _RATE_KEYS}
    out["crash"] = (counts["crash"] + counts["mutual_crash"]) / n
    out["n"] = n
    return out


def summarize_cells(cells):
    """eval_matchups cells -> flat {metric: value}: per bot, per IC and pooled."""
    pooled, by_bot, by_ic = Counter(), {}, {}
    for c in cells:
        pooled.update(c["counts"])
        by_bot.setdefault(c["opponent_label"], Counter()).update(c["counts"])
        by_ic.setdefault(c["ic"], Counter()).update(c["counts"])
    metrics = {}
    for prefix, counts in [("all", pooled)] + [(f"bot/{k.removeprefix('bot_')}", v) for k, v in sorted(by_bot.items())] + [
        (f"ic/{k}", v) for k, v in sorted(by_ic.items())
    ]:
        for name, value in _rates(counts).items():
            metrics[f"eval/{prefix}/{name}"] = value
    return metrics


def _eval_command(config_name, policy_path, out_json, episodes, procs, bots=None):
    """bots: None / "all" = the six scripted bots, or a list of bot names."""
    bot_args = ["--bots"] if bots in (None, "all") else ["--only-bots", *bots]
    return [
        sys.executable, "-m", "tasks.dogfight_sf_scratch.eval_matchups",
        "--config", config_name, "--targets", f"policy={policy_path}",
        *bot_args, "--episodes", str(episodes), "--procs", str(procs), "--out", out_json,
    ]


def log_scalars(scalars, step_name, env_steps):
    """wandb.log of {name: value} against its own x axis `step_name` (no-op without a run)."""
    try:
        import wandb
    except ImportError:
        return
    if wandb.run is None:
        return
    wandb.define_metric(step_name)
    wandb.define_metric(f"{step_name.rsplit('/', 1)[0]}/*", step_metric=step_name)
    wandb.log({**scalars, step_name: env_steps})


def log_metrics(metrics, env_steps):
    """Send to the active wandb run (if any); always echo a one-line summary."""
    log.info(
        f"[bot_eval] @{env_steps}: win {metrics.get('eval/all/win', float('nan')):.3f} "
        f"defeat {metrics.get('eval/all/defeat', float('nan')):.3f} "
        f"crash {metrics.get('eval/all/crash', float('nan')):.3f} "
        f"timeout {metrics.get('eval/all/timeout', float('nan')):.3f}"
    )
    try:
        import wandb
    except ImportError:
        return
    if wandb.run is None:
        return
    wandb.define_metric("eval/env_steps")
    wandb.define_metric("eval/*", step_metric="eval/env_steps")
    wandb.log({**metrics, "eval/env_steps": env_steps})


def _load_cells(out_json):
    with open(out_json) as f:
        return json.load(f)["cells"]


def run_final_eval(config_name, policy_path, out_dir, env_steps, episodes, procs):
    """Blocking evaluation of the finished policy; returns the metrics dict."""
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"eval_final_{env_steps}.json")
    subprocess.run(_eval_command(config_name, policy_path, out_json, episodes, procs), check=True)
    metrics = summarize_cells(_load_cells(out_json))
    log_metrics(metrics, env_steps)
    return metrics


_SNAPSHOT_RE = re.compile(r"snap_(\d+)\.pt$")


def _snapshot_steps(path):
    """env steps of a league snapshot snap_<steps>.pt; None for other pool files (snap_legacy_<name>.pt, Stage 5)"""
    m = _SNAPSHOT_RE.match(os.path.basename(path))
    return int(m.group(1)) if m else None


class BotEvalObserver(AlgoObserver):
    def __init__(self, snapshot_dir, out_dir, config_name, every_steps, episodes, procs, policy_id=0, bots=None):
        self.bots = bots
        self.snapshot_dir = snapshot_dir
        self.out_dir = out_dir
        self.config_name = config_name
        self.every_steps = every_steps
        self.episodes = episodes
        self.procs = procs
        self.policy_id = policy_id
        self.next_boundary = None  # set on the first step (handles resumed runs)
        self.queue = []  # boundaries waiting for a snapshot / a free eval slot
        self.running = None  # (Popen, out_json, snapshot_steps)
        self.last_evaluated = -1

    def on_training_step(self, runner: Runner, training_iteration_since_resume: int) -> None:
        steps = runner.env_steps.get(self.policy_id, 0)
        if self.next_boundary is None:
            self.next_boundary = (steps // self.every_steps + 1) * self.every_steps
        while steps >= self.next_boundary:
            self.queue.append(self.next_boundary)
            self.next_boundary += self.every_steps

        if self.running is not None:
            self._poll()
        self._runner = runner
        if self.running is None and self.queue:
            self._launch()

    def _launch(self):
        boundary = self.queue[0]
        candidates = sorted(
            (p for p in glob.glob(os.path.join(self.snapshot_dir, "snap_*.pt"))
             if _snapshot_steps(p) is not None and _snapshot_steps(p) >= boundary),
            key=_snapshot_steps,
        )
        if not candidates:
            return  # the snapshot for this boundary has not been exported yet
        self.queue.pop(0)
        path = candidates[0]
        steps = _snapshot_steps(path)
        if steps <= self.last_evaluated:
            return
        os.makedirs(self.out_dir, exist_ok=True)
        out_json = os.path.join(self.out_dir, f"eval_{steps:012d}.json")
        cmd = _eval_command(self.config_name, path, out_json, self.episodes, self.procs, self.bots)
        log.info(f"[bot_eval] evaluating snapshot @{steps} (boundary {boundary}) on {self.procs} procs")
        self.running = (subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), out_json, steps)

    def _poll(self):
        proc, out_json, steps = self.running
        code = proc.poll()
        if code is None:
            return
        self.running = None
        if code != 0 or not os.path.exists(out_json):
            log.error(f"[bot_eval] evaluation of snapshot @{steps} failed (exit {code})")
            return
        self.last_evaluated = steps
        self._on_cells(_load_cells(out_json), steps)

    def _on_cells(self, cells, steps):
        log_metrics(summarize_cells(cells), steps)

    def finish(self):
        """Called by train.py once the runner has returned: wait for an in-flight
        evaluation and log it (queued boundaries are dropped; the finished policy gets
        its own final evaluation). Not an on_stop hook: Sample Factory stops its worker
        processes right after that hook and the child would be orphaned."""
        if self.running is not None:
            self.running[0].wait()
            self._poll()


def all_won(cells, min_win_rate=1.0, min_bot_win_rate=None):
    """(passed, win_rate) over every evaluated episode of `cells`; passed needs a pooled win
    rate >= min_win_rate and, at the default 1.0, every single cell fully won. min_bot_win_rate
    (Exp 24.1): also every opponent's own win rate (its cells pooled over the start sets) >= it."""
    wins = sum(c["counts"].get("victory", 0) for c in cells)
    total = sum(sum(c["counts"].values()) for c in cells)
    rate = wins / total if total else 0.0
    passed = rate >= min_win_rate
    if min_bot_win_rate is not None:
        per_bot = {}
        for c in cells:
            w, n = per_bot.get(c["opponent_label"], (0, 0))
            per_bot[c["opponent_label"]] = (w + c["counts"].get("victory", 0), n + sum(c["counts"].values()))
        passed = passed and all(n and w / n >= min_bot_win_rate for w, n in per_bot.values())
    return passed, rate


class EarlyExitObserver(BotEvalObserver):
    """Stop the stage once the policy beats the scripted `bots` every time (win rate >=
    min_win_rate) in `consecutive` evaluations in a row. The evaluations are the same
    background `eval_matchups` runs as BotEvalObserver's (newest snapshot past each
    `every_steps` boundary); on success the training end condition is forced and a
    marker file records why the stage stopped."""

    def __init__(self, snapshot_dir, out_dir, config_name, marker_path, *, bots, every_steps, episodes,
                 consecutive, min_win_rate, procs, policy_id=0, min_bot_win_rate=None):
        super().__init__(snapshot_dir, out_dir, config_name, every_steps, episodes, procs, policy_id, bots=bots)
        self.marker_path = marker_path
        self.consecutive = consecutive
        self.min_win_rate = min_win_rate
        self.min_bot_win_rate = min_bot_win_rate
        self.streak = 0
        self.exited = False

    def _on_cells(self, cells, steps):
        passed, rate = all_won(cells, self.min_win_rate, self.min_bot_win_rate)
        self.streak = self.streak + 1 if passed else 0
        log.info(f"[early_exit] @{steps}: win rate {rate:.3f} vs {self.bots}, streak {self.streak}/{self.consecutive}")
        log_scalars({"early_exit/win_rate": rate, "early_exit/streak": self.streak}, "early_exit/env_steps", steps)
        if self.streak >= self.consecutive and not self.exited:
            self.exited = True
            with open(self.marker_path, "w") as f:
                json.dump({"env_steps": steps, "win_rate": rate, "consecutive": self.consecutive,
                           "bots": self.bots, "min_win_rate": self.min_win_rate,
                           "min_bot_win_rate": self.min_bot_win_rate}, f, indent=1)
            log.info(f"[early_exit] {self.consecutive} evaluations in a row at >= {self.min_win_rate}: stopping the stage")
            self._runner.cfg.train_for_env_steps = 0  # _should_end_training fires on the next iteration
