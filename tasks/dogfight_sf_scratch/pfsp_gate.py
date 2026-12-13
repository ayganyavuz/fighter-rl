"""PFSP gate (Exp 24.4, SELFPLAY_DESIGN.md): the league pool is drawn with P = 0.5 * P_bot + 0.5 * P_PFSP.

No Sample Factory import (unit-tested anywhere, test_pfsp_gate.py); league.LeagueSnapshotObserver drives it with the interface of
pool_gate.PoolGate (staging_dir, submit, poll, check, finish).

  * P_bot, how strong a pool member is: its win rate against the pure pursuit bot, the lead pursuit bot and the six old scripted
    bots (three groups, `bot_episodes` each, rounded up to a whole number per bot), measured once, when the member joins. Its
    weight is max(mean of the three rates - bot_base, bot_floor).
  * P_PFSP, how hard a member is for the learner NOW: every snapshot (every league_snapshot_freq steps) plays every member of the
    pool (`episodes` each). p = the win rate (victory + the opponent's crash; a timeout or a collision is no win) is blended into
    the member's running p (smoothing * new + (1 - smoothing) * old; a member starts at `prior`), the weight is
    max((1 - p)^power, floor).
  * Exp 24.7, `anchor_min_share`: the learner's start policy (INIT_NAME) is an anchor that never leaves the pool: its share is
    pool_weights.anchor_share(n, anchor_min_share) = max(anchor_min_share, 1 / n) of the pool draws, fixed, outside P_bot, P_PFSP
    and the cap; the other members share the rest as below. It is still measured every round (the jsonl shows the learner's
    win rate against it, a drift tracker) but that does not touch its share. None (default): no anchor, as in Exp 24.4 - 24.6.
  * Both weights are normalised, mixed (mix_bot, 1 - mix_bot), capped per member (pool_weights.cap_shares, max_share) and written
    as <run_dir>/pool_weights.json, which the env workers read at each reset: the env needs nothing PFSP-specific. The details are
    in <run_dir>/pfsp_state.json, every round is appended to <run_dir>/pfsp_gate.jsonl.
  * A snapshot is exported into <run_dir>/pool_staging/ (env workers never see it), evaluated in the background by pfsp_eval.py
    (clean env, the config's evaluation rules, 180 s, the same paired starts for every opponent, start sets in the training ratio,
    deterministic policies), one evaluation at a time (queue), and moves to the pool when the result is in. Nobody is rejected.
    If an evaluation cannot be run or read the snapshot is ADMITTED, loudly: it then has no bot score (the median weight of the
    others) and the p's stay as they were.
  * `check` (blocking, before training, every core idle) does the first round for the seed opponents and the learner's start policy.
"""

import glob
import json
import os
import subprocess
import sys
import time

from tasks.dogfight_sf_scratch import pool_weights

WIN = ("victory", "opp_crash")
SEED_BASE = 20261017  # the base of the Exp 23 grids, as pool_gate
IC_MIX = {"random": 0.55, "offensive": 0.10, "neutral": 0.15, "defensive": 0.20}  # SelfPlayDogfightEnv.IC_MIXED_* (tested)
BOT_GROUPS = {
    "pure": ("pure_pursuit",),
    "lead": ("lead_pursuit",),
    "scripted": ("straight", "weaving", "defensive", "aggressive", "jinking", "break_extend"),
}
DEFAULTS = dict(mix_bot=0.5, bot_base=0.7, bot_floor=0.02, bot_episodes=100, power=2.0, floor=0.02, episodes=60,
                smoothing=0.5, prior=0.5, max_share=0.25, anchor_min_share=None)
INIT_NAME = "snap_000000000000.pt"  # the learner's start policy in the pool
LEARNER_START = "learner_start"  # its label as the target of the first round


def split_episodes(n, mix=None):
    """n episodes over the start sets in the ratio of `mix` (the training ratio); largest remainder, the counts add up to n."""
    mix = mix or IC_MIX
    raw = {ic: n * w for ic, w in mix.items()}
    counts = {ic: int(v) for ic, v in raw.items()}
    for ic in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[: n - sum(counts.values())]:
        counts[ic] += 1
    return counts


def bot_label(behavior):
    return f"bot_{behavior}"


def _per_bot(episodes, bots):
    return -(-int(episodes) // len(bots))  # rounded up: 100 episodes over the six old bots are 17 each


def make_job(target, target_path, opponent, opponent_path, n):
    return {"target": target, "target_path": target_path, "opponent": opponent, "opponent_path": opponent_path,
            "episodes": split_episodes(n)}


def bot_jobs(target, target_path, episodes):
    """The target against every bot of the three groups."""
    return [make_job(target, target_path, bot_label(b), f"bot:{b}", _per_bot(episodes, bots))
            for bots in BOT_GROUPS.values() for b in bots]


def win_counts(jsonl_path):
    """{(target label, opponent label): (wins, episodes)} from a pfsp_eval results file."""
    out = {}
    if not os.path.exists(jsonl_path):
        return out
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["target"], r["opponent"])
            w, n = out.get(key, (0, 0))
            out[key] = (w + sum(r["counts"].get(k, 0) for k in WIN), n + sum(r["counts"].values()))
    return out


def bot_rates(counts, target, episodes):
    """{group: the target's win rate against the group's bots, None if episodes are missing}."""
    rates = {}
    for group, bots in BOT_GROUPS.items():
        pairs = [counts.get((target, bot_label(b)), (0, 0)) for b in bots]
        wins, n = sum(w for w, _ in pairs), sum(k for _, k in pairs)
        rates[group] = wins / n if n >= _per_bot(episodes, bots) * len(bots) else None
    return rates


def bot_score(rates):
    """Mean of the group rates; None unless all three groups were played."""
    return None if None in rates.values() else sum(rates.values()) / len(rates)


def eval_command(spec_path, out_path, workers):
    return [sys.executable, "-m", "tasks.dogfight_sf_scratch.pfsp_eval", "run", "--spec", spec_path, "--out", out_path,
            "--workers", str(workers)]


class PfspGate:
    DEFAULTS = DEFAULTS

    def __init__(self, run_dir, config_name, pool_dir, weights_file, workers, params=None, launch=subprocess.Popen,
                 run=subprocess.run, log=print):
        unknown = set(params or {}) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"pfsp: unknown keys {sorted(unknown)}")
        self.p = {**self.DEFAULTS, **(params or {})}
        self.run_dir, self.config_name, self.pool_dir = run_dir, config_name, pool_dir
        self.weights_file, self.workers = weights_file, int(workers)
        self.launch, self.run, self.log = launch, run, log
        self.work_dir = os.path.join(run_dir, "pfsp_gate")
        self.staging_dir = os.path.join(run_dir, "pool_staging")
        self.record_path = os.path.join(run_dir, "pfsp_gate.jsonl")
        self.state_path = os.path.join(run_dir, "pfsp_state.json")
        for d in (self.work_dir, self.staging_dir):
            os.makedirs(d, exist_ok=True)
        self.members = {}  # pool file name -> {"bot": mean group win rate or None, "p": the learner's running win rate}
        self.queue = []  # (label, staged path, pool path)
        self.running = None  # (process, label, staged path, pool path, results file, opponent names, start time)
        self.closing = False  # set by finish()

    # ------------------------------------------------------------------ what is measured (team_pfsp_gate overrides these)
    def _strength_jobs(self, target, target_path):
        """The matches that measure how strong `target` is (1v1: against the bots)."""
        return bot_jobs(target, target_path, self.p["bot_episodes"])

    def _strength(self, counts, target):
        """(strength or None, its details) of `target` from the results."""
        rates = bot_rates(counts, target, self.p["bot_episodes"])
        return bot_score(rates), rates

    def _strength_weight(self, score):
        return pool_weights.weight_of(score, self.p["bot_base"], self.p["bot_floor"])

    def _member_jobs(self, target, target_path, name, member_path):
        """`target` against the pool member `name` (the learner's win rate against it)."""
        return [make_job(target, target_path, name, member_path, self.p["episodes"])]

    def _command(self, spec_path, out_path, workers):
        return eval_command(spec_path, out_path, workers)

    def _counts(self, out_path):
        return win_counts(out_path)

    # ------------------------------------------------------------------ helpers
    def _prepare(self, jobs, tag):
        spec_path = os.path.join(self.work_dir, f"{tag}.json")
        out_path = os.path.join(self.work_dir, f"{tag}.jsonl")
        if os.path.exists(out_path):
            os.remove(out_path)
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump({"config": self.config_name, "seed": SEED_BASE, "jobs": jobs}, f, indent=1)
        return spec_path, out_path

    def _record(self, **rec):
        with open(self.record_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def _blend(self, name, measured):
        """The running p of a member after one more measurement (None: nothing measured, p stays)."""
        if measured is not None:
            s = self.p["smoothing"]
            self.members[name]["p"] = s * measured + (1.0 - s) * self.members[name]["p"]

    def _measured(self, counts, target, names):
        """{opponent name: the target's win rate against it} for the opponents with all their episodes in."""
        need = self.p["episodes"]
        return {name: counts[(target, name)][0] / counts[(target, name)][1] for name in names
                if counts.get((target, name), (0, 0))[1] >= need}

    def weights(self):
        """({name: sampling probability}, {name: the numbers behind it}) of the members now."""
        p, names = self.p, sorted(self.members)
        w_bot = {n: None if self.members[n]["bot"] is None else self._strength_weight(self.members[n]["bot"]) for n in names}
        known = sorted(w for w in w_bot.values() if w is not None)
        fill = float(known[len(known) // 2]) if known else 1.0  # a member without a bot score: the median of the others
        w_bot = {n: fill if w is None else w for n, w in w_bot.items()}
        w_pfsp = {n: pool_weights.pfsp_weight(self.members[n]["p"], p["power"], p["floor"]) for n in names}
        anchor = INIT_NAME if p["anchor_min_share"] is not None and INIT_NAME in self.members else None
        rest = [n for n in names if n != anchor]
        if anchor is not None and not rest:
            probs = {anchor: 1.0}  # the first 5M steps: the anchor is the whole pool
        else:
            parts = [(p["mix_bot"], pool_weights.normalised({n: w_bot[n] for n in rest})),
                     (1.0 - p["mix_bot"], pool_weights.normalised({n: w_pfsp[n] for n in rest}))]
            probs = pool_weights.cap_shares(pool_weights.mixture(parts), p["max_share"])
            if anchor is not None:
                share = pool_weights.anchor_share(len(names), p["anchor_min_share"])
                probs = {**{n: (1.0 - share) * v for n, v in probs.items()}, anchor: share}
        detail = {n: {"bot": self.members[n]["bot"], "p": self.members[n]["p"], "w_bot": w_bot[n], "w_pfsp": w_pfsp[n],
                      "share": probs[n]} for n in names}
        return probs, detail

    def _publish(self):
        probs, detail = self.weights()
        pool_weights.write_weights(self.weights_file, probs)
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(detail, f, indent=1)
        top = max(probs, key=probs.get)
        self.log(f"[pfsp_gate] sampling weights: {len(probs)} pool members, effective pool size "
                 f"{pool_weights.effective_size(list(probs.values())):.1f}, largest share {top} {100 * probs[top]:.1f}%")

    def load_state(self):
        """Resume (Exp 24.8, sliced training): the members and their numbers from pfsp_state.json, as the last publish wrote
        them; members whose snapshot is no longer in the pool are dropped. Publishes the sampling weights again."""
        with open(self.state_path, encoding="utf-8") as f:
            detail = json.load(f)
        self.members = {n: {"bot": d["bot"], "p": d["p"]} for n, d in detail.items()
                        if os.path.exists(os.path.join(self.pool_dir, n))}
        if INIT_NAME not in self.members and self.p["anchor_min_share"] is not None:
            raise ValueError(f"pfsp resume: the anchor {INIT_NAME} is not among the members of {self.state_path}")
        self._publish()

    def submit_staged(self):
        """Resume: snapshots a finished slice left in pool_staging go through the gate now, the evaluation overlapping the
        training of this slice as in an ordinary run. Returns their labels."""
        labels = []
        for path in sorted(glob.glob(os.path.join(self.staging_dir, "snap_*.pt"))):
            label = os.path.splitext(os.path.basename(path))[0]
            self.submit(label, path, os.path.join(self.pool_dir, os.path.basename(path)))
            labels.append(label)
        return labels

    # ------------------------------------------------------------------ the first round, before training
    def _extra_check_jobs(self):
        return []

    def _after_check(self, counts):
        pass

    def check(self, paths, workers=None, exempt=()):
        """Blocking: every seed opponent in `paths` plays the bots, and the learner's start policy (the single path in `exempt`,
        the init policy) plays all of them. Nobody is rejected. Returns {path: (bot score or None, True)}."""
        if len(list(exempt)) != 1:
            raise ValueError("PfspGate.check: `exempt` must be the learner's start policy")
        init = list(exempt)[0]
        sources = {INIT_NAME if path == init else f"snap_legacy_{os.path.splitext(os.path.basename(path))[0]}.pt": path
                   for path in paths}
        jobs = [j for name, src in sources.items() for j in self._strength_jobs(name, src)]
        jobs += [j for name, src in sources.items() for j in self._member_jobs(LEARNER_START, init, name, src)]
        jobs += self._extra_check_jobs()
        spec_path, out_path = self._prepare(jobs, "seeds")
        t0 = time.time()
        code = self.run(self._command(spec_path, out_path, workers or self.workers), stdout=subprocess.DEVNULL).returncode
        counts = self._counts(out_path) if code == 0 else {}
        self._after_check(counts)
        measured = self._measured(counts, LEARNER_START, sources)
        result = {}
        for name, src in sources.items():
            score, rates = self._strength(counts, name)
            self.members[name] = {"bot": score, "p": self.p["prior"]}
            self._blend(name, measured.get(name))
            result[src] = (score, True)
            note = "ok" if code == 0 and score is not None and name in measured else \
                f"evaluation failed or incomplete (exit {code}): no bot score / p, the prior stays"
            self._record(kind="seed", label=name, path=src, bot=score, bot_rates=rates, p_measured=measured.get(name),
                         p=self.members[name]["p"], seconds=round(time.time() - t0), note=note)
            self.log(f"[pfsp_gate] seed {name}: bots {'n/a' if score is None else f'{100 * score:.1f}%'}, learner start wins "
                     f"{'n/a' if name not in measured else f'{100 * measured[name]:.1f}%'} ({note})")
        self._publish()
        return result

    # ------------------------------------------------------------------ snapshots during training
    def submit(self, label, staged_path, pool_path):
        self.queue.append((label, staged_path, pool_path))
        self._start_next()

    def _start_next(self):
        if self.closing or self.running is not None or not self.queue:
            return
        label, staged, pool = self.queue.pop(0)
        names = sorted(self.members)  # the opponents are the members at the moment the evaluation starts
        jobs = self._strength_jobs(label, staged)
        jobs += [j for name in names for j in self._member_jobs(label, staged, name, os.path.join(self.pool_dir, name))]
        spec_path, out_path = self._prepare(jobs, label)
        with open(os.path.join(self.work_dir, f"{label}.log"), "w") as log_file:  # the child keeps its own copy
            proc = self.launch(self._command(spec_path, out_path, self.workers), stdout=subprocess.DEVNULL, stderr=log_file)
        self.running = (proc, label, staged, pool, out_path, names, time.time())
        self.log(f"[pfsp_gate] evaluating {label}: {len(jobs)} matchups ({len(names)} pool members + the bots) on "
                 f"{self.workers} workers")

    def poll(self):
        """Call every training step: finish the running evaluation if it is done and start the next one. Returns the
        (label, True) decisions made by this call."""
        decisions = []
        if self.running is not None and self.running[0].poll() is not None:
            proc, label, staged, pool, out_path, names, t0 = self.running
            self.running = None
            counts = self._counts(out_path) if proc.returncode == 0 else {}
            measured = self._measured(counts, label, names)
            score, rates = self._strength(counts, label)
            ok = proc.returncode == 0 and score is not None and len(measured) == len(names)
            note = "ok" if ok else f"evaluation failed or incomplete (exit {proc.returncode}): admitted"
            for name, rate in measured.items():
                self._blend(name, rate)
            os.replace(staged, pool)
            self.members[os.path.basename(pool)] = {"bot": score, "p": self.p["prior"]}
            self._publish()
            self._record(kind="snapshot", label=label, bot=score, bot_rates=rates, measured=measured,
                         p={n: self.members[n]["p"] for n in sorted(self.members)}, seconds=round(time.time() - t0), note=note)
            self.log(f"[pfsp_gate] {label}: bots {'n/a' if score is None else f'{100 * score:.1f}%'}, "
                     f"{len(measured)}/{len(names)} members measured, joined the pool in {time.time() - t0:.0f} s ({note})")
            decisions.append((label, True))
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
            self.members[os.path.basename(pool)] = {"bot": None, "p": self.p["prior"]}
            self._record(kind="snapshot", label=label, bot=None, note="training ended before the evaluation: admitted")
        self.queue = []
        if self.members:
            self._publish()
