"""Rollback rules of the sliced league training (ROLLBACK_DESIGN.md, Exp 24.8): scores in, decisions out.

Pure logic, no files, no Sample Factory. The controller (rollback_runner.py) evaluates the policy after every slice and calls
`RollbackEngine.on_eval(step, score)`; `step` is the slice number (1, 2, 3, ...), the controller maps it to env steps. The
engine answers with a `Decision`:

* continue -- train the next slice.
* rollback -- restore the checkpoint (`from_attempt`, `from_step`), train on with `seed` and the log_std raise `delta`.
* forced   -- the rollbacks of this stuck point are used up: restore (`from_attempt`, `from_step`) of the best attempt, accept
              its score as the new reference and go on; the rollback floor moves up to that step.
* stop     -- the last slice is done, or the slice budget is spent.

Rules (the document has the reasoning):
* the reference is the mean of the best `top_k` GOOD scores so far (1 good: that one, 2: both, 3 or more: the best 3);
* an eval is bad when score <= reference - threshold (threshold 0, Exp 24.9f: when score < reference, an equal score is good);
  bad evals do not join the good list; the first eval is good;
* `consecutive` bad evals in a row trigger; the last good eval is the rollback target;
* a stuck point is the step of the trigger; the same trigger step again counts against the same `max_rollbacks`, a trigger at
  another step, or a good eval at or past the stuck step, starts the count again;
* the rollbacks of a stuck point raise log_std by deltas[0], deltas[1], ... (the controller applies them capped, see
  rollback_store.raise_log_std);
* when they are used up, the attempts of that stuck point (the one that first got stuck and the rollbacks) are compared at the
  step right after the target; the best score there wins and becomes the new FLOOR: the rollback target of the next trigger
  unless a later eval is good. The floor is NOT a good eval and the reference never moves because of it: the reference is
  the mean of the best `top_k` good scores of the whole run and only a good eval can raise it (nothing lowers it), so a
  run that settles on a lower level keeps being judged against the best level it has reached.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class RollbackParams:
    threshold: float = 5.0
    consecutive: int = 2
    max_rollbacks: int = 3
    deltas: tuple = (0.0, 0.2, 0.4)
    top_k: int = 3
    end_step: int = 20  # the last slice (training is over after it)
    max_total_slices: int = 57  # budget of slices actually trained, all attempts together (300M env steps / 5.24M)
    base_seed: int = 0

    def __post_init__(self):
        self.deltas = tuple(float(d) for d in self.deltas)
        if len(self.deltas) < self.max_rollbacks:
            raise ValueError(f"rollback: deltas needs max_rollbacks={self.max_rollbacks} entries, got {len(self.deltas)}")
        if self.threshold < 0 or self.consecutive < 1 or self.max_rollbacks < 1 or self.top_k < 1:
            raise ValueError("rollback: threshold >= 0 and consecutive, max_rollbacks, top_k >= 1")
        if self.end_step < 1 or self.max_total_slices < 1:
            raise ValueError("rollback: end_step and max_total_slices >= 1")


@dataclass
class Eval:
    attempt: int
    step: int
    score: float


@dataclass
class Decision:
    kind: str  # continue | rollback | forced | stop
    attempt: int  # the attempt that trains next (rollback / forced: a new one)
    from_attempt: int | None = None
    from_step: int | None = None
    seed: int | None = None
    delta: float = 0.0
    reason: str = ""
    info: dict = field(default_factory=dict)


class RollbackEngine:
    def __init__(self, params: RollbackParams):
        self.p = params
        self.attempt = 0
        self.next_attempt = 1
        self.lineage: list[Eval] = []  # every eval on the current path (good and bad)
        self.good: list[Eval] = []  # the good evals the reference is made of
        self.floor: Eval | None = None  # the eval a forced continuation started from (a rollback target, not a good eval)
        self.bad_run = 0
        self.cycle = {"stuck": None, "attempts": [], "used": 0}
        self.scores: dict[int, dict[int, float]] = {0: {}}  # attempt -> {step: score}, for the forced choice
        self.slices_run = 0

    # ------------------------------------------------------------------ helpers
    def reference(self):
        if not self.good:
            return None
        top = sorted((e.score for e in self.good), reverse=True)[: self.p.top_k]
        return sum(top) / len(top)

    def best(self):
        """The best eval on the current path (the model the run ends with); ties go to the later one."""
        return max(self.lineage, key=lambda e: (e.score, e.step)) if self.lineage else None

    def _new_attempt(self):
        a = self.next_attempt
        self.next_attempt += 1
        self.scores[a] = {}
        return a

    def _truncate(self, step):
        self.lineage = [e for e in self.lineage if e.step <= step]
        self.good = [e for e in self.good if e.step <= step]
        if self.floor is not None and self.floor.step > step:
            self.floor = None

    def _target(self):
        """The rollback target: the later of the last good eval and the floor of the last forced continuation."""
        cands = ([self.good[-1]] if self.good else []) + ([self.floor] if self.floor is not None else [])
        return max(cands, key=lambda e: e.step)

    # ------------------------------------------------------------------ the one entry point
    def on_eval(self, step: int, score: float) -> Decision:
        p = self.p
        self.slices_run += 1
        self.scores[self.attempt][step] = float(score)
        ref = self.reference()
        bad = ref is not None and (score <= ref - p.threshold if p.threshold > 0 else score < ref)
        ev = Eval(self.attempt, step, float(score))
        self.lineage.append(ev)
        info = {"attempt": self.attempt, "step": step, "score": float(score), "reference": ref,
                "diff": None if ref is None else float(score) - ref, "bad": bad}
        if bad:
            self.bad_run += 1
        else:
            self.bad_run = 0
            self.good.append(ev)
            if self.cycle["stuck"] is not None and step >= self.cycle["stuck"]:
                self.cycle = {"stuck": None, "attempts": [], "used": 0}  # got past the stuck point
        info["bad_run"] = self.bad_run
        if self.slices_run >= p.max_total_slices:
            return Decision("stop", self.attempt, reason="slice budget spent", info=info)
        if self.bad_run >= p.consecutive:
            return self._trigger(step, info)
        if step >= p.end_step:
            return Decision("stop", self.attempt, reason="training finished", info=info)
        return Decision("continue", self.attempt, info=info)

    def _trigger(self, step, info):
        p = self.p
        self.bad_run = 0
        if self.cycle["stuck"] != step:
            self.cycle = {"stuck": step, "attempts": [self.attempt], "used": 0}
        target = self._target()  # the first eval is always good, so there is always a good eval or a floor
        info = {**info, "stuck": step, "target_attempt": target.attempt, "target_step": target.step,
                "rollbacks_used": self.cycle["used"]}
        if self.cycle["used"] < p.max_rollbacks:
            used = self.cycle["used"]
            self.cycle["used"] += 1
            new = self._new_attempt()
            self.cycle["attempts"].append(new)
            self._truncate(target.step)
            self.attempt = new
            return Decision("rollback", new, from_attempt=target.attempt, from_step=target.step, seed=p.base_seed + new,
                            delta=p.deltas[used], reason=f"rollback {used + 1}/{p.max_rollbacks} at stuck step {step}",
                            info=info)
        # forced continuation: the best attempt at the step right after the target
        later = sorted(s for s in self.scores[self.attempt] if s > target.step)
        base = later[0]
        cands = [(self.scores[a][base], -a, a) for a in self.cycle["attempts"] if base in self.scores.get(a, {})]
        score, _, chosen = max(cands)
        new = self._new_attempt()
        self._truncate(target.step)
        accepted = Eval(chosen, base, score)
        self.lineage.append(accepted)
        self.floor = accepted  # the next target at the earliest; the good list and so the reference stay as they were
        self.cycle = {"stuck": None, "attempts": [], "used": 0}
        self.attempt = new
        info = {**info, "forced_base_step": base, "forced_scores": {a: self.scores[a][base] for _, _, a in cands}}
        return Decision("forced", new, from_attempt=chosen, from_step=base, seed=p.base_seed + new, delta=0.0,
                        reason=f"rollbacks used up at stuck step {step}: continue from attempt {chosen} at step {base}",
                        info=info)

    # ------------------------------------------------------------------ the controller's state file
    def to_dict(self):
        return {"params": asdict(self.p), "attempt": self.attempt, "next_attempt": self.next_attempt,
                "lineage": [asdict(e) for e in self.lineage], "good": [asdict(e) for e in self.good],
                "floor": None if self.floor is None else asdict(self.floor), "bad_run": self.bad_run, "cycle": self.cycle,
                "scores": {str(a): {str(s): v for s, v in d.items()} for a, d in self.scores.items()},
                "slices_run": self.slices_run}

    @classmethod
    def from_dict(cls, d):
        e = cls(RollbackParams(**d["params"]))
        e.attempt, e.next_attempt = d["attempt"], d["next_attempt"]
        e.lineage = [Eval(**x) for x in d["lineage"]]
        e.good = [Eval(**x) for x in d["good"]]
        e.floor = Eval(**d["floor"]) if d.get("floor") else None
        e.bad_run, e.cycle, e.slices_run = d["bad_run"], d["cycle"], d["slices_run"]
        e.scores = {int(a): {int(s): v for s, v in x.items()} for a, x in d["scores"].items()}
        return e

    def dumps(self):
        return json.dumps(self.to_dict())

    @classmethod
    def loads(cls, text):
        return cls.from_dict(json.loads(text))
