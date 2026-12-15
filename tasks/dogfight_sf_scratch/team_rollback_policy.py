"""Rollback rules of the team curriculum (Exp 29, TEAM_CHANGES_EXP28.md sections 9.5 and 9.7): scores in, decisions out.

Pure logic, no files. The controller (team_rollback_runner.py) evaluates every slice twice, the team score (c1) and the 1v1
score (c2), and calls `TeamRollbackEngine.on_eval(step, team, v1)`; `step` is the slice number within the stage (1, 2, ...).

References (the 1v1 engine's rule, one per score): the mean of the best `top_k` accepted scores, of the whole curriculum
(they carry over from stage to stage), starting with T0's scores (`init_references`).

A slice is accepted when both hold:
  1. team >= team reference;
  2. v1 >= v1 reference - min(max_v1_drop, team - team reference): the 1v1 may lose at most what the team gained in that
     slice over its reference, and never more than max_v1_drop.

Decisions:
* continue   -- accepted; train the next slice.
* stage_done -- accepted and it was the stage's last slice (`slices`).
* rollback   -- rejected: restore (`from_attempt`, `from_step`), the last accepted (or forced) point of the stage; step 0 is
                the stage's start. Train again with `seed` and the log_std raise `delta` (deltas[0], [1], [2]).
* forced     -- the first slice of a stage was rejected `max_rollbacks` + 1 times: the stage is not skipped, it goes on from
                the best of these attempts (among those passing rule 2 the highest team score, else the highest 1v1 score).
                A forced slice is not accepted: it joins neither reference nor the stage's best.
* stage_end  -- a later slice was rejected `max_rollbacks` + 1 times: the stage ends here.

The stage's output (`output()`) is its last accepted slice; None when it accepted none. `best` (the accepted slice with the
highest team score) is kept for the logs only: the highest of a few noisy measurements is the luckiest one (Exp 29 T1:
15M 55.0 against 49.5 / 51.5 at 20M / 25M), so it was the output only until Exp 29 T2.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class TeamRollbackParams:
    slices: int = 5
    max_rollbacks: int = 3
    deltas: tuple = (0.0, 0.2, 0.4)
    top_k: int = 3
    max_v1_drop: float = 5.0
    base_seed: int = 0

    def __post_init__(self):
        self.deltas = tuple(float(d) for d in self.deltas)
        if len(self.deltas) < self.max_rollbacks or self.slices < 1 or self.max_rollbacks < 1 or self.top_k < 1 \
                or self.max_v1_drop < 0:
            raise ValueError("team rollback: slices, max_rollbacks, top_k >= 1, a delta per rollback, max_v1_drop >= 0")


@dataclass
class Slice:
    attempt: int
    step: int
    team: float
    v1: float


@dataclass
class Decision:
    kind: str  # continue | stage_done | rollback | forced | stage_end
    attempt: int  # the attempt that trains next
    from_attempt: int | None = None
    from_step: int | None = None
    seed: int | None = None
    delta: float = 0.0
    reason: str = ""
    info: dict = field(default_factory=dict)


def _mean_top(values, k):
    top = sorted(values, reverse=True)[:k]
    return sum(top) / len(top)


class TeamRollbackEngine:
    def __init__(self, params: TeamRollbackParams):
        self.p = params
        self.team_good: list[float] = []
        self.v1_good: list[float] = []
        self.stage = 0
        self._new_stage_state()

    def _new_stage_state(self):
        self.attempt, self.next_attempt = 0, 1
        self.target = (None, 0)  # (attempt, step) the next rollback restores; step 0 = the stage's start
        self.point = {"step": None, "attempts": [], "used": 0}
        self.best: Slice | None = None
        self.accepted: list[Slice] = []

    # ------------------------------------------------------------------ references
    def init_references(self, team, v1):
        """T0's scores: the first entries of both references."""
        self.team_good, self.v1_good = [float(team)], [float(v1)]

    def team_reference(self):
        return _mean_top(self.team_good, self.p.top_k)

    def v1_reference(self):
        return _mean_top(self.v1_good, self.p.top_k)

    def v1_floor(self, team):
        return self.v1_reference() - min(self.p.max_v1_drop, max(0.0, float(team) - self.team_reference()))

    def seed_of(self, attempt):
        return self.p.base_seed + 200 * self.stage + attempt

    # ------------------------------------------------------------------ stages
    def start_stage(self, stage):
        """A new stage: the references stay, everything else starts again."""
        self.stage = int(stage)
        self._new_stage_state()

    # ------------------------------------------------------------------ the one entry point
    def on_eval(self, step, team, v1) -> Decision:
        if not self.team_good:
            raise RuntimeError("init_references first (T0's scores)")
        team, v1 = float(team), float(v1)
        t_ref, v_ref, floor = self.team_reference(), self.v1_reference(), self.v1_floor(team)
        ok_team, ok_v1 = team >= t_ref, v1 >= floor
        info = {"stage": self.stage, "attempt": self.attempt, "step": step, "team": team, "v1": v1, "team_ref": t_ref,
                "v1_ref": v_ref, "v1_floor": floor, "ok_team": ok_team, "ok_v1": ok_v1}
        if self.point["step"] != step:
            self.point = {"step": step, "attempts": [], "used": 0}
        self.point["attempts"].append([self.attempt, team, v1, ok_v1])
        if ok_team and ok_v1:
            s = Slice(self.attempt, step, team, v1)
            self.team_good.append(team)
            self.v1_good.append(v1)
            self.accepted.append(s)
            if self.best is None or team >= self.best.team:
                self.best = s
            self.target = (self.attempt, step)
            self.point = {"step": None, "attempts": [], "used": 0}
            if step >= self.p.slices:
                return Decision("stage_done", self.attempt, reason="the stage's last slice was accepted", info=info)
            return Decision("continue", self.attempt, reason="accepted", info=info)
        why = "team below its reference" if not ok_team else "1v1 below its floor"
        if self.point["used"] < self.p.max_rollbacks:
            used = self.point["used"]
            self.point["used"] += 1
            new = self._new_attempt()
            from_attempt, from_step = self.target
            return Decision("rollback", new, from_attempt=from_attempt, from_step=from_step, seed=self.seed_of(new),
                            delta=self.p.deltas[used], reason=f"{why}: rollback {used + 1}/{self.p.max_rollbacks}",
                            info=info)
        if step == 1:  # the stage's first slice is never skipped: go on from the best attempt
            passing = [a for a in self.point["attempts"] if a[3]]
            chosen = max(passing, key=lambda a: (a[1], a[0])) if passing else max(self.point["attempts"],
                                                                                  key=lambda a: (a[2], a[0]))
            info = {**info, "forced_from": chosen[0], "forced_attempts": self.point["attempts"]}
            self.target = (chosen[0], step)
            self.point = {"step": None, "attempts": [], "used": 0}
            new = self._new_attempt()
            if step >= self.p.slices:
                return Decision("stage_done", new, reason="forced on the stage's only slice", info=info)
            return Decision("forced", new, from_attempt=chosen[0], from_step=step, seed=self.seed_of(new), delta=0.0,
                            reason=f"{why}: rollbacks used up on the first slice, continue from attempt {chosen[0]}",
                            info=info)
        return Decision("stage_end", self.attempt, reason=f"{why}: rollbacks used up at slice {step}", info=info)

    def output(self):
        """The stage's output: its last accepted slice (a forced slice is not accepted), None when it accepted none."""
        return self.accepted[-1] if self.accepted else None

    def _new_attempt(self):
        a = self.next_attempt
        self.next_attempt += 1
        self.attempt = a
        return a

    # ------------------------------------------------------------------ the controller's state file
    def to_dict(self):
        return {"params": asdict(self.p), "team_good": self.team_good, "v1_good": self.v1_good, "stage": self.stage,
                "attempt": self.attempt, "next_attempt": self.next_attempt, "target": list(self.target),
                "point": self.point, "best": None if self.best is None else asdict(self.best),
                "accepted": [asdict(s) for s in self.accepted]}

    @classmethod
    def from_dict(cls, d):
        e = cls(TeamRollbackParams(**d["params"]))
        e.team_good, e.v1_good, e.stage = list(d["team_good"]), list(d["v1_good"]), d["stage"]
        e.attempt, e.next_attempt = d["attempt"], d["next_attempt"]
        e.target, e.point = tuple(d["target"]), d["point"]
        e.best = Slice(**d["best"]) if d["best"] else None
        e.accepted = [Slice(**s) for s in d["accepted"]]
        return e
