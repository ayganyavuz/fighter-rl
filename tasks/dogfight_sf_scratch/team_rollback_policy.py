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

Options of Exp 33 (all off by default: the rules above):
* forced_every_slice -- the 1v1 engine's forced continuation (rollback_policy.py): whatever slice runs out of rollbacks, training
  goes on from the best of its attempts, there is no stage_end. Best = the highest team score among the attempts that pass
  every rule but the first; when none does, the highest team score of all.
* team_drop -- rule 1 becomes team >= team reference - team_drop (0: the rule above).
* clean and noisy scores (`parts` of on_eval: team_clean, team_noisy, v1_clean, v1_noisy; team and v1 are then their means):
  3. noisy_drop: team_noisy >= its own reference (the mean of the best `top_k` accepted ones) - noisy_drop;
  4. clean_drop: team_clean and v1_clean >= the start policy's (init_references) - clean_drop, a fixed floor.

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
    forced_every_slice: bool = False
    team_drop: float = 0.0
    noisy_drop: float | None = None
    clean_drop: float | None = None

    def __post_init__(self):
        self.deltas = tuple(float(d) for d in self.deltas)
        if any(d is not None and d < 0 for d in (self.noisy_drop, self.clean_drop)):
            raise ValueError("team rollback: noisy_drop and clean_drop >= 0 (or None)")
        if self.team_drop < 0:
            raise ValueError("team rollback: team_drop >= 0")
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
        self.noisy_good: list[float] = []  # team_noisy of the accepted slices
        self.start_clean: list[float] | None = None  # [team, v1] of the start policy without noise
        self.stage = 0
        self._new_stage_state()

    def _new_stage_state(self):
        self.attempt, self.next_attempt = 0, 1
        self.target = (None, 0)  # (attempt, step) the next rollback restores; step 0 = the stage's start
        self.point = {"step": None, "attempts": [], "used": 0}
        self.best: Slice | None = None
        self.accepted: list[Slice] = []

    # ------------------------------------------------------------------ references
    def init_references(self, team, v1, parts=None):
        """T0's scores: the first entries of both references."""
        self._check_parts(parts)
        self.team_good, self.v1_good = [float(team)], [float(v1)]
        if parts is not None:
            self.noisy_good = [float(parts["team_noisy"])]
            self.start_clean = [float(parts["team_clean"]), float(parts["v1_clean"])]

    def _check_parts(self, parts):
        if parts is None and (self.p.noisy_drop is not None or self.p.clean_drop is not None):
            raise ValueError("noisy_drop / clean_drop need the clean and noisy scores (parts)")

    def _extra_rules(self, parts):
        """Rules 3 and 4: ({name: passed}, the bars for the log)."""
        ok, bars = {}, {}
        if self.p.noisy_drop is not None:
            bars["noisy_floor"] = _mean_top(self.noisy_good, self.p.top_k) - self.p.noisy_drop
            ok["noisy team below its floor"] = float(parts["team_noisy"]) >= bars["noisy_floor"]
        if self.p.clean_drop is not None:
            bars["clean_team_floor"], bars["clean_v1_floor"] = (s - self.p.clean_drop for s in self.start_clean)
            ok["clean team below its floor"] = float(parts["team_clean"]) >= bars["clean_team_floor"]
            ok["clean 1v1 below its floor"] = float(parts["v1_clean"]) >= bars["clean_v1_floor"]
        return ok, bars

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
    def on_eval(self, step, team, v1, parts=None) -> Decision:
        if not self.team_good:
            raise RuntimeError("init_references first (T0's scores)")
        self._check_parts(parts)
        team, v1 = float(team), float(v1)
        t_ref, v_ref, floor = self.team_reference(), self.v1_reference(), self.v1_floor(team)
        ok_team, ok_v1 = team >= t_ref - self.p.team_drop, v1 >= floor
        info = {"stage": self.stage, "attempt": self.attempt, "step": step, "team": team, "v1": v1, "team_ref": t_ref,
                "team_floor": t_ref - self.p.team_drop,
                "v1_ref": v_ref, "v1_floor": floor, "ok_team": ok_team, "ok_v1": ok_v1}
        extra, bars = self._extra_rules(parts)
        ok_guards = ok_v1 and all(extra.values())
        if parts is not None:
            info = {**info, **{k: float(v) for k, v in parts.items()}, **bars}
        if self.point["step"] != step:
            self.point = {"step": step, "attempts": [], "used": 0}
        self.point["attempts"].append([self.attempt, team, v1, ok_guards])
        if ok_team and ok_guards:
            s = Slice(self.attempt, step, team, v1)
            self.team_good.append(team)
            self.v1_good.append(v1)
            if parts is not None:
                self.noisy_good.append(float(parts["team_noisy"]))
            self.accepted.append(s)
            if self.best is None or team >= self.best.team:
                self.best = s
            self.target = (self.attempt, step)
            self.point = {"step": None, "attempts": [], "used": 0}
            if step >= self.p.slices:
                return Decision("stage_done", self.attempt, reason="the stage's last slice was accepted", info=info)
            return Decision("continue", self.attempt, reason="accepted", info=info)
        why = ("team below its floor" if self.p.team_drop else "team below its reference") if not ok_team else "1v1 below its floor" if not ok_v1 \
            else next(name for name, passed in extra.items() if not passed)
        if self.point["used"] < self.p.max_rollbacks:
            used = self.point["used"]
            self.point["used"] += 1
            new = self._new_attempt()
            from_attempt, from_step = self.target
            return Decision("rollback", new, from_attempt=from_attempt, from_step=from_step, seed=self.seed_of(new),
                            delta=self.p.deltas[used], reason=f"{why}: rollback {used + 1}/{self.p.max_rollbacks}",
                            info=info)
        if step == 1 or self.p.forced_every_slice:  # never skipped: go on from the best attempt
            passing = [a for a in self.point["attempts"] if a[3]]
            fallback = 1 if self.p.forced_every_slice else 2  # none passes: the highest team score (Exp 29: 1v1 score)
            chosen = max(passing, key=lambda a: (a[1], a[0])) if passing else max(self.point["attempts"],
                                                                                  key=lambda a: (a[fallback], a[0]))
            info = {**info, "forced_from": chosen[0], "forced_attempts": self.point["attempts"]}
            self.target = (chosen[0], step)
            self.point = {"step": None, "attempts": [], "used": 0}
            new = self._new_attempt()
            if step >= self.p.slices:
                return Decision("stage_done", new, reason=f"{why}: forced on the stage's last slice", info=info)
            return Decision("forced", new, from_attempt=chosen[0], from_step=step, seed=self.seed_of(new), delta=0.0,
                            reason=f"{why}: rollbacks used up at slice {step}, continue from attempt {chosen[0]}",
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
        return {"params": asdict(self.p), "team_good": self.team_good, "v1_good": self.v1_good,
                "noisy_good": self.noisy_good, "start_clean": self.start_clean, "stage": self.stage,
                "attempt": self.attempt, "next_attempt": self.next_attempt, "target": list(self.target),
                "point": self.point, "best": None if self.best is None else asdict(self.best),
                "accepted": [asdict(s) for s in self.accepted]}

    @classmethod
    def from_dict(cls, d):
        e = cls(TeamRollbackParams(**d["params"]))
        e.team_good, e.v1_good, e.stage = list(d["team_good"]), list(d["v1_good"]), d["stage"]
        e.noisy_good, e.start_clean = list(d.get("noisy_good", [])), d.get("start_clean")
        e.attempt, e.next_attempt = d["attempt"], d["next_attempt"]
        e.target, e.point = tuple(d["target"]), d["point"]
        e.best = Slice(**d["best"]) if d["best"] else None
        e.accepted = [Slice(**s) for s in d["accepted"]]
        return e
