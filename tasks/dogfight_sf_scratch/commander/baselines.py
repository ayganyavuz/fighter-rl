"""Non-RL baseline commanders (Exp 26 / 27 evaluation and AIAA SciTech baselines).

All baselines share the same frozen low-level aircraft policy (e.g. Exp 25 T4) and assign one living enemy target
per living friendly aircraft at the commander's decision cadence:

- RuleMixedCommander: mirrors TeamDogfightEnv's built-in rule (50% nearest, 25% most threatening, 25% random,
  held 10-20 s, retarget immediately when the current target dies).
- RuleNearestCommander: greedy nearest living enemy (re-evaluated every decision step).
- RuleThreatCommander: greedy most threatening enemy (smallest opponent ATA toward any living friendly aircraft,
  tie-broken by range).
- HungarianCommander: optimal 1-step bipartite matching (Kuhn, 1955) over a tactical geometric cost matrix built
  from the same blue-red pair features (range, own ATA, opponent ATA threat urgency, and target-hold hysteresis).
  When n_friendly > n_enemy, enemy columns are tiled with an incremental crowding penalty so excess aircraft spread
  across enemies instead of piling onto one.
"""

from __future__ import annotations

import math

import numpy as np

from tasks.dogfight_sf_scratch.observation import geometry, nose_ned, read_state, relative_ned

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except Exception:  # pragma: no cover - optional on UHEM fighter-rl-sf env
    _scipy_lsa = None


def linear_sum_assignment_exact(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-cost bipartite assignment for any finite (n_rows, n_cols) matrix.

    Uses scipy when installed, otherwise falls back to an exact O(n^3) Kuhn-Munkres (Hungarian) implementation
    so the baseline has zero extra dependencies on UHEM clusters.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError(f"cost must be 2D, got shape {cost.shape}")
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    if _scipy_lsa is not None:
        r, c = _scipy_lsa(cost)
        return r.astype(int), c.astype(int)

    transposed = n_rows > n_cols
    a = cost.T if transposed else cost
    n, m = a.shape  # n <= m
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int64)
    way = np.zeros(m + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_i0 = a[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(n, dtype=int)
    col_ind = np.empty(n, dtype=int)
    for j in range(1, m + 1):
        if p[j] > 0:
            r_idx = int(p[j]) - 1
            row_ind[r_idx] = r_idx
            col_ind[r_idx] = j - 1
    if transposed:
        order = np.argsort(col_ind)
        return col_ind[order], row_ind[order]
    return row_ind, col_ind


class BaseRuleCommander:
    """Interface shared by non-RL commanders."""

    def reset(self):
        pass

    def select_targets(self, env, team: str, rng: np.random.Generator) -> dict[str, str | None]:
        raise NotImplementedError


def _living_teams(env, team: str):
    own_all = env.blue if team == "blue" else env.red
    opp_all = env.red if team == "blue" else env.blue
    own = [a for a in own_all if a in env._alive and a in env.fdms]
    opp = [e for e in opp_all if e in env._alive and e in env.fdms]
    st = {a: read_state(env.fdms[a]) for a in own + opp}
    return own_all, own, opp, st


class RuleNearestCommander(BaseRuleCommander):
    """Assign each living friendly aircraft to its nearest living enemy."""

    def select_targets(self, env, team: str, rng: np.random.Generator) -> dict[str, str | None]:
        own_all, own, opp, st = _living_teams(env, team)
        out: dict[str, str | None] = {a: None for a in own_all}
        if not opp:
            return out
        for a in own:
            out[a] = min(opp, key=lambda e: float(np.linalg.norm(relative_ned(st[a], st[e]))))
        return out


class RuleThreatCommander(BaseRuleCommander):
    """Assign each living friendly aircraft to the highest-threat living enemy (smallest enemy ATA to any teammate)."""

    def select_targets(self, env, team: str, rng: np.random.Generator) -> dict[str, str | None]:
        own_all, own, opp, st = _living_teams(env, team)
        out: dict[str, str | None] = {a: None for a in own_all}
        if not opp:
            return out
        threat = {e: min(geometry(st[e], st[m], nose=True)["ata"] for m in own) for e in opp}
        for a in own:
            out[a] = min(opp, key=lambda e: (threat[e], float(np.linalg.norm(relative_ned(st[a], st[e])))))
        return out


class RuleMixedCommander(BaseRuleCommander):
    """Exact mirror of TeamDogfightEnv's built-in rule-based target assigner."""

    def __init__(self, target_mix=(0.5, 0.25, 0.25), retarget_s=(10.0, 20.0)):
        self.target_mix = tuple(target_mix)
        self.retarget_s = tuple(retarget_s)
        self._held: dict[str, str] = {}
        self._until: dict[str, float] = {}

    def reset(self):
        self._held.clear()
        self._until.clear()

    def select_targets(self, env, team: str, rng: np.random.Generator) -> dict[str, str | None]:
        own_all, own, opp, st = _living_teams(env, team)
        out: dict[str, str | None] = {a: None for a in own_all}
        if not opp:
            return out
        now = env._sim_time()
        opp_set = set(opp)
        for a in own:
            cur = self._held.get(a)
            if len(opp) == 1:
                chosen = opp[0]
            elif cur in opp_set and now < self._until.get(a, 0.0):
                chosen = cur
            else:
                r = float(rng.random())
                if r < self.target_mix[0]:
                    chosen = min(opp, key=lambda e: float(np.linalg.norm(relative_ned(st[a], st[e]))))
                elif r < self.target_mix[0] + self.target_mix[1]:
                    chosen = min(opp, key=lambda e: min(geometry(st[e], st[m], nose=True)["ata"] for m in own))
                else:
                    chosen = str(opp[int(rng.integers(len(opp)))])
                self._until[a] = now + float(rng.uniform(*self.retarget_s))
            self._held[a] = chosen
            out[a] = chosen
        return out


class HungarianCommander(BaseRuleCommander):
    """Optimal 1-step bipartite target assignment (Hungarian / linear sum assignment) on geometric tactical cost.

    Cost(own i, enemy j):
      + w_dist * (d_ij / 15000 ft)
      + w_ata  * (ata_own_ij / pi)                              # prefer enemies already in front of our nose
      - w_thr  * (1 - ata_opp_ij / pi) * exp(-d_ij / 15000 ft)  # prioritize close enemies pointing at us
      - w_hold * is_current_target                              # hysteresis to avoid 1 Hz target chattering
    When n_own > n_opp, columns are tiled ceil(n_own / n_opp) times with an incremental crowding penalty so
    excess friendly aircraft distribute across enemies rather than double-stacking onto a single target.
    """

    def __init__(self, w_dist=1.0, w_ata=1.5, w_thr=1.0, w_hold=0.35, crowd_penalty=0.5):
        self.w_dist = float(w_dist)
        self.w_ata = float(w_ata)
        self.w_thr = float(w_thr)
        self.w_hold = float(w_hold)
        self.crowd_penalty = float(crowd_penalty)
        self._prev: dict[str, str] = {}

    def reset(self):
        self._prev.clear()

    def select_targets(self, env, team: str, rng: np.random.Generator) -> dict[str, str | None]:
        own_all, own, opp, st = _living_teams(env, team)
        out: dict[str, str | None] = {a: None for a in own_all}
        if not own or not opp:
            return out

        n_own, n_opp = len(own), len(opp)
        base = np.zeros((n_own, n_opp), dtype=np.float64)
        noses = {a: nose_ned(st[a]["phi"], st[a]["theta"], st[a]["psi"]) for a in own + opp}
        for i, a in enumerate(own):
            na = noses[a]
            prev_t = self._prev.get(a)
            for j, e in enumerate(opp):
                los = relative_ned(st[a], st[e])
                d = float(np.linalg.norm(los)) + 1e-6
                ata_own = math.acos(float(np.clip(na @ los / d, -1.0, 1.0)))
                ata_opp = math.acos(float(np.clip(-noses[e] @ los / d, -1.0, 1.0)))
                cost = (
                    self.w_dist * (d / 15000.0)
                    + self.w_ata * (ata_own / math.pi)
                    - self.w_thr * (1.0 - ata_opp / math.pi) * math.exp(-d / 15000.0)
                    - (self.w_hold if prev_t == e else 0.0)
                )
                base[i, j] = cost

        if n_own <= n_opp:
            cost_mat = base
            col_to_enemy = opp
        else:
            reps = (n_own + n_opp - 1) // n_opp
            blocks = [base + self.crowd_penalty * k for k in range(reps)]
            cost_mat = np.concatenate(blocks, axis=1)
            col_to_enemy = opp * reps

        rows, cols = linear_sum_assignment_exact(cost_mat)
        for r_idx, c_idx in zip(rows, cols):
            a = own[int(r_idx)]
            chosen = col_to_enemy[int(c_idx)]
            self._prev[a] = chosen
            out[a] = chosen
        return out


BASELINE_CLASSES = {
    "rule_mixed": RuleMixedCommander,
    "rule_nearest": RuleNearestCommander,
    "rule_threat": RuleThreatCommander,
    "hungarian": HungarianCommander,
}


def make_baseline_commander(name: str) -> BaseRuleCommander:
    if name not in BASELINE_CLASSES:
        raise ValueError(f"Unknown baseline commander '{name}'. Choose from: {sorted(BASELINE_CLASSES)}")
    return BASELINE_CLASSES[name]()
