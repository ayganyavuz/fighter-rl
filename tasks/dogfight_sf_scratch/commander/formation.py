"""In-flight formation reward (reports/COMMANDER_OBS_DECISIONS.md, "Oyun içi formasyon ödülü"): called once per decision."""
import numpy as np

from ..observation import read_state, relative_ned
from .baselines import linear_sum_assignment_exact

SYMMETRIES = np.array([(-1, 1), (1, -1), (-1, -1)])
FPS_TO_KT = 0.592484


def angle_diff(a, b):
    return (a - b + 180) % 360 - 180


def spacing_error(x, threshold):
    levels = []
    for v in np.sort(x):
        if not levels or v - levels[-1][0] > threshold:
            levels.append([])
        levels[-1].append(v)
    if len(levels) < 3:
        return 0.0
    gaps = np.diff([np.mean(v) for v in levels])
    return gaps.std() / gaps.mean()


def geometry_score(pos, heading_deg):
    """Regular spacing and symmetry around the heading, best over a few degrees; pos (n, 2) north / east ft."""
    n = len(pos)
    pos = pos - pos.mean(0)
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(n) * 1e9
    m = dist.min(1).mean()
    if m < 1:
        return 0.0
    tol, best = {3: 5, 4: 10}.get(n, 15), 0.0
    for a in np.radians(heading_deg + np.arange(-tol, tol + 1, 5)):
        p = pos @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])  # forward, right
        c2 = np.mean([spacing_error(x, min(0.2 * m, 1000)) ** 2 for x in p.T])
        if np.exp(-c2 / 0.09) <= best:
            continue
        costs = ((p * SYMMETRIES[:, None])[:, :, None] - p) ** 2
        e2 = min(c[linear_sum_assignment_exact(c)].mean() for c in costs.sum(-1)) / m ** 2
        best = max(best, np.exp(-e2 / 0.0625 - c2 / 0.09))
    return best


class FormationReward:
    # Horizontal spacing (ft), altitude delta (ft), heading delta (deg), TAS delta (kt).
    JOIN_LIMITS = (8000, 2000, 30, 125)
    HOLD_LIMITS = (10000, 3000, 40, 160)

    def __init__(self, env, weight, team="blue"):
        self.env, self.weight = env, weight
        self.own, self.opp = (env.blue, env.red) if team == "blue" else (env.red, env.blue)
        n = len(self.own)
        self.seen, self.links = np.zeros((n, n), int), np.zeros((n, n), bool)
        self.groups = ()
        self.open, self.min_dist, self.q, self.total = n >= 3, np.inf, None, 0.0
        self.samples = self.group_count = self.member_count = 0
        self.geometry_sum = self.team_q_sum = self.window_s = 0.0
        self.step()

    def stats(self):
        out = {"formation/reward": self.total, "formation/active_rate": float(self.samples > 0)}
        if self.samples:
            out["formation/window_s"] = min(self.env._sim_time(), 40.0) if self.open else self.window_s
        if self.samples >= 2:
            out["formation/team_q"] = self.team_q_sum / (self.samples - 1)
        if self.group_count:
            out["formation/q_mean"] = self.geometry_sum / self.member_count
            out["formation/group_size"] = self.member_count / self.group_count
        return out

    def step(self):
        if not self.open:
            return 0.0
        env, t = self.env, self.env._sim_time()
        self.window_s = min(t, 40.0)
        own = [read_state(env.fdms[a]) for a in self.own if a in env._alive]
        opp = [read_state(env.fdms[a]) for a in self.opp if a in env._alive]
        if len(own) < len(self.own) or not opp:
            self.open = False
            return 0.0
        pos = np.array([relative_ned(own[0], s)[:2] for s in own + opp])
        gaps = np.linalg.norm(pos[:len(own), None] - pos[None, len(own):], axis=-1)
        self.min_dist = min(self.min_dist, gaps.min())
        w = min(np.clip((self.min_dist - 20000) / 10000, 0, 1), np.clip((40 - t) / 20, 0, 1))
        if w <= 0:
            self.open = False
            return 0.0
        q = self.team_score(own, pos[:len(own)])
        self.samples += 1
        if self.samples >= 2:
            self.team_q_sum += q
        # The second observation confirms links and sets the reference score.
        r = 0.0 if self.samples <= 2 else self.weight * w * (q - self.q)
        self.q = q
        self.total += r
        return r

    def team_score(self, own, pos):
        n = len(own)
        alt, heading, tas = np.array([(s["alt"], np.degrees(s["psi"]), s["vt_fps"] * FPS_TO_KT) for s in own]).T
        diffs = (np.linalg.norm(pos[:, None] - pos[None], axis=-1), abs(alt[:, None] - alt),
                 abs(angle_diff(heading[:, None], heading)), abs(tas[:, None] - tas))
        within = lambda limits: np.all([d <= x for d, x in zip(diffs, limits)], axis=0)
        self.seen = np.where(within(self.JOIN_LIMITS), self.seen + 1, 0)
        self.links = (self.links & within(self.HOLD_LIMITS)) | (self.seen >= 2)
        reach = np.linalg.matrix_power((self.links | np.eye(n, dtype=bool)).astype(float), n) > 0
        velocity, score = np.array([s["v_ned"][:2] for s in own]), 0.0
        self.groups = tuple(g for g in {tuple(np.flatnonzero(r)) for r in reach} if len(g) >= 3)
        for g in self.groups:
            g = list(g)
            h = np.radians(heading[g])
            spread = angle_diff(heading[g], np.degrees(np.arctan2(np.sin(h).mean(), np.cos(h).mean())))
            motion = (np.exp(-np.mean(spread ** 2) / 400) + np.exp(-tas[g].var() / 75 ** 2)) / 2
            v = velocity[g].mean(0)
            geometry = geometry_score(pos[g], np.degrees(np.arctan2(v[1], v[0])))
            self.geometry_sum += len(g) * geometry
            self.member_count += len(g)
            self.group_count += 1
            score += len(g) * (0.8 * geometry + 0.2 * motion)
        return score / n
