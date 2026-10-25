"""One continuous random trajectory per episode, and the waypoints a follower sees along it.

The trajectory starts on the aircraft at the episode start and is a chain of random flyable segments: whenever
the reference gets within AHEAD_FT of the end, a new segment is appended at the end of the last one (same point,
same direction), never restarted on the aircraft -- restarting on it every few seconds wiped the follower's
error and taught it to drift and wait for the reset (Traj 1.2).

Every segment has a plan speed V_plan ~ U(PLAN_SPEED_FPS), independent of our speed (the meta policy will choose
it; a plan speed derived from ours let the follower pick slow, easy plans, Traj 1 / 1.1). The reference point
moves along the trajectory at a commanded speed that starts at ours and changes towards the current segment's
V_plan at REF_ACCEL_FPS2 at most (what the jet can roughly do). A segment is built at the larger of the reference
speed and its V_plan, so it is flyable at either.

`random_plan` draws uniform parameters of a representation until the path is flyable (reps.load_ratio <= 1),
stays inside ALT_BAND_FT and ends within MAX_RANGE_FT of the opponent. `Course` holds the trajectory in a fixed
flat-earth frame (NED ft, origin = where we were at the episode start) and gives

  advance(dt, me, opp)  move the reference on by dt s (and append segments as needed)
  reference()           reference point and trajectory direction now
  waypoints(me)         the reference points 1, 2, ..., N_AHEAD s ahead, in body axes: relative position /
                        WP_SCALE_FT (clipped to [-1, 1]) and the trajectory direction there -- 6 per waypoint
  progress(me)          cross-track distance (ft) to the trajectory, whatever the time (a diagnostic)
"""

import numpy as np

from tasks.dogfight_sf_scratch.aml_bot import body_from_ned
from trajs.reps import REPS, Path, Scene, load_ratio, resample

ALT_BAND_FT = (6000.0, 35000.0)
MAX_RANGE_FT = 60000.0     # the env ends the episode at 150,000 ft from the opponent
WAYPOINT_S = 1.0
PLAN_SPEED_FPS = (700.0, 1000.0)  # TAS; ~340-490 KCAS at 15,000 ft (F-16 corner speed ~330 KCAS)
REF_ACCEL_FPS2 = 16.0              # ~0.5 g, the reference's largest speed change per second
N_AHEAD = 3
WP_SCALE_FT = 5000.0
FINE_FT = 25.0             # resampling step of the stored trajectory
AHEAD_FT = 8000.0          # keep at least this much trajectory ahead of the reference
R_FT = 20925000.0          # flat-earth conversion of aml_bot / the reward code


def rel_ned(origin, me):
    """NED vector (ft) from origin to me; both dicts with lat, lon (rad) and alt (ft) (aml_bot.read_fdm)."""
    return np.array([(me["lat"] - origin["lat"]) * R_FT, (me["lon"] - origin["lon"]) * R_FT * np.cos(origin["lat"]),
                     origin["alt"] - me["alt"]])


def random_plan(rep, scene, alt_ft, rng, tries=200):
    """(params, path): uniform parameters redrawn until the path is flyable and keeps the margins; the flyable
    draw with the best margin if none keeps them."""
    best = None
    for _ in range(tries):
        x = rng.uniform(-1.0, 1.0, rep.dim)
        try:
            path = rep.build(x, scene)
            ratio = load_ratio(path, scene).max()
        except ValueError:  # a degenerate draw (e.g. no Dubins word found numerically): draw again
            continue
        if not np.isfinite(path.pts).all() or not ratio <= 1.0:
            continue
        alt = alt_ft - path.pts[:, 2]
        margin = min(alt.min() - ALT_BAND_FT[0], ALT_BAND_FT[1] - alt.max(),
                     MAX_RANGE_FT - float(np.linalg.norm(path.pts[-1] - scene.opp_p)))
        if margin >= 0.0:
            return x, path
        if best is None or margin > best[0]:
            best = (margin, x, path)
    if best is None:  # nothing flyable at all (should not happen with dubins / primitives): fly straight on
        return np.zeros(rep.dim), Path(np.outer(np.linspace(0.0, 1.0, 50), scene.v * 10.0))
    return best[1], best[2]


class Course:
    """The episode's trajectory and the reference point moving along it."""

    def __init__(self, reps=("dubins", "primitives"), rng=None):
        self.reps = [REPS[r] for r in reps]
        self.rng = rng if rng is not None else np.random.default_rng()

    def reset(self, me, opp):
        """A new trajectory starting on us (me / opp: aml_bot.read_fdm dicts)."""
        self.origin = {"lat": me["lat"], "lon": me["lon"], "alt": me["alt"]}
        speed = float(np.linalg.norm(me["v"]))
        self.pts = np.zeros((1, 3))
        self.cum = np.zeros(1)
        self.end_dir = me["v"] / max(speed, 1e-6)
        self.segments = []  # dict(start, end (indices into pts), raw, ratio, rep, v_plan)
        self.s_ref, self.v_ref, self.idx = 0.0, speed, 0
        self._extend(me, opp)

    def _extend(self, me, opp):
        """Append segments until AHEAD_FT of trajectory lies ahead of the reference."""
        while self.cum[-1] - self.s_ref < AHEAD_FT:
            v_plan = float(self.rng.uniform(*PLAN_SPEED_FPS))
            build = max(self.v_ref, v_plan)
            speed = max(float(np.linalg.norm(me["v"])), 1e-6)
            start = self.pts[-1]
            alt = self.origin["alt"] - start[2]
            scene = Scene(v=self.end_dir * build, opp_p=rel_ned(self.origin, opp) - start, opp_v=opp["v"],
                          alt_ft=alt, mach=me["mach"] * build / speed)
            rep = self.reps[self.rng.integers(len(self.reps))]
            x, path = random_plan(rep, scene, alt, self.rng)
            length = float(np.linalg.norm(np.diff(path.pts, axis=0), axis=1).sum())
            seg = resample(path.pts, max(int(length / FINE_FT), 2)) + start
            step = np.linalg.norm(np.diff(seg, axis=0), axis=1)
            first = len(self.pts)
            self.pts = np.concatenate([self.pts, seg[1:]])
            self.cum = np.concatenate([self.cum, self.cum[-1] + np.cumsum(step)])
            d = seg[-1] - seg[-2]
            self.end_dir = d / max(np.linalg.norm(d), 1e-9)
            self.segments.append(dict(start=first - 1, end=len(self.pts) - 1, raw=path.pts + start,
                                      ratio=load_ratio(path, scene), rep=rep.name, v_plan=v_plan))
        self.tang = np.gradient(self.pts, axis=0) if len(self.pts) > 1 else np.tile(self.end_dir, (1, 1))
        self.tang /= np.maximum(np.linalg.norm(self.tang, axis=1, keepdims=True), 1e-9)

    def _segment_at(self, i):
        for seg in self.segments:
            if i <= seg["end"]:
                return seg
        return self.segments[-1]

    def _index(self, s):
        return min(int(np.searchsorted(self.cum, s)), len(self.pts) - 1)

    @staticmethod
    def _ramp(v, target, t):
        """(distance, speed) after t s starting at speed v, changing towards target at REF_ACCEL_FPS2."""
        dv = target - v
        a = np.sign(dv) * REF_ACCEL_FPS2
        t_r = abs(dv) / REF_ACCEL_FPS2
        if t < t_r:
            return v * t + 0.5 * a * t * t, v + a * t
        return v * t_r + 0.5 * a * t_r * t_r + target * (t - t_r), target

    def advance(self, dt, me, opp):
        """Move the reference on by dt s at the commanded speed (towards the current segment's plan speed)."""
        target = self._segment_at(self._index(self.s_ref))["v_plan"]
        ds, self.v_ref = self._ramp(self.v_ref, target, dt)
        self.s_ref += ds
        self._extend(me, opp)

    @property
    def ref_speed(self):
        return self.v_ref

    @property
    def v_plan(self):
        return self._segment_at(self._index(self.s_ref))["v_plan"]

    def reference(self):
        """(reference point, trajectory direction) now."""
        i = self._index(self.s_ref)
        return self.pts[i], self.tang[i]

    def waypoint_indices(self):
        """Indices of the reference points WAYPOINT_S, 2 WAYPOINT_S, ... ahead (the current plan speed held)."""
        target = self.v_plan
        return [self._index(self.s_ref + self._ramp(self.v_ref, target, k * WAYPOINT_S)[0])
                for k in range(1, N_AHEAD + 1)]

    def progress(self, me):
        """(cross-track distance ft, trajectory tangent, closest index), searching forward from the last closest
        point (a window of 10 s at 1000 ft/s, so a crossing loop is not short-cut). A diagnostic: the reward uses
        the time-indexed reference."""
        pos = rel_ned(self.origin, me)
        hi = min(self.idx + int(10.0 * PLAN_SPEED_FPS[1] / FINE_FT) + 1, len(self.pts))
        d = np.linalg.norm(self.pts[self.idx:hi] - pos, axis=1)
        self.idx += int(np.argmin(d))
        return float(d.min()), self.tang[self.idx], self.idx

    def waypoints(self, me):
        """The reference points 1..N_AHEAD s ahead: N_AHEAD x (relative position in body axes / WP_SCALE_FT,
        trajectory direction in body axes), flat."""
        pos = rel_ned(self.origin, me)
        c_bn = body_from_ned(me["phi"], me["theta"], me["psi"])
        out = []
        for i in self.waypoint_indices():
            out.append(np.clip(c_bn @ (self.pts[i] - pos) / WP_SCALE_FT, -1.0, 1.0))
            out.append(c_bn @ self.tang[i])
        return np.concatenate(out).astype(np.float32)
