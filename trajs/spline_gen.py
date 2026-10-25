"""Random flyable plans from the aircraft's current state, and the waypoints a follower sees along them.

`random_plan` draws uniform parameters of a representation until the path is flyable (reps.load_ratio <= 1),
stays inside ALT_BAND_FT and ends within MAX_RANGE_FT of the opponent. `Course` holds the current plan in a
fixed flat-earth frame (NED ft, origin = where we were at plan time), extended by a straight line along its end
direction so there are always waypoints ahead, and gives

  progress(me)   cross-track distance (ft), path tangent at the closest point, index of the closest point
  waypoints(me)  the next N_AHEAD waypoints (WAYPOINT_S of flight apart along the path, at the plan's speed)
                 ahead of our projection, in body axes: relative position / WP_SCALE_FT (clipped to [-1, 1])
                 and the path direction there (unit vector) -- 6 per waypoint

The meta policy will plan the same way: every so often, from wherever the aircraft is.
"""

import numpy as np

from tasks.dogfight_sf_scratch.aml_bot import body_from_ned
from trajs.reps import REPS, Path, Scene, load_ratio, resample

ALT_BAND_FT = (6000.0, 35000.0)
MAX_RANGE_FT = 60000.0     # the env ends the episode at 150,000 ft from the opponent
WAYPOINT_S = 1.0
N_AHEAD = 3
WP_SCALE_FT = 5000.0
FINE_FT = 25.0             # resampling step of the stored path
EXTEND_S = 15.0            # straight continuation past the plan's end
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
    """The current plan and the follower's progress along it."""

    def __init__(self, reps=("dubins", "primitives"), rng=None):
        self.reps = [REPS[r] for r in reps]
        self.rng = rng if rng is not None else np.random.default_rng()
        self.plan = None

    def replan(self, me, opp):
        """A new random plan from our current state (me / opp: aml_bot.read_fdm dicts)."""
        scene = Scene(v=me["v"], opp_p=rel_ned(me, opp), opp_v=opp["v"], alt_ft=me["alt"], mach=me["mach"])
        rep = self.reps[self.rng.integers(len(self.reps))]
        x, path = random_plan(rep, scene, me["alt"], self.rng)
        pts = resample(path.pts, max(int(np.linalg.norm(np.diff(path.pts, axis=0), axis=1).sum() / FINE_FT), 20))
        end_dir = pts[-1] - pts[-2]
        end_dir /= max(np.linalg.norm(end_dir), 1e-9)
        ext = pts[-1] + np.outer(np.arange(1, int(EXTEND_S * scene.speed / FINE_FT) + 1) * FINE_FT, end_dir)
        pts = np.concatenate([pts, ext])
        tang = np.gradient(pts, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        self.plan = dict(origin={"lat": me["lat"], "lon": me["lon"], "alt": me["alt"]}, pts=pts, tang=tang,
                         raw=path.pts, ratio=load_ratio(path, scene), rep=rep.name, params=x,
                         spacing=max(int(round(WAYPOINT_S * scene.speed / FINE_FT)), 1), idx=0)

    def progress(self, me):
        """(cross-track distance ft, path tangent, closest index), searching forward from the last closest point
        (a window of 10 s at the plan's spacing, so a crossing loop is not short-cut)."""
        p = self.plan
        pos = rel_ned(p["origin"], me)
        hi = min(p["idx"] + 10 * p["spacing"] + 1, len(p["pts"]))
        d = np.linalg.norm(p["pts"][p["idx"]:hi] - pos, axis=1)
        p["idx"] += int(np.argmin(d))
        return float(d.min()), p["tang"][p["idx"]], p["idx"]

    def waypoints(self, me):
        """N_AHEAD x (relative position in body axes / WP_SCALE_FT, path direction in body axes), flat."""
        p = self.plan
        pos = rel_ned(p["origin"], me)
        c_bn = body_from_ned(me["phi"], me["theta"], me["psi"])
        out = []
        for k in range(1, N_AHEAD + 1):
            i = min(p["idx"] + k * p["spacing"], len(p["pts"]) - 1)
            out.append(np.clip(c_bn @ (p["pts"][i] - pos) / WP_SCALE_FT, -1.0, 1.0))
            out.append(c_bn @ p["tang"][i])
        return np.concatenate(out).astype(np.float32)
