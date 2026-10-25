"""Rule-based goal states (position + direction, our NED frame) and fitting a representation to one.

A goal-state representation starts from its `encode` of the goal; every representation is then searched on its
parameters (endpoint position and direction error + a penalty on load factors above n_max), so the free-form
ones (bspline, primitives) are tested on the same goals.
"""

import numpy as np
from scipy.optimize import differential_evolution, minimize

from tasks.dogfight_sf_scratch.aml_bot import plane_axes
from trajs.reps import load_ratio, unit

LAG_S, REAR_FT, YOYO_FT = 3.0, 3000.0, 4000.0


def _lead_t(scene):
    return float(np.clip(np.linalg.norm(scene.opp_p) / scene.speed, 1.0, 6.0))


def goal_pure(scene):
    return scene.opp_p.copy(), unit(scene.opp_p)


def goal_lead(scene):
    p = scene.opp_p + _lead_t(scene) * scene.opp_v
    return p, unit(p)


def goal_lag(scene):
    return scene.opp_p - LAG_S * scene.opp_v, unit(scene.opp_v)


def goal_rear_quarter(scene):
    f = unit(scene.opp_v)
    return scene.opp_p + _lead_t(scene) * scene.opp_v - REAR_FT * f, f


def goal_high_yoyo(scene):
    p, f = goal_rear_quarter(scene)
    _, up, _ = plane_axes(scene.opp_v)
    down = np.radians(25.0)
    return p + YOYO_FT * up, unit(np.cos(down) * f - np.sin(down) * up)


def goal_extend(scene):
    away = -scene.opp_p * np.array([1.0, 1.0, 0.0])
    away = unit(away) if np.linalg.norm(away) > 1.0 else unit(scene.v * np.array([1.0, 1.0, 0.0]))
    d = unit(away + np.array([0.0, 0.0, np.tan(np.radians(10.0))]))
    return 15000.0 * d, d


RULES = {"pure": goal_pure, "lead": goal_lead, "lag": goal_lag, "rear_quarter": goal_rear_quarter,
         "high_yoyo": goal_high_yoyo, "extend": goal_extend}


def end_dir(path):
    return unit(path.pts[-1] - path.pts[-2])


def goal_error(path, goal_p, goal_d):
    """(position error ft, direction error deg) of the path's end."""
    return (float(np.linalg.norm(path.pts[-1] - goal_p)),
            float(np.degrees(np.arccos(np.clip(end_dir(path) @ goal_d, -1.0, 1.0)))))


def fit(rep, scene, goal_p, goal_d, x0=None, global_search=False, restarts=3, seed=0, maxfev=600):
    """Parameters of `rep` whose path ends closest to the goal state while staying flyable, and their cost.
    Starts: x0 (e.g. the previous plan's), the rep's encode, random restarts. global_search: differential
    evolution over the whole box first (the gallery's fair comparison; Powell alone gets stuck in 9-12 dims)."""
    scale = max(np.linalg.norm(goal_p), 2000.0)

    def cost(x):
        path = rep.build(x, scene)
        pos_e, ang_e = goal_error(path, goal_p, goal_d)
        over = max(float(load_ratio(path, scene).max()) - 1.0, 0.0)
        return pos_e / scale + ang_e / 45.0 + 10.0 * over

    rng = np.random.default_rng(seed)
    bounds = [(-1.0, 1.0)] * rep.dim
    starts = [s for s in (x0, rep.encode(scene, goal_p, goal_d)) if s is not None]
    if global_search:
        de = differential_evolution(cost, bounds, x0=starts[0] if starts else None, popsize=10, maxiter=60,
                                    tol=1e-4, polish=False, seed=seed)
        starts = [de.x]
    starts += [rng.uniform(-1, 1, rep.dim) for _ in range(restarts)]
    best = None
    for s in starts:
        r = minimize(cost, s, method="Powell", bounds=bounds, options={"maxfev": maxfev, "xtol": 1e-3, "ftol": 1e-4})
        if best is None or r.fun < best.fun:
            best = r
    return np.clip(best.x, -1.0, 1.0), float(best.fun)
