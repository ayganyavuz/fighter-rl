"""Trajectory representations: params in [-1, 1]^dim -> a path in our own NED frame (ft, origin = our aircraft).

Every representation sees the same `Scene` (our state + the opponent's, relative to us) and returns a `Path`:
points (N, 3) and, for the time-parameterised ones, times and speeds. `required_g` is the load factor the path
asks for at every point (lift needed against gravity, at the path's speed), `scene.n_max` the F-16's maximum
(aml_f16_tables.json) at our altitude and Mach; `load_ratio` puts that and a timed path's speed limits on one
scale (> 1 = not flyable). See README.md for the list.
"""

from dataclasses import dataclass

import numpy as np

from tasks.dogfight_sf_scratch.aml_bot import G, load_factors, plane_axes

N_PTS = 200
GRAV = np.array([0.0, 0.0, G])  # NED: gravity points down


@dataclass
class Scene:
    """Our aircraft at the origin with velocity v (ft/s, NED); the opponent at opp_p with velocity opp_v."""
    v: np.ndarray
    opp_p: np.ndarray
    opp_v: np.ndarray
    alt_ft: float = 15000.0
    mach: float = 0.7

    @property
    def speed(self):
        return float(np.linalg.norm(self.v))

    @property
    def n_max(self):
        return load_factors(self.alt_ft, self.mach)[0]


@dataclass
class Path:
    pts: np.ndarray            # (N, 3) NED ft
    t: np.ndarray = None       # (N,) s, time-parameterised paths only
    speed: np.ndarray = None   # (N,) ft/s, time-parameterised paths only


def lin(x, lo, hi):
    return lo + (np.clip(x, -1.0, 1.0) + 1.0) * 0.5 * (hi - lo)


def unlin(y, lo, hi):
    return float(np.clip(2.0 * (y - lo) / (hi - lo) - 1.0, -1.0, 1.0))


def unit(x):
    return x / max(np.linalg.norm(x), 1e-9)


def direction(az_deg, el_deg, v):
    """Unit vector at azimuth az (right of v) and elevation el (above v) in v's frame (plane_axes)."""
    f, up, right = plane_axes(v)
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.cos(el) * (np.cos(az) * f + np.sin(az) * right) + np.sin(el) * up


def angles_of(d, v):
    """Inverse of `direction`: (az, el) in degrees of the vector d in v's frame."""
    f, up, right = plane_axes(v)
    d = unit(d)
    return float(np.degrees(np.arctan2(d @ right, d @ f))), float(np.degrees(np.arcsin(np.clip(d @ up, -1.0, 1.0))))


def resample(pts, n=N_PTS):
    """Uniform arc-length resampling."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    if s[-1] < 1e-6:
        return np.repeat(pts[:1], n, axis=0)
    q = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(q, s, pts[:, k]) for k in range(3)], axis=1)


def _kinematics(path, speed):
    """(unit tangent, velocity, acceleration) along the path. A geometric path is resampled by arc length and
    flown at the constant `speed`, a timed one at its own speed profile."""
    if path.t is not None:
        vel = np.gradient(path.pts, path.t, axis=0)
        acc = np.gradient(vel, path.t, axis=0)
    else:
        p = resample(path.pts)
        ds = np.linalg.norm(p[1] - p[0])
        if ds < 1e-6:
            vel = np.tile(np.array([speed, 0.0, 0.0]), (len(p), 1))
            return vel / speed, vel, np.zeros_like(vel)
        tang = np.gradient(p, ds, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        vel = tang * speed
        acc = np.gradient(tang, ds, axis=0) * speed ** 2
    tang = vel / np.maximum(np.linalg.norm(vel, axis=1, keepdims=True), 1e-9)
    return tang, vel, acc


def required_g(path, speed):
    """Load factor (g) along the path: |a_perp - g_perp| / g, the lift that keeps the velocity on the path."""
    tang, _, acc = _kinematics(path, speed)
    a_perp = acc - np.sum(acc * tang, axis=1, keepdims=True) * tang
    g_perp = GRAV - (tang @ GRAV)[:, None] * tang
    return np.linalg.norm(a_perp - g_perp, axis=1) / G


SPEED_FPS = (300.0, 1300.0)  # ~180 kt TAS (near the stall) .. ~M 1.25 at 15,000 ft
ACC_T_G = (-1.5, 1.0)        # along the path: idle + drag (+ pull) at most -1.5 g, afterburner at most +1 g (generous)


def load_ratio(path, scene):
    """Per point, how far into the F-16's limits the path goes: required_g / n_max and, on a timed path, also
    the speed and the acceleration along the path against their bounds. <= 1 flyable, > 1 not (a time-
    parameterised path can otherwise 'reverse' by slowing through zero speed)."""
    ratio = required_g(path, scene.speed) / scene.n_max
    if path.t is None:
        return ratio
    tang, vel, acc = _kinematics(path, scene.speed)
    spd = np.linalg.norm(vel, axis=1)
    a_t = np.sum(acc * tang, axis=1) / G
    return np.max(np.stack([ratio, SPEED_FPS[0] / np.maximum(spd, 1e-6), spd / SPEED_FPS[1],
                            a_t / ACC_T_G[1], a_t / ACC_T_G[0]]), axis=0)


def hermite(p0, m0, p1, m1, n=N_PTS):
    s = np.linspace(0.0, 1.0, n)[:, None]
    h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
    h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


class Rep:
    """name, dim, build(x, scene) -> Path; encode(scene, goal_p, goal_d) -> x or None (goal-state reps)."""
    name, dim, timed = "", 0, False

    def build(self, x, scene):
        raise NotImplementedError

    def encode(self, scene, goal_p, goal_d):
        return None


# ---------------------------------------------------------------------- 1, 2: cubic Hermite to a goal state
R_RANGE, AZ, EL = (2000.0, 25000.0), (-180.0, 180.0), (-60.0, 60.0)
K_RANGE = (0.3, 1.5)


class HermiteOwn(Rep):
    """Goal position (range, az, el) and goal direction (az, el) in our velocity frame, tangent scale k: the
    tangents are k x the chord length, the first one along our velocity."""
    name, dim = "hermite_own", 6

    def build(self, x, scene):
        p1 = lin(x[0], *R_RANGE) * direction(lin(x[1], *AZ), lin(x[2], *EL), scene.v)
        d1 = direction(lin(x[3], *AZ), lin(x[4], *EL), scene.v)
        k = lin(x[5], *K_RANGE) * np.linalg.norm(p1)
        return Path(hermite(np.zeros(3), k * unit(scene.v), p1, k * d1))

    def encode(self, scene, goal_p, goal_d):
        az, el = angles_of(goal_p, scene.v)
        daz, delv = angles_of(goal_d, scene.v)
        return np.array([unlin(np.linalg.norm(goal_p), *R_RANGE), unlin(az, *AZ), unlin(el, *EL),
                         unlin(daz, *AZ), unlin(delv, *EL), unlin(1.0, *K_RANGE)])


T_PRED, BEHIND, OFFSET = (0.0, 6.0), (-2000.0, 8000.0), (-4000.0, 4000.0)
DAZ_OPP, DEL_OPP = (-90.0, 90.0), (-45.0, 45.0)


class HermiteOpp(Rep):
    """Goal in the opponent's frame: its position predicted T s ahead (straight line), then `behind` ft behind
    it, lateral / vertical offsets, goal direction = the opponent's velocity turned by (daz, del)."""
    name, dim = "hermite_opp", 6

    def build(self, x, scene):
        f, up, right = plane_axes(scene.opp_v)
        p1 = (scene.opp_p + lin(x[0], *T_PRED) * scene.opp_v - lin(x[1], *BEHIND) * f
              + lin(x[2], *OFFSET) * right + lin(x[3], *OFFSET) * up)
        d1 = direction(lin(x[4], *DAZ_OPP), lin(x[5], *DEL_OPP), scene.opp_v)
        k = np.linalg.norm(p1)
        return Path(hermite(np.zeros(3), k * unit(scene.v), p1, k * d1))

    def encode(self, scene, goal_p, goal_d):
        f, up, right = plane_axes(scene.opp_v)
        rel = goal_p - scene.opp_p
        daz, delv = angles_of(goal_d, scene.opp_v)
        return np.array([unlin(0.0, *T_PRED), unlin(-rel @ f, *BEHIND), unlin(rel @ right, *OFFSET),
                         unlin(rel @ up, *OFFSET), unlin(daz, *DAZ_OPP), unlin(delv, *DEL_OPP)])


# ---------------------------------------------------------------------- 3: B-spline, free control points
K_SEG, SEG_AZ, SEG_EL, SEG_LEN = 4, (-90.0, 90.0), (-60.0, 60.0), (1000.0, 6000.0)
FIRST_LEG_FT = 1500.0


class BSplineRep(Rep):
    """Clamped cubic B-spline through K+2 control points: the origin, one FIRST_LEG_FT along our velocity (the
    start tangent), then K legs, each turned (az, el) from the previous leg and of length len."""
    name, dim = "bspline", 3 * K_SEG

    def build(self, x, scene):
        from scipy.interpolate import BSpline  # lazily: .venv-sf (the trainer's venv) has no scipy

        d = unit(scene.v)
        ctrl = [np.zeros(3), FIRST_LEG_FT * d]
        for i in range(K_SEG):
            d = direction(lin(x[3 * i], *SEG_AZ), lin(x[3 * i + 1], *SEG_EL), d)
            ctrl.append(ctrl[-1] + lin(x[3 * i + 2], *SEG_LEN) * d)
        ctrl = np.array(ctrl)
        deg = 3
        knots = np.concatenate([np.zeros(deg), np.linspace(0.0, 1.0, len(ctrl) - deg + 1), np.ones(deg)])
        return Path(BSpline(knots, ctrl, deg)(np.linspace(0.0, 1.0, N_PTS)))


# ---------------------------------------------------------------------- 4: maneuver primitives (AMLB's language)
N_PRIM, RHO, N_FRAC, DUR = 3, (-180.0, 180.0), (0.0, 1.0), (0.5, 10.0)


class Primitives(Rep):
    """N_PRIM constant-plane turns at our speed: plane angle rho around the velocity (0 = pull up, 90 = right),
    centripetal acceleration a fraction of (n_max - 1) g in that plane (flyable in every plane: a pull straight up
    needs a + 1 g), duration s. Time-parameterised (constant speed)."""
    name, dim, timed = "primitives", 3 * N_PRIM, True

    def build(self, x, scene):
        V, a_max = scene.speed, (scene.n_max - 1.0) * G
        p, v, t0 = np.zeros(3), scene.v.copy(), 0.0
        pts, ts = [p[None]], [np.zeros(1)]
        per = N_PTS // N_PRIM
        for i in range(N_PRIM):
            rho, a, dur = np.radians(lin(x[3 * i], *RHO)), lin(x[3 * i + 1], *N_FRAC) * a_max, lin(x[3 * i + 2], *DUR)
            f, up, right = plane_axes(v)
            u = np.cos(rho) * up + np.sin(rho) * right
            t = np.linspace(0.0, dur, per + 1)[1:, None]
            w = a / V
            if w < 1e-6:
                seg, vend = p + V * t * f, V * f
            else:
                seg = p + V / w * (np.sin(w * t) * f + (1.0 - np.cos(w * t)) * u)
                vend = V * (np.cos(w * dur) * f + np.sin(w * dur) * u)
            pts.append(seg)
            ts.append(t0 + t[:, 0])
            p, v, t0 = seg[-1], vend, t0 + dur
        t = np.concatenate(ts)
        return Path(np.concatenate(pts), t=t, speed=np.full(len(t), V))


# ---------------------------------------------------------------------- 5: Dubins (horizontal) + linear climb
DUB_EL, DUB_TURN_FRAC = (-30.0, 30.0), 0.8


def _mod2pi(a):
    return a % (2.0 * np.pi)


def _dubins_words(alpha, beta, d):
    """(word, t, p, q) candidates of the normalised Dubins problem (radius 1, start at the origin heading alpha,
    goal at (d, 0) heading beta, both angles relative to the start->goal line). Shkel & Lumelsky 2001."""
    sa, ca, sb, cb = np.sin(alpha), np.cos(alpha), np.sin(beta), np.cos(beta)
    cab = np.cos(alpha - beta)
    out = []
    tmp = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if tmp >= 0:
        th = np.arctan2(cb - ca, d + sa - sb)
        out.append(("LSL", _mod2pi(-alpha + th), np.sqrt(tmp), _mod2pi(beta - th)))
    tmp = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if tmp >= 0:
        th = np.arctan2(ca - cb, d - sa + sb)
        out.append(("RSR", _mod2pi(alpha - th), np.sqrt(tmp), _mod2pi(-beta + th)))
    tmp = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if tmp >= 0:
        p = np.sqrt(tmp)
        th = np.arctan2(-ca - cb, d + sa + sb) - np.arctan2(-2.0, p)
        out.append(("LSR", _mod2pi(-alpha + th), p, _mod2pi(-_mod2pi(beta) + th)))
    tmp = d * d - 2 + 2 * cab - 2 * d * (sa + sb)
    if tmp >= 0:
        p = np.sqrt(tmp)
        th = np.arctan2(ca + cb, d - sa - sb) - np.arctan2(2.0, p)
        out.append(("RSL", _mod2pi(alpha - th), p, _mod2pi(beta - th)))
    tmp = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(tmp) <= 1:
        p = _mod2pi(2 * np.pi - np.arccos(tmp))
        t = _mod2pi(alpha - np.arctan2(ca - cb, d - sa + sb) + p / 2)
        out.append(("RLR", t, p, _mod2pi(alpha - beta - t + p)))
    tmp = (6 - d * d + 2 * cab + 2 * d * (-sa + sb)) / 8
    if abs(tmp) <= 1:
        p = _mod2pi(2 * np.pi - np.arccos(tmp))
        t = _mod2pi(-alpha - np.arctan2(ca - cb, d + sa - sb) + p / 2)
        out.append(("LRL", t, p, _mod2pi(_mod2pi(beta) - alpha - t + p)))
    return out


def _dubins_trace(word, lengths, th0, radius, n=N_PTS):
    """Integrate a Dubins word in the plane (x east, y north, heading th CCW from east); n points by arc length."""
    total = sum(lengths) * radius
    s = np.linspace(0.0, total, n)
    out = np.zeros((n, 2))
    x, y, th, s0 = 0.0, 0.0, th0, 0.0
    for ch, seg in zip(word, lengths):
        seg_len = seg * radius
        m = (s >= s0) & (s <= s0 + seg_len + 1e-9)
        ds = s[m] - s0
        if ch == "S":
            out[m] = np.stack([x + ds * np.cos(th), y + ds * np.sin(th)], axis=1)
            x, y = x + seg_len * np.cos(th), y + seg_len * np.sin(th)
        else:
            sgn = 1.0 if ch == "L" else -1.0
            a = th + sgn * ds / radius
            out[m] = np.stack([x + sgn * radius * (np.sin(a) - np.sin(th)), y - sgn * radius * (np.cos(a) - np.cos(th))], axis=1)
            th_e = th + sgn * seg_len / radius
            x, y = x + sgn * radius * (np.sin(th_e) - np.sin(th)), y - sgn * radius * (np.cos(th_e) - np.cos(th))
            th = th_e
        s0 += seg_len
    return out, (x, y, th)


def dubins_2d(goal_en, th0, th1, radius):
    """Shortest Dubins path from the origin heading th0 to goal_en heading th1 (x east, y north, CCW from east);
    each candidate is traced and kept only if it really ends at the goal state. Returns (n, 2) points."""
    dx, dy = goal_en
    D = np.hypot(dx, dy)
    phi = np.arctan2(dy, dx)
    best = None
    for word, t, p, q in _dubins_words(_mod2pi(th0 - phi), _mod2pi(th1 - phi), D / radius):
        L = t + p + q
        if best is not None and L >= best[0]:
            continue
        pts, (x, y, th) = _dubins_trace(word, (t, p, q), th0, radius)
        ang = abs((th - th1 + np.pi) % (2 * np.pi) - np.pi)
        if np.hypot(x - dx, y - dy) < 1e-3 * max(radius, D) + 1.0 and ang < 1e-3:
            best = (L, pts, word)
    if best is None:
        raise ValueError(f"no Dubins word reaches {goal_en} (radius {radius})")
    return best[1], best[2]


class Dubins(Rep):
    """Goal (range, az, el) and goal heading (relative to ours); shortest horizontal Dubins path with the turn
    radius of a level turn at DUB_TURN_FRAC x n_max, altitude a cubic along the path (level at the goal)."""
    name, dim = "dubins", 4

    def build(self, x, scene):
        rng, az, el = lin(x[0], *R_RANGE), np.radians(lin(x[1], *AZ)), np.radians(lin(x[2], *DUB_EL))
        psi0 = np.arctan2(scene.v[1], scene.v[0])  # NED heading, clockwise from north
        psi_g = psi0 + az
        goal_ne = rng * np.cos(el) * np.array([np.cos(psi_g), np.sin(psi_g)])
        dpsi = np.radians(lin(x[3], *AZ))
        return Path(self._path(scene, goal_ne, -rng * np.sin(el), psi0, psi0 + dpsi))

    @staticmethod
    def _path(scene, goal_ne, goal_down, psi0, psi1):
        # floor 1.05 g: near the stall n_max can fall to ~1 g, where a level turn is barely possible (huge radius)
        n = max(DUB_TURN_FRAC * scene.n_max, 1.05)
        radius = scene.speed ** 2 / (G * np.sqrt(n * n - 1.0))
        # NED heading psi (CW from north) -> plane heading CCW from east = pi/2 - psi; (east, north) coordinates
        pts, _ = dubins_2d((goal_ne[1], goal_ne[0]), np.pi / 2 - psi0, np.pi / 2 - psi1, radius)
        # altitude: cubic in arc length, from our flight-path slope to level at the goal (a linear profile would
        # break the start tangent)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        u = s / max(s[-1], 1e-6)
        slope0 = scene.v[2] / max(np.hypot(scene.v[0], scene.v[1]), 1e-6)
        down = (3 * u ** 2 - 2 * u ** 3) * goal_down + (u ** 3 - 2 * u ** 2 + u) * slope0 * s[-1]
        return np.stack([pts[:, 1], pts[:, 0], down], axis=1)

    def encode(self, scene, goal_p, goal_d):
        psi0 = np.arctan2(scene.v[1], scene.v[0])
        hr = np.hypot(goal_p[0], goal_p[1])
        az = np.degrees(np.arctan2(goal_p[1], goal_p[0]) - psi0)
        el = np.degrees(np.arctan2(-goal_p[2], hr))
        dpsi = np.degrees(np.arctan2(goal_d[1], goal_d[0]) - psi0)
        wrap = lambda a: (a + 180.0) % 360.0 - 180.0
        return np.array([unlin(np.linalg.norm(goal_p), *R_RANGE), unlin(wrap(az), *AZ), unlin(el, *DUB_EL),
                         unlin(wrap(dpsi), *AZ)])


# ---------------------------------------------------------------------- 6: quintic (min-jerk) with a speed profile
SPD_FRAC, T_FRAC = (0.6, 1.3), (0.5, 1.5)


def quintic(p0, v0, a0, p1, v1, a1, T, n=N_PTS):
    """Per-axis quintic polynomial with position/velocity/acceleration boundary conditions; (pts, t, speed)."""
    M = np.array([[T ** 3, T ** 4, T ** 5], [3 * T ** 2, 4 * T ** 3, 5 * T ** 4], [6 * T, 12 * T ** 2, 20 * T ** 3]])
    rhs = np.stack([p1 - p0 - v0 * T - 0.5 * a0 * T * T, v1 - v0 - a0 * T, a1 - a0])
    c3, c4, c5 = np.linalg.solve(M, rhs)
    t = np.linspace(0.0, T, n)[:, None]
    pts = p0 + v0 * t + 0.5 * a0 * t ** 2 + c3 * t ** 3 + c4 * t ** 4 + c5 * t ** 5
    vel = v0 + a0 * t + 3 * c3 * t ** 2 + 4 * c4 * t ** 3 + 5 * c5 * t ** 4
    return pts, t[:, 0], np.linalg.norm(vel, axis=1)


class Quintic(Rep):
    """Goal position (range, az, el), goal velocity (speed as a fraction of ours, az, el), duration as a fraction
    of range / our speed. Zero acceleration at both ends (the 1 g of level flight is gravity's, not the path's)."""
    name, dim, timed = "quintic", 7, True

    def build(self, x, scene):
        V = scene.speed
        rng = lin(x[0], *R_RANGE)
        p1 = rng * direction(lin(x[1], *AZ), lin(x[2], *EL), scene.v)
        v1 = lin(x[3], *SPD_FRAC) * V * direction(lin(x[4], *AZ), lin(x[5], *EL), scene.v)
        T = lin(x[6], *T_FRAC) * rng / V
        pts, t, spd = quintic(np.zeros(3), scene.v, np.zeros(3), p1, v1, np.zeros(3), T)
        return Path(pts, t=t, speed=spd)

    def encode(self, scene, goal_p, goal_d):
        az, el = angles_of(goal_p, scene.v)
        daz, delv = angles_of(goal_d, scene.v)
        return np.array([unlin(np.linalg.norm(goal_p), *R_RANGE), unlin(az, *AZ), unlin(el, *EL),
                         unlin(1.0, *SPD_FRAC), unlin(daz, *AZ), unlin(delv, *EL), unlin(1.0, *T_FRAC)])


REPS = {r.name: r for r in (HermiteOwn(), HermiteOpp(), BSplineRep(), Primitives(), Dubins(), Quintic())}
