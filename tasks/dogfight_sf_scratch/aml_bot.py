"""AMLB: the IF => THEN Adaptive Maneuvering Logic (Burgin & Sidor, NASA CR-4160, 1988) as an eval-only opponent.

Ported from the report's section 3 and its Fortran listing of SELCTB (the lead/lag part = REACTB, appendix A,
lines 0196-0364), throttle law from THRTLT (NASA CR-3985, 1986, appendix A). See AML_BASELINE.md for the
mapping and every porting decision. In short:

  every step       ground avoidance: dive angle (minus the flight-path angle) above the dive-recovery angle of
                   table RECAGB (altitude above the crash floor x Mach, CR-3985 table 4.3.6-2) starts a wings-level
                   maximum-g pull-up, kept until the flight path is level again; throttle to corner speed.
  every decision   (decision_steps, default 15 = 1 s; the report: 0.5-1.5 s) with lambda = our line-of-sight angle
                   (from our velocity) and eps = the opponent's angle-off (its velocity vs the line of sight):
                     lambda <= 30 and eps <= 45     pointing algorithm (nose straight at the opponent)
                     lambda <= 90 - eps             pure pursuit (aim at the opponent)
                     lambda <= 180 - eps            lag pursuit (aim at where the opponent was 3 s ago)
                     otherwise                      pure pursuit
                   maneuver plane rho = atan2(right, up) of the aim point around our velocity; load factor
                   (LODST + LODMX) / 2 above 400 ft/s or 396 kt CAS, else LODST; in the forward sector
                   (lambda < 60) the intercept-circle load factor if lower; negative g (down to -2) when the
                   opponent is below, |roll| < 30 deg, we are slower than 0.9 x its speed and the inverted
                   plane needs the smaller change of rho; tail-chase evasion (eps > 120 and lambda > 120): rho - 90 deg
                   at 0.9 x LODMX (1.0 above 330 kt CAS).
  throttle         CR-4160 section 3.3.3: afterburner, except toward corner speed in a dive recovery and idle
                   when an overshoot threatens; "overshoot threatens" = the geometric conditions of THRTLT (the
                   opponent ahead within 3000 ft, or within 5000 ft closing faster than 300 ft/s, ...; behind and
                   closing). THRTLT's first line (idle whenever faster than the opponent by > M 0.05) is the trial-
                   maneuver aircraft's speed matching and not part of the AMLB summary, so it is left out.

Execution on the JSBSim F-16 (fly-by-wire: aileron = roll-rate command, elevator = g command, negative = pull):
the maneuver-plane command (rho, n) is flown as in AML's equations of motion -- the lift vector is rolled so that
lift plus gravity keep the velocity in the plane, and n is tracked by a PI loop on Nz. The pointing algorithm
(AML's pointing control system, CR-4160 section 4.4) commands roll and pitch directly from the nose-to-target
error. Load-factor tables LODMX / LODST: aml_f16_tables.json, measured in JSBSim by aml_tables.py.
"""

import json
from pathlib import Path

import numpy as np

FT_PER_S_TO_KT = 0.5925  # as in the listing (TAS = VELB * 0.5925)
G = 32.174
CORNER_KCAS = 330.0  # the listing's corner-speed constant (CAS > 1.2 * 330 / CAS > 330)
LAG_S = 3.0  # DTPRED of lag pursuit (aim at the opponent's position 3 s ago)
NEG_G_MAX = 2.0  # GLVNEG
TABLES = json.loads((Path(__file__).resolve().parent / "aml_f16_tables.json").read_text())

# CR-3985 table 4.3.6-2, RECAGB: dive-recovery angle (deg) vs altitude (ft, above the ground) x Mach
REC_ALT = np.array([200.0, 2500.0, 5000.0, 7500.0, 10000.0, 12500.0, 15000.0, 20000.0])
REC_MACH = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5])
RECAGB = np.array([
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [53.0, 50.0, 45.0, 40.0, 35.0, 33.0, 32.0, 18.0, 15.0],
    [90.0, 90.0, 82.0, 70.0, 60.0, 57.0, 55.0, 30.0, 28.0],
    [90.0, 90.0, 90.0, 90.0, 88.0, 80.0, 75.0, 38.0, 37.0],
    [90.0, 90.0, 90.0, 90.0, 90.0, 90.0, 90.0, 48.0, 45.0],
    [90.0, 90.0, 90.0, 90.0, 90.0, 90.0, 90.0, 60.0, 55.0],
    [90.0, 90.0, 90.0, 90.0, 90.0, 90.0, 90.0, 72.0, 65.0],
    [90.0, 90.0, 90.0, 90.0, 90.0, 90.0, 90.0, 90.0, 88.0],
])

MODES = {1: "dive_recovery", 2: "dive_recovery_start", 3: "lead", 4: "pursuit", 5: "lag", 6: "intercept",
         7: "pointing", 8: "tail_chase_evasion", 9: "pursuit_far", 11: "negative_g", 12: "airspeed_g",
         21: "bfm_climb", 22: "bfm_diving_overshoot", 23: "bfm_vertical_overshoot"}

# SELCTB's basic fighter maneuvers (CR-4160 section 6, appendix A: CLIMB, OVRSHT, VTOVSH): (mode, duration s,
# plane rho or None = recomputed toward an aim point, load factor as a fraction of LODMX or in g, ends on opening range)
BFM_CLIMB, BFM_DIVE_OVS, BFM_VERT_OVS = 21, 22, 23
BFM_MIN_ALT_FT = 10000.0  # diving overshoot only this far above the floor (the aim point is 10,000 ft below the opponent)


def _interp2(xs, ys, table, x, y):
    """Bilinear interpolation, clamped at the table edges (TLU2 in the listing)."""
    x = float(np.clip(x, xs[0], xs[-1]))
    y = float(np.clip(y, ys[0], ys[-1]))
    i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
    j = int(np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2))
    tx = (x - xs[i]) / (xs[i + 1] - xs[i])
    ty = (y - ys[j]) / (ys[j + 1] - ys[j])
    t = np.asarray(table)
    return float((1 - tx) * ((1 - ty) * t[i, j] + ty * t[i, j + 1]) + tx * ((1 - ty) * t[i + 1, j] + ty * t[i + 1, j + 1]))


def load_factors(alt_ft, mach):
    """(LODMX, LODST) of the JSBSim F-16 (aml_f16_tables.json)."""
    xs, ys = np.array(TABLES["alt_ft"], float), np.array(TABLES["mach"], float)
    lodmx = _interp2(xs, ys, TABLES["lodmx"], alt_ft, mach)
    lodst = _interp2(xs, ys, TABLES["lodst"], alt_ft, mach)
    return max(lodmx, 1.0), float(np.clip(lodst, 1.0, max(lodmx, 1.0)))


def body_from_ned(phi, theta, psi):
    cf, sf, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    return np.array([
        [ct * cp, ct * sp, -st],
        [sf * st * cp - cf * sp, sf * st * sp + cf * cp, sf * ct],
        [cf * st * cp + sf * sp, cf * st * sp - sf * cp, cf * ct],
    ])


def read_fdm(fdm):
    return {
        "lat": fdm["position/lat-geod-rad"], "lon": fdm["position/long-gc-rad"], "alt": fdm["position/h-sl-ft"],
        "v": np.array([fdm["velocities/v-north-fps"], fdm["velocities/v-east-fps"], fdm["velocities/v-down-fps"]]),
        "phi": fdm["attitude/phi-rad"], "theta": fdm["attitude/pitch-rad"], "psi": fdm["attitude/psi-rad"],
        "mach": fdm["velocities/mach"], "kcas": fdm["velocities/vc-kts"], "nz": fdm["accelerations/Nz"],
    }


def plane_axes(v):
    """Unit vectors perpendicular to the velocity: 'up' (in the vertical plane, towards the sky) and 'right'
    (horizontal) -- the reference of the maneuver-plane rotation angle rho (0 = pull up, 90 deg = to the right)."""
    vh = np.array([v[0], v[1], 0.0])
    vn = v / max(np.linalg.norm(v), 1e-6)
    right = np.array([-v[1], v[0], 0.0])
    right = right / np.linalg.norm(right) if np.linalg.norm(vh) > 1e-3 else np.array([0.0, 1.0, 0.0])
    up = np.cross(right, vn)  # NED: right x forward = -down component ... points to the sky
    if up[2] > 0:
        up = -up
    return vn, up / max(np.linalg.norm(up), 1e-9), right


class AMLB:
    """IF => THEN AML. `step(own_fdm, opp_fdm)` -> normalised FBW commands for agent_2."""

    def __init__(self, decision_steps=15, floor_ft=0.0, dt=1.0 / 15.0, bfm=False, bfm_prob=0.5, rng=None):
        """bfm: also SELCTB's basic fighter maneuvers (aml_b_bfm); bfm_prob: chance of taking a BFM when one is
        available (CR-4160 section 6: "the selection ... is decided by the means of a random number")."""
        self.decision_steps = int(decision_steps)
        self.bfm, self.bfm_prob = bool(bfm), float(bfm_prob)
        self.rng = rng if rng is not None else np.random
        self.floor_ft = float(floor_ft)
        self.dt = dt
        self.reset()

    def reset(self):
        self.k = 0
        self.mode = 4
        self.rho, self.glev, self.pointing, self.recovering = 0.0, 0.5, False, False
        self.throttle = 1.0
        self.n_integ = 0.0
        self.opp_hist = []  # opponent positions (relative-frame independent: lat, lon, alt) for the 3 s lag point
        self.mode_counts = {m: 0 for m in MODES}
        self.bfm_active, self.bfm_until, self.prev_range = None, 0, None

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def _rel(me, other):
        """NED vector (ft) from me to other (flat earth, as the env's rewards)."""
        r = 20925000.0
        return np.array([(other["lat"] - me["lat"]) * r, (other["lon"] - me["lon"]) * r * np.cos(me["lat"]),
                         me["alt"] - other["alt"]])

    def step(self, own_fdm, opp_fdm):
        me, opp = read_fdm(own_fdm), read_fdm(opp_fdm)
        self.opp_hist.append((opp["lat"], opp["lon"], opp["alt"]))
        del self.opp_hist[:-int(round(LAG_S / self.dt)) - 1]
        lodmx, lodst = load_factors(me["alt"], me["mach"])
        speed = float(np.linalg.norm(me["v"]))

        # ---- ground avoidance, every step
        # DIVEAN = -THETBB: the flight path's angle below the horizon, positive in a dive
        dive = np.degrees(np.arcsin(np.clip(me["v"][2] / max(speed, 1e-6), -1.0, 1.0)))
        h = me["alt"] - self.floor_ft
        if self.recovering and dive > 0.0:
            self._set(1, rho=0.0, glev=1.0, pointing=False)
        else:
            self.recovering = False
            rec = _interp2(REC_ALT, REC_MACH, RECAGB, max(h, 200.0), max(me["mach"], 0.4)) if h < 20000.0 else 90.0
            if dive > rec:
                self.recovering = True
                self.bfm_active = None  # ground avoidance outranks a BFM
                self._set(2, rho=0.0, glev=1.0, pointing=False)
            elif self.k % self.decision_steps == 0:
                if not (self.bfm and self._bfm(me, opp, lodmx)):
                    self._decide(me, opp, lodmx, lodst)
        self.k += 1
        self.mode_counts[self.mode] += 1
        return self._fly(own_fdm, me, opp, lodmx, lodst)

    def _set(self, mode, rho=None, glev=None, pointing=None):
        self.mode = mode
        if rho is not None:
            self.rho = rho
        if glev is not None:
            self.glev = glev
        if pointing is not None:
            self.pointing = pointing

    # ------------------------------------------------------------------ SELCTB basic fighter maneuvers
    def _bfm(self, me, opp, lodmx):
        """Continue / end an active BFM, or select a new one. True when a BFM flies this decision interval."""
        rel = self._rel(me, opp)
        rng = float(np.linalg.norm(rel))
        rrate = float(np.dot(rel, opp["v"] - me["v"])) / max(rng, 1e-6)  # > 0: opening
        if self.bfm_active is not None:
            ends_on_opening = self.bfm_active in (BFM_DIVE_OVS, BFM_VERT_OVS)
            if self.k >= self.bfm_until or (ends_on_opening and rrate > 0.0):
                self.bfm_active = None
            else:
                self._fly_bfm(me, opp, rel, lodmx)
                return True
        speed = float(np.linalg.norm(me["v"]))
        lam = np.degrees(np.arccos(np.clip(np.dot(me["v"], rel) / max(speed * rng, 1e-6), -1.0, 1.0)))
        eps = np.degrees(np.arccos(np.clip(np.dot(opp["v"], rel) / max(np.linalg.norm(opp["v"]) * rng, 1e-6), -1.0, 1.0)))
        choice, secs = None, 0.0
        if 120.0 <= eps <= 180.0 and lam <= 60.0:
            choice, secs = BFM_CLIMB, 5.0  # ISLCTR 1010
        elif 120.0 <= eps <= 180.0 and 60.0 <= lam <= 120.0:
            dalt = opp["alt"] - me["alt"]
            if abs(dalt) <= 1000.0:
                if rng <= 6000.0 and me["alt"] - self.floor_ft > BFM_MIN_ALT_FT:
                    choice, secs = BFM_DIVE_OVS, 15.0  # ISLCTR 400
            elif dalt > 1000.0:
                choice, secs = BFM_VERT_OVS, 15.0  # ISLCTR 810 (the opponent higher)
        if choice is None or self.rng.random() >= self.bfm_prob:
            return False
        self.bfm_active, self.bfm_until = choice, self.k + int(round(secs / self.dt))
        self._fly_bfm(me, opp, rel, lodmx)
        return True

    def _fly_bfm(self, me, opp, rel, lodmx):
        self.pointing = False
        if self.bfm_active == BFM_CLIMB:  # wings-level pull-up, 0.95 x LODMX, 5 s
            self._set(BFM_CLIMB, rho=0.0, glev=0.95)
        elif self.bfm_active == BFM_VERT_OVS:  # vertical pull-up at 1.5 g (VTOVSH: low g to keep energy)
            self._set(BFM_VERT_OVS, rho=0.0, glev=1.5 / lodmx)
        else:  # diving overshoot (OVRSHT): pursuit of a point 10,000 ft below the opponent, 0.95 x LODMX
            aim = rel + np.array([0.0, 0.0, 10000.0])
            vn, up, right = plane_axes(me["v"])
            self._set(BFM_DIVE_OVS, rho=float(np.arctan2(np.dot(aim, right), np.dot(aim, up))), glev=0.95)

    # ------------------------------------------------------------------ REACTB decision
    def _decide(self, me, opp, lodmx, lodst):
        rel = self._rel(me, opp)
        rng = float(np.linalg.norm(rel))
        speed = float(np.linalg.norm(me["v"]))
        vb, va = me["v"], opp["v"]
        lam = np.degrees(np.arccos(np.clip(np.dot(vb, rel) / max(speed * rng, 1e-6), -1.0, 1.0)))
        eps = np.degrees(np.arccos(np.clip(np.dot(va, rel) / max(np.linalg.norm(va) * rng, 1e-6), -1.0, 1.0)))
        rho_prev = self.rho
        if lam <= 30.0 and eps <= 45.0:
            self._set(7, pointing=True)
            return
        self.pointing = False
        if eps <= 30.0 and lam <= 30.0:
            dtpred, mode = 3.0, 3  # lead pursuit (unreachable after the pointing test, kept as in the listing)
        elif lam <= 90.0 - eps:
            dtpred, mode = 0.0, 4
        elif lam <= 180.0 - eps:
            dtpred, mode = -LAG_S, 5
        else:
            dtpred, mode = 0.0, 9
        if dtpred < 0.0:  # lag point: where the opponent was LAG_S ago
            lat, lon, alt = self.opp_hist[0]
            aim = self._rel(me, {"lat": lat, "lon": lon, "alt": alt})
        else:
            aim = rel + dtpred * va
        vn, up, right = plane_axes(vb)
        rho = float(np.arctan2(np.dot(aim, right), np.dot(aim, up)))

        # airspeed-oriented positive g level (fraction of LODMX)
        glvpos = (lodst + lodmx) / (2.0 * lodmx) if speed > 400.0 else lodst / lodmx
        if me["kcas"] > 1.2 * CORNER_KCAS:
            glvpos = (lodst + lodmx) / (2.0 * lodmx)
        self._set(12, rho=rho, glev=glvpos)
        if lam < 60.0:
            # intercept circle through the aim point, tangent to our velocity, in the maneuver plane
            u = np.cos(rho) * up + np.sin(rho) * right
            zmt = float(np.dot(aim, u))
            n_int = glvpos * lodmx
            if zmt > 1e-3:
                radius = float(np.dot(aim, aim)) / (2.0 * zmt)
                n_int = self._load_for(vn, u, speed ** 2 / radius / G)
            glev = min(glvpos, n_int / lodmx)
            # negative-g option (inverted plane), as the four conditions of the listing
            rho_neg = rho + np.pi if rho <= 0.0 else rho - np.pi
            el = np.degrees(np.arcsin(np.clip(-rel[2] / max(rng, 1e-6), -1.0, 1.0)))
            neg_ok = (el <= -5.0 and abs(np.degrees(me["phi"])) < 30.0 and speed <= 0.9 * np.linalg.norm(va))
            if neg_ok and abs(_wrap(rho_neg - rho_prev)) < abs(_wrap(rho - rho_prev)):
                self._set(11, rho=rho_neg, glev=-min(NEG_G_MAX, max(n_int, 1.0)) / lodmx)
            else:
                self._set(6, glev=glev)
            return
        if eps > 120.0 and lam > 120.0:
            self._set(8, rho=rho - np.pi / 2.0, glev=1.0 if me["kcas"] > CORNER_KCAS else 0.9)
            return
        self.mode = mode

    @staticmethod
    def _load_for(vn, u, centripetal_g):
        """Load factor that turns the velocity along u with the given centripetal acceleration (in g), with the
        lift also cancelling gravity's component across the velocity."""
        g_perp = np.array([0.0, 0.0, 1.0]) - np.dot([0.0, 0.0, 1.0], vn) * vn  # gravity / G, across the velocity
        need = centripetal_g * u - g_perp
        return float(np.linalg.norm(need))

    # ------------------------------------------------------------------ execution
    def _fly(self, fdm, me, opp, lodmx, lodst):
        c_bn = body_from_ned(me["phi"], me["theta"], me["psi"])
        if self.pointing:
            rel = self._rel(me, opp)
            b = c_bn @ (rel / max(np.linalg.norm(rel), 1e-6))
            roll_err = np.degrees(np.arctan2(b[1], -b[2] + 0.05))
            pitch_err = np.degrees(np.arctan2(-b[2], b[0]))
            aileron = np.clip(roll_err / 40.0, -1.0, 1.0)
            in_plane = np.clip(1.0 - abs(roll_err) / 90.0, 0.0, 1.0)
            elevator = np.clip(-max(pitch_err, 0.0) / 6.0 * in_plane + max(-pitch_err, 0.0) / 6.0, -1.0, 0.5)
            self.n_integ = 0.0
        else:
            n_cmd = self.glev * lodmx
            vn, up, right = plane_axes(me["v"])
            u = np.cos(self.rho) * up + np.sin(self.rho) * right  # the maneuver plane's turn direction
            w = np.cross(vn, u)
            g_perp = np.array([0.0, 0.0, 1.0]) - np.dot([0.0, 0.0, 1.0], vn) * vn
            if n_cmd >= 0.0:
                # lift (in g) n * l with its out-of-plane part cancelling gravity's: n l = a u - (g_perp . w) w
                beta = -float(np.dot(g_perp, w))
                alpha = np.sqrt(max(n_cmd * n_cmd - beta * beta, 0.0))
                lift_dir = alpha * u + beta * w
                lift_dir = lift_dir / np.linalg.norm(lift_dir) if np.linalg.norm(lift_dir) > 1e-6 else u
            else:
                # negative g in the inverted plane: canopy towards u (the plane rho_neg), pushing turns away from
                # u, i.e. towards the opponent (no gravity correction; |n| <= 2 g)
                lift_dir = u
            d = c_bn @ lift_dir  # desired lift axis (-z body) in body axes
            roll_err = np.degrees(np.arctan2(d[1], -d[2]))
            aileron = np.clip(roll_err / 40.0, -1.0, 1.0)
            # pull only once the lift is roughly in the plane (AML rolls first under a high load demand)
            n_target = n_cmd if abs(roll_err) < 45.0 else 1.0
            err = n_target - me["nz"]
            self.n_integ = float(np.clip(self.n_integ + err * self.dt, -3.0, 3.0))
            elevator = np.clip(-(0.12 * err + 0.5 * self.n_integ), -1.0, 1.0)
        return {"aileron": float(aileron), "elevator": float(elevator), "rudder": 0.0,
                "throttle": self._throttle(me, opp), "mode": self.mode}

    # ------------------------------------------------------------------ throttle (CR-4160 3.3.3 + THRTLT overshoot tests)
    def _throttle(self, me, opp):
        if self.mode in (BFM_CLIMB, BFM_DIVE_OVS, BFM_VERT_OVS):
            return 1.0  # TPOSB = 2.0 (afterburner) in all three BFM routines
        if self.mode in (1, 2):  # dive recovery: towards corner speed
            return 0.0 if me["kcas"] > CORNER_KCAS else 1.0
        rel = self._rel(me, opp)
        rng = float(np.linalg.norm(rel))
        rrate = float(np.dot(rel, opp["v"] - me["v"])) / max(rng, 1e-6)  # < 0: closing
        c_bn = body_from_ned(me["phi"], me["theta"], me["psi"])
        x_body = float((c_bn @ rel)[0])
        speed, sa = np.linalg.norm(me["v"]), np.linalg.norm(opp["v"])
        dev = np.degrees(np.arccos(np.clip(np.dot(me["v"], rel) / max(speed * rng, 1e-6), -1.0, 1.0)))
        if x_body >= 0.0:  # the opponent ahead
            angoff = np.degrees(np.arccos(np.clip(np.dot(opp["v"], rel) / max(sa * rng, 1e-6), -1.0, 1.0)))
            if angoff >= 60.0 or dev >= 60.0 or rng >= 5000.0:
                return 1.0
            if rng < 3000.0:
                return 0.0
            if rrate >= -300.0:
                return 1.0
            path = np.degrees(np.arcsin(np.clip(-me["v"][2] / max(speed, 1e-6), -1.0, 1.0)))
            return 0.0 if path < 60.0 else 1.0
        # the opponent behind: its line-of-sight angle to us
        loss = np.degrees(np.arccos(np.clip(np.dot(opp["v"], -rel) / max(sa * rng, 1e-6), -1.0, 1.0)))
        if loss <= 10.0 or loss >= 60.0 or rng >= 1500.0 or rrate >= -300.0:
            return 1.0
        return 0.0


AML_BEHAVIORS = ("aml_b", "aml_b_bfm")


def is_aml(name):
    return isinstance(name, str) and name in AML_BEHAVIORS


def bot_mode_name(env):
    """Current maneuver of the env's rule-based opponent (Han tree or AML), for viewer labels."""
    if getattr(env, "_aml_bot", None) is not None:
        return MODES[env._aml_bot.mode]
    if getattr(env, "_han_bot", None) is not None:
        from tasks.dogfight.han_bot import MODE_NAMES

        return MODE_NAMES[env._han_bot.mode]
    return ""


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi
