"""Rule-based opponent after Han, Cheng & Lv, "Interpretable DRL-based Maneuver Decision of UCAV
Dogfight" (arXiv 2407.01571), re-implemented for the JSBSim F-16 (eval-only; see HAN_BASELINE.md).

Three parts, all taken from the paper (formulas) and cross-checked against the authors' public
code for units (the repository has no licence, nothing was copied):

  * `Strategy`   decision tree: protection -> escape -> yo-yo -> tracking, with the four switches
                 height protection, velocity protection, escape, yo-yo (Table I of the paper has
                 8 combinations of SP = both protections, ES, YY). The one deviation from the paper's
                 thresholds: the height protection starts at 1500 m instead of 1000 m (see H_PROTECT_M).
  * guidance     the eight basic flight maneuvers (BFM): straight, climb, lopping (somersault),
                 split-S, attitude tracking, position tracking, high / low yo-yo. A BFM yields a
                 normal load (clipped to [-1, 5] g), a desired angle of attack alpha_d =
                 clip(4 * load, -4, 20 deg) and a desired roll angle. Errors are in DEGREES,
                 gain 0.02 per degree on the angle error (paper Eq. 13 as implemented by the authors).
  * low level    PID on alpha (elevator), roll angle (aileron), sideslip (rudder), throttle full
                 below Mach 0.9, idle above. Han's surfaces are deflections in degrees; the JSBSim
                 F-16 is fly-by-wire (aileron command = roll-rate command, elevator command =
                 g / pitch-rate command, negative = pull), so the same PID structure is used with
                 gains rescaled once to that interface (constants below, tuned in
                 test_han_bot.py: alpha step response).

Decision rate: the maneuver is re-selected EVERY step (15 Hz, same rate as our own policies); the
multi-stage maneuvers (lopping, split-S) and the yo-yos are committed for `hold_steps` (1 s), because
re-selecting them every step would cancel them before they act.
"""
import numpy as np

FT = 0.3048
R_FT = 20925000.0  # same flat-earth conversion as the env's reward code
G = 9.81
DEG = 180.0 / np.pi

STRAIGHT, CLIMB, LOPPING, SPLIT_S, ATTITUDE, POSITION, HIGH_YOYO, LOW_YOYO = 1, 2, 3, 4, 5, 6, 7, 8
MODE_NAMES = {1: "straight", 2: "climb", 3: "lopping", 4: "split_s", 5: "attitude", 6: "position",
              7: "high_yoyo", 8: "low_yoyo"}
COMMITTED = (LOPPING, SPLIT_S, HIGH_YOYO, LOW_YOYO)

# --- decision tree thresholds (paper Sec. IV-A, metres / degrees) -------------------------------
# Paper: 1000 m. Ours: 1500 m (user decision). Our F-16 pulls out with a lower g cap than Han's open-loop plant
# (8 g by decision, stick limited by dynamic pressure) and our crash deck (1000 ft) is ~300 m above his (10 m).
# Only the variants with SP on are affected.
H_PROTECT_M = 1500.0
MACH_PROTECT = 0.3
D_CLOSE_M = 3000.0
ATA_AIM_DEG = 30.0
ESCAPE_DEG = 120.0
YOYO_AA_MIN, YOYO_AA_MAX = 30.0, 60.0
YOYO_KH = 0.1          # authors' code: dh = kh * V^2 / (2 g)
MACH_CRUISE = 0.9
ALPHA_MIN, ALPHA_MAX, ALPHA_FULL = -4.0, 20.0, 30.0
K_ANGLE = 0.02         # load gain per degree of angle error (clipped to +-1 -> V m/s^2)
K_ALPHA_PER_G = 4.0

# --- interface to the JSBSim FBW (our retuning of Han's PID gains; surfaces normalised) ----------
# Han: aileron deflection = 0.07 * roll_err[deg] (limit 21.5 deg); elevator = PID on alpha
# (0.8, -1.8 on alpha-dot, I 10, limit 25 deg); rudder = 12 * beta_err - 4 * beta-dot (limit 30 deg).
AIL_PER_DEG = 0.07 / 21.5
ELEV_KP, ELEV_KD, ELEV_KI = 0.05, 0.0, 0.15   # Han 0.8/25, -1.8/25, 10/25; D = 0 (FBW damps pitch), see HAN_BASELINE.md
ELEV_KP_SCALE = 1.0    # set by the alpha-step calibration (see test_han_bot.py / HAN_BASELINE.md)
ELEV_I_MAX = 0.5
RUD_KP, RUD_KD = 12.0 / 30.0, 4.0 / 30.0
NZ_LIMIT = 9.0         # same g threshold our policies are penalised at (g_limit_penalty at g > 9); the bot's pull is
                      # faded out between 9 and 10.5 g. No other bot-side limiter: same airframe, same stick range.


def angle_error(angle, angle_des):
    e = angle_des - angle
    if e > 180.0:
        e -= 360.0
    elif e < -180.0:
        e += 360.0
    return e


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def read_state(fdm):
    """What the bot needs from one JSBSim FDM (no sensor noise: perfect state, as in the paper)."""
    vn, ve, vd = (fdm["velocities/v-north-fps"] * FT, fdm["velocities/v-east-fps"] * FT,
                  fdm["velocities/v-down-fps"] * FT)
    phi, theta, psi = fdm["attitude/phi-rad"], fdm["attitude/pitch-rad"], fdm["attitude/psi-rad"]
    gs = float(np.sqrt(vn * vn + ve * ve + vd * vd))
    return {
        "lat": fdm["position/lat-geod-rad"], "lon": fdm["position/long-gc-rad"],
        "alt_ft": fdm["position/h-sl-ft"], "height_m": fdm["position/h-sl-ft"] * FT,
        "phi": phi, "theta": theta, "psi": psi,
        "gs": gs, "mach": fdm["velocities/mach"],
        "vd": vd,  # m/s, positive = sinking
        "path_pitch": float(np.arctan2(-vd, np.hypot(vn, ve))), "path_yaw": float(np.arctan2(ve, vn)),
        "alpha": fdm["aero/alpha-deg"], "beta": fdm["aero/beta-deg"],
        "nz": fdm["accelerations/Nz"], "qbar": fdm["aero/qbar-psf"],
        "heading": np.array([np.cos(theta) * np.cos(psi), np.cos(theta) * np.sin(psi), -np.sin(theta)]),
    }


def los_vector_m(me, tgt):
    """NED vector (m) from `me` to `tgt`, same flat-earth math as the env."""
    dN = (tgt["lat"] - me["lat"]) * R_FT
    dE = (tgt["lon"] - me["lon"]) * R_FT * np.cos(me["lat"])
    dD = me["alt_ft"] - tgt["alt_ft"]
    return np.array([dN, dE, dD]) * FT


class Strategy:
    """Decision tree of the paper / authors' `Strategy.process` (modes 1..8), height protection at 1500 m."""

    def __init__(self, sp=True, es=True, yy=True, h_protect_m=None, close_attitude_only=False):
        self.height_protection = self.velocity_protection = bool(sp)
        # authors' train/Env/strategy.py (the evaluation code): inside d_close it always returns attitude tracking
        # (the paper's "position tracking if ATA > 30" branch is commented out there)
        self.close_attitude_only = bool(close_attitude_only)
        self.h_protect_m = H_PROTECT_M if h_protect_m is None else float(h_protect_m)  # paper: 1000 m
        self.escape = bool(es)
        self.use_yoyo = bool(yy)

    def process(self, me, tgt):
        if self.height_protection and me["height_m"] < self.h_protect_m:
            return CLIMB
        if self.velocity_protection and me["mach"] < MACH_PROTECT:
            return STRAIGHT
        los = los_vector_m(me, tgt)
        d = float(np.linalg.norm(los))
        if d <= 0.0:
            return POSITION
        ata = np.degrees(np.arccos(np.clip(np.dot(los, me["heading"]) / d, -1.0, 1.0)))
        aa = np.degrees(np.arccos(np.clip(np.dot(los, tgt["heading"]) / d, -1.0, 1.0)))
        if d > D_CLOSE_M:
            if self.use_yoyo and ata < ATA_AIM_DEG and YOYO_AA_MIN < aa < YOYO_AA_MAX:
                return LOW_YOYO if me["gs"] < tgt["gs"] else HIGH_YOYO
            return POSITION
        if self.escape and ata > ESCAPE_DEG and aa > ESCAPE_DEG:
            return LOPPING if me["height_m"] > tgt["height_m"] else SPLIT_S
        return POSITION if ata > ATA_AIM_DEG and not self.close_attitude_only else ATTITUDE


class HanBot:
    """Eight-BFM decision-tree opponent. `step(me, tgt)` -> dict of normalised FBW commands."""

    def __init__(self, sp=True, es=True, yy=True, hold_steps=15, dt=1.0 / 15.0, h_protect_m=None,
                 decision_steps=None, close_attitude_only=False):
        self.strategy = Strategy(sp, es, yy, h_protect_m, close_attitude_only)
        self.hold_steps = int(hold_steps)
        # None: re-select every step (committed maneuvers held hold_steps). N: the authors' code, one decision per
        # N steps (their 1 s decision period), the mode held in between whatever it is
        self.decision_steps = None if decision_steps is None else int(decision_steps)
        self.dt = dt
        self.reset()

    def reset(self):
        self.mode = POSITION
        self._hold = 0
        self._since = 0
        self.alpha_last = None
        self.alpha_integral = 0.0
        self.beta_last = None
        self.sp_stage1 = self.sp_stage2 = True
        self.mode_counts = {m: 0 for m in MODE_NAMES}

    # ------------------------------------------------------------------ selection
    def select(self, me, tgt):
        if self.decision_steps is not None:
            if self._since % self.decision_steps == 0:
                self._held = self.strategy.process(me, tgt)
            self._since += 1
            return self._held
        if self._hold > 0 and self.mode in COMMITTED:
            self._hold -= 1
            return self.mode
        mode = self.strategy.process(me, tgt)
        if mode in COMMITTED and mode != self.mode:
            self._hold = self.hold_steps - 1
        return mode

    # ------------------------------------------------------------------ guidance
    def _loads(self, me, pitch_ref_deg, yaw_ref_deg, pitch_des, yaw_des):
        """Return (alpha_des, roll_des_deg) for a tracking maneuver. `*_ref` is the angle that is
        driven to `*_des` (path angles for position tracking, Euler angles for attitude tracking)."""
        pitch_err = angle_error(pitch_ref_deg, pitch_des)
        yaw_err = angle_error(yaw_ref_deg, yaw_des)
        gs, pp = me["gs"], me["path_pitch"]
        pitch_load = gs * np.clip(K_ANGLE * pitch_err, -1.0, 1.0) + G * np.cos(pp)
        yaw_load = gs * np.clip(K_ANGLE * yaw_err, -1.0, 1.0) * np.cos(pp)
        load_traj = np.array([0.0, yaw_load, -pitch_load])
        r_traj = _rz(me["path_yaw"]) @ _ry(pp)
        r_vel = r_traj @ _rx(me["phi"])
        load_vel = r_vel.T @ (r_traj @ load_traj)
        load = float(np.clip(-load_vel[2] / G, -1.0, 5.0))
        alpha_des = float(np.clip(load * K_ALPHA_PER_G, ALPHA_MIN, ALPHA_MAX))
        roll_des = float(np.degrees(np.arctan2(load_traj[1], -load_traj[2])))
        return alpha_des, roll_des

    def _straight(self, me, pitch_des):
        pitch_err = angle_error(np.degrees(me["theta"]), pitch_des)
        load = me["gs"] * np.clip(K_ANGLE * pitch_err, -1.0, 1.0) + G * np.cos(me["path_pitch"])
        load = float(np.clip(load / G, -1.0, 5.0))
        return float(np.clip(load * K_ALPHA_PER_G, ALPHA_MIN, ALPHA_MAX)), 0.0

    def guidance(self, mode, me, tgt):
        """-> (alpha_des deg, roll_des deg, full_throttle)"""
        roll = np.degrees(me["phi"])
        if mode == STRAIGHT:
            a, r = self._straight(me, 0.0)
            return a, r, me["mach"] < MACH_CRUISE
        if mode == CLIMB:
            a, r = self._straight(me, 20.0)
            return a, r, me["mach"] < MACH_CRUISE
        if mode == LOPPING:
            return ALPHA_FULL, (0.0 if abs(roll) < 90.0 else 180.0), True
        if mode == SPLIT_S:
            if self.sp_stage1:
                if abs(roll) > 170.0:
                    self.sp_stage1 = False
                return 0.0, 180.0, True
            if self.sp_stage2:
                if np.degrees(me["theta"]) > 2.0:
                    self.sp_stage2 = False
                return ALPHA_FULL, (180.0 if abs(roll) > 160.0 else 0.0), True
            a, r = self._straight(me, 0.0)
            return a, r, True
        los = los_vector_m(me, tgt)
        horiz = float(np.hypot(los[0], los[1]))
        yaw_des = float(np.degrees(np.arctan2(los[1], los[0])))
        if mode == ATTITUDE:
            pitch_des = float(np.degrees(np.arctan2(-los[2], horiz)))
            a, r = self._loads(me, np.degrees(me["theta"]), np.degrees(me["psi"]), pitch_des, yaw_des)
        else:
            off = 0.0
            if mode in (HIGH_YOYO, LOW_YOYO):
                off = me["gs"] ** 2 / (2.0 * 9.805) * (YOYO_KH if mode == HIGH_YOYO else -YOYO_KH)
            pitch_des = float(np.degrees(np.arctan2(-los[2] + off, horiz)))
            a, r = self._loads(me, np.degrees(me["path_pitch"]), np.degrees(me["path_yaw"]), pitch_des, yaw_des)
        return a, r, me["mach"] < MACH_CRUISE

    # ------------------------------------------------------------------ low level
    def _elevator(self, me, alpha_des):
        alpha = me["alpha"]
        if self.alpha_last is None:
            self.alpha_last = alpha
        err = angle_error(alpha, alpha_des)
        alpha_dot = (alpha - self.alpha_last) / self.dt
        self.alpha_last = alpha
        self.alpha_integral = float(np.clip(self.alpha_integral + ELEV_KI * err * self.dt, -ELEV_I_MAX, ELEV_I_MAX))
        ctrl = ELEV_KP_SCALE * (ELEV_KP * err - ELEV_KD * alpha_dot) + self.alpha_integral
        cmd = -float(np.clip(ctrl, -0.44, 1.0))  # FBW: negative stick = pull, push is capped at +0.44
        if cmd < 0.0 and me["nz"] > NZ_LIMIT:  # g limit: fade the pull out between 9 and 10.5 g
            cmd *= float(np.clip((NZ_LIMIT + 1.5 - me["nz"]) / 1.5, 0.0, 1.0))
        return float(np.clip(cmd, -1.0, 0.44))

    def _aileron(self, me, roll_des):
        err = angle_error(np.degrees(me["phi"]), roll_des)
        return float(np.clip(AIL_PER_DEG * err, -1.0, 1.0))

    def _rudder(self, me):
        beta = me["beta"]
        if self.beta_last is None:
            self.beta_last = beta
        beta_dot = (beta - self.beta_last) / self.dt
        self.beta_last = beta
        return float(np.clip(RUD_KP * (0.0 - beta) - RUD_KD * beta_dot, -1.0, 1.0))

    def step(self, me, tgt):
        mode = self.select(me, tgt)
        if mode == SPLIT_S and self.mode != SPLIT_S:
            self.sp_stage1 = self.sp_stage2 = True  # a new split-S starts from stage 1
        self.mode = mode
        self.mode_counts[mode] += 1
        alpha_des, roll_des, full_thr = self.guidance(mode, me, tgt)
        return {
            "mode": mode, "alpha_des": alpha_des, "roll_des": roll_des,
            "elevator": self._elevator(me, alpha_des), "aileron": self._aileron(me, roll_des),
            "rudder": self._rudder(me), "throttle": 1.0 if full_thr else 0.0,
        }


# ---------------------------------------------------------------------------- initial conditions
def mach_to_cas_kts(mach, alt_ft):
    """Calibrated airspeed (kts) for a Mach number at `alt_ft` (ISA troposphere / isothermal above)."""
    alt = min(alt_ft, 36089.0)
    theta = 1.0 - 6.8756e-6 * alt
    p_ratio = theta ** 5.2559 if alt_ft <= 36089.0 else 0.2234 * np.exp(-(alt_ft - 36089.0) / 20806.7)
    qc_over_p = (1.0 + 0.2 * mach * mach) ** 3.5 - 1.0
    qc_over_p0 = qc_over_p * p_ratio
    return float(661.4786 * np.sqrt(5.0 * ((qc_over_p0 + 1.0) ** (2.0 / 7.0) - 1.0)))


# The paper draws Mach 0.3-0.9 and 3-8 km. We use the part of that range that also lies inside our training
# distribution (initial Mach >= ~0.5, 10-20k ft): Mach 0.5-0.9, 3.05-6.1 km. Everything else (box, headings,
# level start) is the paper's. The paper redraws pairs closer than 500 m; we raise that to 2220 m (7283 ft), the
# separation of our closest structured training starts (offensive/defensive, IC offset 0.02 deg): with 500 m, 22 % of
# the starts were closer than anything but a rare `random` training draw.
HAN_MACH = (0.5, 0.9)
HAN_ALT_M = (10000.0 * FT, 20000.0 * FT)
HAN_MIN_SEP_M = 2220.0


def sample_han_ics(rng, lat0=37.6190, lon0=-122.3749, min_sep_m=HAN_MIN_SEP_M, mach_range=HAN_MACH, alt_range_m=HAN_ALT_M):
    """Initial conditions after the paper (Sec. IV-A): each aircraft at a random point of [-3, 3] km x [-3, 3] km,
    altitude and Mach drawn from HAN_ALT_M / HAN_MACH, level (pitch = roll = 0), random heading; pairs closer than
    min_sep_m are redrawn (paper: 500 m, here HAN_MIN_SEP_M). Pass min_sep_m=500 and the paper's own ranges
    (0.3-0.9, 3000-8000 m) to reproduce them."""
    while True:
        pts = []
        for _ in range(2):
            n_m, e_m = rng.uniform(-3000.0, 3000.0), rng.uniform(-3000.0, 3000.0)
            alt_m = rng.uniform(*alt_range_m)
            mach = mach_range[1] - rng.uniform() * (mach_range[1] - mach_range[0])
            yaw = rng.uniform(-1.0, 1.0) * 180.0
            pts.append((n_m, e_m, alt_m, mach, yaw))
        d = np.sqrt((pts[0][0] - pts[1][0]) ** 2 + (pts[0][1] - pts[1][1]) ** 2 + (pts[0][2] - pts[1][2]) ** 2)
        if d > min_sep_m:
            break
    ics = {}
    for agent, (n_m, e_m, alt_m, mach, yaw) in zip(("agent_1", "agent_2"), pts):
        alt_ft = alt_m / FT
        lat = lat0 + np.degrees(n_m / FT / R_FT)
        lon = lon0 + np.degrees(e_m / FT / (R_FT * np.cos(np.radians(lat0))))
        ics[agent] = {"alt": alt_ft, "vc": mach_to_cas_kts(mach, alt_ft), "pitch": 0.0, "roll": 0.0,
                      "yaw": yaw % 360.0, "lat": lat, "long": lon, "mach": mach}
    return ics


HAN_VARIANTS = tuple(f"han_{sp}{es}{yy}" for sp in "01" for es in "01" for yy in "01")


def parse_behavior(name):
    """'han_111' -> (sp, es, yy). Bits are SP (height + velocity protection), ES (escape), YY (yo-yo)."""
    bits = name[len("han_"):]
    if not name.startswith("han_") or len(bits) != 3 or any(b not in "01" for b in bits):
        raise ValueError(f"bad Han behavior '{name}', expected han_<SP><ES><YY> with 0/1 bits")
    return tuple(b == "1" for b in bits)


def is_han(name):
    return isinstance(name, str) and name.startswith("han_")
