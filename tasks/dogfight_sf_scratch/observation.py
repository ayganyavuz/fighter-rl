"""Multi-agent-ready observation (v2) -- see OBSERVATION_DESIGN.md and inputs.pdf.

Layout of the flat vector, every block oldest frame first (lags in `lags` order):

    [ own(23) x L | target(22) x L | enemy_1(22) | enemy_2(22) | friend_1(10) | friend_2(10) | flags(5) ]

`L = len(lags)`. Only the own and target blocks carry history; the extra enemy and
friend slots hold the current frame. In 1v1 the extra slots are zero with their
validity flag at 0. flags = [target, enemy_1, enemy_2, friend_1, friend_2] valid.

Features are pure functions of two plain aircraft-state dicts (`read_state`), so they
can be unit-tested without JSBSim. All values are clipped to [-1, 1].
"""

from collections import deque

import numpy as np

R_FT = 20925000.0  # same flat-earth conversion as the reward code
G_FT_S2 = 32.174
KTS_TO_FPS = 1.68781

OWN_DIM = 23
ENEMY_DIM = 22
FRIEND_DIM = 10
N_EXTRA_ENEMIES = 2
N_FRIENDS = 2
N_FLAGS = 1 + N_EXTRA_ENEMIES + N_FRIENDS
DEFAULT_LAGS = (100, 50, 2, 1, 0)

OWN_NAMES = (
    "norm_alt", "log_alt", "norm_vc", "norm_mach", "roll_sin", "roll_cos", "norm_pitch",
    "norm_p", "norm_q", "norm_r", "norm_climb", "norm_tti",
    "norm_alpha", "norm_beta", "norm_g", "norm_qbar", "norm_thrust",
    "elev", "ail", "rud", "thr",
    "norm_my_energy", "norm_delta_energy",
)
ENEMY_NAMES = (
    "norm_distance", "log_distance", "norm_delta_alt", "log_delta_alt",
    "off_x", "log_off_x", "off_y", "log_off_y", "norm_ata", "norm_aa",
    "los_x", "los_y", "los_z", "opp_dir_x", "opp_dir_y", "opp_dir_z",
    "closure_rate", "ata_rate",
    "norm_opp_vc", "opp_roll_sin", "opp_roll_cos", "norm_opp_pitch",
)
FRIEND_NAMES = (
    "los_x", "los_y", "los_z", "log_distance", "closure_rate",
    "opp_dir_x", "opp_dir_y", "opp_dir_z", "norm_opp_vc", "log_delta_alt",
)
assert len(OWN_NAMES) == OWN_DIM and len(ENEMY_NAMES) == ENEMY_DIM and len(FRIEND_NAMES) == FRIEND_DIM

# v3 (Exp 19): ATA / AA from the aircraft noses instead of the velocity vectors, plus two fine-scale
# angle features per enemy, tanh(ATA / 8 deg) for our nose and for the enemy's nose (a 3 deg lock is
# only 0.017 in ATA / pi; the saturating tanh resolves 0..16 deg).
FINE_ANGLE_DEG = 8.0
ENEMY_NAMES_V3 = ENEMY_NAMES + ("fine_ata", "fine_opp_ata")
ENEMY_DIM_V3 = len(ENEMY_NAMES_V3)


def enemy_dim(version="v2"):
    return ENEMY_DIM_V3 if version == "v3" else ENEMY_DIM


def obs_dim(lags=DEFAULT_LAGS, version="v2"):
    n = len(lags)
    ed = enemy_dim(version)
    return (OWN_DIM + ed) * n + N_EXTRA_ENEMIES * ed + N_FRIENDS * FRIEND_DIM + N_FLAGS


def team_input_columns(lags=DEFAULT_LAGS, version="v2"):
    """Indices of the inputs that are always zero in 1v1: the extra enemy and friend slots and their
    validity flags (the target flag excluded)."""
    ed = enemy_dim(version)
    start = (OWN_DIM + ed) * len(lags)
    slots = list(range(start, start + N_EXTRA_ENEMIES * ed + N_FRIENDS * FRIEND_DIM))
    flags_start = start + len(slots)
    return slots + list(range(flags_start + 1, flags_start + N_FLAGS))


def read_state(fdm):
    """Snapshot of the JSBSim properties the observation needs."""
    return {
        "alt": fdm["position/h-sl-ft"],
        "lat": fdm["position/lat-geod-rad"],
        "lon": fdm["position/long-gc-rad"],
        "vc_kts": fdm["velocities/vc-kts"],
        "vt_fps": fdm["velocities/vt-fps"],
        "mach": fdm["velocities/mach"],
        "phi": fdm["attitude/phi-rad"],
        "theta": fdm["attitude/pitch-rad"],
        "psi": fdm["attitude/psi-rad"],
        "p": fdm["velocities/p-rad_sec"],
        "q": fdm["velocities/q-rad_sec"],
        "r": fdm["velocities/r-rad_sec"],
        "hdot": fdm["velocities/h-dot-fps"],
        "alpha": fdm["aero/alpha-rad"],
        "beta": fdm["aero/beta-rad"],
        "nz": fdm["accelerations/Nz"],
        "qbar": fdm["aero/qbar-psf"],
        "thrust": fdm["propulsion/engine/thrust-lbs"],
        "elev": fdm["fcs/elevator-cmd-norm"],
        "ail": fdm["fcs/aileron-cmd-norm"],
        "rud": fdm["fcs/rudder-cmd-norm"],
        "thr": fdm["fcs/throttle-cmd-norm"],
        "v_ned": np.array(
            [fdm["velocities/v-north-fps"], fdm["velocities/v-east-fps"], fdm["velocities/v-down-fps"]],
            dtype=np.float64,
        ),
    }


def specific_energy(s):
    return s["alt"] + s["vt_fps"] ** 2 / (2.0 * G_FT_S2)


def ned_to_body(phi, theta, psi):
    """DCM C_nb: NED vector -> body axes (x forward, y right, z down), 3-2-1 Euler."""
    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cps, sps = np.cos(psi), np.sin(psi)
    return np.array(
        [
            [cth * cps, cth * sps, -sth],
            [sph * sth * cps - cph * sps, sph * sth * sps + cph * cps, sph * cth],
            [cph * sth * cps + sph * sps, cph * sth * sps - sph * cps, cph * cth],
        ]
    )


def nose_ned(phi, theta, psi):
    """Unit vector of the aircraft nose (body x axis) in NED."""
    return np.array([np.cos(theta) * np.cos(psi), np.cos(theta) * np.sin(psi), -np.sin(theta)])


def relative_ned(own, other):
    """NED vector (ft) from `own` to `other`, same flat-earth math as the rewards."""
    dN = (other["lat"] - own["lat"]) * R_FT
    dE = (other["lon"] - own["lon"]) * R_FT * np.cos(own["lat"])
    dD = own["alt"] - other["alt"]
    return np.array([dN, dE, dD])


def _angle(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)))


def geometry(own, other, nose=False):
    """Range, ATA, AA and body-frame unit vectors of `other` as seen from `own`. `nose=True`
    measures ATA from our nose and AA as pi - (the other's nose to us angle), the v3 convention."""
    los_ned = relative_ned(own, other)
    dist = float(np.linalg.norm(los_ned))
    if nose:
        ata = _angle(nose_ned(own["phi"], own["theta"], own["psi"]), los_ned)
        aa = float(np.pi - _angle(nose_ned(other["phi"], other["theta"], other["psi"]), -los_ned))
    else:
        ata = _angle(own["v_ned"], los_ned)
        aa = _angle(other["v_ned"], los_ned)
    c_nb = ned_to_body(own["phi"], own["theta"], own["psi"])
    los_b = c_nb @ los_ned / dist if dist > 0.0 else np.zeros(3)
    vn = np.linalg.norm(other["v_ned"])
    dir_b = c_nb @ other["v_ned"] / vn if vn > 0.0 else np.zeros(3)
    return {"dist": dist, "ata": ata, "aa": aa, "los_b": los_b, "dir_b": dir_b, "delta_alt": other["alt"] - own["alt"]}


def _slog(x, ref, top):
    """sign(x) * ln(1 + |x|/ref) / ln(1 + top/ref)."""
    return np.sign(x) * np.log1p(abs(x) / ref) / np.log1p(top / ref)


def _log_distance(d):
    return 2.0 * (np.log(max(d, 200.0)) - np.log(200.0)) / (np.log(100000.0) - np.log(200.0)) - 1.0


def own_features(own, target=None):
    h = max(own["alt"] - 1000.0, 0.0)
    sink = max(-own["hdot"], 0.0)
    tti = h / sink if sink > 0.0 else np.inf
    energy = specific_energy(own)
    d_energy = energy - specific_energy(target) if target is not None else 0.0
    return np.array(
        [
            (own["alt"] - 15000.0) / 15000.0,
            2.0 * np.log1p(h / 1000.0) / np.log1p(29000.0 / 1000.0) - 1.0,
            (own["vc_kts"] - 400.0) / 400.0,
            (own["mach"] - 0.6) / 0.8,
            np.sin(own["phi"]),
            np.cos(own["phi"]),
            own["theta"] / np.pi,
            own["p"] / (1.25 * np.pi),
            own["q"] * 5.0 / np.pi,
            own["r"] * 6.0 / np.pi,
            own["hdot"] / 1000.0,
            2.0 * np.exp(-tti / 10.0) - 1.0,
            own["alpha"] * 3.0 / np.pi,
            own["beta"] * 6.0 / np.pi,
            own["nz"] / 12.0,
            (own["qbar"] - 1000.0) / 1000.0,
            (own["thrust"] - 14000.0) / 19000.0,
            own["elev"],
            own["ail"],
            own["rud"],
            own["thr"],
            (energy - 22000.0) / 21000.0,
            d_energy / 20000.0,
        ],
        dtype=np.float64,
    )


def enemy_features(own, enemy, geo, prev, dt, fine=False):
    """22 features of one enemy (24 with `fine`, v3). `prev` = (ata, dist) of the previous step or None
    (-> closure_rate = ata_rate = 0)."""
    d = geo["dist"]
    los_b = geo["los_b"]
    off_x, off_y = d * los_b[0], d * los_b[1]
    if prev is None or dt <= 0.0:
        closure, ata_rate = 0.0, 0.0
    else:
        closure = (prev[1] - d) / dt / 2200.0
        ata_rate = np.tanh(np.degrees(geo["ata"] - prev[0]) / dt / 15.0)
    feats = np.array(
        [
            (d - 75000.0) / 75000.0,
            _log_distance(d),
            geo["delta_alt"] / 15000.0,
            _slog(geo["delta_alt"], 500.0, 10000.0),
            off_x / 100000.0,
            _slog(off_x, 500.0, 75000.0),
            off_y / 100000.0,
            _slog(off_y, 500.0, 75000.0),
            geo["ata"] / np.pi,
            geo["aa"] / np.pi,
            los_b[0], los_b[1], los_b[2],
            geo["dir_b"][0], geo["dir_b"][1], geo["dir_b"][2],
            closure,
            ata_rate,
            (enemy["vc_kts"] - 400.0) / 400.0,
            np.sin(enemy["phi"]),
            np.cos(enemy["phi"]),
            enemy["theta"] / np.pi,
        ],
        dtype=np.float64,
    )
    if fine:
        fine_deg = np.radians(FINE_ANGLE_DEG)
        opp_ata = np.pi - geo["aa"]
        feats = np.concatenate([feats, [np.tanh(geo["ata"] / fine_deg), np.tanh(opp_ata / fine_deg)]])
    return feats


def friend_features(own, friend, geo, prev, dt):
    """10 features of one friendly aircraft (no weapon-geometry terms)."""
    closure = 0.0 if prev is None or dt <= 0.0 else (prev[1] - geo["dist"]) / dt / 2200.0
    return np.array(
        [
            geo["los_b"][0], geo["los_b"][1], geo["los_b"][2],
            _log_distance(geo["dist"]),
            closure,
            geo["dir_b"][0], geo["dir_b"][1], geo["dir_b"][2],
            (friend["vc_kts"] - 400.0) / 400.0,
            _slog(geo["delta_alt"], 500.0, 10000.0),
        ],
        dtype=np.float64,
    )


def _clean(x):
    return np.clip(np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)


class ObservationBuilder:
    """Per-aircraft observation: owns the lag history and the previous-step geometry
    used for closure_rate / ata_rate. Call `reset()` at episode start and `build()`
    exactly once per RL step."""

    def __init__(self, lags=DEFAULT_LAGS, dt=1.0 / 15.0, version="v2"):
        self.lags = tuple(lags)
        self.dt = float(dt)
        self.version = version
        self.enemy_dim = enemy_dim(version)
        self.dim = obs_dim(self.lags, version)
        self.reset()

    def reset(self):
        depth = max(max(self.lags), 1)
        self._own_hist = deque(maxlen=depth)
        self._tgt_hist = deque(maxlen=depth)
        self._prev = {}

    def retarget(self, past):
        """A new target: rebuild the own and target history as if it had been the target all along. `past` holds the
        (own, target) state pairs of the steps before this one, oldest first (up to max lag + 1: the oldest one then
        only gives the next one its closure / ata rate). The own frames are rebuilt too: their energy difference is
        to the target. The rates of the extra enemy and friend slots are kept (keyed by aircraft)."""
        depth = max(max(self.lags), 1)
        self._own_hist, self._tgt_hist = deque(maxlen=depth), deque(maxlen=depth)
        prev = None
        for own, target in past:
            geo = geometry(own, target, nose=self.version == "v3")
            self._tgt_hist.append(_clean(enemy_features(own, target, geo, prev, self.dt, fine=self.version == "v3")))
            self._own_hist.append(_clean(own_features(own, target)))
            prev = (geo["ata"], geo["dist"])
        self._prev.pop("target", None)
        if prev is not None:
            self._prev["target"] = prev

    def _stack(self, hist, current):
        frames = []
        for lag in self.lags:
            if lag == 0:
                frames.append(current)
            elif len(hist) >= lag:
                frames.append(hist[-lag])
            else:
                frames.append(current)  # not enough history yet -> current frame
        hist.append(current)
        return np.concatenate(frames)

    def build(self, own, target=None, extra_enemies=(), friends=()):
        """own/target: state dicts. extra_enemies / friends: lists of (key, state);
        key identifies the aircraft across steps for the rate features. Slots beyond
        N_EXTRA_ENEMIES / N_FRIENDS are ignored (callers pass them nearest-first)."""
        dt = self.dt
        seen = {}
        if target is None:
            tgt_frame = np.zeros(self.enemy_dim)
            tgt_valid = 0.0
        else:
            geo = geometry(own, target, nose=self.version == "v3")
            tgt_frame = enemy_features(own, target, geo, self._prev.get("target"), dt, fine=self.version == "v3")
            seen["target"] = (geo["ata"], geo["dist"])
            tgt_valid = 1.0
        own_frame = own_features(own, target)
        parts = [self._stack(self._own_hist, _clean(own_frame)), self._stack(self._tgt_hist, _clean(tgt_frame))]

        flags = [tgt_valid]
        for i in range(N_EXTRA_ENEMIES):
            if i < len(extra_enemies):
                key, st = extra_enemies[i]
                geo = geometry(own, st, nose=self.version == "v3")
                parts.append(_clean(enemy_features(own, st, geo, self._prev.get(("e", key)), dt, fine=self.version == "v3")))
                seen[("e", key)] = (geo["ata"], geo["dist"])
                flags.append(1.0)
            else:
                parts.append(np.zeros(self.enemy_dim))
                flags.append(0.0)
        for i in range(N_FRIENDS):
            if i < len(friends):
                key, st = friends[i]
                geo = geometry(own, st, nose=self.version == "v3")
                parts.append(_clean(friend_features(own, st, geo, self._prev.get(("f", key)), dt)))
                seen[("f", key)] = (geo["ata"], geo["dist"])
                flags.append(1.0)
            else:
                parts.append(np.zeros(FRIEND_DIM))
                flags.append(0.0)
        parts.append(np.array(flags))
        self._prev = seen
        return np.concatenate(parts).astype(np.float32)


# --- v1: the original 28-dim observation, kept for the observation A/B (Exp 16) and for
# --- evaluating / playing against pre-v2 checkpoints. Mirrors tasks/dogfight's _get_obs.

V1_FRAME_DIM = 28
V1_STACK = 4  # SuperSuit frame_stack_v1(4) of the original trainer


def obs_dim_v1(stack=V1_STACK):
    return V1_FRAME_DIM * stack


def v1_frame(own, target, ata, aa, dist):
    """The 28 original features. `ata`/`aa`/`dist` come from the env's step cache exactly
    like the original code (its distance is not the flat-earth one)."""
    e_own, e_opp = specific_energy(own), specific_energy(target)
    frame = np.array(
        [
            own["alt"] / 50000.0, own["vc_kts"] / 1500.0, own["mach"] / 2.0,
            own["phi"] / np.pi, own["theta"] / np.pi,
            own["p"] / np.pi, own["q"] / np.pi, own["r"] / np.pi, own["hdot"] / 1000.0,
            own["alpha"] / np.pi, own["beta"] / np.pi, own["nz"] / 12.0,
            own["qbar"] / 2500.0, own["thrust"] / 30000.0,
            own["elev"], own["ail"], own["rud"], own["thr"],
            dist / 100000.0, (target["alt"] - own["alt"]) / 30000.0, ata / np.pi, aa / np.pi,
            target["vc_kts"] / 1000.0, target["phi"] / np.pi, target["theta"] / np.pi,
            e_own / 120000.0, e_opp / 120000.0, (e_own - e_opp) / 50000.0,
        ],
        dtype=np.float32,
    )
    return np.clip(np.nan_to_num(frame, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)


class ObservationBuilderV1:
    """Original observation: 28-dim frame, SuperSuit-style 4-frame stack (zeros at reset,
    oldest frame first)."""

    legacy = True  # built from the env's step cache (ata / aa / dist), see SelfPlayDogfightEnv._get_obs

    def __init__(self, stack=V1_STACK):
        self.stack = int(stack)
        self.dim = obs_dim_v1(self.stack)
        self.reset()

    def reset(self):
        self._buf = np.zeros(self.dim, dtype=np.float32)

    def build(self, own, target, ata, aa, dist):
        self._buf[:-V1_FRAME_DIM] = self._buf[V1_FRAME_DIM:]
        self._buf[-V1_FRAME_DIM:] = v1_frame(own, target, ata, aa, dist)
        return self._buf.copy()


# --- legacy temporal stacks of the original 28-dim frame (Exp 12.3 .. 12.3.4 checkpoints) ---

LEGACY_LAGS = {140: (100, 3, 2, 1, 0), 168: (100, 50, 3, 2, 1, 0)}
LEGACY_DIMS = (obs_dim_v1(),) + tuple(LEGACY_LAGS)  # 112 plain 4-frame stack, 140, 168


class ObservationBuilderLegacyTemporal:
    """Original `use_temporal_stack` observation: the 28-dim frames of `lags` steps ago from the
    raw history (the current frame stands in until that much history exists). `lags` is
    ordered oldest first, like the original env."""

    legacy = True

    def __init__(self, lags):
        self.lags = tuple(lags)
        self.dim = V1_FRAME_DIM * len(self.lags)
        self.reset()

    def reset(self):
        self._hist = deque(maxlen=max(self.lags))

    def build(self, own, target, ata, aa, dist):
        frame = v1_frame(own, target, ata, aa, dist)
        frames = []
        for lag in self.lags:
            if lag == 0 or len(self._hist) < lag:
                frames.append(frame)
            else:
                frames.append(self._hist[-lag])
        self._hist.append(frame)
        return np.concatenate(frames).astype(np.float32)


def make_legacy_builder(dim):
    """Observation builder of a pre-v2 policy from its input width."""
    if dim == obs_dim_v1():
        return ObservationBuilderV1()
    if dim in LEGACY_LAGS:
        return ObservationBuilderLegacyTemporal(LEGACY_LAGS[dim])
    raise ValueError(f"no legacy observation format with {dim} inputs (known: {LEGACY_DIMS})")
