"""Sensor and control noise models for Stage 5 (see STAGE5_DESIGN.md sections 3-4).

SensorModel corrupts a normalised 28-dim observation frame: per-episode Gaussian
bias, per-step Gaussian noise (both scaled by a fixed per-input std table) and a
common integer-step delay. ControlNoiseModel corrupts the action (3 or 4 channels) with a
per-episode Gaussian bias and per-step Gaussian noise. Both are inactive (identity,
no RNG draws) until `reset` is called with non-zero parameters.
"""
from collections import deque

import numpy as np

OBS_DIM = 28

CHANNEL_NAMES = (
    "alt", "vc", "mach", "roll", "pitch", "p", "q", "r", "climb", "alpha", "beta",
    "Nz", "qbar", "thrust", "elev_cmd", "ail_cmd", "rud_cmd", "thr_cmd", "dist",
    "d_alt", "ATA", "AA", "opp_vc", "opp_roll", "opp_pitch", "my_E", "opp_E", "dE",
)

# std_i of each normalised (clipped) observation channel, measured on clean
# 12.3.4@100M rollouts in the combat ic modes (neutral/offensive/defensive weighted
# 15/10/20), then alt x0.4 and my_E/opp_E x0.5 to keep the t-100 energy-trend SNR
# >= ~4 (STAGE5_DESIGN.md section 3). The four internal command channels
# (elev/ail/rud/thr cmd) stay noise-free and undelayed (std 0).
SENSOR_STD = {
    "alt": 0.0490, "vc": 0.0453, "mach": 0.0638, "roll": 0.3389, "pitch": 0.1512,
    "p": 0.2299, "q": 0.0294, "r": 0.0112, "climb": 0.2625, "alpha": 0.0297,
    "beta": 0.0134, "Nz": 0.1586, "qbar": 0.0540, "thrust": 0.3662,
    "dist": 0.0237, "d_alt": 0.0582, "ATA": 0.2409, "AA": 0.2500, "opp_vc": 0.0822,
    "opp_roll": 0.3523, "opp_pitch": 0.1530, "my_E": 0.0298, "opp_E": 0.0319,
    "dE": 0.0703,
}
COMMAND_CHANNELS = ("elev_cmd", "ail_cmd", "rud_cmd", "thr_cmd")

STD_VECTOR = np.array(
    [SENSOR_STD.get(name, 0.0) for name in CHANNEL_NAMES], dtype=np.float64
)
NOISY_MASK = STD_VECTOR > 0.0
assert len(CHANNEL_NAMES) == OBS_DIM
assert int(NOISY_MASK.sum()) == 24 and not NOISY_MASK[[CHANNEL_NAMES.index(c) for c in COMMAND_CHANNELS]].any()


class SensorModel:
    def __init__(self, std=STD_VECTOR):
        self.std = np.asarray(std, dtype=np.float64)
        self.mask = self.std > 0.0
        self.reset(0.0, 0.0, 0)

    def reset(self, eps, beta, delay):
        """New episode: draw the constant per-channel bias and clear the delay
        buffer. All-zero parameters make the model an exact identity."""
        self.eps = float(eps)
        self.beta = float(beta)
        self.delay = int(delay)
        self.active = self.eps > 0.0 or self.beta > 0.0 or self.delay > 0
        self.sigma = self.eps * self.std
        if self.beta > 0.0:
            self.bias = np.random.normal(0.0, 1.0, self.std.shape) * (self.beta * self.std)
        else:
            self.bias = np.zeros_like(self.std)
        # maxlen delay+1: buf[0] is the frame `delay` steps ago once full, the very
        # first frame of the episode before that.
        self._buf = deque(maxlen=self.delay + 1)

    def apply(self, frame):
        """frame: clean normalised 28-dim obs of the current step. Returns the
        delayed + biased + noisy frame, clipped to [-1, 1]. Command channels pass
        through from the current frame."""
        if not self.active:
            return frame
        self._buf.append(np.array(frame, dtype=np.float64))
        delayed = self._buf[0]
        out = np.array(frame, dtype=np.float64)
        noise = np.random.normal(0.0, 1.0, self.std.shape) * self.sigma
        out[self.mask] = np.clip(
            delayed[self.mask] + self.bias[self.mask] + noise[self.mask], -1.0, 1.0
        )
        return out.astype(np.float32)


class ControlNoiseModel:
    """a_applied = clip(a + b + eta, -1, 1), b ~ N(0, bias_sigma^2) per episode and
    channel, eta_t ~ N(0, noise_sigma^2) per step and channel."""

    def __init__(self, dim=3):
        self.dim = int(dim)
        self.reset(0.0, 0.0)

    def reset(self, bias_sigma, noise_sigma):
        self.bias_sigma = float(bias_sigma)
        self.noise_sigma = float(noise_sigma)
        self.active = self.bias_sigma > 0.0 or self.noise_sigma > 0.0
        if self.bias_sigma > 0.0:
            self.bias = np.random.normal(0.0, self.bias_sigma, self.dim)
        else:
            self.bias = np.zeros(self.dim)

    def apply(self, action):
        if not self.active:
            return action
        a = np.asarray(action, dtype=np.float64)
        return np.clip(a + self.bias + np.random.normal(0.0, self.noise_sigma, self.dim), -1.0, 1.0)


# --- v2 / v3 observation: sensor noise on the aircraft states -----------------------------------------------
# The v2 / v3 features (ATA, AA, line of sight, closure_rate, ata_rate, the lag history) are functions of two
# plain state dicts (observation.read_state), so the noise goes on the STATES and every derived feature stays
# consistent (the old SensorModel above corrupts the 28 channels of the pre-v2 frame and cannot be used here).
#
#   own aircraft : additive noise + bias on altitude, attitude, rates, hdot, alpha, beta, Nz, qbar, thrust; one
#                  multiplicative speed error shared by vc, vt, mach and the velocity vector.
#   target       : measured like a radar, in OUR body frame: the line-of-sight direction gets an angular error
#                  and the range a relative error, then it is turned back to NED with the (noisy) attitude of
#                  our own aircraft; plus the target's roll / pitch / heading and speed. Because the angle is
#                  measured in the body frame, our own attitude noise does not enter the ATA.
#   delay        : the sensors report the true states `delay` steps ago; the four command echoes (elev, ail,
#                  rud, thr) stay current and noise-free, as before.
#
# sigma_i = eps * STATE_STD[i] per step, bias sigma_i = beta * STATE_STD[i] per episode (the same table, as in
# the original design). STATE_STD is sigma at eps = 1; the comments give sigma at the training maximum 0.1.
#
# The table was calibrated on 65k steps of E22@100 fighting the Han bots so that every observation channel keeps
# SNR100 = std(x_t - x_t-100) / (sqrt(2) * sigma_noise) >= 4 at eps = 0.1 (STAGE5_DESIGN.md, section 3: the energy
# trend is read from the t-100 / t-50 frames). The noise is correlated over time (SENSOR_RHO) so that the rate
# features (closure_rate, ata_rate: differences of consecutive frames) stay readable.
STATE_STD = {
    "alt_ft": 1400,  # 140 ft at eps 0.1: altitude
    "speed_rel": 0.05,  # 0.5 % at eps 0.1: airspeed, shared by vc / vt / mach / velocity vector
    "phi_deg": 14.69,  # 1.47 deg at eps 0.1: own roll
    "theta_deg": 3.974,  # 0.397 deg at eps 0.1: own pitch
    "psi_deg": 3.974,  # 0.397 deg at eps 0.1: own heading
    "p_dps": 41,  # 4.1 deg/s at eps 0.1: roll rate
    "q_dps": 5.3,  # 0.53 deg/s at eps 0.1: pitch rate
    "r_dps": 2,  # 0.2 deg/s at eps 0.1: yaw rate
    "hdot_fps": 260,  # 26 fps at eps 0.1: climb rate
    "alpha_deg": 4.033,  # 0.403 deg at eps 0.1: angle of attack
    "beta_deg": 2.4,  # 0.24 deg at eps 0.1: sideslip
    "nz_g": 1.9,  # 0.19 g at eps 0.1: Nz
    "qbar_psf": 135,  # 13.5 psf at eps 0.1: dynamic pressure
    "thrust_lbf": 10010,  # 1001 lbf at eps 0.1: thrust
    "los_deg": 4.9,  # 0.49 deg at eps 0.1: line of sight, per body axis (radar-like)
    "range_rel": 0.1015,  # 1.01 % at eps 0.1: range
    "tgt_phi_deg": 63,  # 6.3 deg at eps 0.1: target roll
    "tgt_theta_deg": 5.6,  # 0.56 deg at eps 0.1: target pitch
    "tgt_psi_deg": 5.6,  # 0.56 deg at eps 0.1: target heading
    "tgt_speed_rel": 0.05,  # 0.5 % at eps 0.1: target airspeed
}
SENSOR_RHO = 0.98  # per-step correlation of the sensor noise (AR(1)); 0 = white noise
COMMAND_KEYS = ("elev", "ail", "rud", "thr")
_OWN_SCALARS = (
    ("alt", "alt_ft", 1.0), ("hdot", "hdot_fps", 1.0), ("nz", "nz_g", 1.0),
    ("qbar", "qbar_psf", 1.0), ("thrust", "thrust_lbf", 1.0),
    ("phi", "phi_deg", np.pi / 180.0), ("theta", "theta_deg", np.pi / 180.0), ("psi", "psi_deg", np.pi / 180.0),
    ("p", "p_dps", np.pi / 180.0), ("q", "q_dps", np.pi / 180.0), ("r", "r_dps", np.pi / 180.0),
    ("alpha", "alpha_deg", np.pi / 180.0), ("beta", "beta_deg", np.pi / 180.0),
)
_TGT_ANGLES = (("phi", "tgt_phi_deg"), ("theta", "tgt_theta_deg"), ("psi", "tgt_psi_deg"))
_SPEED_KEYS = ("vc_kts", "vt_fps", "mach")


class StateSensorModel:
    """Per-aircraft sensor model for the v2 / v3 observation, see the comment above. Inactive (identity, no RNG
    draws) until `reset` is called with a non-zero eps, beta or delay. `apply` must be called exactly once per
    step (it advances the delay buffer)."""

    def __init__(self, std=None, rho=None):
        """rho: per-step correlation of the noise (AR(1), the stationary sigma stays eps * std); default SENSOR_RHO.
        0 = white noise, as in the original design; a tracking filter's output is correlated, which keeps the rate features
        (closure_rate, ata_rate: differences of consecutive frames) readable at the same sigma."""
        self.std = dict(STATE_STD if std is None else std)
        self.rho = float(SENSOR_RHO if rho is None else rho)
        if not 0.0 <= self.rho < 1.0:
            raise ValueError("rho must be in [0, 1)")
        self.reset(0.0, 0.0, 0)

    def reset(self, eps, beta, delay):
        self.eps, self.beta, self.delay = float(eps), float(beta), int(delay)
        self.active = self.eps > 0.0 or self.beta > 0.0 or self.delay > 0
        self._buf = deque(maxlen=self.delay + 1)
        draw = (lambda name, n=None: np.random.normal(0.0, 1.0, n) * self.beta * self.std[name]) if self.beta > 0.0             else (lambda name, n=None: np.zeros(n) if n else 0.0)
        self._bias = {name: draw(name) for name in self.std if name != "los_deg"}
        self._bias["los_deg"] = draw("los_deg", 3)  # boresight error, constant in our body frame
        self._ar = {}

    def _noise(self, name, n=None):
        """one step of the noise of table entry `name` (call at most once per name and step)"""
        if self.eps <= 0.0:
            return np.zeros(n) if n else 0.0
        xi = np.random.normal(0.0, 1.0, n)
        if self.rho > 0.0:
            prev = self._ar.get(name)
            if prev is None:
                prev = np.random.normal(0.0, 1.0, n)  # start in the stationary distribution
            xi = self.rho * prev + np.sqrt(1.0 - self.rho ** 2) * xi
            self._ar[name] = xi
        return xi * self.eps * self.std[name]

    def _add(self, name):
        """one bias + noise draw of the table entry `name` (in its own unit)"""
        return self._bias[name] + self._noise(name)

    def apply(self, own, target):
        """own / target: observation.read_state dicts of the current step. Returns the perturbed (and delayed) pair."""
        if not self.active:
            return own, target
        self._buf.append((own, target))
        own_d, tgt_d = self._buf[0]  # `delay` steps ago once the buffer is full, the first frame before that
        own_n = self._own(own_d, own)
        tgt_n = self._target(own_d, tgt_d, own_n) if target is not None else None
        return own_n, tgt_n

    def _own(self, s, current):
        out = dict(s)
        for key, name, unit in _OWN_SCALARS:
            out[key] = s[key] + unit * self._add(name)
        k = 1.0 + self._add("speed_rel")
        for key in _SPEED_KEYS:
            out[key] = s[key] * k
        out["v_ned"] = np.asarray(s["v_ned"], dtype=np.float64) * k
        for key in COMMAND_KEYS:
            out[key] = current[key]
        return out

    def _target(self, own_true, tgt_true, own_noisy):
        from tasks.dogfight_sf_scratch.observation import R_FT, ned_to_body, relative_ned

        out = dict(tgt_true)
        r = relative_ned(own_true, tgt_true)
        dist = float(np.linalg.norm(r))
        if dist > 0.0:
            c_true = ned_to_body(own_true["phi"], own_true["theta"], own_true["psi"])
            direction = c_true @ r / dist
            err = np.radians(self._bias["los_deg"] + self._noise("los_deg", 3))
            direction = direction + err - np.dot(err, direction) * direction  # tilt perpendicular to the line of sight
            direction = direction / np.linalg.norm(direction)
            dist = dist * (1.0 + self._add("range_rel"))
            c_noisy = ned_to_body(own_noisy["phi"], own_noisy["theta"], own_noisy["psi"])
            r = c_noisy.T @ (dist * direction)
        # place the target so that observation.relative_ned(own_noisy, target_noisy) == r
        out["lat"] = own_noisy["lat"] + r[0] / R_FT
        out["lon"] = own_noisy["lon"] + r[1] / (R_FT * np.cos(own_noisy["lat"]))
        out["alt"] = own_noisy["alt"] - r[2]
        att_err = {}
        for key, name in _TGT_ANGLES:
            att_err[key] = np.radians(self._add(name))
            out[key] = tgt_true[key] + att_err[key]
        k = 1.0 + self._add("tgt_speed_rel")
        for key in _SPEED_KEYS:
            out[key] = tgt_true[key] * k
        v = np.asarray(tgt_true["v_ned"], dtype=np.float64) * k
        if np.linalg.norm(v) > 0.0:  # heading / pitch error of the measured velocity vector
            tilt = np.array([att_err["psi"], att_err["theta"], 0.0])
            u = v / np.linalg.norm(v)
            e = tilt - np.dot(tilt, u) * u
            u = u + e
            v = np.linalg.norm(v) * u / np.linalg.norm(u)
        out["v_ned"] = v
        return out


class TeamSensorModel:
    """The sensors of one aircraft in the team env (Exp 33): StateSensorModel with any number of aircraft in view.

    The own-aircraft errors are one StateSensorModel; every other aircraft (target, extra enemies, friends) has its own one
    for the measurement errors, created when it is first seen and kept for the episode, so a change of target does not
    redraw them. One delay for everything. `history` keeps the measured states of the last steps: after a change of target
    the observation history is rebuilt from what was measured, never from the true states. Inactive (identity, no RNG
    draws) until `reset` gets a non-zero value; `apply` exactly once per step."""

    def __init__(self, history=1):
        self.history = deque(maxlen=int(history))
        self.reset(0.0, 0.0, 0)

    def reset(self, eps, beta, delay):
        self.eps, self.beta, self.delay = float(eps), float(beta), int(delay)
        self.active = self.eps > 0.0 or self.beta > 0.0 or self.delay > 0
        self._buf = deque(maxlen=self.delay + 1)
        self._own_model = self._model()
        self._seen = {}
        self.history.clear()

    def _model(self):
        model = StateSensorModel()
        if self.eps > 0.0 or self.beta > 0.0:
            model.reset(self.eps, self.beta, 0)  # the delay is applied here, to all of them together
        return model

    def apply(self, own, others):
        """own: read_state dict, others: {aircraft id: read_state dict}. Returns the measured (own, others)."""
        if not self.active:
            return own, others
        self._buf.append((own, others))
        own_d, others_d = self._buf[0]
        own_n = self._own_model._own(own_d, own)
        others_n = {}
        for key, state in others.items():
            if key not in self._seen:
                self._seen[key] = self._model()
            others_n[key] = self._seen[key]._target(own_d, others_d.get(key, state), own_n)
        self.history.append((own_n, others_n))
        return own_n, others_n
