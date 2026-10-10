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
