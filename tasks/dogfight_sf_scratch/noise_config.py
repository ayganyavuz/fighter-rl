"""Stage 5 noise / disturbance configuration, ramp schedules and episode sampling.

Design reference: STAGE5_DESIGN.md. Pure numpy, no JSBSim / torch imports, so the
sampling logic can be unit-tested and reused by the trainers and eval scripts.

Per episode, `sample_episode_plan` draws an `EpisodePlan`: which agents get sensor
and control noise, the wind vector, the turbulence severity. Everything is a
function of the global training progress (env steps) so the same code serves the
ramp (training) and fixed levels (eval overrides, see `plan_from_override`).
"""
import os
import re
from dataclasses import asdict, dataclass, field

import numpy as np

KTS_TO_FPS = 1.68781

# Opponent pool groups. "legacy": trained without noise (seeded checkpoints and
# the step-0 snapshot); "ramp": snapshots taken while the noise was still ramping;
# "mature": snapshots taken after the ramp finished.
OPP_GROUPS = ("legacy", "ramp", "mature")
# Episode modes. clean: nothing on (incl. wind/turbulence). learner_noisy:
# learner's sensors/controls noisy, opponent's clean (wind/turbulence universal).
# both_noisy: both. scripted_*: scripted dummy opponent (it has no sensors).
MODES = ("clean", "learner_noisy", "both_noisy")


@dataclass
class NoiseConfig:
    # Continuous factors ramp linearly 0 -> max over this many env steps, then hold.
    ramp_steps: int = 30_000_000
    sensor_eps_max: float = 0.1     # per-step sensor noise: sigma_i = eps * std_i
    sensor_beta_max: float = 0.1    # per-episode sensor bias: sigma_i = beta * std_i
    ctrl_bias_max: float = 0.05     # per-episode control bias sigma (action units)
    ctrl_noise_max: float = 0.05    # per-step control noise sigma (action units)
    wind_sigma_kts_max: float = 8.0  # sigma of each horizontal wind component
    # Discrete factors: the allowed set {0..k} grows by one level each time the
    # global step passes the next entry; within the set levels are drawn with the
    # (renormalised) weights. len(weights) == len(stage_steps) + 1.
    severity_stage_steps: tuple = (7_500_000, 15_000_000, 22_500_000, 30_000_000)
    severity_weights: tuple = (0.30, 0.20, 0.20, 0.20, 0.10)
    delay_stage_steps: tuple = (10_000_000, 20_000_000)
    delay_weights: tuple = (0.40, 0.35, 0.25)
    # (clean, learner_noisy, both_noisy) probabilities by opponent group.
    mode_probs: dict = field(default_factory=lambda: {
        "legacy": (0.20, 0.50, 0.30),
        "ramp": (0.20, 0.30, 0.50),
        "mature": (0.20, 0.10, 0.70),
    })
    # League: probability that this episode's opponent is the scripted dummy, and
    # the probability that the learner is noisy in a dummy episode.
    scripted_prob: float = 0.08
    scripted_noisy_prob: float = 0.625
    # Team env (Exp 33): (clean, blue team noisy, both teams noisy), whoever flies red (the red team may change during the
    # episode, the noise does not; scripted bots have no sensors).
    team_mode_probs: tuple = (0.20, 0.30, 0.50)

    def __post_init__(self):
        self.severity_stage_steps = tuple(int(s) for s in self.severity_stage_steps)
        self.severity_weights = tuple(float(w) for w in self.severity_weights)
        self.delay_stage_steps = tuple(int(s) for s in self.delay_stage_steps)
        self.delay_weights = tuple(float(w) for w in self.delay_weights)
        self.mode_probs = {k: tuple(float(p) for p in v) for k, v in self.mode_probs.items()}
        self.team_mode_probs = tuple(float(p) for p in self.team_mode_probs)
        if self.ramp_steps <= 0:
            raise ValueError("ramp_steps must be > 0")
        if len(self.severity_weights) != len(self.severity_stage_steps) + 1:
            raise ValueError("severity_weights must have len(severity_stage_steps) + 1 entries")
        if len(self.delay_weights) != len(self.delay_stage_steps) + 1:
            raise ValueError("delay_weights must have len(delay_stage_steps) + 1 entries")
        for name, steps in (("severity", self.severity_stage_steps), ("delay", self.delay_stage_steps)):
            if list(steps) != sorted(steps):
                raise ValueError(f"{name}_stage_steps must be ascending")
        if set(self.mode_probs) != set(OPP_GROUPS):
            raise ValueError(f"mode_probs needs exactly the groups {OPP_GROUPS}")
        for group, probs in self.mode_probs.items():
            if len(probs) != 3 or abs(sum(probs) - 1.0) > 1e-6 or min(probs) < 0:
                raise ValueError(f"mode_probs['{group}'] must be 3 probabilities summing to 1")
        t = self.team_mode_probs
        if len(t) != 3 or abs(sum(t) - 1.0) > 1e-6 or min(t) < 0:
            raise ValueError("team_mode_probs must be 3 probabilities summing to 1")
        if not 0.0 <= self.scripted_prob <= 1.0 or not 0.0 <= self.scripted_noisy_prob <= 1.0:
            raise ValueError("scripted_prob / scripted_noisy_prob must be in [0, 1]")

    @classmethod
    def from_dict(cls, d):
        if isinstance(d, cls):
            return d
        return cls(**(d or {}))

    def to_dict(self):
        return asdict(self)


@dataclass
class AgentNoise:
    """Noise parameters of one aircraft for one episode (all zero = clean)."""
    sensor_eps: float = 0.0
    sensor_beta: float = 0.0
    delay: int = 0
    ctrl_bias: float = 0.0
    ctrl_noise: float = 0.0

    @property
    def noisy(self):
        return bool(self.sensor_eps > 0 or self.sensor_beta > 0 or self.delay > 0
                    or self.ctrl_bias > 0 or self.ctrl_noise > 0)


@dataclass
class EpisodePlan:
    mode: str                                   # MODES entry or "scripted_noisy"/"scripted_clean"
    opp_group: str                              # OPP_GROUPS entry, "scripted" or "none"
    agents: dict = field(default_factory=dict)  # agent id -> AgentNoise
    wind_ned_fps: tuple = (0.0, 0.0)            # (north, east) wind vector, fps
    severity: int = 0                           # MIL-spec turbulence severity index
    steps: int = 0                              # global progress this plan was drawn at

    def agent(self, agent_id):
        return self.agents.get(agent_id, AgentNoise())

    @property
    def wind_kts(self):
        return float(np.hypot(*self.wind_ned_fps) / KTS_TO_FPS)


def ramp_fraction(steps, cfg):
    return float(min(max(steps / cfg.ramp_steps, 0.0), 1.0))


def stage_probs(steps, stage_steps, weights):
    """Probabilities over levels 0..k where k = number of stage thresholds passed."""
    allowed = 1 + sum(1 for s in stage_steps if steps >= s)
    w = np.asarray(weights[:allowed], dtype=np.float64)
    return w / w.sum()


def sample_stage_level(steps, stage_steps, weights):
    p = stage_probs(steps, stage_steps, weights)
    return int(np.random.choice(len(p), p=p))


def sample_agent_noise(cfg, steps):
    p = ramp_fraction(steps, cfg)
    # Independent U(0,1) scale per factor times the current ramp bound: low levels
    # keep being seen after the bound has grown.
    s = np.random.uniform(0.0, 1.0, 4)
    return AgentNoise(
        sensor_eps=float(s[0] * p * cfg.sensor_eps_max),
        sensor_beta=float(s[1] * p * cfg.sensor_beta_max),
        delay=sample_stage_level(steps, cfg.delay_stage_steps, cfg.delay_weights),
        ctrl_bias=float(s[2] * p * cfg.ctrl_bias_max),
        ctrl_noise=float(s[3] * p * cfg.ctrl_noise_max),
    )


def sample_environment(cfg, steps):
    """(wind_ned_fps, severity) shared by both aircraft."""
    p = ramp_fraction(steps, cfg)
    sigma_fps = float(np.random.uniform(0.0, 1.0) * p * cfg.wind_sigma_kts_max * KTS_TO_FPS)
    wind = tuple(float(x) for x in np.random.normal(0.0, sigma_fps, 2)) if sigma_fps > 0 else (0.0, 0.0)
    severity = sample_stage_level(steps, cfg.severity_stage_steps, cfg.severity_weights)
    return wind, severity


def sample_episode_plan(cfg, steps, opp_group, scripted):
    """Draw the episode's noise plan. `opp_group` is an OPP_GROUPS entry (ignored
    when `scripted`)."""
    if scripted:
        noisy = np.random.random() < cfg.scripted_noisy_prob
        if not noisy:
            return EpisodePlan("scripted_clean", "scripted", {}, (0.0, 0.0), 0, steps)
        wind, sev = sample_environment(cfg, steps)
        return EpisodePlan("scripted_noisy", "scripted",
                           {"agent_1": sample_agent_noise(cfg, steps)}, wind, sev, steps)
    probs = cfg.mode_probs[opp_group]
    u = np.random.random()
    if u < probs[0]:
        return EpisodePlan("clean", opp_group, {}, (0.0, 0.0), 0, steps)
    wind, sev = sample_environment(cfg, steps)
    agents = {"agent_1": sample_agent_noise(cfg, steps)}
    mode = "learner_noisy"
    if u >= probs[0] + probs[1]:
        agents["agent_2"] = sample_agent_noise(cfg, steps)
        mode = "both_noisy"
    return EpisodePlan(mode, opp_group, agents, wind, sev, steps)


def sample_team_plan(cfg, steps, blue, red):
    """The team env's episode plan: one noise level per team, shared by its aircraft (each one still draws its own biases
    and noise), wind and turbulence level for everybody. blue / red: the agent ids."""
    u = np.random.random()
    clean, blue_only, _ = cfg.team_mode_probs
    if u < clean:
        return EpisodePlan("clean", "team", {}, (0.0, 0.0), 0, steps)
    wind, sev = sample_environment(cfg, steps)
    agents = dict.fromkeys(blue, sample_agent_noise(cfg, steps))
    if u < clean + blue_only:
        return EpisodePlan("learner_noisy", "team", agents, wind, sev, steps)
    agents.update(dict.fromkeys(red, sample_agent_noise(cfg, steps)))
    return EpisodePlan("both_noisy", "team", agents, wind, sev, steps)


def team_plan_from_override(override, blue, red):
    """plan_from_override for the team env: its "agent_1" is every blue, its "agent_2" every red."""
    plan = plan_from_override(override)
    sides = {"agent_1": blue, "agent_2": red}
    plan.agents = {a: noise for side, noise in plan.agents.items() for a in sides[side]}
    return plan


def plan_from_override(override):
    """Fixed-level plan for evaluation. Keys:
      "agent_1" / "agent_2": dict of AgentNoise fields (missing agent = clean)
      "wind_sigma_kts": sigma of each horizontal wind component (components drawn
          per episode), or "wind_ned_fps": explicit (north, east)
      "severity": MIL-spec turbulence severity index
      "seed": optional; the wind is then drawn from its own generator. This plan is drawn before the start
          conditions (BaseEnv.reset), so drawing the wind from the global RNG would shift every start of a
          seeded evaluation; with a seed the starts are the same in every noise condition (paired).
    The bias terms are still drawn per episode from the given sigmas."""
    agents = {}
    for a in ("agent_1", "agent_2"):
        if override.get(a):
            agents[a] = AgentNoise(**override[a])
    if "wind_ned_fps" in override:
        wind = tuple(float(x) for x in override["wind_ned_fps"])
    else:
        sigma_fps = float(override.get("wind_sigma_kts", 0.0)) * KTS_TO_FPS
        normal = np.random.default_rng(override["seed"]).normal if "seed" in override else np.random.normal
        wind = tuple(float(x) for x in normal(0.0, sigma_fps, 2)) if sigma_fps > 0 else (0.0, 0.0)
    severity = int(override.get("severity", 0))
    noisy_any = any(n.noisy for n in agents.values()) or any(wind) or severity > 0
    return EpisodePlan("override" if noisy_any else "clean", "none", agents, wind, severity, 0)


def noise_presets():
    """Named fixed-level overrides for the evaluation sweeps of STAGE5_DESIGN.md
    section 8. Sensor/control/delay noise is applied to agent_1 (the evaluated
    policy); wind and turbulence are universal. "clean" is the plain old env.
    Levels beyond the training maxima (eps/beta 0.2 and 0.4, delay 3, control 0.1,
    wind sigma 16 kts, severity 6) are the stress tests."""
    presets = {"clean": None}
    for eps in (0.05, 0.1, 0.2, 0.4):
        presets[f"sensor_{eps}"] = {"agent_1": {"sensor_eps": eps, "sensor_beta": eps}}
    for d in (1, 2, 3):
        presets[f"delay_{d}"] = {"agent_1": {"delay": d}}
    presets["ctrl_isaac"] = {"agent_1": {"ctrl_bias": 0.015, "ctrl_noise": 0.05}}
    presets["ctrl_train"] = {"agent_1": {"ctrl_bias": 0.05, "ctrl_noise": 0.05}}
    presets["ctrl_stress"] = {"agent_1": {"ctrl_bias": 0.1, "ctrl_noise": 0.1}}
    for w in (4, 8, 10, 16):
        presets[f"wind_{w}"] = {"wind_sigma_kts": float(w)}
    for sev in (1, 2, 3, 4, 6):
        presets[f"turb_{sev}"] = {"severity": sev}
    presets["all_train"] = {
        "agent_1": {"sensor_eps": 0.1, "sensor_beta": 0.1, "delay": 2, "ctrl_bias": 0.05, "ctrl_noise": 0.05},
        "wind_sigma_kts": 8.0, "severity": 4,
    }
    presets["all_stress"] = {
        "agent_1": {"sensor_eps": 0.2, "sensor_beta": 0.2, "delay": 3, "ctrl_bias": 0.1, "ctrl_noise": 0.1},
        "wind_sigma_kts": 16.0, "severity": 6,
    }
    # Exp 23 evaluation grid (every channel together): half of the training maxima, the maxima, twice the
    # maxima. Wind sigma 10 kts and severity 4 are the exp23 config's; delay 4 steps = 0.27 s; severity 6 is the top of
    # the supported scale (twice 4 would be 8), whose measured sigma (~13.6 ft/s at "2x") lies between 5 and 6 (those two
    # are extrapolated, see W20_FPS). Sensor / control / delay noise on the evaluated policy only, wind and turbulence
    # for both aircraft (the scripted opponent has no sensors, as in training).
    presets["eval_half"] = {
        "agent_1": {"sensor_eps": 0.05, "sensor_beta": 0.05, "delay": 1, "ctrl_bias": 0.025, "ctrl_noise": 0.025},
        "wind_sigma_kts": 5.0, "severity": 2,
    }
    presets["eval_train"] = {
        "agent_1": {"sensor_eps": 0.1, "sensor_beta": 0.1, "delay": 2, "ctrl_bias": 0.05, "ctrl_noise": 0.05},
        "wind_sigma_kts": 10.0, "severity": 4,
    }
    # Exp 33 (team T3 with noise): eval_train with the sensor bias halved (beta 0.05), the exp33 config's maxima
    presets["eval_train_b05"] = {
        "agent_1": {"sensor_eps": 0.1, "sensor_beta": 0.05, "delay": 2, "ctrl_bias": 0.05, "ctrl_noise": 0.05},
        "wind_sigma_kts": 10.0, "severity": 4,
    }
    # the same on both sides (Exp 33's final evaluation; scripted bots have no sensors)
    presets["eval_train_b05_both"] = {**presets["eval_train_b05"], "agent_2": dict(presets["eval_train_b05"]["agent_1"])}
    presets["eval_x2"] = {
        "agent_1": {"sensor_eps": 0.2, "sensor_beta": 0.2, "delay": 4, "ctrl_bias": 0.1, "ctrl_noise": 0.1},
        "wind_sigma_kts": 20.0, "severity": 6,
    }
    return presets


_SNAP_RE = re.compile(r"snap_(\d+)")


def opponent_group(path, ramp_steps):
    """Pool group of an opponent snapshot from its file name: snap_legacy_* and the
    step-0 snapshot are 'legacy'; snap_<N> with N <= ramp_steps is 'ramp', later
    snapshots are 'mature'."""
    name = os.path.basename(path)
    if name.startswith("snap_legacy"):
        return "legacy"
    m = _SNAP_RE.match(name)
    if not m:
        return "legacy"
    step = int(m.group(1))
    if step == 0:
        return "legacy"
    return "ramp" if step <= ramp_steps else "mature"
