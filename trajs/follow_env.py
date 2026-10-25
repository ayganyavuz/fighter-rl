"""Waypoint-following env for Sample Factory: the dogfight observation + alpha + the next 3 waypoints, rewarded
only for following the plan.

Observation = SelfPlayDogfightEnv's (v3 / temporal stack of the experiment config, 308 for Exp 24.3's) followed by
FOLLOW_DIM = 1 + 6 * N_AHEAD inputs: alpha, then spline_gen.Course.waypoints (the time-indexed reference points
1..N_AHEAD s ahead). One continuous trajectory per episode (spline_gen.Course): it starts on the aircraft and is
extended at its end, never restarted on the aircraft, so an error is never wiped (Traj 1.2's policy drifted and
waited for the 5 s re-plan on top of it).

Reward per step: exp(-(d / SIGMA_FT)^2) * max(0, cos theta), d = distance to the reference point at this time
(so lagging behind costs like straying off; Traj 1's geometric cross-track reward was cheapest to earn by flying
slowly), theta = angle between our velocity and the trajectory's direction there; in [0, 1]. Nothing else (plus the experiment config's
raw-action overshoot penalty, as every run). The env's own rewards are ignored; the opponent (a straight-flying
dummy) only keeps the target block of the observation real: it never shoots, we never score (no WEZ win), the
collision radius is 1 ft. Episodes end on a crash, out of bounds (150,000 ft from the opponent), losing the
trajectory (more than LOST_FT from the reference) or at 180 s.
"""

import gymnasium as gym
import numpy as np

from tasks.dogfight_sf_scratch.aml_bot import read_fdm
from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from trajs.spline_gen import N_AHEAD, Course, rel_ned

AGENT = "agent_1"
SIGMA_FT = 500.0
LOST_FT = 3000.0  # farther than this from the reference ends the episode: the reward is ~0 beyond ~1500 ft and the
                  # waypoint inputs saturate at 5000 ft, so a lost trajectory would leave no signal to come back
ALPHA = 1.0
FOLLOW_DIM = 1 + 6 * N_AHEAD
STEP_S = 1.0 / 15.0


def env_kwargs_from_config(cfg):
    """SelfPlayDogfightEnv kwargs of an experiment config, as far as they shape the observation and the flight
    (no league / noise / bot mix: follow_env_kwargs fixes the opponent). Not train.py's: that module needs
    sample_factory, which the viewer's venv lacks."""
    return dict(
        reward_weights=cfg.reward_weights, offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
        offensive_gate_span_ft=cfg.offensive_gate_span_ft, ic_mode=cfg.ic_mode,
        temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version, use_rudder=cfg.use_rudder,
        engagement_rules=cfg.engagement_rules, opp_lock_deg=cfg.opp_lock_deg,
        proximity_all_aspects=cfg.proximity_all_aspects, collision_risk=cfg.collision_risk,
        proximity_inner_ft=cfg.proximity_inner_ft, proximity_outer_ft=cfg.proximity_outer_ft,
        cpa_full_ft=cfg.cpa_full_ft, cpa_zero_ft=cfg.cpa_zero_ft, kill_rule=cfg.kill_rule,
        kill_area_ref_m2=cfg.kill_area_ref_m2,
    )


def follow_env_kwargs(env_kwargs):
    """The dogfight env as a passive backdrop: straight dummy that never shoots, no WEZ win, no collisions."""
    return dict(env_kwargs, dummy_opponent=True, opponent_behavior="straight", bot_wez=False,
                symmetric_wez=False, tracking_steps_to_win=10 ** 9, collision_radius_ft=1.0)


class FollowSFEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, env_kwargs, seed=None, action_bound_penalty=0.0, info_mode="episode"):
        if seed is not None:
            np.random.seed(seed)  # SelfPlayDogfightEnv draws its initial conditions from np.random
        self._env = SelfPlayDogfightEnv(render_mode="none", info_mode=info_mode, **follow_env_kwargs(env_kwargs))
        self.course = Course(rng=np.random.default_rng(seed))
        base = self._env.observation_space(AGENT)
        self.observation_space = gym.spaces.Box(
            np.concatenate([base.low, -np.ones(FOLLOW_DIM, dtype=np.float32)]),
            np.concatenate([base.high, np.ones(FOLLOW_DIM, dtype=np.float32)]), dtype=np.float32)
        self.action_space = self._env.action_space(AGENT)
        self._bound_coef = float(action_bound_penalty)
        self._bound_idx = [0, 1, 3] if self._env.action_dim == 4 else [0, 1]

    def _states(self):
        return read_fdm(self._env.fdms[AGENT]), read_fdm(self._env.fdms["agent_2"])

    def _obs(self, base_obs, me):
        return np.concatenate([base_obs, [ALPHA], self.course.waypoints(me)]).astype(np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        obs, _ = self._env.reset(seed=seed, options=options)
        me, opp = self._states()
        self.course.reset(me, opp)
        self._k = 0
        self._ep = {"reward": 0.0, "err": 0.0, "err_max": 0.0, "xtrack": 0.0, "penalty": 0.0, "kcas": 0.0,
                    "speed_ratio": 0.0}
        return self._obs(obs[AGENT], me), {}

    def step(self, action):
        raw = np.asarray(action, dtype=np.float32)
        action = np.clip(raw, -1.0, 1.0)  # Sample Factory passes the raw Gaussian sample (env_wrapper.py)
        penalty = self._bound_coef * float(np.sum(np.maximum(np.abs(raw[self._bound_idx]) - 1.0, 0.0) ** 2))
        obs, _, terms, truncs, _ = self._env.step({AGENT: action})
        self._k += 1
        me, opp = self._states()
        self.course.advance(STEP_S, me, opp)
        ref, tang = self.course.reference()
        d = float(np.linalg.norm(ref - rel_ned(self.course.origin, me)))
        xtrack, _, _ = self.course.progress(me)
        speed = float(np.linalg.norm(me["v"]))
        cos = float(np.dot(me["v"], tang)) / max(speed, 1e-6)
        reward = float(np.exp(-(d / SIGMA_FT) ** 2) * max(cos, 0.0))
        ep = self._ep
        ep["reward"] += reward
        ep["err"] += d
        ep["err_max"] = max(ep["err_max"], d)
        ep["xtrack"] += xtrack
        ep["penalty"] += penalty
        ep["kcas"] += me["kcas"]
        ep["speed_ratio"] += speed / self.course.ref_speed
        term, trunc = bool(terms.get(AGENT, False)), bool(truncs.get(AGENT, False))
        lost = d > LOST_FT and not term
        term = term or lost
        info = {}
        if term or trunc:
            alt_low = me["alt"] < self._env.crash_alt_ft
            info["episode_extra_stats"] = {
                "rewards/follow": ep["reward"], "rewards/action_bound_penalty": -ep["penalty"],
                "metrics/track_error_mean_ft": ep["err"] / self._k, "metrics/track_error_max_ft": ep["err_max"],
                "metrics/cross_track_mean_ft": ep["xtrack"] / self._k,
                "metrics/follow_reward_per_step": ep["reward"] / self._k,
                "metrics/plans": float(len(self.course.segments)),
                "metrics/kcas_mean": ep["kcas"] / self._k,
                "metrics/plan_speed_fps_mean": float(np.mean([g["v_plan"] for g in self.course.segments])),
                "metrics/speed_over_ref_speed": ep["speed_ratio"] / self._k,
                "outcome/crash": float(term and alt_low and not lost), "outcome/lost": float(lost),
                "outcome/out_of_bounds": float(term and not alt_low and not lost),
                "outcome/truncation": float(trunc and not term),
            }
        base = obs.get(AGENT)
        if base is None:  # the agent is gone after a terminal step: any valid vector of the right size
            base = np.zeros(self.observation_space.shape[0] - FOLLOW_DIM, dtype=np.float32)
        return self._obs(base, me), reward - penalty, term, trunc, info

    def close(self):
        pass
