from collections import deque

import numpy as np
from gymnasium import spaces
from tasks.dogfight.han_bot import HanBot, is_han, parse_behavior, sample_han_ics
from tasks.dogfight.han_bot import read_state as han_state
from tasks.dogfight_sf_scratch.aml_bot import AMLB, is_aml
from tasks.dogfight_sf_scratch.base_env import BaseEnv
from tasks.dogfight_sf_scratch.presented_area import planform_area_m2, presented_area_m2
from tasks.dogfight_sf_scratch.pursuit_bot import PURSUIT_BEHAVIORS, make_pursuit_bot
from tasks.dogfight_sf_scratch.disturbances import configure_fdm_disturbances
from tasks.dogfight_sf_scratch.noise_config import (
    NoiseConfig,
    opponent_group,
    plan_from_override,
    sample_episode_plan,
)
from tasks.dogfight_sf_scratch.observation import (
    DEFAULT_LAGS,
    ObservationBuilder,
    ObservationBuilderV1,
    make_legacy_builder,
    nose_ned,
    obs_dim,
    obs_dim_v1,
    read_state,
)
from tasks.dogfight_sf_scratch import pool_weights
from tasks.dogfight_sf_scratch.sensors import ControlNoiseModel, StateSensorModel

# League self-play opponent policies are cached at module (process) scope, not per
# env instance: concat_vec_envs runs many env instances inside each worker process,
# so a per-instance cache would load a separate copy of every sampled snapshot per
# instance (256 copies of the seed at startup -> a multi-GB spike that swapped).
# Sharing across a worker's instances bounds it to _OPP_CACHE_CAP policies per
# process. Safe to share: instances step sequentially within a process and
# inference is stateless.
_OPP_POLICY_CACHE = {}
_OPP_CACHE_CAP = 3
_OPP_THREADS_PINNED = False


def _load_opponent_policy(path):
    """Load (and process-cache) a frozen opponent policy net for league self-play.
    Pins torch to one thread on first use: each worker process runs opponent CPU
    inference, and torch's default intra-op parallelism (6 threads here) across all
    ~10 workers oversubscribes the 12 cores (run queue 60+, ~8x slowdown). A
    single-sample MLP forward pass gains nothing from multiple threads."""
    global _OPP_THREADS_PINNED
    if not _OPP_THREADS_PINNED:
        import torch

        torch.set_num_threads(1)
        _OPP_THREADS_PINNED = True
    if path not in _OPP_POLICY_CACHE:
        if len(_OPP_POLICY_CACHE) >= _OPP_CACHE_CAP:
            # Drop the oldest cached policy (insertion-ordered dict).
            _OPP_POLICY_CACHE.pop(next(iter(_OPP_POLICY_CACHE)))
        # .pt snapshot (Sample Factory league pool) or an SB3 .zip (weights read from
        # policy.pth, no SB3 needed): same .predict(obs, deterministic) interface. A policy with
        # a pre-v2 observation width becomes a LegacyPolicy (the env builds its observation).
        from tasks.dogfight_sf_scratch.legacy import wrap_if_legacy
        from tasks.dogfight_sf_scratch.policy_net import load_policy

        _OPP_POLICY_CACHE[path] = wrap_if_legacy(load_policy(path))
    return _OPP_POLICY_CACHE[path]


class SelfPlayDogfightEnv(BaseEnv):
    metadata = {"render_modes": ["debug", "human", "none"], "name": "dogfight_v0"}

    # Fallback only — no training script relies on this anymore (see
    # tasks/dogfight_sf_scratch/experiment_config.py); ad hoc callers like
    # `rollout_debug.py --random` get this neutral baseline.
    DEFAULT_REWARD_WEIGHTS = {
        "survival_reward": 1.0,
        "g_limit_penalty": 1.0,
        "action_penalty": 1.0,
        "offensive_reward": 1.0,
        "delta_energy_reward": 0.1,
        "distance_reward": 1.0,
        "wez_reward": 1.0,
        "crash_penalty": 1.0,
        "out_of_bounds_penalty": 1.0,
        "victory_reward": 1.0,
        "defeat_penalty": 1.0,
        "danger_penalty": 1.0,
        "collision_penalty": 1.0,
        "proximity_penalty": 1.0,
        "roll_penalty": 1.0,
        "low_altitude_penalty": 1.0,
        "time_penalty": 1.0,
        "energy_trend_penalty": 1.0,
        "recovery_reward": 1.0,
        "truncation_penalty": 0.0,
    }
    # Added after most configs were written: a config may omit them (weight 0, the old reward).
    OPTIONAL_REWARD_WEIGHTS = ("truncation_penalty",)

    # Rolling-window specific-energy trend penalty (Exp 11.8): penalizes a
    # sustained net loss of *own* specific energy (altitude + kinetic, not
    # altitude alone) over the window, independent of current altitude and of
    # the opponent's energy. Catches a slow scissors bleed at any altitude,
    # long before low_altitude_penalty's <3000ft gate would ever see it, while
    # a clean dive/zoom (altitude traded for airspeed, energy conserved) stays
    # unpenalized.
    ENERGY_TREND_WINDOW_STEPS = 100  # ~6.7s of sim time (60Hz / 4 substeps)
    # Exp 12.2: energy_trend_penalty became a weighted average of two signals
    # over the same window -- energy change and offensive_score change -- so a
    # hard sustained-G scissors that's actually winning isn't taxed the same as
    # one going nowhere. Norms are each signal's own "full scale" (clip point,
    # not a hard cutoff): ENERGY_TREND_NORM_FT calibrated a notch above the
    # real ~3000-4300ft/window average measured in DEFENSIVE repros (leaves
    # room above the typical case instead of saturating on it);
    # OFFENSIVE_TREND_NORM similarly above the typical ~0.2-0.3 recovery swing
    # measured over the same window. Offense weighted 0.6 vs energy 0.4 (not
    # the other way -- tried energy-heavier first, but with two signed inputs
    # summed, whichever side is heavier always wins one of the two "mixed"
    # corners: energy-heavier meant spending your whole energy budget for a
    # full offensive win still net-penalized, which punishes exactly the
    # committed, decisive play this whole exp track is trying to encourage.
    # Offense-heavier flips that corner to net-positive and instead leaves a
    # smaller, opposite leak -- gaining energy while giving up a little
    # offense can still land slightly positive.
    ENERGY_TREND_NORM_FT = 7000.0
    OFFENSIVE_TREND_NORM = 0.7
    ENERGY_TREND_ENERGY_WEIGHT = 0.4
    ENERGY_TREND_OFFENSE_WEIGHT = 0.6
    # That remaining leak (energy gained, offense given up a little, still
    # net positive) is real but small and only bites in a narrow corner --
    # dampened 3x rather than patched to exactly 0/full, since a hard cutoff
    # right at offense_delta=0 would just move the same cliff problem here.
    ENERGY_TREND_LEAK_DAMPING = 3.0

    # Observation lags live in observation.DEFAULT_LAGS (v2: 294-dim multi-agent layout).

    # Recovery Reward (Exp 11.10): energy_trend_penalty and low_altitude_penalty
    # are both purely punitive -- they say "this is bad" but never "this
    # corrective action is good". Unlike delta_energy_reward (opponent-relative,
    # gated to *above* 3000ft -- exactly backwards for this purpose), this pays
    # unconditionally for climbing while below the threshold, regardless of the
    # opponent's state or whether the engagement is resolving. Gives the agent
    # an always-available, unilateral "bail out" incentive.
    RECOVERY_ALT_THRESHOLD_FT = 3000.0
    RECOVERY_CLIMB_NORM_FPS = 200.0

    # Mutual head-on standoff (Exp 11.8): neither side has an angular
    # advantage (both ATA < gate), so closing further is just racing toward a
    # collision, not a tactical gain. Gates both the distance_reward cap and
    # the TTC term folded into proximity_penalty. A real offensive closure (on
    # someone's tail) never satisfies this -- their opp_ata_rad stays large.
    HEAD_ON_GATE_RAD = np.radians(30.0)
    # engagement_rules "v2" (Exp 19). Angles in degrees, ranges in ft.
    WEZ_MIN_FT, WEZ_MAX_FT = 500.0, 3000.0
    KILL_CONE_DEG = 3.0
    OPP_LOCK_DEG = 10.0  # opponent's ATA below this (in range): our WEZ does not count
    OPP_RAMP_END_DEG = 20.0  # opponent ATA 10..20: WEZ reward ramps 0 -> full
    WEZ_BASE, WEZ_PER_DEG = 8.0, 2.0  # in the kill cone: 8 at 3 deg, 14 at 0 deg
    GUIDE_MAX, GUIDE_END_DEG = 3.0, 20.0  # outside the cone: 3 at 3 deg -> 0 at 20 deg
    DANGER_OUTER_DEG, DANGER_KNEE_DEG = 30.0, 6.0
    DANGER_KNEE, DANGER_MAX = -4.0, -12.0  # opponent ATA 30 -> 6: 0 -> -4, 6 -> 0: -4 -> -12
    CLOSING_REWARD_MIN_FT = 1000.0  # no positive closing reward inside this range

    @classmethod
    def v2_wez_reward(cls, ata_deg, opp_ata_deg, lock_deg=None, ramp_end_deg=None):
        """Graded WEZ reward: opponent-lock ramp (0 below lock_deg, full from ramp_end_deg; defaults
        10 / 20) times our own aim term (kill cone 8..14, guidance 3..0 up to 20 deg). Only meaningful
        in 500-3000 ft."""
        lock = cls.OPP_LOCK_DEG if lock_deg is None else lock_deg
        end = cls.OPP_RAMP_END_DEG if ramp_end_deg is None else ramp_end_deg
        ramp = float(opp_ata_deg >= lock) if end <= lock else min(max((opp_ata_deg - lock) / (end - lock), 0.0), 1.0)
        if ata_deg < cls.KILL_CONE_DEG:
            aim = cls.WEZ_BASE + cls.WEZ_PER_DEG * (cls.KILL_CONE_DEG - ata_deg)
        else:
            aim = cls.GUIDE_MAX * min(max((cls.GUIDE_END_DEG - ata_deg) / (cls.GUIDE_END_DEG - cls.KILL_CONE_DEG), 0.0), 1.0)
        return ramp * aim

    @classmethod
    def proximity_close_severity(cls, dist_ft, opp_ata_rad, all_aspects=False, inner_ft=None, outer_ft=None):
        """0..1 severity of the proximity band: (outer - d) / (outer - inner) inside inner..outer ft (defaults
        PROX_INNER_FT / PROX_OUTER_FT = 200 / 500; the env passes its proximity_inner_ft / proximity_outer_ft).
        By default only when the opponent's ATA is < 90 deg (not when we are clearly behind it); all_aspects
        (Exp 20) drops that condition, so a tail chase drifting inside the band is penalised too."""
        inner = cls.PROX_INNER_FT if inner_ft is None else inner_ft
        outer = cls.PROX_OUTER_FT if outer_ft is None else outer_ft
        if inner <= dist_ft < outer and (all_aspects or opp_ata_rad < np.pi / 2.0):
            return (outer - dist_ft) / (outer - inner)
        return 0.0

    @classmethod
    def cpa_severity(cls, rel_pos, rel_vel, full_ft=None, zero_ft=None):
        """0..1 collision risk from the closest point of approach if both aircraft keep their velocity:
        t_cpa = -(r.v)/|v|^2, d_cpa = |r + v t_cpa| (r: opponent relative position, v: its relative
        velocity, same frame and units). 0 when diverging (t_cpa <= 0), beyond CPA_ONSET_S, or when the
        pass misses by more than zero_ft; 1 for an immediate pass inside full_ft (defaults CPA_FULL_FT /
        CPA_ZERO_FT = 200 / 800, the env passes its cpa_full_ft / cpa_zero_ft)."""
        full = cls.CPA_FULL_FT if full_ft is None else full_ft
        zero = cls.CPA_ZERO_FT if zero_ft is None else zero_ft
        r = np.asarray(rel_pos, dtype=float)
        v = np.asarray(rel_vel, dtype=float)
        vv = float(np.dot(v, v))
        if vv < 1e-6:
            return 0.0
        t = -float(np.dot(r, v)) / vv
        if t <= 0.0 or t >= cls.CPA_ONSET_S:
            return 0.0
        d = float(np.linalg.norm(r + v * t))
        f = ((cls.CPA_ONSET_S - t) / cls.CPA_ONSET_S) ** 2
        g = min(max((zero - d) / (zero - full), 0.0), 1.0)
        return f * g

    @classmethod
    def v2_danger(cls, opp_ata_deg):
        """Danger penalty (<= 0) for the opponent's nose-to-us angle; only in 500-3000 ft."""
        if opp_ata_deg >= cls.DANGER_OUTER_DEG:
            return 0.0
        if opp_ata_deg >= cls.DANGER_KNEE_DEG:
            return cls.DANGER_KNEE * (cls.DANGER_OUTER_DEG - opp_ata_deg) / (cls.DANGER_OUTER_DEG - cls.DANGER_KNEE_DEG)
        return cls.DANGER_KNEE + (cls.DANGER_MAX - cls.DANGER_KNEE) * (cls.DANGER_KNEE_DEG - opp_ata_deg) / cls.DANGER_KNEE_DEG
    HEAD_ON_CAP_FT = 3500.0
    TTC_ONSET_S = 3.0  # time-to-collision below which proximity_penalty starts ramping
    # collision_risk "cpa" (Exp 21): closest point of approach of the straight-line extrapolation,
    # severity ((ONSET - t_cpa) / ONSET)^2 x clip((ZERO - d_cpa) / (ZERO - FULL), 0, 1), any geometry.
    CPA_ONSET_S, CPA_FULL_FT, CPA_ZERO_FT = 5.0, 200.0, 800.0
    PROX_INNER_FT, PROX_OUTER_FT = 200.0, 500.0  # proximity band: 0 at the outer edge -> full at the inner

    # ic_mode="mixed" (Exp 11.9): training with a fully-random IC generator never
    # produces the aligned, sustained NEUTRAL/OFFENSIVE/DEFENSIVE geometries used
    # by eval_advanced.py -- independent random headings for both agents make an
    # exact head-on or six-o'clock chase essentially probability-zero at reset.
    # DEFENSIVE recovery in particular was never practiced in ~100M steps of any
    # prior Stage 4 experiment.
    # Weights (Exp 11.10): 55/10/15/20 (random/offensive/neutral/defensive) --
    # shifted from 11.9's 40/15/20/25 toward more RANDOM exposure (general-
    # purpose robustness against varied/unfamiliar opponent behavior, e.g. the
    # cross-lineage OFFENSIVE failure found in Exp 11.9) now that DEFENSIVE has
    # already gotten a decisive practice boost (peaked 81% win in 11.9); still
    # keeps DEFENSIVE the largest of the three structured modes, OFFENSIVE the
    # lightest (already ~solved).
    IC_MIXED_MODES = ("random", "offensive", "neutral", "defensive")
    IC_MIXED_WEIGHTS = (0.55, 0.10, 0.15, 0.20)

    # NEUTRAL/OFFENSIVE/DEFENSIVE energy variety (Exp 12): these three were
    # near-fixed (same alt/vc every episode), so self-play only ever drilled
    # one exact energy state per geometry. +-25% per-agent spread around a
    # shared random base reproduces the real energy-delta range seen in
    # repros (~5000-10000) while keeping both aircraft in the same rough band.
    IC_ENERGY_SPREAD = 0.25

    # Exp 24.9 (`ic_geometry`): dist_ft [lo, hi] = horizontal range of the offensive / defensive starts, neutral_dist_ft the
    # same for the neutral ones, heading_deg = each aircraft's heading error U(-h, h) (fixed geometry: 15), position_angle_deg
    # = the line from us to the opponent is turned by U(-a, a) off our six (defensive) / twelve o'clock (offensive, neutral);
    # the base headings stay parallel (neutral: opposite).
    IC_GEOMETRY_KEYS = ("dist_ft", "neutral_dist_ft", "heading_deg", "position_angle_deg")
    FT_PER_DEG_LAT = 364000.0

    # Fine Aim multiplier: 1.0x at the 15deg WEZ edge, FINE_AIM_MAX_MULT at a
    # dead-on 0deg lock, linear in between. Scales wez_reward/danger_penalty.
    FINE_AIM_MAX_MULT = 3.0

    # Reversal bonus (Exp 11.11): offensive_reward only ever paid for the
    # current angle, never for the act of improving a bad one -- a DEFENSIVE-
    # start repro showed offensive_score staying below neutral for 700+ steps
    # straight with zero distinct credit for narrowing the gap. Adds a bonus
    # on top of the existing level term, scaled by the same weight, whenever
    # offensive_score is improving from a not-ahead position.
    REVERSAL_SCALE = 50.0

    # distance_reward advantage-gating (Exp 12): -0.2 norm_delta_energy is
    # about the worst seen in real repros, so that's where energy_frac hits 0.
    ENERGY_ADVANTAGE_K = 0.2

    # Every scripted-opponent behavior _drive_scripted_opponent implements.
    # "mixed" (accepted by __init__/configs) is not itself a behavior: it samples
    # uniformly from this tuple at each episode reset.
    AML_BEHAVIORS = ("aml_b", "aml_b_bfm")  # aml_bot.AML_BEHAVIORS
    SCRIPTED_BEHAVIORS = (
        "straight",
        "weaving",
        "defensive",
        "aggressive",
        "jinking",
        "break_extend",
    )
    # Exp 24: always-attacking bots (pursuit_bot.py), opt-in per config through scripted_behaviors
    PURSUIT_BEHAVIORS = PURSUIT_BEHAVIORS

    def __init__(
        self,
        render_mode="none",
        reward_weights=None,
        dummy_opponent=False,
        offensive_gate_outer_ft=50000.0,
        offensive_gate_span_ft=44000.0,
        opponent_behavior="straight",
        league_pool_dir="",
        symmetric_wez=False,
        ic_mode="random",
        temporal_stack_lags=None,
        obs_version="v2",
        use_rudder=True,
        tracking_steps_to_win=16,
        engagement_rules="v1",
        opp_lock_deg=None,
        proximity_all_aspects=False,
        collision_risk="ttc",
        collision_radius_ft=None,
        proximity_inner_ft=None,
        proximity_outer_ft=None,
        cpa_full_ft=None,
        cpa_zero_ft=None,
        han_rules=False,
        episode_time_s=180.0,
        crash_alt_ft=1000.0,
        han_bot_h_protect_m=None,
        han_strict=False,
        han_ata_deg=1.0,
        han_bot_decision_steps=None,
        han_bot_close_attitude=False,
        legacy_obs=None,
        info_mode="full",
        scripted_prob=0.05,
        noise_cfg=None,
        noise_override=None,
        noise_progress_path="",
        pool_weights_path="",
        scripted_behaviors=None,
        bot_wez=False,
        scripted_weights=None,
        kill_rule="steps",
        kill_area_ref_m2=None,
        switch_prob=0.0,
        switch_bot_s=(5.0, 20.0),
        switch_other_s=(30.0, 80.0),
        ic_mixed_weights=None,
        ic_geometry=None,
    ):
        # Action channels: (aileron, elevator, throttle, rudder). use_rudder=False restores the
        # original 3-dim interface (no rudder command; Exp 16 and earlier runs).
        self.use_rudder = bool(use_rudder)
        super().__init__(
            number_of_agents=2, render_mode=render_mode, aircraft="f16",
            action_dim=4 if self.use_rudder else 3,
        )

        # "full": per-step telemetry in every info (eval/debug scripts read it).
        # "episode": infos stay empty except one "episode_summary" on an agent's
        # final step -- training only needs episode aggregates, and per-step info
        # dicts cost ~1KB each to pickle, pipe and deepcopy across 256 envs.
        if info_mode not in ("full", "episode"):
            raise ValueError(f"info_mode must be 'full' or 'episode', got '{info_mode}'")
        self.info_mode = info_mode
        self._episode_log = {}
        self._step_done = {}

        self.reward_weights = reward_weights or self.DEFAULT_REWARD_WEIGHTS
        self.dummy_opponent = dummy_opponent
        self.offensive_gate_outer_ft = offensive_gate_outer_ft
        self.offensive_gate_span_ft = offensive_gate_span_ft
        # Dynamic-league self-play: when league_pool_dir is set, agent_2 is a
        # simulated body (like dummy_opponent) but driven each step by a frozen
        # policy sampled from the pool dir, instead of the scripted autopilot.
        self.league_pool_dir = league_pool_dir
        self.league = bool(league_pool_dir)
        # Symmetric WEZ (league only): let the frozen opponent also score a kill.
        # When it holds WEZ on the learner for tracking_steps_to_win steps the episode ends as a
        # defeat and the learner takes defeat_penalty -- making the self-play
        # arms-race two-sided (the learner is pushed to not-lose, not just to win).
        self.symmetric_wez = bool(symmetric_wez)
        # Consecutive-WEZ steps that end an episode as a kill (the same number decides the frozen
        # opponent's kill under symmetric_wez). 16 = the original `tracking_time > 15`; Exp 18 uses 32.
        self.tracking_steps_to_win = int(tracking_steps_to_win)
        # "v1": the original geometry (ATA / AA from the velocity vectors, WEZ = <3000 ft and
        # <15 deg). "v2" (Exp 19): ATA from the aircraft nose, kill cone 500-3000 ft and <3 deg,
        # the graded WEZ reward / danger penalty of the V2_* constants below, a kill needs the
        # opponent not to hold us inside OPP_LOCK_DEG, closing reward off inside 1000 ft.
        if engagement_rules not in ("v1", "v2"):
            raise ValueError(f"engagement_rules must be 'v1' or 'v2', got '{engagement_rules}'")
        self.engagement_rules = engagement_rules
        # v2 only: opponent ATA below which a kill does not count (both sides) and the WEZ reward ramp
        # starts; the ramp keeps its 10 deg width (Exp 19: 10 -> 20, Exp 20: 45 -> 55).
        self.opp_lock_deg = self.OPP_LOCK_DEG if opp_lock_deg is None else float(opp_lock_deg)
        self.opp_ramp_end_deg = self.opp_lock_deg + (self.OPP_RAMP_END_DEG - self.OPP_LOCK_DEG)
        # Kill counter (v2 only). "steps": +1 per step in the kill cone, -1 outside, a kill at tracking_steps_to_win.
        # "area" (Exp 24.3): the increment is the target's presented area along our line of sight over
        # kill_area_ref_m2 (default the planform seen from above, 50.7 m^2; presented_area.py), still -1 outside, so a
        # target showing its planform dies in tracking_steps_to_win steps, its side in twice that and a nose-on one in
        # ~10x. The WEZ reward is scaled by the same fraction and the danger penalty by our own presented area; the
        # opponent-lock ramp of the WEZ reward is dropped (full reward from opp_lock_deg on).
        if kill_rule not in ("steps", "area"):
            raise ValueError(f"kill_rule must be 'steps' or 'area', got '{kill_rule}'")
        if kill_rule == "area" and (engagement_rules != "v2" or han_rules):
            raise ValueError("kill_rule 'area' needs engagement_rules 'v2' and no han_rules")
        self.kill_rule = kill_rule
        if kill_rule == "area":
            self.kill_area_ref_m2 = planform_area_m2() if kill_area_ref_m2 is None else float(kill_area_ref_m2)
            self.opp_ramp_end_deg = self.opp_lock_deg
        # proximity_penalty's 200-500 ft term in every aspect (Exp 20); False = only while the opponent's
        # ATA < 90 deg (Exp 19 and earlier).
        self.proximity_all_aspects = bool(proximity_all_aspects)
        # The early-warning part of proximity_penalty: "ttc" = time-to-collision for a mutual head-on
        # (both noses < 30 deg, TTC < 3 s; Exp 20 and earlier), "cpa" = closest point of approach in any
        # geometry (Exp 21, see cpa_severity).
        if collision_risk not in ("ttc", "cpa"):
            raise ValueError(f"collision_risk must be 'ttc' or 'cpa', got '{collision_risk}'")
        self.collision_risk = collision_risk
        # None: the training rule, a collision when the step-end distance is < 200 ft. A number: the radius,
        # tested on the closest approach during the step (positions interpolated linearly between the two
        # step ends), so a small radius is not skipped at high closure (~107 ft per step at 1600 ft/s).
        self.collision_radius_ft = None if collision_radius_ft is None else float(collision_radius_ft)
        # Distances of the proximity band and the CPA warning (None = the class defaults 200-500 / 200-800 ft, tuned
        # for the 200 ft collision; Exp 24 shifts both by -150 ft for its 50 ft radius, keeping the widths).
        self.proximity_inner_ft = self.PROX_INNER_FT if proximity_inner_ft is None else float(proximity_inner_ft)
        self.proximity_outer_ft = self.PROX_OUTER_FT if proximity_outer_ft is None else float(proximity_outer_ft)
        self.cpa_full_ft = self.CPA_FULL_FT if cpa_full_ft is None else float(cpa_full_ft)
        self.cpa_zero_ft = self.CPA_ZERO_FT if cpa_zero_ft is None else float(cpa_zero_ft)
        if not (self.proximity_inner_ft < self.proximity_outer_ft and self.cpa_full_ft < self.cpa_zero_ft):
            raise ValueError("need proximity_inner_ft < proximity_outer_ft and cpa_full_ft < cpa_zero_ft")
        # Eval-only kill rule of Han et al. (arXiv 2407.01571, Eq. 7): 100-1000 m and ATA <= 1 deg, no face-shot rule.
        # ATA from the nose (the gun line): the paper's point-mass model has no attitude, so its "heading" (velocity
        # direction) is where the aircraft points; in 6-DOF that is the nose, up to 20 deg from the velocity in a turn; damage accumulates (blood = 1 s of fire), so the kill
        # comes after HAN_BLOOD_S in the zone in total, not in a row. Both sides shoot (with symmetric_wez); a kill
        # of both in the same step is a tie. Replaces the v1 / v2 kill counters; the shaping rewards stay as they are.
        self.han_rules = bool(han_rules)
        self._time_limit_s = float(episode_time_s)  # not episode_time_s: TeamDogfightEnv has its own
        self.crash_alt_ft = float(crash_alt_ft)
        self.han_bot_h_protect_m = han_bot_h_protect_m  # None: han_bot's default (1500 m), the paper uses 1000 m
        # han_strict (with han_rules): the rest of the authors' env.py as well -- a stall (alpha > 45 deg) is a crash for
        # either side, a collision outranks a crash in the same step, no out-of-bounds end, both sides down in the
        # same step is a tie. han_ata_deg: the kill cone (paper text 1 deg, authors' code 2 deg).
        self.han_strict = bool(han_strict)
        self.han_ata_deg = float(han_ata_deg)
        self.han_bot_decision_steps = han_bot_decision_steps
        self.han_bot_close_attitude = bool(han_bot_close_attitude)
        # "random" | "neutral" | "offensive" | "defensive" | "mixed" (Exp 11.9):
        # samples one of the four per episode reset, see _get_initial_conditions.
        # External callers (eval_advanced.py, rollout debug scripts) also set
        # self.ic_mode directly post-construction to force one specific mode.
        self.ic_mode = ic_mode
        # Exp 24.6: the shares of IC_MIXED_MODES (random, offensive, neutral, defensive) in "mixed"; None = IC_MIXED_WEIGHTS
        self.ic_mixed_weights = self.IC_MIXED_WEIGHTS if ic_mixed_weights is None else tuple(float(w) for w in ic_mixed_weights)
        if len(self.ic_mixed_weights) != len(self.IC_MIXED_MODES) or min(self.ic_mixed_weights) < 0 \
                or abs(sum(self.ic_mixed_weights) - 1.0) > 1e-6:
            raise ValueError(f"ic_mixed_weights must be {len(self.IC_MIXED_MODES)} non-negative shares adding up to 1")
        # Exp 24.9: randomised neutral / offensive / defensive starts (IC_GEOMETRY_KEYS); None = the fixed geometry
        if ic_geometry is not None and set(ic_geometry) != set(self.IC_GEOMETRY_KEYS):
            raise ValueError(f"ic_geometry needs exactly the keys {self.IC_GEOMETRY_KEYS}")
        self.ic_geometry = None if ic_geometry is None else dict(ic_geometry)
        self.temporal_stack_lags = (
            tuple(temporal_stack_lags) if temporal_stack_lags is not None else DEFAULT_LAGS
        )
        # "v2": 294-dim multi-agent layout (observation.py). "v1": the original 28-dim frame
        # x 4 stacked frames, for the observation A/B (Exp 16) and pre-v2 checkpoints.
        if obs_version not in ("v1", "v2", "v3"):
            raise ValueError(f"obs_version must be 'v1', 'v2' or 'v3', got '{obs_version}'")
        self.obs_version = obs_version
        # Opponent policies are cached at module scope (shared across this worker's
        # env instances) -- see _load_opponent_policy. Per-episode handle + obs
        # stack live on the instance.
        self._opp_policy = None
        self._opp_path = None  # the pool file the frozen opponent was loaded from (None: a bot, or no pool)
        # Exp 24.4 switching (see _schedule_switch): sim time of the next change of opponent, None = no switching this episode
        self._switch_next_t = None
        self._switch_count = 0
        self._start_opponent = "pool"
        self._opponent_crashed = False
        # Consecutive-WEZ counter for the frozen opponent (symmetric_wez); the
        # learner's own counter lives in self.tracking_time. agent_2 is outside
        # possible_agents, so it needs a standalone counter.
        self._opp_tracking_time = 0
        # One of SCRIPTED_BEHAVIORS, or "mixed" to sample uniformly from all of
        # them at each episode reset (Exp 8+ training regime) -- see
        # _drive_scripted_opponent for what each behavior does.
        # "han_<SP><ES><YY>" (tasks/dogfight/han_bot.py, HAN_BASELINE.md) are eval-only: they are not in
        # SCRIPTED_BEHAVIORS, so "mixed" training never sees them.
        # "aml_b" (aml_bot.py, AML_BASELINE.md): the IF => THEN Adaptive Maneuvering Logic, eval-only as well.
        if is_han(opponent_behavior):
            parse_behavior(opponent_behavior)
        elif opponent_behavior in self.AML_BEHAVIORS + self.PURSUIT_BEHAVIORS:
            pass
        elif opponent_behavior != "mixed" and opponent_behavior not in self.SCRIPTED_BEHAVIORS:
            raise ValueError(
                f"opponent_behavior must be 'mixed' or one of {self.SCRIPTED_BEHAVIORS}, "
                f"got '{opponent_behavior}'"
            )
        self.opponent_behavior = opponent_behavior
        # The bots "mixed" and league-scripted episodes draw from (default the six SCRIPTED_BEHAVIORS; Exp 24 adds
        # PURSUIT_BEHAVIORS). bot_wez: the bot's kill counter runs in every bot episode (our rule mirrored onto it,
        # as symmetric_wez does in league mode), so a bot can win; False = bots never score (Exp 23 and earlier).
        self.scripted_behaviors = tuple(self.SCRIPTED_BEHAVIORS if scripted_behaviors is None else scripted_behaviors)
        bad = set(self.scripted_behaviors) - set(self.SCRIPTED_BEHAVIORS + self.PURSUIT_BEHAVIORS)
        if not self.scripted_behaviors or bad:
            raise ValueError(f"scripted_behaviors must be a non-empty subset of the training bots, got {self.scripted_behaviors}")
        self.bot_wez = bool(bot_wez)
        # Draw probabilities of scripted_behaviors (None = uniform), Exp 24.1
        if scripted_weights is None:
            self.scripted_probs = None
        else:
            w = np.asarray(scripted_weights, dtype=float)
            if w.shape != (len(self.scripted_behaviors),) or (w < 0).any() or w.sum() <= 0:
                raise ValueError("scripted_weights must give one non-negative weight per scripted behavior")
            self.scripted_probs = w / w.sum()
        # The behavior actually flown this episode (== opponent_behavior unless
        # "mixed", which resolves per episode in _task_reset).
        self._active_opponent_behavior = (
            opponent_behavior if opponent_behavior != "mixed" else "straight"
        )

        # In dummy mode agent_2 stays a simulated body (kept in sim_agents) but is no
        # longer an RL agent: it is dropped from possible_agents so SB3 never sees its
        # transitions (no behavioral cloning of the scripted opponent). Its controls are
        # set once in _task_reset and held by JSBSim. All per-agent state below is built
        # over the narrowed possible_agents.
        if dummy_opponent or self.league:
            self.possible_agents = ["agent_1"]
            self.agents = ["agent_1"]
            self.action_spaces = {"agent_1": self.action_spaces["agent_1"]}
            self._dummy_alt_target = 0.0

        obs_size = obs_dim_v1() if obs_version == "v1" else obs_dim(self.temporal_stack_lags, obs_version)
        self.observation_spaces = {
            agent: spaces.Box(low=-1.0, high=1.0, shape=(obs_size,), dtype=np.float32)
            for agent in self.possible_agents
        }
        self.prev_dist = 0

        self.tracking_time = {agent: 0 for agent in self.possible_agents}

        self.eval_metrics = {
            agent: {
                "min_dist": float('inf'),
                "dominance_time": 0,
                "fine_aim_time": 0,
                "very_fine_aim_time": 0,
                "first_wez_time": -1.0,
                "total_wez_time": 0,
            }
            for agent in self.sim_agents
        }

        # Cache populated by _calculate_rewards_and_dones (runs before _get_obs each step)
        self._step_cache = {
            agent: {"ata_rad": 0.0, "aa_rad": 0.0, "ata_n_rad": 0.0, "opp_ata_n_rad": 0.0, "dist_ft": 0.0}
            for agent in self.possible_agents
        }

        # Previous action per agent, for the rate-based (jitter) action penalty.
        self._prev_action = {
            agent: np.zeros(self.action_dim, dtype=np.float32) for agent in self.possible_agents
        }

        # Previous offensive_score per agent, for the reversal bonus (Exp
        # 11.11). None on the first step of an episode so no spurious delta
        # is computed before there is a real prior value.
        self._prev_offensive_score = {agent: None for agent in self.possible_agents}

        # Rolling window of own specific-energy samples, for energy_trend_penalty.
        self._energy_history = {
            agent: deque(maxlen=self.ENERGY_TREND_WINDOW_STEPS)
            for agent in self.possible_agents
        }
        # Same window, but of offensive_score -- Exp 12.2's "was the energy
        # spent worth it" signal (see ENERGY_TREND_NORM_FT comment).
        self._offensive_score_history = {
            agent: deque(maxlen=self.ENERGY_TREND_WINDOW_STEPS)
            for agent in self.possible_agents
        }
        # Per-agent observation builders (lag history + previous-step geometry for
        # closure_rate / ata_rate) -- keyed by sim_agents, not possible_agents, since
        # agent_2 needs its own in league mode even though it sits outside
        # possible_agents there (see _drive_league_opponent).
        # legacy_obs {agent: input width}: that agent gets a pre-v2 (original 28-dim based)
        # observation, e.g. {"agent_2": 140} for an old checkpoint playing as the opponent in
        # two-agent mode. League opponents switch per episode, see _set_opponent_builder.
        self._legacy_obs = dict(legacy_obs or {})
        self._obs_builders = {
            agent: (make_legacy_builder(self._legacy_obs[agent]) if agent in self._legacy_obs else self._default_builder())
            for agent in self.sim_agents
        }

        # Stage 5 noise / disturbances (STAGE5_DESIGN.md). Everything below is inert
        # (identity, no RNG draws) unless noise_cfg or noise_override is given.
        #   noise_cfg: NoiseConfig (or dict) -> training: per-episode plan drawn from
        #     the ramp progress (steps read from noise_progress_path at each reset).
        #   noise_override: fixed-level plan for evaluation, see
        #     noise_config.plan_from_override.
        # scripted_prob: league-mode chance that an episode's opponent is the scripted
        # dummy; with noise_cfg it comes from the config.
        self._noise_cfg = NoiseConfig.from_dict(noise_cfg) if noise_cfg is not None else None
        self._noise_override = noise_override
        self._noise_active = self._noise_cfg is not None or noise_override is not None
        self._noise_progress_path = noise_progress_path
        # Exp 23.2: <run_dir>/pool_weights.json (pool_gate.PoolGate): the league opponent is drawn with those weights,
        # uniformly when empty (the default, and every run before the gate).
        self._pool_weights_path = pool_weights_path
        self.noise_steps = 0  # global training progress; set directly in tests/eval
        self.scripted_prob = (
            self._noise_cfg.scripted_prob if self._noise_cfg is not None else scripted_prob
        )
        # Exp 24.4 switching (league only): with probability switch_prob an episode is a switching episode, its opponent
        # changes at random times (segments of switch_bot_s seconds [lo, hi] for the six old scripted bots, switch_other_s for
        # the pursuit bots and the pool snapshots), every new one a fresh draw from the usual distribution. 0 = never (and
        # then no random number is drawn for it: the episodes are those of the env before it existed).
        self.switch_prob = float(switch_prob)
        self.switch_bot_s, self.switch_other_s = tuple(map(float, switch_bot_s)), tuple(map(float, switch_other_s))
        if not 0.0 <= self.switch_prob <= 1.0:
            raise ValueError("switch_prob must be in [0, 1]")
        if self.switch_prob > 0.0 and (not self.league or self._noise_active):
            raise ValueError("switching needs league mode and no noise")
        for lo_hi in (self.switch_bot_s, self.switch_other_s):
            if len(lo_hi) != 2 or not 0.0 < lo_hi[0] <= lo_hi[1]:
                raise ValueError("switch_bot_s / switch_other_s must be [lo, hi] with 0 < lo <= hi (seconds)")
        self._sensor_models = {agent: StateSensorModel() for agent in self.sim_agents}
        self._ctrl_models = {agent: ControlNoiseModel(self.action_dim) for agent in self.sim_agents}
        self._noise_plan = None
        # True when _pre_reset already drew this episode's league opponent decision
        # (scripted or which pool member), so _task_reset must not draw it again.
        self._pre_decided = False
        self._pending_scripted = False
        self._pending_opp_path = None

        self.reward_components = {
            agent: {
                "survival_reward": 0.0,
                "g_limit_penalty": 0.0,
                "action_penalty": 0.0,
                "offensive_reward": 0.0,
                "delta_energy_reward": 0.0,
                "distance_reward": 0.0,
                "wez_reward": 0.0,
                "crash_penalty": 0.0,
                "out_of_bounds_penalty": 0.0,
                "victory_reward": 0.0,
                "defeat_penalty": 0.0,
                "danger_penalty": 0.0,
                "collision_penalty": 0.0,
                "proximity_penalty": 0.0,
                "roll_penalty": 0.0,
                "low_altitude_penalty": 0.0,
                "time_penalty": 0.0,
                "energy_trend_penalty": 0.0,
                "recovery_reward": 0.0,
                "truncation_penalty": 0.0,
                # Telemetry-only marker (not a weighted reward, not added to the
                # returned reward): set to 1.0 on the step the league opponent
                # flies into the ground, so the metrics callback can classify the
                # episode as opponent_crash rather than a plain truncation.
                "opponent_crash": 0.0,
                # Telemetry-only as well: 1.0 when both sides complete their kill in the same step (a tie, possible
                # only with opp_lock_deg <= the kill cone or under han_rules).
                "mutual_kill": 0.0,
            }
            for agent in self.possible_agents
        }

    def _get_initial_conditions(self):
        ic_mode = getattr(self, "ic_mode", "random")
        if ic_mode == "mixed":
            ic_mode = np.random.choice(self.IC_MIXED_MODES, p=self.ic_mixed_weights)
        # Resolved per-episode mode (concrete, never "mixed") -- consumed by
        # _get_info for DogfightMetricsCallback's per-scenario win-rate logging.
        self._active_ic_mode = ic_mode
        if ic_mode == "han":
            # Eval-only: Han et al.'s start generator on the range shared with our training (han_bot.sample_han_ics)
            return sample_han_ics(np.random)
        if ic_mode == "han_full":
            # Eval-only: the paper's full range (3-8 km, Mach 0.3-0.9); 500 m minimum separation as the authors' code
            return sample_han_ics(np.random, min_sep_m=500.0, mach_range=(0.3, 0.9), alt_range_m=(3000.0, 8000.0))
        pitch_noise = np.random.uniform(-0.05, 0.05)
        roll_noise = np.random.uniform(-0.05, 0.05)
        if ic_mode == "random":
            return {
                agent: {
                    "alt": np.random.uniform(10000.0, 20000.0),
                    "vc": np.random.uniform(350.0, 450.0),
                    "pitch": 0.0 + pitch_noise, "roll": 0.0 + roll_noise, "yaw": np.random.uniform(0.0, 360.0),
                    "lat": 37.6190 + np.random.uniform(-0.10, +0.10),
                    "long": -122.3749 + np.random.uniform(-0.10, +0.10),
                }
                for agent in self.sim_agents
            }

        # Sabit başlangıç koordinatları (Kuzey-Güney ekseninde)
        lat_base, long_base = 37.6190, -122.3749
        offset_deg = 0.02  # Yaklaşık 6000-7000 fit mesafe

        # Ortak taban + ajan başına bağımsız sapma (Exp 12) -- geometri (açı/
        # pozisyon) sabit kalıyor, enerji durumu çeşitleniyor.
        shared_alt = np.random.uniform(10000.0, 20000.0)
        shared_vc = np.random.uniform(350.0, 450.0)
        lo, hi = 1.0 - self.IC_ENERGY_SPREAD, 1.0 + self.IC_ENERGY_SPREAD
        alt_1 = shared_alt * np.random.uniform(lo, hi)
        alt_2 = shared_alt * np.random.uniform(lo, hi)
        vc_1 = shared_vc * np.random.uniform(lo, hi)
        vc_2 = shared_vc * np.random.uniform(lo, hi)

        # Ajan başına bağımsız tutum gürültüsü (eskiden ikisi aynı değeri
        # paylaşıyordu) + yaw gürültüsü (+-15deg -- WEZ sınırıyla aynı, en
        # kötü durumda bile OFFENSIVE'in gerçek avantajını WEZ dışına taşırmıyor).
        p1, p2 = np.random.uniform(-0.05, 0.05), np.random.uniform(-0.05, 0.05)
        r1, r2 = np.random.uniform(-0.05, 0.05), np.random.uniform(-0.05, 0.05)
        geometry = self.ic_geometry
        spread = 15.0 if geometry is None else float(geometry["heading_deg"])
        y1, y2 = np.random.uniform(-spread, spread), np.random.uniform(-spread, spread)

        ics = {}
        if geometry is not None:
            # Exp 24.9: we stay at the base point, the opponent is placed at a random range and position angle from us
            lo_hi = geometry["neutral_dist_ft" if ic_mode == "neutral" else "dist_ft"]
            dist_ft = np.random.uniform(*lo_hi)
            angle = float(geometry["position_angle_deg"])
            bearing = np.radians((180.0 if ic_mode == "defensive" else 0.0) + np.random.uniform(-angle, angle))
            lat_2 = lat_base + dist_ft * np.cos(bearing) / self.FT_PER_DEG_LAT
            long_2 = long_base + dist_ft * np.sin(bearing) / (self.FT_PER_DEG_LAT * np.cos(np.radians(lat_base)))
            ics["agent_1"] = {"alt": alt_1, "vc": vc_1, "pitch": p1, "roll": r1, "yaw": (0.0 + y1) % 360.0, "lat": lat_base, "long": long_base}
            if "agent_2" in self.sim_agents:
                yaw_2 = ((180.0 if ic_mode == "neutral" else 0.0) + y2) % 360.0
                ics["agent_2"] = {"alt": alt_2, "vc": vc_2, "pitch": p2, "roll": r2, "yaw": yaw_2, "lat": lat_2, "long": long_2}

        elif ic_mode == "neutral":
            # Kafa kafaya (Head-on)
            ics["agent_1"] = {"alt": alt_1, "vc": vc_1, "pitch": p1, "roll": r1, "yaw": 0.0 + y1, "lat": lat_base - offset_deg, "long": long_base}
            if "agent_2" in self.sim_agents:
                ics["agent_2"] = {"alt": alt_2, "vc": vc_2, "pitch": p2, "roll": r2, "yaw": 180.0 + y2, "lat": lat_base + offset_deg, "long": long_base}

        elif ic_mode == "offensive":
            # Ajan 1, Rakibin arkasında (Avantajlı)
            ics["agent_1"] = {"alt": alt_1, "vc": vc_1, "pitch": p1, "roll": r1, "yaw": 0.0 + y1, "lat": lat_base - offset_deg, "long": long_base}
            if "agent_2" in self.sim_agents:
                ics["agent_2"] = {"alt": alt_2, "vc": vc_2, "pitch": p2, "roll": r2, "yaw": 0.0 + y2, "lat": lat_base, "long": long_base}

        elif ic_mode == "defensive":
            # Ajan 1, Rakibin önünde (Dezavantajlı)
            ics["agent_1"] = {"alt": alt_1, "vc": vc_1, "pitch": p1, "roll": r1, "yaw": 0.0 + y1, "lat": lat_base, "long": long_base}
            if "agent_2" in self.sim_agents:
                ics["agent_2"] = {"alt": alt_2, "vc": vc_2, "pitch": p2, "roll": r2, "yaw": 0.0 + y2, "lat": lat_base - offset_deg, "long": long_base}

        return ics

    def _task_reset(self):
        self.prev_dist = 0
        self._han_dealt = self._han_taken = 0
        self.tracking_time = {agent: 0 for agent in self.possible_agents}

        for agent in self.sim_agents:
            self.eval_metrics[agent] = {
                "min_dist": float('inf'),
                "dominance_time": 0,
                "fine_aim_time": 0,
                "very_fine_aim_time": 0,
                "first_wez_time": -1.0,
                "total_wez_time": 0,
            }
            self._obs_builders[agent].reset()

        for agent in self.possible_agents:
            for key in self.reward_components[agent]:
                self.reward_components[agent][key] = 0.0
            self._step_cache[agent] = {"ata_rad": 0.0, "aa_rad": 0.0, "ata_n_rad": 0.0, "opp_ata_n_rad": 0.0, "dist_ft": 0.0}
            self._prev_action[agent] = np.zeros(self.action_dim, dtype=np.float32)
            self._energy_history[agent] = deque(maxlen=self.ENERGY_TREND_WINDOW_STEPS)
            self._offensive_score_history[agent] = deque(maxlen=self.ENERGY_TREND_WINDOW_STEPS)
            self._prev_offensive_score[agent] = None
            self._episode_log[agent] = self._new_episode_log()
        self._step_done = {}

        # Chance (scripted_prob, 5% by default) in league mode to use a scripted
        # opponent (Anchor Agent) to prevent meta-overfitting
        self._is_mixed_league_scripted = False
        if self._pre_decided:
            self._is_mixed_league_scripted = self._pending_scripted
        elif self.league and np.random.random() < self.scripted_prob:
            self._is_mixed_league_scripted = True

        self._han_bot = None
        self._aml_bot = None
        # Capture the scripted opponent's starting altitude as its hold target; the
        # autopilot in _drive_scripted_opponent keeps it level there each step.
        if self.dummy_opponent or self._is_mixed_league_scripted:
            self._dummy_alt_target = self.fdms["agent_2"]["position/h-sl-ft"]
            if self.opponent_behavior == "mixed" or self._is_mixed_league_scripted:
                self._active_opponent_behavior = str(np.random.choice(self.scripted_behaviors, p=self.scripted_probs))
            else:
                self._active_opponent_behavior = self.opponent_behavior
            # Per-episode state for the stateful behaviors. jinking: piecewise-
            # constant random bank target, resampled every few seconds (_jink_next_t
            # = 0 forces a sample on the first driven step). break_extend: 3-mode
            # state machine (cruise -> break -> extend), see _drive_scripted_opponent.
            self._scripted_state = self.new_scripted_state(self._dummy_alt_target)
            if is_han(self._active_opponent_behavior):
                self._han_bot = HanBot(*parse_behavior(self._active_opponent_behavior),
                                       h_protect_m=self.han_bot_h_protect_m,
                                       decision_steps=self.han_bot_decision_steps,
                                       close_attitude_only=self.han_bot_close_attitude)
            elif self._active_opponent_behavior in self.AML_BEHAVIORS:
                self._aml_bot = AMLB(floor_ft=self.crash_alt_ft, bfm=self._active_opponent_behavior == "aml_b_bfm")
            elif self._active_opponent_behavior in self.PURSUIT_BEHAVIORS:
                # AMLB's flight layer, flown through the AMLB hook of _drive_scripted_opponent
                self._aml_bot = make_pursuit_bot(self._active_opponent_behavior, self.crash_alt_ft)
            self._opp_tracking_time = 0

        # League: pick this episode's frozen opponent from the pool.
        # _dummy_alt_target is unused here (the opponent flies itself).
        self._opp_path = None
        if self.league and not self._is_mixed_league_scripted:
            self._opp_path = self._pending_opp_path if self._pre_decided else self._sample_opponent_path()
            self._opp_policy = _load_opponent_policy(self._opp_path) if self._opp_path is not None else None
            self._set_opponent_builder()
            self._opponent_crashed = False
            self._opp_tracking_time = 0
        self._start_opponent = "bot" if self._is_mixed_league_scripted else "pool"
        self._schedule_switch()

        # Stage 5: per-episode sensor / control noise parameters (identity when no
        # plan: models stay inactive and cost one attribute check per call).
        plan = self._noise_plan if self._noise_active else None
        for agent in self.sim_agents:
            an = plan.agent(agent) if plan is not None else None
            if an is None:
                self._sensor_models[agent].reset(0.0, 0.0, 0)
                self._ctrl_models[agent].reset(0.0, 0.0)
            else:
                self._sensor_models[agent].reset(an.sensor_eps, an.sensor_beta, an.delay)
                self._ctrl_models[agent].reset(an.ctrl_bias, an.ctrl_noise)

    def _default_builder(self):
        if self.obs_version == "v1":
            return ObservationBuilderV1()
        return ObservationBuilder(self.temporal_stack_lags, dt=self.substeps / self.sim_rate_hz, version=self.obs_version)

    def _set_opponent_builder(self):
        """League: the sampled opponent may be a pre-v2 policy -> it gets the observation it was
        trained on (fresh per-episode state); a v2 / same-version opponent gets the env's own."""
        dim = getattr(self._opp_policy, "legacy_obs_dim", None)
        self._obs_builders["agent_2"] = make_legacy_builder(dim) if dim else self._default_builder()

    def _list_opponent_paths(self):
        import glob
        import os

        return sorted(
            glob.glob(os.path.join(self.league_pool_dir, "snap_*.zip"))
            + glob.glob(os.path.join(self.league_pool_dir, "snap_*.pt"))
        )

    def _pick_opponent(self, paths):
        if self._pool_weights_path:
            return pool_weights.choose(paths, self._pool_weights_path)
        return str(np.random.choice(paths))

    def _sample_opponent_path(self):
        """Draw a pool file (uniformly, or by the weights file), None if the pool is somehow empty."""
        paths = self._list_opponent_paths()
        return self._pick_opponent(paths) if paths else None

    def _sample_opponent_policy(self):
        """Sample this episode's frozen opponent uniformly from the pool dir and
        return its policy net (from the process-shared cache), or None if the pool
        is somehow empty."""
        path = self._sample_opponent_path()
        return None if path is None else _load_opponent_policy(path)

    # ------------------------------------------------------------------ Exp 24.4: switching
    SWITCH_REDRAWS = 10  # draws to get an opponent other than the one flying now

    def _segment_end(self, now):
        """Sim time at which the current opponent's segment ends: a bot of the six old ones flies switch_bot_s seconds, the
        pursuit bots and the pool snapshots switch_other_s."""
        old_bot = self._is_mixed_league_scripted and self._active_opponent_behavior in self.SCRIPTED_BEHAVIORS
        return now + float(np.random.uniform(*(self.switch_bot_s if old_bot else self.switch_other_s)))

    def _schedule_switch(self):
        """End of _task_reset: with probability switch_prob this is a switching episode, the first segment is scheduled."""
        self._switch_next_t = None
        self._switch_count = 0
        if self.switch_prob <= 0.0 or not self.league or np.random.random() >= self.switch_prob:
            return
        if self._is_mixed_league_scripted:  # a bot first: the opponent-side observation builder starts clean (_warm_opponent_obs)
            self._obs_builders["agent_2"] = self._default_builder()
        self._switch_next_t = self._segment_end(self.fdms["agent_1"].get_sim_time())

    def _opponent_key(self):
        return ("bot", self._active_opponent_behavior) if self._is_mixed_league_scripted else ("pool", self._opp_path)

    def _switch_opponent(self):
        """A segment of a switching episode is over: a fresh draw from the usual distribution (a bot with probability
        scripted_prob, else a pool file by the pool weights), not the opponent flying now. Policy to policy only the policy
        changes, the opponent-side observation builder keeps its history; to a bot, the bot's state is built from the opponent's
        present altitude; bot to policy, the builder has been following the fight (_warm_opponent_obs). The WEZ counters, the
        positions and the clock go on."""
        current = self._opponent_key()
        for _ in range(self.SWITCH_REDRAWS):
            scripted = bool(np.random.random() < self.scripted_prob)
            if scripted:
                behavior, path = str(np.random.choice(self.scripted_behaviors, p=self.scripted_probs)), None
            else:
                behavior, path = None, self._sample_opponent_path()
            if (("bot", behavior) if scripted else ("pool", path)) != current:
                break
        if not scripted and path is None:  # an empty pool: nothing to switch to
            return
        if scripted:
            self._is_mixed_league_scripted = True
            self._active_opponent_behavior = behavior
            self._dummy_alt_target = self.fdms["agent_2"]["position/h-sl-ft"]
            self._scripted_state = self.new_scripted_state(self._dummy_alt_target)
            self._aml_bot = make_pursuit_bot(behavior, self.crash_alt_ft) if behavior in self.PURSUIT_BEHAVIORS else None
            self._opp_policy, self._opp_path = None, None
        else:
            policy = _load_opponent_policy(path)
            builder = self._obs_builders["agent_2"]
            old_layout = builder.dim if getattr(builder, "legacy", False) else None  # a pre-v2 builder's width, else v2 / v3
            self._is_mixed_league_scripted = False
            self._aml_bot = None
            self._opp_policy, self._opp_path = policy, path
            if getattr(policy, "legacy_obs_dim", None) != old_layout:  # another observation layout: a fresh builder
                self._set_opponent_builder()
        self._switch_count += 1
        self._switch_next_t = self._segment_end(self.fdms["agent_1"].get_sim_time())

    def _warm_opponent_obs(self):
        """A bot segment of a switching episode: agent_2's observation builder keeps following the fight, so a policy segment
        after it starts with the real history instead of an empty one."""
        self._fill_opponent_geometry()
        self._get_obs("agent_2")

    def _read_noise_progress(self):
        """Global training progress (env steps), written by NoiseProgressCallback."""
        if self._noise_progress_path:
            try:
                with open(self._noise_progress_path) as f:
                    self.noise_steps = int(f.read().strip())
            except (OSError, ValueError):
                pass  # keep the last known value (file missing / mid-replace)
        return self.noise_steps

    def _pre_reset(self):
        """Runs before the FDMs are created. With noise on, decides the episode's
        opponent (scripted dummy or which pool member) and noise plan up front: the
        plan depends on the opponent's pool group, and the wind has to be handed to
        the FDMs before run_ic()."""
        self._pre_decided = False
        self._noise_plan = None
        if not self._noise_active:
            return
        steps = self._read_noise_progress()
        scripted = bool(self.dummy_opponent)
        group = "none"
        if self.league:
            scripted = bool(np.random.random() < self.scripted_prob)
            path = None
            if not scripted:
                paths = self._list_opponent_paths()
                path = self._pick_opponent(paths) if paths else None
                ramp_steps = self._noise_cfg.ramp_steps if self._noise_cfg is not None else 0
                group = opponent_group(path, ramp_steps) if path is not None else "legacy"
            self._pre_decided = True
            self._pending_scripted = scripted
            self._pending_opp_path = path
        if self._noise_override is not None:
            self._noise_plan = plan_from_override(self._noise_override)
        else:
            self._noise_plan = sample_episode_plan(
                self._noise_cfg, steps, "mature" if group == "none" else group, scripted
            )

    def _configure_fdm(self, agent, fdm):
        plan = self._noise_plan
        if self._noise_active and plan is not None:
            configure_fdm_disturbances(fdm, plan)

    def _perturb_action(self, agent, action):
        model = self._ctrl_models.get(agent)
        if model is not None and model.active:
            return model.apply(action)
        return action

    def step(self, actions):
        # Drive agent_2 each step before the FDMs are integrated. The `actions`
        # guard is essential: black_death probes a fully-dead env with an empty
        # dict, and BaseEnv.step returns early on empty actions so the episode
        # terminates. Writing controls then would keep agent_2 alive and the
        # episode would never end.
        if actions:
            if self._switch_next_t is not None and self.fdms["agent_1"].get_sim_time() >= self._switch_next_t:
                self._switch_opponent()
            if self.dummy_opponent or getattr(self, "_is_mixed_league_scripted", False):
                self._drive_scripted_opponent()
                if self._switch_next_t is not None:
                    self._warm_opponent_obs()
            elif self.league:
                self._drive_league_opponent()
        return super().step(actions)

    def _drive_league_opponent(self):
        # Frozen-policy opponent: build agent_2's observation exactly as the learner
        # receives it (same ObservationBuilder layout), query the sampled policy, and
        # map its 3-dim action onto agent_2's FDM the same way BaseEnv maps the
        # learner's action (aileron, elevator, throttle; no rudder -- the RL action
        # space has none).
        if self._opp_policy is None:
            return
        self._fill_opponent_geometry()
        obs_vec = self._get_obs("agent_2")
        action, _ = self._opp_policy.predict(obs_vec, deterministic=False)
        # Control noise of the opponent (Stage 5, both_noisy episodes). Unlike the
        # learner it has no actuator-lag filter, so this is applied right before
        # the commands are written.
        action = self._perturb_action("agent_2", action)
        f2 = self.fdms["agent_2"]
        f2["fcs/aileron-cmd-norm"] = float(action[0])
        f2["fcs/elevator-cmd-norm"] = float(action[1])
        f2["fcs/throttle-cmd-norm[0]"] = float((action[2] + 1.0) / 2.0)
        # A rudder channel only if both the env and the frozen policy have one (a pre-rudder
        # 3-dim policy leaves the rudder centred).
        if self.use_rudder and len(action) > 3:
            f2["fcs/rudder-cmd-norm"] = float(np.clip(action[3], -1.0, 1.0))

    def _fill_opponent_geometry(self):
        # _get_obs reads ata/aa/dist from _step_cache[agent_id]; the reward loop
        # only populates it for agent_1 (the sole RL agent), so compute agent_2's
        # own geometry here before building its observation. Mirrors the ATA/AA
        # math in _calculate_rewards_and_dones, from agent_2's perspective.
        fdm = self.fdms["agent_2"]
        opp = self.fdms["agent_1"]
        lat1, alt1 = fdm["position/lat-geod-rad"], fdm["position/h-sl-ft"]
        lat2, alt2 = opp["position/lat-geod-rad"], opp["position/h-sl-ft"]
        R_ft = 20925000.0
        dN = (lat2 - lat1) * R_ft
        dE = (opp["position/long-gc-rad"] - fdm["position/long-gc-rad"]) * R_ft * np.cos(lat1)
        dD = alt1 - alt2
        los = np.array([dN, dE, dD])
        los_dist = np.linalg.norm(los)
        v1 = np.array([fdm["velocities/v-north-fps"], fdm["velocities/v-east-fps"], fdm["velocities/v-down-fps"]])
        v2 = np.array([opp["velocities/v-north-fps"], opp["velocities/v-east-fps"], opp["velocities/v-down-fps"]])
        v1s, v2s = np.linalg.norm(v1), np.linalg.norm(v2)
        ata = np.arccos(np.clip(np.dot(v1, los) / (v1s * los_dist), -1.0, 1.0)) if v1s > 0 and los_dist > 0 else 0.0
        aa = np.arccos(np.clip(np.dot(v2, los) / (v2s * los_dist), -1.0, 1.0)) if v2s > 0 and los_dist > 0 else 0.0
        # Distance is symmetric; reuse agent_1's ECEF distance from last step's
        # reward pass when available, else the LOS distance computed here.
        dist = self._step_cache.get("agent_1", {}).get("dist_ft", 0.0) or los_dist
        nose2 = nose_ned(fdm["attitude/phi-rad"], fdm["attitude/pitch-rad"], fdm["attitude/psi-rad"])
        nose1 = nose_ned(opp["attitude/phi-rad"], opp["attitude/pitch-rad"], opp["attitude/psi-rad"])
        ata_n = float(np.arccos(np.clip(np.dot(nose2, los) / los_dist, -1.0, 1.0))) if los_dist > 0 else 0.0
        opp_ata_n = float(np.arccos(np.clip(-np.dot(nose1, los) / los_dist, -1.0, 1.0))) if los_dist > 0 else 0.0
        self._step_cache["agent_2"] = {"ata_rad": ata, "aa_rad": aa, "ata_n_rad": ata_n, "opp_ata_n_rad": opp_ata_n, "dist_ft": dist}

    @staticmethod
    def new_scripted_state(alt_target):
        """Per-aircraft state of the scripted autopilot: altitude to hold, jinking's bank target and
        resample time, break_extend's mode machine."""
        return {"alt_target": float(alt_target), "jink_target": 0.0, "jink_next_t": 0.0, "be_mode": "cruise",
                "be_break_until": 0.0}

    def _drive_scripted_opponent(self):
        # _step_cache is populated by _calculate_rewards_and_dones (runs after
        # this, in super().step()), so this reads last step's distance -- a
        # 1-step-stale but adequate threat signal. Falls back to "far" (0.0 is
        # falsy) right after reset, before the cache has a real value.
        if self._han_bot is not None:
            f2 = self.fdms["agent_2"]
            cmd = self._han_bot.step(han_state(f2), han_state(self.fdms["agent_1"]))
            f2["fcs/aileron-cmd-norm"] = cmd["aileron"]
            f2["fcs/elevator-cmd-norm"] = cmd["elevator"]
            f2["fcs/rudder-cmd-norm"] = cmd["rudder"]
            f2["fcs/throttle-cmd-norm[0]"] = cmd["throttle"]
            return
        if self._aml_bot is not None:
            f2 = self.fdms["agent_2"]
            cmd = self._aml_bot.step(f2, self.fdms["agent_1"])
            f2["fcs/aileron-cmd-norm"] = cmd["aileron"]
            f2["fcs/elevator-cmd-norm"] = cmd["elevator"]
            f2["fcs/rudder-cmd-norm"] = cmd["rudder"]
            f2["fcs/throttle-cmd-norm[0]"] = cmd["throttle"]
            return
        dist = self._step_cache.get("agent_1", {}).get("dist_ft", 0.0) or 1e9
        self.scripted_controls(self.fdms["agent_2"], self.fdms["agent_1"], self._active_opponent_behavior,
                               self._scripted_state, dist)

    @staticmethod
    def scripted_controls(fdm, threat_fdm, behavior, state, dist):
        """Write one step of the scripted autopilot's commands to `fdm`, reacting to `threat_fdm` at
        distance `dist` (ft); `state` from new_scripted_state, updated in place. The 1v1 env drives
        agent_2 against agent_1 with it, the team env every red aircraft against its nearest blue."""
        # Stability-augmented autopilot for the scripted opponent. The open-loop F16
        # FDM is laterally unstable (rolls inverted) with an undamped phugoid, so any
        # fixed control diverges and crashes; these loops damp yaw, hold the reset
        # altitude, and hold ~350 kts. Rudder is set directly here because it is not
        # part of the 3-dim RL action space.
        #
        # "straight": bank target is 0 (wings level, holds heading) -- the setup every
        # checkpoint so far was trained against. Validated crash-free with <4 deg roll
        # across 30 random-IC 180 s episodes.
        # "weaving": bank target oscillates +-20 deg on a 16 s period (same stability
        # gains, just a nonzero bounded reference) -- a slow S-turn that gives genuine
        # heading change over an episode.
        # "defensive": stays wings-level until agent_1 closes inside 8000 ft, then
        # breaks hard (60 deg bank) away from whichever side agent_1 is on -- a
        # genuinely reactive (if simple, rule-based) evasion, not just a fixed pattern.
        # "aggressive": banks proportionally to the bearing toward agent_1 (capped
        # +-55 deg), continuously turning its nose onto the agent -- the only behavior
        # that attacks the agent's own geometry rather than fleeing or ignoring it.
        # "jinking": piecewise-constant random bank target (+-35 deg) resampled every
        # 3-7 s -- weaving's unpredictable cousin: no fixed period or amplitude to
        # memorize.
        # "break_extend": defensive's escalation as a 3-mode state machine: cruise
        # wings-level until agent_1 closes inside 8000 ft, break hard away for 6 s,
        # then extend -- turn to put agent_1 on the tail and run at full throttle
        # until separation exceeds 15000 ft, then back to cruise.
        f2 = fdm
        roll = f2["attitude/phi-rad"]
        p = f2["velocities/p-rad_sec"]
        r = f2["velocities/r-rad_sec"]
        q = f2["velocities/q-rad_sec"]
        alt = f2["position/h-sl-ft"]
        vc = f2["velocities/vc-kts"]
        t = f2.get_sim_time()

        def bearing_to_agent():
            # Flat-earth bearing from the opponent to agent_1, relative to the
            # opponent's heading, wrapped to [-pi, pi] (positive = agent to the right).
            f1 = threat_fdm
            dN = (f1["position/lat-geod-rad"] - f2["position/lat-geod-rad"]) * 20925000.0
            dE = ((f1["position/long-gc-rad"] - f2["position/long-gc-rad"])
                  * 20925000.0 * np.cos(f2["position/lat-geod-rad"]))
            bearing = np.arctan2(dE, dN) - f2["attitude/psi-rad"]
            return (bearing + np.pi) % (2.0 * np.pi) - np.pi

        roll_target = 0.0
        throttle_gain = 0.5 + 0.02 * (350.0 - vc)
        if behavior == "weaving":
            roll_target = np.radians(20.0) * np.sin(2.0 * np.pi * t / 16.0)
        elif behavior == "defensive":
            if dist < 8000.0:
                break_dir = -1.0 if bearing_to_agent() > 0 else 1.0
                roll_target = break_dir * np.radians(60.0)
        elif behavior == "aggressive":
            roll_target = np.clip(1.5 * bearing_to_agent(), -np.radians(55.0), np.radians(55.0))
        elif behavior == "jinking":
            if t >= state["jink_next_t"]:
                state["jink_target"] = np.random.uniform(-np.radians(35.0), np.radians(35.0))
                state["jink_next_t"] = t + np.random.uniform(3.0, 7.0)
            roll_target = state["jink_target"]
        elif behavior == "break_extend":
            if state["be_mode"] == "cruise":
                if dist < 8000.0:
                    state["be_mode"] = "break"
                    state["be_break_until"] = t + 6.0
            elif state["be_mode"] == "break":
                if t >= state["be_break_until"]:
                    state["be_mode"] = "extend"
            elif state["be_mode"] == "extend":
                if dist > 15000.0:
                    state["be_mode"] = "cruise"
                elif dist < 8000.0:
                    state["be_mode"] = "break"
                    state["be_break_until"] = t + 6.0
            if state["be_mode"] == "break":
                break_dir = -1.0 if bearing_to_agent() > 0 else 1.0
                roll_target = break_dir * np.radians(60.0)
            elif state["be_mode"] == "extend":
                # Turn until agent_1 sits at the tail (bearing +-pi), then run.
                away_err = (bearing_to_agent() + 2.0 * np.pi) % (2.0 * np.pi) - np.pi
                roll_target = np.clip(1.2 * away_err, -np.radians(45.0), np.radians(45.0))
                throttle_gain = 1.0

        f2["fcs/aileron-cmd-norm"] = np.clip(-8.0 * (roll - roll_target) - 3.2 * p, -0.6, 0.6)
        f2["fcs/rudder-cmd-norm"] = np.clip(-4.0 * r, -0.6, 0.6)
        f2["fcs/elevator-cmd-norm"] = np.clip(
            0.3 * (alt - state["alt_target"]) / 1000.0 + 4.0 * q, -0.4, 0.4
        )
        f2["fcs/throttle-cmd-norm[0]"] = np.clip(throttle_gain, 0.0, 1.0)

    def _get_obs(self, agent_id):
        opponent_agent_id = next(uid for uid in self.fdms.keys() if uid != agent_id)
        own = read_state(self.fdms[agent_id])
        target = read_state(self.fdms[opponent_agent_id])

        # 1v1: the single enemy is the designated target; the extra enemy / friend
        # slots stay empty (zeros + validity flag 0). See observation.py.
        builder = self._obs_builders[agent_id]
        # Stage 5 sensor noise / delay: on the states, before the features and the lag history are built
        # (sensors.StateSensorModel). Pre-v2 (legacy) builders read the step cache instead of the states: an
        # opponent with such a builder flies noise-free, the learner never has one.
        sensor = self._sensor_models.get(agent_id)
        if sensor is not None and sensor.active:
            if not getattr(builder, "legacy", False):
                own, target = sensor.apply(own, target)
            elif agent_id == "agent_1":
                raise NotImplementedError("sensor noise needs a v2 / v3 observation builder")
        if getattr(builder, "legacy", False):
            cache = self._step_cache[agent_id]  # ata / aa / dist from the reward pass, as originally
            obs = builder.build(own, target, cache["ata_rad"], cache["aa_rad"], cache["dist_ft"])
        else:
            obs = builder.build(own, target)

        return obs

    def _noise_summary(self, agent_id):
        """Stage 5 episode descriptors for logging; empty when noise is off."""
        plan = self._noise_plan if self._noise_active else None
        if plan is None:
            return {}
        an = plan.agent(agent_id)
        return {
            "noise_mode": plan.mode,
            "opp_group": plan.opp_group,
            "noise_progress": float(plan.steps),
            "noise_eps": float(an.sensor_eps),
            "noise_beta": float(an.sensor_beta),
            "noise_delay": float(an.delay),
            "noise_ctrl_bias": float(an.ctrl_bias),
            "noise_ctrl_noise": float(an.ctrl_noise),
            "noise_wind_kts": float(plan.wind_kts),
            "noise_severity": float(plan.severity),
        }

    def _new_episode_log(self):
        return {
            "dists": [],
            "energies": [],
            "tracking": [],
            "jsbsim_times": [],
            "reward_times": [],
            "obs_times": [],
            "rewards": {key: [] for key in self.reward_components["agent_1"]},
        }

    def _episode_info(self, agent_id):
        """info_mode="episode": log this step, return {} or the episode summary.

        Same aggregates DogfightMetricsCallback used to compute from per-step
        infos, but the final step's own values are used -- in "full" mode that
        step's dist/energy/tracking were overwritten by the auto-reset infos."""
        if self.is_resetting:
            return {}

        fdm = self.fdms[agent_id]
        log = self._episode_log[agent_id]
        log["dists"].append(self._step_cache[agent_id]["dist_ft"])
        log["energies"].append(
            fdm["position/h-sl-ft"] + (fdm["velocities/vt-fps"] ** 2) / (2 * 32.174)
        )
        log["tracking"].append(self.tracking_time[agent_id])
        log["jsbsim_times"].append(self._step_timing["jsbsim_s"])
        log["reward_times"].append(self._step_timing["reward_s"])
        log["obs_times"].append(self._step_timing["obs_s"])
        for key, value in self.reward_components[agent_id].items():
            log["rewards"][key].append(value)

        if not self._step_done.get(agent_id):
            return {}

        summary = {
            "avg_distance_ft": np.mean(np.nan_to_num(np.asarray(log["dists"]))),
            "avg_energy": np.mean(np.nan_to_num(np.asarray(log["energies"]))),
            "avg_tracking_time": np.mean(np.nan_to_num(np.asarray(log["tracking"]))),
            "time_jsbsim_ms": np.mean(log["jsbsim_times"]) * 1000,
            "time_reward_ms": np.mean(log["reward_times"]) * 1000,
            "time_obs_ms": np.mean(log["obs_times"]) * 1000,
            "reward_sums": {
                key: np.sum(np.nan_to_num(np.asarray(values)))
                for key, values in log["rewards"].items()
            },
            "ic_mode": str(getattr(self, "_active_ic_mode", "random")),
        }
        if self.dummy_opponent:
            summary["opponent_behavior"] = str(self._active_opponent_behavior)
        if self.league:  # who the episode started against (a switching episode may end against another)
            summary["start_opponent"] = self._start_opponent
        if self.switch_prob > 0.0:
            summary["switching"] = float(self._switch_next_t is not None)
            summary["opp_switches"] = float(self._switch_count)
        summary.update(self._noise_summary(agent_id))
        self._episode_log[agent_id] = self._new_episode_log()
        return {"episode_summary": summary}

    def _get_info(self, agent_id):
        if self.info_mode == "episode":
            return self._episode_info(agent_id)

        fdm = self.fdms[agent_id]
        vt_fps = fdm["velocities/vt-fps"]
        alt_ft = fdm["position/h-sl-ft"]

        info = super()._get_info(agent_id)
        info.update(
            {
                "dist_ft": self._step_cache[agent_id]["dist_ft"],
                "energy": alt_ft + (vt_fps**2) / (2 * 32.174),
                "tracking_time": self.tracking_time[agent_id],
                "eval_metrics": {k: dict(v) for k, v in self.eval_metrics.items()},
            }
        )

        if not getattr(self, "is_resetting", False):
            info["reward_components"] = dict(self.reward_components[agent_id])

        # Which scripted behavior this episode is flying against (resolved per
        # episode when opponent_behavior="mixed") -- consumed by
        # DogfightMetricsCallback for per-opponent win-rate logging.
        if self.dummy_opponent:
            info["opponent_behavior"] = str(self._active_opponent_behavior)

        # Which _get_initial_conditions geometry this episode started from
        # (resolved per episode when ic_mode="mixed") -- consumed by
        # DogfightMetricsCallback for per-scenario win-rate logging.
        info["ic_mode"] = str(getattr(self, "_active_ic_mode", "random"))
        info.update(self._noise_summary(agent_id))

        # In dummy mode the scripted opponent is not an RL agent, so it has no info of
        # its own. Attach its debug telemetry here so a viewer can still render it.
        if self.dummy_opponent and self.render_mode == "debug":
            opp_info = super()._get_info("agent_2")
            
            # --- BOT İÇİN EKSİK ENERJİ HESAPLAMASI ---
            opp_fdm = self.fdms["agent_2"]
            opp_vt_fps = opp_fdm["velocities/vt-fps"]
            opp_alt_ft = opp_fdm["position/h-sl-ft"]
            opp_info["energy"] = opp_alt_ft + (opp_vt_fps**2) / (2 * 32.174)
            # -----------------------------------------
            
            info["opponent_debug"] = opp_info

        return info

    def _pair_geometry(self, agent_id, opponent_id, current_dist):
        """Geometry and energy of agent_id against opponent_id after the integration step (the
        per-agent head of the reward loop, unchanged; shared with TeamDogfightEnv)."""
        opp_fdm = self.fdms[opponent_id]
        fdm = self.fdms[agent_id]

        # Survival
        current_alt = fdm["position/h-sl-ft"]
        g_force = fdm["accelerations/Nz"]

        vt_fps = fdm["velocities/vt-fps"]
        specific_energy = current_alt + (vt_fps**2) / (2 * 32.174)


        # Delta Energy
        opp_vt_fps = opp_fdm["velocities/vt-fps"]
        opp_alt = opp_fdm["position/h-sl-ft"]
        opp_specific_energy = opp_alt + (opp_vt_fps**2) / (2 * 32.174)
        delta_energy = specific_energy - opp_specific_energy
        norm_delta_energy = delta_energy / 50000.0

        # ATA and AA calcs. (current_dist zaten yukarıda var)
        lat1, lon1 = fdm["position/lat-geod-rad"], fdm["position/long-gc-rad"]
        lat2, lon2 = (
            opp_fdm["position/lat-geod-rad"],
            opp_fdm["position/long-gc-rad"],
        )
        R_ft = 20925000.0

        dN = (lat2 - lat1) * R_ft
        dE = (lon2 - lon1) * R_ft * np.cos(lat1)
        dD = current_alt - opp_alt
        los_vector = np.array([dN, dE, dD])
        los_dist = np.linalg.norm(los_vector)

        v1_vector = np.array(
            [
                fdm["velocities/v-north-fps"],
                fdm["velocities/v-east-fps"],
                fdm["velocities/v-down-fps"],
            ]
        )
        v2_vector = np.array(
            [
                opp_fdm["velocities/v-north-fps"],
                opp_fdm["velocities/v-east-fps"],
                opp_fdm["velocities/v-down-fps"],
            ]
        )

        v1_speed = np.linalg.norm(v1_vector)
        v2_speed = np.linalg.norm(v2_vector)

        ata_rad = 0.0
        if v1_speed > 0 and los_dist > 0:
            ata_cos = np.dot(v1_vector, los_vector) / (v1_speed * los_dist)
            ata_rad = np.arccos(np.clip(ata_cos, -1.0, 1.0))

        aa_rad = 0.0
        if v2_speed > 0 and los_dist > 0:
            aa_cos = np.dot(v2_vector, los_vector) / (v2_speed * los_dist)
            aa_rad = np.arccos(np.clip(aa_cos, -1.0, 1.0))

        # Nose-based angles (the original ATA / AA above use the velocity vectors). The cache
        # keeps the velocity-based ones for the legacy observation builders; engagement_rules
        # "v2" drives every reward / metric from the nose-based ones.
        ata_vel, aa_vel = ata_rad, aa_rad
        nose_own = nose_ned(fdm["attitude/phi-rad"], fdm["attitude/pitch-rad"], fdm["attitude/psi-rad"])
        nose_opp = nose_ned(opp_fdm["attitude/phi-rad"], opp_fdm["attitude/pitch-rad"], opp_fdm["attitude/psi-rad"])
        ata_n = float(np.arccos(np.clip(np.dot(nose_own, los_vector) / los_dist, -1.0, 1.0))) if los_dist > 0 else 0.0
        opp_ata_n = float(np.arccos(np.clip(-np.dot(nose_opp, los_vector) / los_dist, -1.0, 1.0))) if los_dist > 0 else 0.0
        if self.engagement_rules == "v2":
            ata_rad = ata_n
            aa_rad = np.pi - opp_ata_n
        in_rng = (self.WEZ_MIN_FT if self.engagement_rules == "v2" else 0.0) <= current_dist < self.WEZ_MAX_FT

        norm_ata = ata_rad / np.pi
        norm_aa = aa_rad / np.pi

        # kill_rule "area": presented area fractions, the opponent's along our line of sight and ours along its
        area_opp = area_own = 1.0
        if self.kill_rule == "area":
            ref = self.kill_area_ref_m2
            area_opp = presented_area_m2(opp_fdm["attitude/phi-rad"], opp_fdm["attitude/pitch-rad"],
                                         opp_fdm["attitude/psi-rad"], los_vector) / ref
            area_own = presented_area_m2(fdm["attitude/phi-rad"], fdm["attitude/pitch-rad"],
                                         fdm["attitude/psi-rad"], los_vector) / ref

        return dict(fdm=fdm, current_alt=current_alt, g_force=g_force, specific_energy=specific_energy,
                    norm_delta_energy=norm_delta_energy, los_vector=los_vector, v1_vector=v1_vector,
                    v2_vector=v2_vector, ata_rad=ata_rad, aa_rad=aa_rad, ata_vel=ata_vel, aa_vel=aa_vel,
                    ata_n=ata_n, opp_ata_n=opp_ata_n, in_rng=in_rng, norm_ata=norm_ata, norm_aa=norm_aa,
                    area_opp=area_opp, area_own=area_own)

    def _record_eval_metrics(self, agent_id, opponent_id, g, current_dist):
        ata_rad, aa_rad, fdm, in_rng = g["ata_rad"], g["aa_rad"], g["fdm"], g["in_rng"]
        # --- YENİ: EVAL METRİKLERİNİ KAYDETME ---
        ata_deg = ata_rad * (180.0 / np.pi)
        aa_deg = aa_rad * (180.0 / np.pi)
        # GERÇEK GEOMETRİ: Rakibin ATA'sı bizim Aspect Angle'ımızın 180 derece tersidir.
        opp_ata_deg = 180.0 - aa_deg
        
        sim_time = fdm.get_sim_time()

        self.eval_metrics[agent_id]["min_dist"] = min(self.eval_metrics[agent_id]["min_dist"], current_dist)
        
        # ÜSTÜNLÜK: Benim burnum ona, onun burnunun bana baktığından daha iyi bakıyorsa!
        if ata_deg < opp_ata_deg:
            self.eval_metrics[agent_id]["dominance_time"] += 1
            
        if in_rng and ata_deg < 15.0:
            self.eval_metrics[agent_id]["total_wez_time"] += 1
            if self.eval_metrics[agent_id]["first_wez_time"] == -1.0:
                self.eval_metrics[agent_id]["first_wez_time"] = sim_time
            if ata_deg < 3.0:
                self.eval_metrics[agent_id]["fine_aim_time"] += 1
            if ata_deg < 1.0:
                self.eval_metrics[agent_id]["very_fine_aim_time"] += 1

        if opponent_id not in self.possible_agents: # Scripted bota karşıysa onun da metriklerini hesapla
            self.eval_metrics[opponent_id]["min_dist"] = min(self.eval_metrics[opponent_id]["min_dist"], current_dist)
            
            # Rakibin Üstünlüğü
            if opp_ata_deg < ata_deg:
                self.eval_metrics[opponent_id]["dominance_time"] += 1
                
            if in_rng and opp_ata_deg < 15.0:
                self.eval_metrics[opponent_id]["total_wez_time"] += 1
                if self.eval_metrics[opponent_id]["first_wez_time"] == -1.0:
                    self.eval_metrics[opponent_id]["first_wez_time"] = sim_time
                if opp_ata_deg < 3.0:
                    self.eval_metrics[opponent_id]["fine_aim_time"] += 1
                if opp_ata_deg < 1.0:
                    self.eval_metrics[opponent_id]["very_fine_aim_time"] += 1
        # ----------------------------------------



    def _shaping_reward(self, agent_id, g, actions, current_dist, distance_delta):
        """Survival / time / g-limit / energy trend / recovery / action / roll / offensive / energy /
        closing terms against the given opponent (unchanged); stores opp_ata_rad and
        is_mutual_headon in g for the later terms."""
        fdm, current_alt, g_force = g["fdm"], g["current_alt"], g["g_force"]
        specific_energy, norm_delta_energy = g["specific_energy"], g["norm_delta_energy"]
        ata_rad, aa_rad, norm_ata, norm_aa = g["ata_rad"], g["aa_rad"], g["norm_ata"], g["norm_aa"]
        # Reward Shaping
        step_reward = 0.0

        # Survival Reward / Time Penalty
        survival_reward = 0.05 * self.reward_weights["survival_reward"]
        step_reward += survival_reward
        self.reward_components[agent_id]["survival_reward"] = survival_reward

        time_p = -0.025 * self.reward_weights.get("time_penalty", 0.0)
        step_reward += time_p
        self.reward_components[agent_id]["time_penalty"] = time_p

        # G Limit
        g_limit_p = 0.0
        if g_force > 9.0 or g_force < -3.0:
            g_limit_p = -0.5 * self.reward_weights["g_limit_penalty"]
            step_reward += g_limit_p
        self.reward_components[agent_id]["g_limit_penalty"] = g_limit_p

        # Energy Trend (Exp 11.8, reworked Exp 12.2) — was the last
        # ENERGY_TREND_WINDOW_STEPS' worth of own energy spending "worth
        # it"? Weighted average of two signals over the same window: how
        # much specific energy changed, and how much offensive_score
        # changed. Both gained -> reward (best outcome); both lost ->
        # penalty (worst outcome); one up one down -> partial, energy
        # weighted higher (ENERGY_TREND_ENERGY_WEIGHT > _OFFENSE_WEIGHT --
        # a bit more scared of losing energy than of losing angle). Each
        # signal is its own clip(-1,1), so neither can dominate by going
        # further past its own "full scale" than the other.
        offensive_score = (1.0 - norm_ata) + (1.0 - norm_aa)
        energy_history = self._energy_history[agent_id]
        off_history = self._offensive_score_history[agent_id]
        trend_p = 0.0
        if len(energy_history) == energy_history.maxlen:
            energy_drop = energy_history[0] - specific_energy
            off_delta = offensive_score - off_history[0]
            e = float(np.clip(-energy_drop / self.ENERGY_TREND_NORM_FT, -1.0, 1.0))
            o = float(np.clip(off_delta / self.OFFENSIVE_TREND_NORM, -1.0, 1.0))
            combined = (
                self.ENERGY_TREND_ENERGY_WEIGHT * e
                + self.ENERGY_TREND_OFFENSE_WEIGHT * o
            )
            if e > 0.0 and o < 0.0 and combined > 0.0:
                combined /= self.ENERGY_TREND_LEAK_DAMPING
            trend_p = combined * self.reward_weights.get("energy_trend_penalty", 0.0)
            step_reward += trend_p
        energy_history.append(specific_energy)
        off_history.append(offensive_score)
        self.reward_components[agent_id]["energy_trend_penalty"] = trend_p

        # Recovery Reward (Exp 11.10) — unconditional, unilateral "bail out"
        # incentive: paid for positive climb rate whenever below
        # RECOVERY_ALT_THRESHOLD_FT, independent of the opponent and of
        # whether the engagement is resolving. Complements the purely
        # punitive energy_trend_penalty/low_altitude_penalty (which say
        # "this is bad" but never "this correction is good") and fills the
        # gap delta_energy_reward leaves below 3000ft (it only pays above).
        recovery_reward = 0.0
        if current_alt < self.RECOVERY_ALT_THRESHOLD_FT:
            climb_fps = fdm["velocities/h-dot-fps"]
            recovery_reward = (
                np.clip(climb_fps / self.RECOVERY_CLIMB_NORM_FPS, 0.0, 1.0)
                * self.reward_weights.get("recovery_reward", 0.0)
            )
            step_reward += recovery_reward
        self.reward_components[agent_id]["recovery_reward"] = recovery_reward

        # Stability — penalize control rate (jitter), not sustained deflection, so
        # holding a hard turn is free while rapid aileron/elevator reversals are taxed.
        agent_actions = actions[agent_id]
        d_ail = agent_actions[0] - self._prev_action[agent_id][0]
        d_elev = agent_actions[1] - self._prev_action[agent_id][1]
        action_p = (
            -0.1 * (d_ail**2 + d_elev**2) * self.reward_weights["action_penalty"]
        )
        step_reward += action_p
        self.reward_components[agent_id]["action_penalty"] = action_p
        
        # Positioning & Geometry — gated by range: nose-on pays only inside ~8 nm and
        # keeps climbing all the way to WEZ range (full weight at ~6000 ft), so there is
        # a gradient for the final approach and parking just outside guns is not optimal.
        closeness = np.clip(
            (self.offensive_gate_outer_ft - current_dist)
            / self.offensive_gate_span_ft,
            0.0,
            1.0,
        )

        # Roll Penalty — penalize sustained deflection of aileron and elevator.
        # Applied based on distance: fully active when far away (1.0 - closeness = 1.0)
        # and smoothly fades to zero when close (closeness = 1.0) so the agent is completely
        # free to maneuver without penalty during dogfights.
        aileron_effort = max(0.0, abs(agent_actions[0]) - 0.25)
        elevator_effort = max(0.0, abs(agent_actions[1]) - 0.25)
        effort_p = (
            -0.1 * (aileron_effort**2 + elevator_effort**2) 
            * (1.0 - closeness) 
            * self.reward_weights["roll_penalty"]
        )
        step_reward += effort_p
        self.reward_components[agent_id]["roll_penalty"] = effort_p
        
        self._prev_action[agent_id] = np.array(agent_actions, dtype=np.float32)

        # Reversal bonus (Exp 11.11): credit narrowing the gap from a
        # not-ahead position, on top of the existing level term -- see
        # REVERSAL_SCALE for why. No bonus once already ahead (>1.0),
        # so it can't be farmed by oscillating around a winning position.
        prev_score = self._prev_offensive_score[agent_id]
        reversal_bonus = 0.0
        if prev_score is not None and offensive_score <= 1.0:
            delta_off = offensive_score - prev_score
            if delta_off > 0:
                reversal_bonus = delta_off * self.REVERSAL_SCALE
        self._prev_offensive_score[agent_id] = offensive_score

        off_reward = (
            (offensive_score - 1.0 + reversal_bonus)
            * closeness
            * self.reward_weights["offensive_reward"]
        )
        step_reward += off_reward
        self.reward_components[agent_id]["offensive_reward"] = off_reward

        # Energy
        en_reward = 0.0
        # Enerji avantajı varsa VE uçak 3000 fitin (ceza sınırının) üzerindeyse ödül ver
        if norm_delta_energy > 0 and current_alt >= 3000.0:
            en_reward = 0.05 * self.reward_weights["delta_energy_reward"]
            step_reward += en_reward
        self.reward_components[agent_id]["delta_energy_reward"] = en_reward

        opp_ata_rad = np.pi - aa_rad
        is_mutual_headon = (
            ata_rad < self.HEAD_ON_GATE_RAD and opp_ata_rad < self.HEAD_ON_GATE_RAD
        )

        # Closing reward — strong, bounded pull toward the merge. Capped at
        # zero inside a mutual head-on standoff (Exp 11.9): neither side has
        # an angle there, so closing further is just racing toward a
        # collision, not a tactical gain. Opening (negative distance_delta)
        # still gets its normal (negative) value -- only the positive,
        # closing side is capped.
        dist_reward = (
            np.clip(distance_delta / 80.0, -0.5, 0.5)
            * self.reward_weights["distance_reward"]
        )
        if is_mutual_headon and current_dist < self.HEAD_ON_CAP_FT:
            dist_reward = min(dist_reward, 0.0)
        if self.engagement_rules == "v2" and current_dist < self.CLOSING_REWARD_MIN_FT:
            dist_reward = min(dist_reward, 0.0)

        # Advantage-gating (Exp 12, replaces 11.11's binary disengage
        # gate): distance_reward used to pay the same +-0.5 cap regardless
        # of angle, so closing on a bad angle was rewarded identically to
        # closing on a good one -- a repro showed the agent rushing a
        # DEFENSIVE start straight into a bad-angle merge on exactly this
        # incentive, getting WEZ-locked in ~150 steps. Scale dist_reward
        # (both directions) by how disadvantaged the agent currently is;
        # quadratic so it bites hardest at a mediocre "half-improved"
        # angle, not just the extremes; skipped entirely once angle is
        # neutral-or-better so OFFENSIVE's press-the-advantage pressure is
        # untouched; energy only matters while angle is still bad, and is
        # averaged (not min'd) with angle so a strong energy edge can
        # offset a still-recovering angle instead of one bad factor
        # zeroing everything.
        if offensive_score < 1.0 and current_dist < self.HEAD_ON_CAP_FT:
            angle_frac = np.clip(offensive_score, 0.0, 1.0)
            energy_frac = np.clip(1.0 + norm_delta_energy / self.ENERGY_ADVANTAGE_K, 0.0, 1.0)
            advantage_frac = (angle_frac + energy_frac) / 2.0
            dist_reward *= advantage_frac ** 2

        step_reward += dist_reward
        self.reward_components[agent_id]["distance_reward"] = dist_reward

        g["opp_ata_rad"], g["is_mutual_headon"] = opp_ata_rad, is_mutual_headon
        return step_reward

    def _wez_danger_reward(self, agent_id, g, current_dist, step_reward):
        """WEZ reward, danger penalty and the kill counter against the given opponent (unchanged)."""
        ata_rad, opp_ata_rad, in_rng = g["ata_rad"], g["opp_ata_rad"], g["in_rng"]
        if self.engagement_rules == "v2":
            ata_deg_w = ata_rad * 180.0 / np.pi
            opp_ata_deg_w = opp_ata_rad * 180.0 / np.pi
            danger_p = 0.0
            wez_reward = 0.0
            if in_rng:
                # kill_rule "area": area_own / area_opp are the presented area fractions (1.0 under "steps")
                danger_p = self.v2_danger(opp_ata_deg_w) * self.reward_weights.get("danger_penalty", 0.0) * g["area_own"]
                wez_reward = self.v2_wez_reward(ata_deg_w, opp_ata_deg_w, self.opp_lock_deg, self.opp_ramp_end_deg) \
                    * self.reward_weights["wez_reward"] * g["area_opp"]
            step_reward += danger_p + wez_reward
            self.reward_components[agent_id]["danger_penalty"] = danger_p
            # Kill cone: in range, nose within 3 deg, and the opponent is not holding us
            # inside OPP_LOCK_DEG (then our WEZ does not count at all).
            if in_rng and ata_deg_w < self.KILL_CONE_DEG and opp_ata_deg_w >= self.opp_lock_deg:
                self.tracking_time[agent_id] += g["area_opp"]
            else:
                self.tracking_time[agent_id] = max(0, self.tracking_time[agent_id] - 1)
            self.reward_components[agent_id]["wez_reward"] = wez_reward
        else:
            in_opp_wez = current_dist < 3000.0 and opp_ata_rad < (15.0 * np.pi / 180.0)

            in_wez = current_dist < 3000.0 and ata_rad < (15.0 * np.pi / 180.0)

            # Savunma (Danger Zone) Cezası -- scaled by Fine Aim multiplier.
            danger_p = 0.0
            if in_opp_wez:
                opp_ata_deg = opp_ata_rad * 180.0 / np.pi
                danger_quality = np.clip(1.0 - opp_ata_deg / 15.0, 0.0, 1.0)
                danger_mult = 1.0 + (self.FINE_AIM_MAX_MULT - 1.0) * danger_quality
                danger_p = -2.0 * danger_mult * self.reward_weights.get("danger_penalty", 0.0)
                step_reward += danger_p
            self.reward_components[agent_id]["danger_penalty"] = danger_p

            wez_reward = 0.0
            # Sadece hedef biz değilsek ödül kazanılabilir (Face shot engelleme)
            if in_wez and not in_opp_wez:
                # Fine Aim multiplier (see FINE_AIM_MAX_MULT).
                ata_deg = ata_rad * 180.0 / np.pi
                aim_quality = np.clip(1.0 - ata_deg / 15.0, 0.0, 1.0)
                fine_aim_mult = 1.0 + (self.FINE_AIM_MAX_MULT - 1.0) * aim_quality
                wez_reward = 2.0 * fine_aim_mult * self.reward_weights["wez_reward"]
                step_reward += wez_reward
                self.tracking_time[agent_id] += 1
            else:
                self.tracking_time[agent_id] = max(0, self.tracking_time[agent_id] - 1)
            self.reward_components[agent_id]["wez_reward"] = wez_reward

        return step_reward

    def _proximity_penalty(self, agent_id, g, current_dist, closure_fps):
        """proximity_penalty against the given opponent (unchanged): -10 x max(proximity band (200-500 ft by default),
        early warning) x weight."""
        opp_ata_rad, is_mutual_headon = g["opp_ata_rad"], g["is_mutual_headon"]
        los_vector, v1_vector, v2_vector = g["los_vector"], g["v1_vector"], g["v2_vector"]
        # Proximity/collision risk (Exp 11.9): one knob, two triggers blended
        # by severity (whichever is worse wins) --
        #  - close_severity: raw closeness backstop, unchanged from before
        #    (200-500ft, any aspect that isn't clearly behind the opponent; every aspect
        #    with proximity_all_aspects, Exp 20).
        #  - ttc_severity: early warning for a fast mutual head-on closure
        #    (time-to-collision < TTC_ONSET_S), so a "chicken game" merge
        #    starts costing well before the old 500ft gate, not just in the
        #    last fraction of a second before impact.
        close_severity = self.proximity_close_severity(current_dist, opp_ata_rad, self.proximity_all_aspects,
                                                       self.proximity_inner_ft, self.proximity_outer_ft)

        ttc_severity = 0.0
        if self.collision_risk == "cpa":
            ttc_severity = self.cpa_severity(los_vector, v2_vector - v1_vector, self.cpa_full_ft, self.cpa_zero_ft)
        elif is_mutual_headon and closure_fps > 0:
            ttc = current_dist / closure_fps
            if ttc < self.TTC_ONSET_S:
                ttc_severity = ((self.TTC_ONSET_S - ttc) / self.TTC_ONSET_S) ** 2

        prox_p = (
            -10.0
            * max(close_severity, ttc_severity)
            * self.reward_weights.get("proximity_penalty", 0.0)
        )
        return prox_p

    HAN_RANGE_FT = (100.0 / 0.3048, 1000.0 / 0.3048)
    HAN_BLOOD_S = 1.0
    HAN_STALL_ALPHA_DEG = 45.0

    def _han_kill_check(self, current_dist, terminations, rewards):
        """han_rules: accumulate damage on both sides (steps in the zone, never decays) and end on a kill."""
        if self.han_strict and self._opponent_down():
            return  # authors' order: crash / stall before shooting
        self._fill_opponent_geometry()
        in_rng = self.HAN_RANGE_FT[0] < current_dist < self.HAN_RANGE_FT[1]
        lim = np.radians(self.han_ata_deg)
        self._han_dealt += int(in_rng and self._step_cache["agent_1"]["ata_n_rad"] < lim)
        self._han_taken += int(in_rng and self.symmetric_wez and self._step_cache["agent_2"]["ata_n_rad"] < lim)
        need = int(round(self.HAN_BLOOD_S * self.sim_rate_hz / self.substeps))
        we, they = self._han_dealt >= need, self._han_taken >= need
        if we and they:  # both shot down in the same step: a tie, as both fail
            terminations["agent_1"] = True
            self.reward_components["agent_1"]["mutual_kill"] = 1.0
        elif we:
            vic = 100.0 * self.reward_weights["victory_reward"]
            rewards["agent_1"] += vic
            self.reward_components["agent_1"]["victory_reward"] = vic
            terminations["agent_1"] = True
        elif they:
            defeat = -100.0 * self.reward_weights["defeat_penalty"]
            rewards["agent_1"] += defeat
            self.reward_components["agent_1"]["defeat_penalty"] = defeat
            terminations["agent_1"] = True

    def _opponent_down(self):
        f2 = self.fdms["agent_2"]
        return f2["position/h-sl-ft"] < self.crash_alt_ft or (
            self.han_strict and f2["aero/alpha-deg"] > self.HAN_STALL_ALPHA_DEG)

    def _collision_check(self, rel, dist):
        """Collision this step (see collision_radius_ft); keeps the relative position for the next step."""
        prev = getattr(self, "_prev_rel_ft", None) if self.prev_dist > 0 else None
        self._prev_rel_ft = rel
        if self.collision_radius_ft is None:
            return dist < 200.0
        if prev is None:
            return dist < self.collision_radius_ft
        step = rel - prev
        t = np.clip(-np.dot(prev, step) / max(np.dot(step, step), 1e-9), 0.0, 1.0)
        return float(np.linalg.norm(prev + step * t)) < self.collision_radius_ft

    def _calculate_rewards_and_dones(self, actions):
        rewards = {agent: 0.0 for agent in self.possible_agents}
        terminations = {agent: False for agent in self.possible_agents}
        truncations = {agent: False for agent in self.possible_agents}

        for agent in self.possible_agents:
            for key in self.reward_components[agent]:
                self.reward_components[agent][key] = 0.0

        # Ortak mesafeyi döngüden önce bir kez hesapla
        fdm0 = self.fdms["agent_1"]
        fdm1 = self.fdms["agent_2"]
        p1 = np.array(
            [
                fdm0["position/ecef-x-ft"],
                fdm0["position/ecef-y-ft"],
                fdm0["position/ecef-z-ft"],
            ]
        )
        p2 = np.array(
            [
                fdm1["position/ecef-x-ft"],
                fdm1["position/ecef-y-ft"],
                fdm1["position/ecef-z-ft"],
            ]
        )
        current_dist = np.linalg.norm(p1 - p2)
        self._collided = self._collision_check(p1 - p2, current_dist)

        # Yaklaşma ödülü (Pozitif ise yaklaşıyorlar)
        distance_delta = self.prev_dist - current_dist if self.prev_dist > 0 else 0.0
        self.prev_dist = current_dist

        # Closure rate (ft/s), for the TTC-based term folded into proximity_penalty
        # below. Reuses distance_delta rather than re-deriving from velocity
        # vectors -- same quantity, no extra JSBSim reads.
        dt = self.substeps / self.sim_rate_hz
        closure_fps = distance_delta / dt if dt > 0 else 0.0

        for agent_id in self.possible_agents:
            if agent_id not in self.agents:
                continue

            fdm = self.fdms[agent_id]
            opponent_id = next(uid for uid in self.fdms.keys() if uid != agent_id)
            g = self._pair_geometry(agent_id, opponent_id, current_dist)
            current_alt = g["current_alt"]
            self._record_eval_metrics(agent_id, opponent_id, g, current_dist)

            self._step_cache[agent_id] = {
                "ata_rad": g["ata_vel"],
                "aa_rad": g["aa_vel"],
                "ata_n_rad": g["ata_n"],
                "opp_ata_n_rad": g["opp_ata_n"],
                "dist_ft": current_dist,
                "area_own": g["area_own"],  # kill_rule "area": what the opponent's counter adds per step
            }

            step_reward = self._shaping_reward(agent_id, g, actions, current_dist, distance_delta)
            step_reward = self._wez_danger_reward(agent_id, g, current_dist, step_reward)

            crash_p = 0.0
            vic_reward = 0.0
            out_of_bounds_p = 0.0
            col_p = 0.0
            prox_p = 0.0
            low_alt_p = 0.0

            if current_alt >= 1000.0 and current_alt < 3000.0:
                # Linear, not quadratic (Exp 11.10): the quadratic shape was too
                # weak through the top half of this zone (e.g. only -0.06 at
                # 2500ft) and only bit hard in the last few hundred feet --
                # "too late" by the time it mattered. Same 3000ft onset and -1.0
                # cap at the 1000ft floor, but escalates linearly from the start.
                low_alt_p = -1.0 * ((3000.0 - current_alt) / 2000.0) * self.reward_weights.get("low_altitude_penalty", 0.0)
                step_reward += low_alt_p
            self.reward_components[agent_id]["low_altitude_penalty"] = low_alt_p

            stalled = self.han_strict and fdm["aero/alpha-deg"] > self.HAN_STALL_ALPHA_DEG
            if (current_alt < self.crash_alt_ft or stalled) and not (self.han_strict and self._collided):
                crash_p = -100.0 * self.reward_weights["crash_penalty"]
                step_reward += crash_p
                terminations[agent_id] = True

            elif self._collided:
                col_p = -100.0 * self.reward_weights.get("collision_penalty", 0.0)
                step_reward += col_p
                terminations[agent_id] = True

            elif current_dist > 150000.0 and not self.han_strict:
                out_of_bounds_p = -50.0 * self.reward_weights["out_of_bounds_penalty"]
                step_reward += out_of_bounds_p
                terminations[agent_id] = True

            elif not self.han_rules and self.tracking_time[agent_id] >= self.tracking_steps_to_win:
                vic_reward = 100.0 * self.reward_weights["victory_reward"]
                step_reward += vic_reward
                terminations[agent_id] = True
                # The defeat side only exists when the opponent is an RL agent; in dummy
                # mode agent_2 is a simulated body, not in possible_agents, so skip it.
                if opponent_id in self.possible_agents:
                    terminations[opponent_id] = True
                    rewards[opponent_id] -= (
                        100.0 * self.reward_weights["defeat_penalty"]
                    )
                    self.reward_components[opponent_id]["defeat_penalty"] = (
                        -100.0 * self.reward_weights["defeat_penalty"]
                    )

            self.reward_components[agent_id]["crash_penalty"] = crash_p
            self.reward_components[agent_id]["out_of_bounds_penalty"] = out_of_bounds_p
            self.reward_components[agent_id]["victory_reward"] = vic_reward
            
            prox_p = self._proximity_penalty(agent_id, g, current_dist, closure_fps)
            step_reward += prox_p
            self.reward_components[agent_id]["collision_penalty"] = col_p
            self.reward_components[agent_id]["proximity_penalty"] = prox_p

            if fdm.get_sim_time() > self._time_limit_s:
                truncations[agent_id] = True
                # Exp 24.1: a fixed penalty when the episode runs out of time (not when it ends in this step anyway)
                if not terminations[agent_id]:
                    trunc_p = -100.0 * self.reward_weights.get("truncation_penalty", 0.0)
                    step_reward += trunc_p
                    self.reward_components[agent_id]["truncation_penalty"] = trunc_p

            rewards[agent_id] += step_reward

        # Symmetric WEZ (league): the frozen opponent can also score a kill. Its
        # geometry cache is from drive time (pre-integration), so recompute it at
        # the post-step state -- mirroring how the learner's WEZ is evaluated
        # post-step above -- then apply the same 15-step-hold victory rule from
        # agent_2's side. Placed after the main loop so a same-step mutual WEZ
        # resolves as the learner's victory (offense wins ties: agent_1's
        # terminations["agent_1"] is already set), and before the opponent-crash
        # cleanup so a real defeat takes precedence over a neutral opp crash.
        # The Han and AML bots (eval-only) score kills by the same rule; the other scripted bots never do.
        han = getattr(self, "_han_bot", None) is not None or getattr(self, "_aml_bot", None) is not None
        if self.han_rules and "agent_1" in self.agents and not terminations["agent_1"]:
            self._han_kill_check(current_dist, terminations, rewards)
        elif ((self.symmetric_wez and (self.league or han))
              or (self.bot_wez and (self.dummy_opponent or self._is_mixed_league_scripted))) and "agent_1" in self.agents:
            # Evaluation with the opponent lock off (opp_lock_deg <= the kill cone): both sides can complete their hold
            # in the same step (head-on, noses on each other), which the lock makes impossible (our cone needs the
            # opponent's nose more than the lock away, its cone needs ours). That step is a tie, as in han_rules, not
            # our victory. With the training lock (45 deg) `mutual_possible` is False and nothing here changes.
            mutual_possible = self.engagement_rules == "v2" and self.opp_lock_deg <= self.KILL_CONE_DEG
            won_now = mutual_possible and self.reward_components["agent_1"].get("victory_reward", 0.0) > 0
            if (not terminations["agent_1"] and not truncations["agent_1"]) or won_now:
                self._fill_opponent_geometry()
                if self.engagement_rules == "v2":
                    # the opponent's kill cone, unless we hold it inside OPP_LOCK_DEG
                    cache2 = self._step_cache["agent_2"]
                    opp_in_wez = (
                        self.WEZ_MIN_FT <= current_dist < self.WEZ_MAX_FT
                        and np.degrees(cache2["ata_n_rad"]) < self.KILL_CONE_DEG
                        and np.degrees(cache2["opp_ata_n_rad"]) >= self.opp_lock_deg
                    )
                else:
                    opp_ata = self._step_cache["agent_2"]["ata_rad"]
                    opp_in_wez = current_dist < 3000.0 and opp_ata < (15.0 * np.pi / 180.0)
                    # v1 face-shot rule for the Han bot as for our own counter (no credit while we hold it in
                    # our WEZ too); league opponents keep the one-sided counter (training unchanged). v2's
                    # opp_lock_deg condition above is already symmetric.
                    if han and current_dist < 3000.0 and self._step_cache["agent_1"]["ata_rad"] < np.radians(15.0):
                        opp_in_wez = False
                if opp_in_wez:
                    # kill_rule "area": our presented area along the opponent's line of sight (1.0 under "steps")
                    self._opp_tracking_time += self._step_cache["agent_1"].get("area_own", 1.0)
                else:
                    self._opp_tracking_time = max(0, self._opp_tracking_time - 1)
                if self._opp_tracking_time >= self.tracking_steps_to_win:
                    if won_now:  # both completed the hold in this step: take our victory back, mark the tie
                        rewards["agent_1"] -= self.reward_components["agent_1"]["victory_reward"]
                        self.reward_components["agent_1"]["victory_reward"] = 0.0
                        self.reward_components["agent_1"]["mutual_kill"] = 1.0
                    else:
                        defeat_p = -100.0 * self.reward_weights["defeat_penalty"]
                        rewards["agent_1"] += defeat_p
                        self.reward_components["agent_1"]["defeat_penalty"] = defeat_p
                        terminations["agent_1"] = True

        # League: end the episode if the frozen opponent flew into the ground.
        # Neutral for the learner (no victory/defeat reward -- rewarding the
        # opponent's crash would just teach the learner to stall and wait), but
        # flagged via reward_components so the metrics callback classifies it as
        # opponent_crash rather than a plain 180 s truncation.
        if (self.league or self.dummy_opponent) and "agent_1" in self.agents:
            if self._opponent_down():
                # han_strict: also when we went down in the same step (crash + opponent crash = mutual_crash, a tie);
                # not after a collision (that is already both down)
                if self.han_strict and terminations["agent_1"] and not self._collided and \
                        self.reward_components["agent_1"].get("crash_penalty", 0.0) < 0:
                    self.reward_components["agent_1"]["opponent_crash"] = 1.0
                    self._opponent_crashed = True
                elif not terminations["agent_1"] and not truncations["agent_1"]:
                    terminations["agent_1"] = True
                    self.reward_components["agent_1"]["opponent_crash"] = 1.0
                    self._opponent_crashed = True

        # Read by _get_info (info_mode="episode") to emit the episode summary on
        # an agent's final step -- BaseEnv.step builds infos right after this.
        self._step_done = {
            agent: bool(terminations.get(agent) or truncations.get(agent))
            for agent in self.possible_agents
        }
        return rewards, terminations, truncations
