"""N vs M dogfight (Stage 1.5, TEAM_TRAINING_DESIGN.md): N blue learners against M red aircraft flown by
frozen policies (self-play league + anchors).

Names: blue = agent_1 .. agent_N (the RL agents), red = agent_{N+1} .. agent_{N+M} (simulated bodies, like
agent_2 of the 1v1 league). Every aircraft has a designated target (TargetAssigner below); the
observation puts it in the target slot, the two nearest other living enemies and the two nearest living
friends in the extra slots (observation v3). Rules (engagement_rules v2 only):

- shaping (closing, offensive, energy, WEZ reward, ...) against the designated target, exactly the 1v1 terms;
- danger penalty from the most threatening living enemy, proximity penalty (200-500 ft band, CPA warning)
  from the closest call among all other aircraft, friends included;
- a kill counter per (shooter, enemy) pair for every living enemy: any enemy can be killed;
- crash (< 1000 ft), collision (< 200 ft with any aircraft, both die), out of bounds (nearest enemy > 150000
  ft) and being killed remove an aircraft; a kill does not end the shooter's episode;
- team terms: team_kill_share to the other living blues on every blue kill, team_death_share to them on
  every blue loss, team_win_bonus to the living blues when the red team is gone without a red crash (an
  opponent crash is neutral, as in 1v1);
- the red team (one draw per episode, red_mix): the run's own league snapshots, one of the anchor
  checkpoints (any observation format: v3, v2 or the pre-v2 legacy ones), or the scripted bots (each red its
  own SCRIPTED_BEHAVIORS behavior, reacting to its nearest living blue);
- the episode ends when a team is gone (living blues terminated) or after episode_time_s (truncated).

Exp 25 additions (all off by default, so Exp 22 behaves as before):
- kill_rule "area": every (shooter, enemy) counter adds the enemy's presented-area fraction, the WEZ reward is
  scaled by the target's, each enemy's danger term by our own area towards it; with the opponent lock at or below
  the kill cone a red completing its kill in the step a blue kills it is a tie for that pair (mutual_kill, no
  victory / defeat reward), as in 1v1;
- collision_radius_ft (a number): the swept closest-approach test of the 1v1 env for every pair of aircraft;
- time_penalty_ratio: the per-step time penalty x (living blues / living reds); truncation_penalty on a timeout;
- ic_mix {formation, pairs, energy}: team formations (the ic_mode layouts), mixed pairings (each blue paired
  with a random red, every pair in its own 1v1 geometry, the pairs overlaid) or a formation start with an
  altitude / speed advantage for one team; ic_noise (alt_frac, vc_frac, yaw_deg) per aircraft in every mode;
- bots: the red aircraft draw from scripted_behaviors / scripted_weights (the pursuit bots fly their own AMLB
  flight layer against their nearest living blue).

Exp 28 combat and reward settings (all off by default):
- shared_damage: one damage total per aircraft instead of a separate counter per (shooter, enemy): every enemy
  holding it in its kill cone adds to it (_kill_ctr keeps each shooter's part, their sum is the damage), it decays
  by 1 only in a step without any hit (the parts shrink in proportion), and the aircraft is destroyed when the
  total reaches the kill threshold. The victory reward of a blue kill is split by those parts; a contributing blue
  whose part is below team_kill_share is topped up to it, the other living blues get team_kill_share as before. A
  blue destroyed by reds it helped to shoot down in that same step (and by no other red) is a tie: its part is
  taken back, no defeat penalty. With one shooter it is the per-pair rule;
- offtarget_wez: this weight x the best WEZ reward among the enemies that are not the designated target;
- danger_others: the danger penalty is the worst enemy's + this weight x the others';
- proximity_others: the proximity penalty is the closest call's + this weight x the other aircraft's (friends
  included).

Exp 29 settings (all off by default; TEAM_CHANGES_EXP28.md, section 9):
- outnumbered_time_free: no time penalty while the blues are outnumbered (living blues / living reds < 1);
- outnumbered_kill_slope / outnumbered_kill_max: a blue kill while outnumbered is worth victory x min(max, 1 + slope x
  (living reds / living blues - 1)) (0.5 / 2.0: 2v3 x1.25, 1v2 x1.5, 1v3 x2);
- outnumbering_loss_scale: the team death share x (living blues / living reds) while the blues outnumber the reds;
- reward_breakdown: telemetry only, the danger and proximity penalties also split into danger_worst / danger_others and
  proximity_enemy / proximity_friend;
- switch_prob / switch_bot_s / switch_other_s: the 1v1 switching (Exp 24.4) for the whole red team: in that share of the
  episodes the red team is redrawn at random times (segments of switch_bot_s seconds when every red flies one of the six
  old scripted bots, switch_other_s otherwise), never the one flying now;
- the league is drawn with the pool weights of the PFSP gate when the run has one (pool_weights_path), uniformly otherwise.

compat_1v1=True (N = M = 1 only) keeps the 1v1 env's reset, initial conditions and opponent driving (same
random draws), so the reward code of this class can be compared step by step with SelfPlayDogfightEnv
(test_team_env_matches_1v1). The team reward code is used in both modes.
"""

import copy
import glob
import os
from collections import deque

import numpy as np

from tasks.dogfight_sf_scratch import pool_weights
from tasks.dogfight_sf_scratch.base_env import BaseEnv
from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv, _load_opponent_policy
from tasks.dogfight_sf_scratch.pursuit_bot import make_pursuit_bot
from tasks.dogfight_sf_scratch.observation import (ObservationBuilder, geometry, make_legacy_builder, obs_dim, read_state,
                                                   relative_ned, team_input_columns)
from tasks.dogfight_sf_scratch.noise_config import sample_team_plan, team_plan_from_override
from tasks.dogfight_sf_scratch.sensors import ControlNoiseModel, TeamSensorModel

FT_PER_DEG = 20925000.0 * np.pi / 180.0
_TEAM_START_CACHE = {}  # path -> 1v1 policy with zeroed team inputs (all anchors fit: small nets)


def team_start_policy(policy, lags):
    """A 1v1-trained policy as it enters a team setup: a copy with the first-layer weights of the extra
    enemy / friend inputs zeroed (never trained in 1v1, still at their random init, but non-zero inputs in
    team fights), so it flies as in 1v1. The learner starts from the same zeroing (model.py); a pre-v2
    legacy policy has no such inputs and is returned as is."""
    if getattr(policy, "legacy", False):
        return policy
    width = policy.arch["obs_dim"]
    version = next((v for v in ("v3", "v2") if obs_dim(lags, v) == width), None)
    if version is None:
        raise ValueError(f"no observation format with {width} inputs")
    zeroed = copy.deepcopy(policy)
    zeroed.zero_input_columns(team_input_columns(lags, version))
    return zeroed


def load_team_anchor(path, lags):
    """team_start_policy of an anchor checkpoint, process-cached (the 1v1 cache is left untouched)."""
    if path not in _TEAM_START_CACHE:
        _TEAM_START_CACHE[path] = team_start_policy(_load_opponent_policy(path), lags)
    return _TEAM_START_CACHE[path]


def formation_slots(n, formation, wing_ft):
    """(forward, right) offsets in ft of each slot from the leader: 'vic' (leader ahead, wingmen alternately
    left / right and back) or 'abreast' (line abreast)."""
    if formation == "abreast":
        return [(0.0, (i - (n - 1) / 2.0) * wing_ft) for i in range(n)]
    slots = [(0.0, 0.0)]
    for i in range(1, n):
        k = (i + 1) // 2
        slots.append((-0.7 * wing_ft * k, (-1.0 if i % 2 else 1.0) * wing_ft * k))
    return slots


def split_flights(n):
    """A team of n split into flights of 2-4 (one flight up to 4 aircraft), as few flights as possible, a random
    valid split: 5 -> 3+2, 6 -> 4+2 / 3+3, 9 -> 4+3+2 / 3+3+3, 10 -> 4+4+2 / 4+3+3."""
    if n <= 4:
        return [n]
    k = int(np.ceil(n / 4.0))
    splits = []

    def rec(left, parts, last):
        if len(parts) == k:
            if left == 0:
                splits.append(parts)
            return
        for p in range(min(4, last, left), 1, -1):
            rec(left - p, parts + [p], p)
    rec(n, [], 4)
    return list(splits[np.random.randint(len(splits))])


def flight_slots(n):
    """(forward, right) offsets in ft of a flight of n in combat spread (approximate modern NATO / USAF spacing), and
    its name: every element of two flies line abreast 9000-18000 ft apart (1.5-3 nm). 2 = combat spread; 3 = line
    abreast; 4 = wall (four abreast) or box / offset box (two combat-spread elements, the second 15000-30000 ft in
    trail, offset half a spread in the offset box). Offsets are centred on the flight."""
    s = np.random.uniform(9000.0, 18000.0)
    if n == 1:
        name, slots = "single", [(0.0, 0.0)]
    elif n == 2:
        name, slots = "combat spread", [(0.0, 0.0), (0.0, s)]
    elif n == 3:
        name, slots = "line abreast", [(0.0, 0.0), (0.0, s), (0.0, 2.0 * s)]
    else:
        name = str(np.random.choice(("wall", "box", "offset box")))
        if name == "wall":
            slots = [(0.0, i * s) for i in range(4)]
        else:
            t = np.random.uniform(15000.0, 30000.0)
            off = s / 2.0 if name == "offset box" else 0.0
            slots = [(0.0, 0.0), (0.0, s), (-t, off), (-t, s + off)]
    c = np.mean(np.array(slots), axis=0)
    return name, [(f - c[0], r - c[1]) for f, r in slots]


def tactical_slots(n, gap_ft=(30000.0, 60000.0), stagger_ft=60000.0):
    """A team of n in combat formation: split into flights (split_flights), each in a flight_slots formation, the
    flights `gap_ft` apart (centre to centre; default 5-10 nm) abreast, in trail or staggered (abreast, each flight
    0-stagger_ft further back, so some flights trail others). Returns the (forward, right) offset of every aircraft
    (centred on the team), its flight index, the flights' formation names and the package layout."""
    sizes = split_flights(n)
    package = str(np.random.choice(("abreast", "trail", "staggered")))
    gap = np.random.uniform(*gap_ft)
    slots, flight_of, names = [], [], []
    for k, size in enumerate(sizes):
        name, fs = flight_slots(size)
        names.append(name)
        centre = (k - (len(sizes) - 1) / 2.0) * gap
        back = np.random.uniform(0.0, stagger_ft) if package == "staggered" and len(sizes) > 1 else 0.0
        for f, r in fs:
            slots.append((f - centre, r) if package == "trail" else (f - back, r + centre))
            flight_of.append(k)
    c = np.mean(np.array(slots), axis=0)
    return [(f - c[0], r - c[1]) for f, r in slots], flight_of, names, package


class TeamDogfightEnv(SelfPlayDogfightEnv):
    RED_KINDS = ("league", "anchors", "bots")
    IC_KINDS = ("formation", "pairs", "energy", "pincer")
    # start geometry of the 1v1 Exp 24.9 (ic_geometry / ic_mixed_weights there), used by every team start. Shares of
    # IC_MIXED_MODES (random, offensive, neutral, defensive); the opponent is turned by U(-+ angle) off our twelve /
    # six o'clock. Each aircraft's heading error is ic_noise's yaw_deg.
    TEAM_MIXED_WEIGHTS = (0.35, 0.15, 0.25, 0.25)
    TAIL_DIST_FT = (7000.0, 20000.0)  # offensive / defensive: pairs and formations
    PAIR_RANDOM_DIST_FT = (5000.0, 30000.0)
    PAIR_NEUTRAL_DIST_FT = (10000.0, 20000.0)  # pairs only; formation neutral: neutral_sep_ft
    POSITION_ANGLE_DEG = 30.0
    # formations stay formations: the ic_noise ranges move a whole team (altitude, speed, heading), its aircraft differ
    # by this much in altitude and speed and by 3 deg in heading
    FORMATION_SPREAD = 0.03
    # pincer starts (Exp 28): 2 or 3 enemies, each 7000-20000 ft from the aircraft in the middle and within this angle of
    # its tail (behind it, or at most a little ahead of its wing line), nose on it. Angles between attackers are
    # measured around the tail: 2 attackers 50-180 deg apart; 3 spread, every two >= 50 deg apart; 3 as 2 + 1, the two
    # <= 20 deg apart (flying together), the one >= 70 deg from their middle.
    PINCER_MAX_TAIL_DEG = 110.0
    PINCER_SPLIT_DEG, PINCER_PAIR_DEG, PINCER_SINGLE_DEG = 50.0, 20.0, 70.0
    MIN_START_SEP_FT = 1500.0  # at 3 a side; x sqrt(size factor) for larger teams (_min_sep_ft)
    MAX_SIDE = 10  # aircraft per side
    START_ENEMY_MARGIN_FT = 10000.0  # formation starts: every aircraft's nearest enemy within out_of_bounds_ft - this

    def __init__(self, n_blue=2, n_red=2, red_pool_dir="", red_anchor_paths=(), red_mix=None,
                 team_kill_share=50.0, team_death_share=-50.0, team_win_bonus=100.0, episode_time_s=450.0,
                 retarget_s=(10.0, 20.0), target_mix=(0.5, 0.25, 0.25), compat_1v1=False, time_penalty_ratio=False,
                 ic_mix=None, ic_noise=None, energy_advantage=None, red_deterministic=False,
                 red_team_anchor_paths=(), red_single_anchor_paths=(), red_history=(), shared_damage=False,
                 offtarget_wez=0.0, danger_others=0.0, proximity_others=0.0, outnumbered_time_free=False,
                 outnumbered_kill_slope=0.0, outnumbered_kill_max=1.0, outnumbering_loss_scale=False,
                 reward_breakdown=False, switch_prob=0.0, switch_bot_s=(5.0, 20.0), switch_other_s=(30.0, 80.0),
                 **kwargs):
        if kwargs.get("engagement_rules", "v1") != "v2":
            raise ValueError("TeamDogfightEnv needs engagement_rules v2")
        if kwargs.get("dummy_opponent"):
            raise ValueError("TeamDogfightEnv: red aircraft are flown by policies, no dummy_opponent")
        if compat_1v1 and (n_blue, n_red) != (1, 1):
            raise ValueError("compat_1v1 needs n_blue = n_red = 1")
        if not (red_pool_dir or red_anchor_paths or red_team_anchor_paths or red_single_anchor_paths
                or (red_mix or {}).get("bots")):
            raise ValueError("TeamDogfightEnv needs red_pool_dir, red_anchor_paths and / or bots in red_mix")
        self.n_blue, self.n_red = int(n_blue), int(n_red)
        if not (1 <= self.n_blue <= self.MAX_SIDE and 1 <= self.n_red <= self.MAX_SIDE):
            raise ValueError(f"TeamDogfightEnv: 1-{self.MAX_SIDE} aircraft per side, got {n_blue}v{n_red}")
        self.compat_1v1 = bool(compat_1v1)
        self.red_anchor_paths = tuple(red_anchor_paths)
        # Exp 28: team-trained anchors fly as they are (every size); 1v1 anchors only when there is a single red,
        # since with their team inputs zeroed two of them cannot see (or avoid) each other
        self.red_team_anchor_paths = tuple(red_team_anchor_paths)
        self.red_single_anchor_paths = tuple(red_single_anchor_paths)
        if set(self.red_team_anchor_paths) & set(self.red_anchor_paths + self.red_single_anchor_paths):
            raise ValueError("a red anchor is either team-trained or 1v1, not both")
        self.red_history_pools = self._history_pools(red_history, red_pool_dir)
        # share of the red teams per kind; a kind without opponents (empty pool, no anchors) falls back to
        # the next available one in RED_KINDS order
        mix = dict(red_mix or {"league": 0.6, "anchors": 0.4, "bots": 0.0})
        if set(mix) - set(self.RED_KINDS) or any(v < 0 for v in mix.values()) or sum(mix.values()) <= 0:
            raise ValueError(f"red_mix: weights >= 0 over {self.RED_KINDS}, got {mix}")
        self.red_mix = np.array([mix.get(k, 0.0) for k in self.RED_KINDS], dtype=float) / sum(mix.values())
        self.shared_damage = bool(shared_damage)
        self.offtarget_wez = float(offtarget_wez)
        self.danger_others = float(danger_others)
        self.proximity_others = float(proximity_others)
        self.outnumbered_time_free = bool(outnumbered_time_free)
        self.outnumbered_kill_slope, self.outnumbered_kill_max = float(outnumbered_kill_slope), float(outnumbered_kill_max)
        if self.outnumbered_kill_slope < 0 or self.outnumbered_kill_max < 1:
            raise ValueError("outnumbered_kill_slope >= 0 and outnumbered_kill_max >= 1")
        self.outnumbering_loss_scale = bool(outnumbering_loss_scale)
        self.reward_breakdown = bool(reward_breakdown)
        self.team_switch_prob = float(switch_prob)
        self.team_switch_bot_s, self.team_switch_other_s = tuple(map(float, switch_bot_s)), tuple(map(float, switch_other_s))
        if not 0.0 <= self.team_switch_prob <= 1.0:
            raise ValueError("switch_prob must be in [0, 1]")
        for lo_hi in (self.team_switch_bot_s, self.team_switch_other_s):
            if len(lo_hi) != 2 or not 0.0 < lo_hi[0] <= lo_hi[1]:
                raise ValueError("switch_bot_s / switch_other_s must be [lo, hi] with 0 < lo <= hi (seconds)")
        self._red_switch_t = None
        self.team_kill_share = float(team_kill_share)
        self.team_death_share = float(team_death_share)
        self.team_win_bonus = float(team_win_bonus)
        self.episode_time_s = float(episode_time_s)
        self.retarget_s = tuple(retarget_s)
        self.target_mix = tuple(target_mix)
        self.time_penalty_ratio = bool(time_penalty_ratio)
        self.red_deterministic = bool(red_deterministic)  # eval_team.py: red policies act deterministically
        self.neutral_sep_ft = (10000.0, 40000.0)  # head-on formation start: distance between the team centres (ft)
        self.formation_wing_ft = (1500.0, 6000.0)  # formation starts: spacing between wingmen at 3 a side (ft)
        # "simple" (Exp 22 / 25: one vic or line abreast per team) or "tactical" (flights of 2-4 in combat formations,
        # tactical_slots); self.flights then holds each aircraft's flight label
        self.formation_style = "simple"
        self.flights = {}
        self.flight_gap_ft = (30000.0, 60000.0)  # tactical starts: flight centre to centre
        self.flight_stagger_ft = 60000.0  # tactical "staggered" package: each flight up to this far back
        self.out_of_bounds_ft = 150000.0  # an aircraft whose nearest enemy is farther is out of the fight
        # Exp 26 commander: {blue: red} targets set from outside; a blue whose commanded target is not a living
        # enemy falls back to its nearest living enemy. None = the rule-based assigner for the blues too.
        self.commander_targets = None
        # start kinds (Exp 25): None = the ic_mode formations only (Exp 22)
        mix = dict(ic_mix or {"formation": 1.0})
        if set(mix) - set(self.IC_KINDS) or any(v < 0 for v in mix.values()) or sum(mix.values()) <= 0:
            raise ValueError(f"ic_mix: weights >= 0 over {self.IC_KINDS}, got {mix}")
        self.ic_mix = np.array([mix.get(k, 0.0) for k in self.IC_KINDS], dtype=float) / sum(mix.values())
        # per-aircraft start noise: altitude and speed x U(1 -+ frac), heading + U(-+ deg); None = Exp 22's draws
        self.ic_noise = None if ic_noise is None else {"alt_frac": 0.25, "vc_frac": 0.25, "yaw_deg": 15.0, **ic_noise}
        self.energy_advantage = {"alt_ft": (4000.0, 8000.0), "vc_frac": (0.15, 0.30), **(energy_advantage or {})}
        kwargs.setdefault("symmetric_wez", True)
        # the parent's league machinery (pool listing; in compat mode also the opponent's sampling and
        # driving) needs league_pool_dir set even when only anchors are used
        super().__init__(league_pool_dir=red_pool_dir or "_anchors_only_", **kwargs)
        if not red_pool_dir:
            self.league_pool_dir = ""
        self.blue = [f"agent_{i + 1}" for i in range(self.n_blue)]
        self.red = [f"agent_{self.n_blue + i + 1}" for i in range(self.n_red)]
        self.team = {**{a: "blue" for a in self.blue}, **{a: "red" for a in self.red}}
        box = self.action_spaces["agent_1"]
        obs_space = self.observation_spaces["agent_1"]
        self.possible_agents = list(self.blue)
        self.agents = list(self.blue)
        self.sim_agents = self.blue + self.red
        self.action_spaces = {a: box for a in self.blue}
        self.observation_spaces = {a: obs_space for a in self.blue}
        keys = list(self.reward_components["agent_1"]) + ["team_reward"]
        if reward_breakdown:
            keys += ["danger_worst", "danger_others", "proximity_enemy", "proximity_friend"]
        self.reward_components = {a: dict.fromkeys(keys, 0.0) for a in self.blue}
        self.tracking_time = {a: 0 for a in self.blue}
        self.eval_metrics = {a: self._fresh_eval_metrics() for a in self.sim_agents}
        self._step_cache = {a: self._fresh_cache() for a in self.sim_agents}
        self._prev_action = {a: np.zeros(self.action_dim, dtype=np.float32) for a in self.blue}
        self._prev_offensive_score = {a: None for a in self.blue}
        self._energy_history = {a: deque(maxlen=self.ENERGY_TREND_WINDOW_STEPS) for a in self.blue}
        self._offensive_score_history = {a: deque(maxlen=self.ENERGY_TREND_WINDOW_STEPS) for a in self.blue}
        self._obs_builders = {a: self._default_builder() for a in self.sim_agents}
        self._sensor_models = {a: TeamSensorModel(history=max(self.temporal_stack_lags) + 1) for a in self.sim_agents}
        self._ctrl_models = {a: ControlNoiseModel(self.action_dim) for a in self.sim_agents}
        self._alive = set(self.sim_agents)
        self._targets = {}
        self._retarget_at = {}
        self._kill_ctr = {}
        self._prev_dist = {a: 0.0 for a in self.blue}
        self._remove_next = set()
        self._red_policy = None
        self._red_kind = None
        self._red_bots = {}
        self._prev_pos = {}
        self.team_stats = {}
        # every living aircraft's state at the end of each step (max lag + 1 steps): a new target's observation history
        # is rebuilt from it (_on_target_change), so it is never a copy of the current frame
        self._state_hist = deque(maxlen=max(self.temporal_stack_lags) + 1)

    @staticmethod
    def _fresh_eval_metrics():
        return {"min_dist": float("inf"), "dominance_time": 0, "fine_aim_time": 0, "very_fine_aim_time": 0,
                "first_wez_time": -1.0, "total_wez_time": 0}

    @staticmethod
    def _fresh_cache():
        return {"ata_rad": 0.0, "aa_rad": 0.0, "ata_n_rad": 0.0, "opp_ata_n_rad": 0.0, "dist_ft": 0.0}

    # ------------------------------------------------------------------ reset
    def _get_initial_conditions(self):
        if self.compat_1v1:
            return super()._get_initial_conditions()
        kind = self.IC_KINDS[np.random.choice(len(self.IC_KINDS), p=self.ic_mix)]
        self._active_ic_kind = kind
        ics = self._pincer_ics() if kind == "pincer" else None
        if kind == "pincer" and ics is None:  # 1v1: nobody to make a pincer with
            kind = self._active_ic_kind = "pairs"
        if ics is None:
            ics = self._pair_ics() if kind == "pairs" else self._formation_ics()
        for _ in range(50):  # redraw until every two are apart and every aircraft's nearest enemy is in bounds
            if kind in ("pairs", "pincer") or (self._min_start_gap(ics) >= self._min_sep_ft()
                                   and self._max_nearest_enemy(ics) <= self.out_of_bounds_ft - self.START_ENEMY_MARGIN_FT):
                break
            ics = self._formation_ics()
        if kind == "pairs":
            self._active_ic_mode = "pairs"
        # pairs, pincers and the formation-less "random" layout: every aircraft for itself (a formation draws per team)
        if self.ic_noise is not None and (kind in ("pairs", "pincer") or self._active_ic_mode == "random"):
            n = self.ic_noise
            for ic in ics.values():
                ic["alt"] = max(4000.0, ic["alt"] * np.random.uniform(1.0 - n["alt_frac"], 1.0 + n["alt_frac"]))
                ic["vc"] *= np.random.uniform(1.0 - n["vc_frac"], 1.0 + n["vc_frac"])
                ic["yaw"] += np.random.uniform(-n["yaw_deg"], n["yaw_deg"])
        if kind == "energy":
            self._add_energy_advantage(ics)
        return ics

    def _add_energy_advantage(self, ics):
        # one team clearly higher, faster or both (Exp 25): after the noise, the team's mean is moved to the
        # other team's mean plus the advantage (its aircraft keep their spread)
        team = str(np.random.choice(("blue", "red")))
        what = str(np.random.choice(("alt", "vc", "both")))
        adv = self.blue if team == "blue" else self.red
        oth = self.red if team == "blue" else self.blue
        mean = lambda key, group: float(np.mean([ics[a][key] for a in group]))
        if what != "vc":
            shift = mean("alt", oth) - mean("alt", adv) + np.random.uniform(*self.energy_advantage["alt_ft"])
            for a in adv:
                ics[a]["alt"] = max(4000.0, ics[a]["alt"] + shift)
        if what != "alt":
            k = mean("vc", oth) / mean("vc", adv) * (1.0 + np.random.uniform(*self.energy_advantage["vc_frac"]))
            for a in adv:
                ics[a]["vc"] *= k
        self._active_ic_mode = f"energy_{team}"

    def _size_factor(self):
        """Team size relative to 3 a side (>= 1): large teams start sparser (pairing box x f, formation wing spacing,
        random box and minimum separation x sqrt f; formations grow sublinearly so the nearest enemy stays well inside
        the 150000 ft out-of-bounds limit)."""
        return max(self.n_blue, self.n_red, 3) / 3.0

    def _min_sep_ft(self):
        return self.MIN_START_SEP_FT * np.sqrt(self._size_factor())

    @staticmethod
    def _min_start_gap(ics):
        """Smallest horizontal distance (ft) between two aircraft of an initial-condition dict."""
        lat0 = 37.6190
        pts = np.array([[ic["lat"] * FT_PER_DEG, ic["long"] * FT_PER_DEG * np.cos(np.radians(lat0))] for ic in ics.values()])
        if len(pts) < 2:
            return float("inf")
        gaps = np.linalg.norm(pts[:, None] - pts[None], axis=-1) + np.eye(len(pts)) * 1e12
        return float(gaps.min())

    def _max_nearest_enemy(self, ics):
        """Largest horizontal distance (ft) from an aircraft to its nearest enemy in an initial-condition dict."""
        lat0 = 37.6190
        xy = {a: np.array([ic["lat"] * FT_PER_DEG, ic["long"] * FT_PER_DEG * np.cos(np.radians(lat0))])
              for a, ic in ics.items()}
        return max(min(np.linalg.norm(xy[a] - xy[e]) for e in xy if self.team[e] != self.team[a]) for a in xy)

    def _pair_ics(self, group=None):
        """Mixed pairings (Exp 25): every blue gets a random red (each red used at least once while there are
        blues for it, a red left over pairs with a random blue); every pair starts in its own 1v1 geometry
        (IC_MIXED_MODES / TEAM_MIXED_WEIGHTS, _start_offset), the pairs overlaid within +-15000 ft, every two
        aircraft at least MIN_START_SEP_FT apart. group: a function drawing the positions / headings of some aircraft
        placed first (the pincer); the others are paired among themselves, a leftover one with any placed enemy."""
        lat0, lon0 = 37.6190, -122.3749
        cos_lat = np.cos(np.radians(lat0))
        shared_alt, shared_vc = np.random.uniform(10000.0, 20000.0), np.random.uniform(350.0, 450.0)
        for _ in range(100):
            pos, yaw = group() if group else ({}, {})  # north / east (ft), heading (deg)
            blues = list(np.random.permutation([b for b in self.blue if b not in pos]))
            reds = list(np.random.permutation([r for r in self.red if r not in pos]))
            if blues and reds:
                pairs = [(b, reds[i % len(reds)]) for i, b in enumerate(blues)]
                pairs += [(str(np.random.choice(self.blue)), r) for r in reds[len(blues):]]
            else:
                pairs = [(b, str(np.random.choice(self.red))) for b in blues]
                pairs += [(str(np.random.choice(self.blue)), r) for r in reds]
            for b, r in pairs:
                mode = str(np.random.choice(self.IC_MIXED_MODES, p=self.TEAM_MIXED_WEIGHTS))
                if mode != "random":
                    dist = self.PAIR_NEUTRAL_DIST_FT if mode == "neutral" else self.TAIL_DIST_FT
                    fwd, right = self._start_offset(mode, np.random.uniform(*dist))
                    rel_yaw = 180.0 if mode == "neutral" else 0.0
                else:  # random: the red anywhere in PAIR_RANDOM_DIST_FT, any heading
                    rng, brg = np.random.uniform(*self.PAIR_RANDOM_DIST_FT), np.random.uniform(0.0, 2.0 * np.pi)
                    fwd, right, rel_yaw = rng * np.cos(brg), rng * np.sin(brg), np.random.uniform(0.0, 360.0)
                if b in pos and r in pos:
                    continue
                if r in pos:  # place the blue from its red: invert the pair geometry
                    yaw[b] = yaw[r] - rel_yaw
                    c, s_ = np.cos(np.radians(yaw[b])), np.sin(np.radians(yaw[b]))
                    pos[b] = pos[r] - np.array([fwd * c - right * s_, fwd * s_ + right * c])
                    continue
                if b not in pos:  # overlaid within +-15000 ft at 3 a side, the box growing linearly with the team size
                    half = 15000.0 * self._size_factor()
                    pos[b] = np.random.uniform(-half, half, size=2)
                    yaw[b] = np.random.uniform(0.0, 360.0)
                c, s_ = np.cos(np.radians(yaw[b])), np.sin(np.radians(yaw[b]))
                pos[r] = pos[b] + np.array([fwd * c - right * s_, fwd * s_ + right * c])
                yaw[r] = yaw[b] + rel_yaw
            pts = np.array([pos[a] for a in self.sim_agents])
            gaps = np.linalg.norm(pts[:, None] - pts[None], axis=-1) + np.eye(len(pts)) * 1e9
            if gaps.min() >= self._min_sep_ft():
                break
        lo, hi = 1.0 - self.IC_ENERGY_SPREAD, 1.0 + self.IC_ENERGY_SPREAD
        return {a: {"alt": shared_alt * (1.0 if self.ic_noise is not None else np.random.uniform(lo, hi)),
                    "vc": shared_vc * (1.0 if self.ic_noise is not None else np.random.uniform(lo, hi)),
                    "pitch": 0.0, "roll": 0.0, "yaw": float(yaw[a] % 360.0),
                    "lat": lat0 + pos[a][0] / FT_PER_DEG, "long": lon0 + pos[a][1] / (FT_PER_DEG * cos_lat)}
                for a in self.sim_agents}

    def _pincer_ics(self):
        """Pincer start (Exp 28): one aircraft (blue or red, half each when both are possible) with 2 or 3 enemies coming
        at it from behind (PINCER_* rules; 3 only if that side has 3, then half 2, half 3, and of the 3 half spread,
        half 2 + 1); the others as mixed pairings. None in 1v1."""
        sides = [team for team, enemies in (("blue", self.red), ("red", self.blue)) if len(enemies) >= 2]
        if not sides:
            return None
        side = str(np.random.choice(sides))  # the team of the aircraft in the middle
        middle = str(np.random.choice(self.blue if side == "blue" else self.red))
        enemies = list(self.red if side == "blue" else self.blue)
        n = 3 if len(enemies) >= 3 and np.random.random() < 0.5 else 2
        layout = "two" if n == 2 else str(np.random.choice(("spread", "2+1")))
        attackers = [str(a) for a in np.random.permutation(enemies)[:n]]
        self._pincer = {"middle": middle, "attackers": attackers, "layout": layout}
        self._active_ic_mode = f"pincer_{side}"

        def group():
            angles = self._pincer_angles(layout)
            pos, yaw = {middle: np.zeros(2)}, {middle: np.random.uniform(0.0, 360.0)}
            for a, angle in zip(attackers, angles):
                compass = np.radians(yaw[middle] + 180.0 + angle)  # clockwise from the middle aircraft's tail
                pos[a] = np.random.uniform(*self.TAIL_DIST_FT) * np.array([np.cos(compass), np.sin(compass)])
                yaw[a] = np.degrees(compass) + 180.0  # nose on the middle aircraft (the per-aircraft noise comes later)
            return pos, yaw

        return self._pair_ics(group)

    def _pincer_angles(self, layout):
        """The attackers' angles off the tail (deg) for a pincer layout, drawn until they meet the rules."""
        lim = self.PINCER_MAX_TAIL_DEG
        while True:
            if layout == "2+1":
                mid, gap = np.random.uniform(-lim, lim), np.random.uniform(0.0, self.PINCER_PAIR_DEG)
                angles = [mid - gap / 2.0, mid + gap / 2.0, np.random.uniform(-lim, lim)]
                ok = abs(angles[2] - mid) >= self.PINCER_SINGLE_DEG
            else:
                angles = list(np.random.uniform(-lim, lim, size=2 if layout == "two" else 3))
                ok = min(np.diff(sorted(angles))) >= self.PINCER_SPLIT_DEG
            if ok and max(abs(x) for x in angles) <= lim:
                return angles

    def _start_offset(self, mode, dist_ft):
        """(forward, right) ft of the opponent from us: ahead (neutral, offensive) or astern (defensive), turned by
        U(-+ POSITION_ANGLE_DEG)."""
        angle = np.random.uniform(-self.POSITION_ANGLE_DEG, self.POSITION_ANGLE_DEG)
        bearing = np.radians((180.0 if mode == "defensive" else 0.0) + angle)
        return dist_ft * np.cos(bearing), dist_ft * np.sin(bearing)

    def _formation_ics(self):
        mode = self.ic_mode
        if mode == "mixed":
            mode = np.random.choice(self.IC_MIXED_MODES, p=self.TEAM_MIXED_WEIGHTS)
        self._active_ic_mode = mode
        lat0, lon0 = 37.6190, -122.3749
        lo, hi = 1.0 - self.IC_ENERGY_SPREAD, 1.0 + self.IC_ENERGY_SPREAD
        if self.ic_noise is not None:  # the per-aircraft noise replaces the team-level energy spread
            lo = hi = 1.0
        shared_alt, shared_vc = np.random.uniform(10000.0, 20000.0), np.random.uniform(350.0, 450.0)
        ics = {}
        if mode == "random":
            for a in self.sim_agents:
                ics[a] = {"alt": shared_alt * np.random.uniform(lo, hi), "vc": shared_vc * np.random.uniform(lo, hi),
                          "pitch": 0.0, "roll": 0.0, "yaw": np.random.uniform(0.0, 360.0)}
                # positions in the +-0.1 deg box (x sqrt size factor), redrawn while too close to an earlier one
                box = 0.10 * np.sqrt(self._size_factor())
                for _ in range(100):
                    lat, lon = lat0 + np.random.uniform(-box, box), lon0 + np.random.uniform(-box, box)
                    if all(np.hypot((lat - o["lat"]) * FT_PER_DEG, (lon - o["long"]) * FT_PER_DEG * np.cos(np.radians(lat0)))
                           >= self._min_sep_ft() for o in ics.values() if "lat" in o):
                        break
                ics[a]["lat"], ics[a]["long"] = lat, lon
            return ics
        sep = np.random.uniform(*(self.neutral_sep_ft if mode == "neutral" else self.TAIL_DIST_FT))
        fwd_red, right_red = self._start_offset(mode, sep)  # red team centre from the blue one
        blue_north = {"neutral": -sep / 2.0, "offensive": -sep, "defensive": 0.0}[mode]
        # (team, centre north and east offset in ft, heading): neutral head-on, offensive blue behind red, defensive red
        # behind blue
        layout = (("blue", blue_north, 0.0, 0.0),
                  ("red", blue_north + fwd_red, right_red, 180.0 if mode == "neutral" else 0.0))
        cos_lat = np.cos(np.radians(lat0))
        noise = self.ic_noise or {"alt_frac": self.IC_ENERGY_SPREAD, "vc_frac": self.IC_ENERGY_SPREAD, "yaw_deg": 15.0}
        close = (1.0 - self.FORMATION_SPREAD, 1.0 + self.FORMATION_SPREAD)
        for team, north, east, heading in layout:
            members = self.blue if team == "blue" else self.red
            formation = str(np.random.choice(("vic", "abreast")))
            wing = np.random.uniform(*self.formation_wing_ft) * np.sqrt(self._size_factor())
            if self.formation_style == "tactical":
                slots, flight_of, names, package = tactical_slots(len(members), self.flight_gap_ft, self.flight_stagger_ft)
                letters = "ABCD" if team == "blue" else "WXYZ"
                self.flights.update({a: f"{letters[k]} {names[k]}" for a, k in zip(members, flight_of)})
            else:
                slots = formation_slots(len(members), formation, wing)
            heading += np.random.uniform(-noise["yaw_deg"], noise["yaw_deg"])  # the whole team together
            alt_t = shared_alt * np.random.uniform(1.0 - noise["alt_frac"], 1.0 + noise["alt_frac"])
            vc_t = shared_vc * np.random.uniform(1.0 - noise["vc_frac"], 1.0 + noise["vc_frac"])
            if getattr(self, "_active_ic_kind", None) == "energy":
                alt_t, vc_t = shared_alt, shared_vc  # level teams: only the advantage added afterwards sets them apart
            c, s_ = np.cos(np.radians(heading)), np.sin(np.radians(heading))
            for a, (fwd, right) in zip(members, slots):
                dn, de = fwd * c - right * s_, fwd * s_ + right * c  # forward along the heading, right of it
                ics[a] = {"alt": max(4000.0, alt_t * np.random.uniform(*close)), "vc": vc_t * np.random.uniform(*close),
                          "pitch": 0.0, "roll": 0.0, "yaw": heading + np.random.uniform(-3.0, 3.0),
                          "lat": lat0 + (north + dn) / FT_PER_DEG, "long": lon0 + (east + de) / (FT_PER_DEG * cos_lat)}
        return ics

    def _pre_reset(self):
        """Exp 33: the episode's noise plan, before the FDMs exist (the wind has to be set before run_ic). The red team is
        drawn later as always (_task_reset): the plan does not depend on it. The parent's _task_reset and _configure_fdm
        apply the plan."""
        self._pre_decided = False
        self._noise_plan = None
        if self._noise_override is not None:
            self._noise_plan = team_plan_from_override(self._noise_override, self.blue, self.red)
        elif self._noise_cfg is not None:
            self._noise_plan = sample_team_plan(self._noise_cfg, self._read_noise_progress(), self.blue, self.red)

    def _task_reset(self):
        if self.compat_1v1:
            super()._task_reset()
        else:
            # the parent's per-agent resets, without its single-opponent league / scripted draws
            league, self.league = self.league, False
            super()._task_reset()
            self.league = league
            self._sample_red_policy()
        for a in self.blue:
            self.reward_components[a] = dict.fromkeys(self.reward_components[a], 0.0)
        self._alive = set(self.sim_agents)
        self._remove_next = set()
        self._kill_ctr = {(s, e): 0 for s in self.sim_agents for e in self.sim_agents if self.team[s] != self.team[e]}
        self._prev_dist = {a: 0.0 for a in self.blue}
        self._targets, self._retarget_at = {}, {}
        self.team_stats = {"blue_kills": 0, "red_kills": 0, "blue_lost": 0, "red_lost": 0, "friendly_collisions": 0,
                           "enemy_collisions": 0, "crashes": 0,
                           "red_crashes": 0, "mutual_kills": 0,
                           "blue_friendly_collisions": 0, "red_friendly_collisions": 0,
                           "blue_shared_kills": 0, "red_shared_kills": 0,  # kills with 2 or more contributors
                           "red_switches": 0}
        self._red_switch_t = None
        if not self.compat_1v1 and self.team_switch_prob > 0.0 and np.random.random() < self.team_switch_prob:
            self._red_switch_t = self._red_segment_end()
        self._prev_pos = {}
        self._state_hist.clear()
        self._update_targets()

    @staticmethod
    def _history_pools(dirs, red_pool_dir):
        """Exp 28: the league snapshots of the earlier curriculum stages (their opponent_pool dirs, oldest first),
        read once. Their snap_0 is left out: it is the stage before's end, in that stage's own pool (and at the first
        stage a zeroed 1v1 policy)."""
        if dirs and not red_pool_dir:
            raise ValueError("red_history needs the league (red_pool_dir)")
        pools = []
        for d in dirs:
            paths = [p for p in sorted(glob.glob(os.path.join(d, "snap_*.pt")))
                     if os.path.basename(p) != "snap_000000000000.pt"]
            if not paths:
                raise FileNotFoundError(f"red_history: no snapshots in '{d}'")
            pools.append(paths)
        return pools

    def _sample_league_path(self, own):
        """A league snapshot. Without history: uniform over the run's pool. With it (Exp 28): first the stage, weighted
        by its number squared (the current one counts most), then uniformly within it; the run's snap_0 is the end of
        the stage before and counts there. A stage without snapshots yet is left out."""
        if getattr(self, "_pool_weights_path", ""):  # Exp 29: the PFSP gate's weights (the earlier stages are copied into the pool)
            return pool_weights.choose(own, self._pool_weights_path)
        if not self.red_history_pools:
            return str(np.random.choice(own))
        start = [p for p in own if os.path.basename(p) == "snap_000000000000.pt"]
        groups = [list(g) for g in self.red_history_pools]
        groups[-1] += start
        groups.append([p for p in own if p not in start])
        weights = np.array([(i + 1) ** 2 if g else 0 for i, g in enumerate(groups)], dtype=float)
        group = groups[np.random.choice(len(groups), p=weights / weights.sum())]
        return str(np.random.choice(group))

    def _sample_red_policy(self):
        """The red team of this episode (red_mix): one frozen policy for the whole team (a league snapshot or
        an anchor checkpoint) or the scripted bots (a behavior per aircraft)."""
        kind, choice = self._draw_red()
        self._red_kind = kind
        self._apply_red(kind, choice, keep_builders=False)

    def _draw_red(self):
        """(kind, choice) of a red team draw (red_mix): choice = the policy path, or {red: behavior} for the bots."""
        paths = self._list_opponent_paths() if self.league_pool_dir else []
        anchors = self._red_zeroed() + self.red_team_anchor_paths
        available = {"league": bool(paths), "anchors": bool(anchors), "bots": True}
        kind = self.RED_KINDS[np.random.choice(len(self.RED_KINDS), p=self.red_mix)]
        if not available[kind]:
            kind = next(k for k in self.RED_KINDS if available[k])
        if kind == "bots":
            return kind, {r: str(np.random.choice(self.scripted_behaviors, p=self.scripted_probs)) for r in self.red}
        return kind, self._sample_league_path(paths) if kind == "league" else str(np.random.choice(anchors))

    def _red_zeroed(self):
        """The anchors flown with their team inputs zeroed: the 1v1 anchors, the single-red ones only against one red."""
        return self.red_anchor_paths + (self.red_single_anchor_paths if self.n_red == 1 else ())

    def _apply_red(self, kind, choice, keep_builders):
        """Fly the drawn red team. keep_builders (a switch): a policy keeps the reds' observation builders when their layout
        fits (the history goes on), else they start afresh."""
        self._red_policy, self._red_policy_path, self._red_bots = None, None, {}
        if kind == "bots":
            for r in self.red:
                if r not in self.fdms:
                    continue
                behavior = choice[r]
                state = (make_pursuit_bot(behavior, self.crash_alt_ft) if behavior in self.PURSUIT_BEHAVIORS
                         else self.new_scripted_state(self.fdms[r]["position/h-sl-ft"]))
                self._red_bots[r] = (behavior, state)
            return
        path = choice
        # as they are: league snapshots (team-trained; at the first stage snap_0 is the zeroed 1v1 start) and team
        # anchors. With the team inputs zeroed: the other (1v1) anchors.
        self._red_policy = (load_team_anchor(path, self.temporal_stack_lags) if kind == "anchors" and path in self._red_zeroed()
                            else _load_opponent_policy(path))
        self._red_policy_path = path
        for r in self.red:
            builder = self._builder_for_policy(self._red_policy)
            old = self._obs_builders.get(r)
            if not (keep_builders and old is not None and type(old) is type(builder)
                    and getattr(old, "dim", None) == getattr(builder, "dim", None)):
                self._obs_builders[r] = builder

    # ------------------------------------------------------------- Exp 29: switching
    SWITCH_REDRAWS = 10

    def _red_segment_end(self):
        """Sim time at which the red team's segment ends: switch_bot_s when every red flies one of the six old scripted
        bots, switch_other_s otherwise (pursuit bots, policies)."""
        old_bots = bool(self._red_bots) and all(b in self.SCRIPTED_BEHAVIORS for b, _ in self._red_bots.values())
        return self._sim_time() + float(np.random.uniform(*(self.team_switch_bot_s if old_bots else self.team_switch_other_s)))

    def _red_key(self):
        if self._red_bots:
            return ("bots", tuple(sorted((r, b) for r, (b, _) in self._red_bots.items())))
        return ("policy", self._red_policy_path)

    def _switch_reds(self):
        """A segment of a switching episode is over: a fresh red team draw, not the one flying now."""
        current = self._red_key()
        for _ in range(self.SWITCH_REDRAWS):
            kind, choice = self._draw_red()
            key = ("bots", tuple(sorted(choice.items()))) if kind == "bots" else ("policy", choice)
            if key != current:
                break
        self._apply_red(kind, choice, keep_builders=True)
        self.team_stats["red_switches"] += 1
        self._red_switch_t = self._red_segment_end()

    def _builder_for_policy(self, policy):
        """The observation a frozen policy was trained on, from its input width: pre-v2 legacy formats,
        v2 (294) or the env's own v3."""
        dim = getattr(policy, "legacy_obs_dim", None)
        if dim:
            return make_legacy_builder(dim)
        width = policy.arch["obs_dim"]
        for version in ("v3", "v2"):
            if width == obs_dim(self.temporal_stack_lags, version):
                return ObservationBuilder(self.temporal_stack_lags, dt=self.substeps / self.sim_rate_hz, version=version)
        raise ValueError(f"no observation format with {width} inputs for a red policy")

    # ------------------------------------------------------------- targeting
    def _sim_time(self):
        return next(iter(self.fdms.values())).get_sim_time()

    def _update_targets(self):
        if self.compat_1v1:
            self._targets = {"agent_1": "agent_2", "agent_2": "agent_1"}
            return
        now = self._sim_time()
        for a in self.sim_agents:
            if a not in self._alive:
                continue
            enemies = [e for e in self.sim_agents if e in self._alive and self.team[e] != self.team[a]]
            cur = self._targets.get(a)
            if not enemies:
                self._targets[a] = None
                continue
            if self.commander_targets is not None and self.team[a] == "blue":
                want = self.commander_targets.get(a)
                if want in enemies:
                    new = want
                else:
                    st = {x: read_state(self.fdms[x]) for x in [a] + enemies}
                    new = min(enemies, key=lambda e: np.linalg.norm(relative_ned(st[a], st[e])))
            elif len(enemies) == 1:
                new = enemies[0]
            elif cur in enemies and now < self._retarget_at.get(a, 0.0):
                new = cur
            else:
                new = self._choose_target(a, enemies)
                self._retarget_at[a] = now + np.random.uniform(*self.retarget_s)
            if new != cur and cur is not None:
                self._on_target_change(a, new)
            self._targets[a] = new

    def _choose_target(self, a, enemies):
        """Nearest (target_mix[0]), most threatening (target_mix[1]: the enemy whose nose points closest to
        any aircraft of a's team) or random (rest)."""
        st = {x: read_state(self.fdms[x]) for x in self.sim_agents if x in self._alive}
        r = np.random.random()
        if r < self.target_mix[0]:
            return min(enemies, key=lambda e: np.linalg.norm(relative_ned(st[a], st[e])))
        if r < self.target_mix[0] + self.target_mix[1]:
            mates = [m for m in st if self.team[m] == self.team[a]]
            return min(enemies, key=lambda e: min(geometry(st[e], st[m], nose=True)["ata"] for m in mates))
        return str(np.random.choice(enemies))

    def _on_target_change(self, a, new):
        """A new target: its observation history rebuilt from the recorded states (as if it had been the target all
        along; the own frames kept in step), fresh target-relative reward state (closing, offensive trend). A builder
        without rebuild (pre-v2 legacy formats) starts its history afresh."""
        builder = self._obs_builders[a]
        sensor = self._sensor_models[a]
        if hasattr(builder, "retarget"):
            if sensor.active:  # what a's sensors measured, not the true states
                builder.retarget([(own, others[new]) for own, others in sensor.history if new in others])
            else:
                builder.retarget([(s[a], s[new]) for s in self._state_hist if a in s and new in s])
        else:
            builder.reset()
        if a in self.blue:
            self._prev_dist[a] = 0.0
            self._prev_offensive_score[a] = None
            self._energy_history[a].clear()
            self._offensive_score_history[a].clear()

    # ------------------------------------------------------------ simulation
    def reset(self, seed=None, options=None):
        out = super().reset(seed=seed, options=options)
        if not self.compat_1v1:
            self._record_states()
        return out

    def _record_states(self):
        """The states every observation of this step was built from (the blues' at the end of the step, the reds' at
        the start of the next one: the same states)."""
        self._state_hist.append({a: read_state(self.fdms[a]) for a in self.sim_agents if a in self._alive and a in self.fdms})

    def step(self, actions):
        if self.compat_1v1:
            return super().step(actions)
        for a in self._remove_next:  # aircraft that left the fight last step stop being simulated
            self.fdms.pop(a, None)
        self._remove_next = set()
        if actions:
            if self._red_switch_t is not None and self._sim_time() >= self._red_switch_t:
                self._switch_reds()
            self._drive_reds()
        out = BaseEnv.step(self, actions)
        self._record_states()
        return out

    def _drive_reds(self):
        for r in self.red:
            if r not in self._alive or self._targets.get(r) is None:
                continue
            if self._red_bots:
                if self._red_switch_t is not None:  # a switching episode: the builder follows the fight for a policy segment
                    self._get_obs(r)
                blues = [b for b in self.blue if b in self._alive]
                own = self._ecef(r)
                d = {b: np.linalg.norm(self._ecef(b) - own) for b in blues}
                threat = min(blues, key=d.get)
                behavior, state = self._red_bots[r]
                if behavior in self.PURSUIT_BEHAVIORS:  # AMLB's flight layer, as the 1v1 _drive_scripted_opponent
                    cmd = state.step(self.fdms[r], self.fdms[threat])
                    f = self.fdms[r]
                    f["fcs/aileron-cmd-norm"], f["fcs/elevator-cmd-norm"] = cmd["aileron"], cmd["elevator"]
                    f["fcs/rudder-cmd-norm"], f["fcs/throttle-cmd-norm[0]"] = cmd["rudder"], cmd["throttle"]
                    continue
                self.scripted_controls(self.fdms[r], self.fdms[threat], behavior, state, d[threat])
                continue
            obs = self._get_obs(r)
            action, _ = self._red_policy.predict(obs, deterministic=self.red_deterministic)
            action = self._perturb_action(r, action)  # control noise (both_noisy episodes), as the 1v1 opponent
            f = self.fdms[r]
            f["fcs/aileron-cmd-norm"] = float(action[0])
            f["fcs/elevator-cmd-norm"] = float(action[1])
            f["fcs/throttle-cmd-norm[0]"] = float((action[2] + 1.0) / 2.0)
            if self.use_rudder and len(action) > 3:
                f["fcs/rudder-cmd-norm"] = float(np.clip(action[3], -1.0, 1.0))

    def _get_obs(self, agent_id):
        own = read_state(self.fdms[agent_id])
        tgt = self._targets.get(agent_id)
        target = read_state(self.fdms[tgt]) if tgt is not None and tgt in self.fdms else None
        builder = self._obs_builders[agent_id]
        if getattr(builder, "legacy", False):
            if not self.compat_1v1:  # the 1v1 path fills the cache in _fill_opponent_geometry
                gm = geometry(own, target)
                self._step_cache[agent_id] = {**self._step_cache[agent_id], "ata_rad": gm["ata"], "aa_rad": gm["aa"],
                                              "dist_ft": gm["dist"]}
            c = self._step_cache[agent_id]
            return builder.build(own, target, c["ata_rad"], c["aa_rad"], c["dist_ft"])
        extra, friends = [], []
        others, states = [], {}
        if not self.compat_1v1:
            others = [x for x in self.sim_agents if x != agent_id and x in self._alive and x in self.fdms]
            states = {x: read_state(self.fdms[x]) for x in others}
        sensor = self._sensor_models[agent_id]
        if sensor.active:  # Exp 33: noise and delay on the states, before the features and the lag history (as in 1v1)
            own, states = sensor.apply(own, states if target is None else {**states, tgt: target})
            target = None if target is None else states[tgt]
        if not self.compat_1v1:
            near = sorted(others, key=lambda x: np.linalg.norm(relative_ned(own, states[x])))
            extra = [(x, states[x]) for x in near if self.team[x] != self.team[agent_id] and x != tgt][:2]
            friends = [(x, states[x]) for x in near if self.team[x] == self.team[agent_id]][:2]
        return builder.build(own, target, extra, friends)

    # ---------------------------------------------------------------- reward
    def _ecef(self, a):
        f = self.fdms[a]
        return np.array([f["position/ecef-x-ft"], f["position/ecef-y-ft"], f["position/ecef-z-ft"]])

    @staticmethod
    def _worst_plus(penalties, others_weight):
        """The worst (most negative) of the penalties + others_weight x the sum of the rest; 0 without any."""
        if not penalties:
            return 0.0
        worst = min(penalties)
        return worst + others_weight * (sum(penalties) - worst)

    def _add_damage(self, target, shooters, hits):
        """shared_damage: this step's hits {shooter: presented-area fraction} on `target`. Without any, the total
        decays by 1 and every shooter's part shrinks in proportion. Returns the total."""
        keys = [(s, target) for s in shooters]
        if hits:
            for s, area in hits.items():
                self._kill_ctr[(s, target)] += area
        else:
            held = [k for k in keys if self._kill_ctr[k] > 0]
            if len(held) == 1:  # the per-pair rule, without a rounding error
                self._kill_ctr[held[0]] = max(0, self._kill_ctr[held[0]] - 1)
            elif held:
                total = sum(self._kill_ctr[k] for k in held)
                for k in held:
                    self._kill_ctr[k] *= max(0.0, total - 1.0) / total
        return sum(self._kill_ctr[k] for k in keys)

    def _take_damage(self, target, shooters):
        """shared_damage: the fraction of `target`'s damage each shooter did; the damage is then cleared."""
        parts = {s: self._kill_ctr[(s, target)] for s in shooters if self._kill_ctr[(s, target)] > 0}
        total = sum(parts.values())
        for s in shooters:
            self._kill_ctr[(s, target)] = 0
        return {s: v / total for s, v in parts.items()}

    def _calculate_rewards_and_dones(self, actions):
        rewards = {a: 0.0 for a in self.possible_agents}
        terminations = {a: False for a in self.possible_agents}
        truncations = {a: False for a in self.possible_agents}
        for a in self.possible_agents:
            for key in self.reward_components[a]:
                self.reward_components[a][key] = 0.0
        living = [a for a in self.sim_agents if a in self._alive]
        pos = {a: self._ecef(a) for a in living}

        def dist(a, b):
            return np.linalg.norm(pos[a] - pos[b])

        def collides(a, b):
            """collision_radius_ft None: < 200 ft at the step end (Exp 22); a number: the closest approach of the
            pair within the step (positions linearly interpolated), as the 1v1 env."""
            rel = pos[a] - pos[b]
            if self.collision_radius_ft is None:
                return np.linalg.norm(rel) < 200.0
            if a not in self._prev_pos or b not in self._prev_pos:
                return np.linalg.norm(rel) < self.collision_radius_ft
            prev = self._prev_pos[a] - self._prev_pos[b]
            step = rel - prev
            t = np.clip(-np.dot(prev, step) / max(np.dot(step, step), 1e-9), 0.0, 1.0)
            return float(np.linalg.norm(prev + step * t)) < self.collision_radius_ft

        n_red_alive = sum(1 for a in living if self.team[a] == "red")
        ratio = sum(1 for a in living if self.team[a] == "blue") / max(n_red_alive, 1)
        # Exp 29: a kill while outnumbered is worth more, a teammate lost while outnumbering costs more (this step's counts)
        kill_scale = 1.0
        if self.outnumbered_kill_slope > 0.0 and 0.0 < ratio < 1.0:
            kill_scale = min(self.outnumbered_kill_max, 1.0 + self.outnumbered_kill_slope * (1.0 / ratio - 1.0))
        loss_scale = ratio if self.outnumbering_loss_scale and ratio > 1.0 else 1.0

        self._update_targets()
        dt = self.substeps / self.sim_rate_hz
        died, kills, collided = set(), [], set()
        hits_on_red = {}  # shared_damage: red -> {blue: presented-area fraction} this step
        paid = {}  # shared_damage: shot-down red -> {blue: its part of the victory reward}
        contributors = {}  # shared_damage: shot-down red -> the blues that did damage
        for agent_id in self.blue:
            if agent_id not in self._alive or agent_id not in self.agents:
                continue
            tgt = self._targets.get(agent_id)
            if tgt is None:
                continue
            fdm = self.fdms[agent_id]
            current_dist = dist(agent_id, tgt)
            distance_delta = self._prev_dist[agent_id] - current_dist if self._prev_dist[agent_id] > 0 else 0.0
            self._prev_dist[agent_id] = current_dist
            closure_fps = distance_delta / dt if dt > 0 else 0.0

            g = self._pair_geometry(agent_id, tgt, current_dist)
            current_alt = g["current_alt"]
            self._record_eval_metrics(agent_id, tgt, g, current_dist)
            self._step_cache[agent_id] = {"ata_rad": g["ata_vel"], "aa_rad": g["aa_vel"], "ata_n_rad": g["ata_n"],
                                          "opp_ata_n_rad": g["opp_ata_n"], "dist_ft": current_dist}
            step_reward = self._shaping_reward(agent_id, g, actions, current_dist, distance_delta)
            if self.time_penalty_ratio:
                # Exp 25: waiting costs more while we outnumber them (living blues / living reds, this step); Exp 29: free
                # while outnumbered
                scale = 0.0 if self.outnumbered_time_free and ratio < 1.0 else ratio
                time_p = self.reward_components[agent_id]["time_penalty"]
                step_reward += (scale - 1.0) * time_p
                self.reward_components[agent_id]["time_penalty"] = scale * time_p

            # WEZ reward against the target; danger from the most threatening enemy; a kill counter per enemy
            enemies = [e for e in living if self.team[e] == "red"]
            geo = {tgt: (g, current_dist)}
            for e in enemies:
                if e != tgt:
                    d_e = dist(agent_id, e)
                    geo[e] = (self._pair_geometry(agent_id, e, d_e), d_e)
            ata_deg_w = g["ata_rad"] * 180.0 / np.pi
            opp_ata_deg_w = g["opp_ata_rad"] * 180.0 / np.pi
            dangers = []
            wez_reward = 0.0
            for e in [tgt] + [x for x in enemies if x != tgt]:
                ge, d_e = geo[e]
                if ge["in_rng"]:
                    opp_deg_e = opp_ata_deg_w if e == tgt else (np.pi - ge["aa_rad"]) * 180.0 / np.pi
                    dangers.append(self.v2_danger(opp_deg_e) * self.reward_weights.get("danger_penalty", 0.0)
                                   * ge["area_own"])
            danger_p = self._worst_plus(dangers, self.danger_others)
            if self.reward_breakdown:
                worst = min(dangers) if dangers else 0.0
                self.reward_components[agent_id]["danger_worst"] = worst
                self.reward_components[agent_id]["danger_others"] = danger_p - worst
            if g["in_rng"]:
                wez_reward = self.v2_wez_reward(ata_deg_w, opp_ata_deg_w, self.opp_lock_deg, self.opp_ramp_end_deg) \
                    * self.reward_weights["wez_reward"] * g["area_opp"]
            if self.offtarget_wez:  # the best shot at an enemy that is not the target
                best = 0.0
                for e in enemies:
                    ge, _ = geo[e]
                    if e != tgt and ge["in_rng"]:
                        best = max(best, self.v2_wez_reward(ge["ata_rad"] * 180.0 / np.pi,
                                                            (np.pi - ge["aa_rad"]) * 180.0 / np.pi,
                                                            self.opp_lock_deg, self.opp_ramp_end_deg)
                                   * self.reward_weights["wez_reward"] * ge["area_opp"])
                wez_reward += self.offtarget_wez * best
            step_reward += danger_p + wez_reward
            self.reward_components[agent_id]["danger_penalty"] = danger_p
            shots = {}  # shared_damage: enemy -> area fraction, counted below if we are still flying
            for e in enemies:
                ge, d_e = geo[e]
                a_deg = ata_deg_w if e == tgt else ge["ata_rad"] * 180.0 / np.pi
                o_deg = opp_ata_deg_w if e == tgt else (np.pi - ge["aa_rad"]) * 180.0 / np.pi
                ok = ge["in_rng"] and a_deg < self.KILL_CONE_DEG and o_deg >= self.opp_lock_deg
                if self.shared_damage:
                    if ok:
                        shots[e] = ge["area_opp"]
                    continue
                self._kill_ctr[(agent_id, e)] = (self._kill_ctr[(agent_id, e)] + ge["area_opp"] if ok
                                                 else max(0, self._kill_ctr[(agent_id, e)] - 1))
            self.tracking_time[agent_id] = self._kill_ctr[(agent_id, tgt)]
            self.reward_components[agent_id]["wez_reward"] = wez_reward

            crash_p = vic_reward = out_of_bounds_p = col_p = low_alt_p = 0.0
            if current_alt >= 1000.0 and current_alt < 3000.0:
                low_alt_p = -1.0 * ((3000.0 - current_alt) / 2000.0) * self.reward_weights.get("low_altitude_penalty", 0.0)
                step_reward += low_alt_p
            self.reward_components[agent_id]["low_altitude_penalty"] = low_alt_p
            others = [o for o in living if o != agent_id]
            d_other = {o: (current_dist if o == tgt else dist(agent_id, o)) for o in others}
            nearest_enemy = min(geo[e][1] for e in enemies)
            hit = [o for o in others if collides(agent_id, o)]
            if current_alt < 1000.0:
                crash_p = -100.0 * self.reward_weights["crash_penalty"]
                step_reward += crash_p
                terminations[agent_id] = True
                died.add(agent_id)
                self.team_stats["crashes"] += 1
            elif hit:
                col_p = -100.0 * self.reward_weights.get("collision_penalty", 0.0)
                step_reward += col_p
                terminations[agent_id] = True
                died.add(agent_id)
                for o in hit:
                    died.add(o)
                    collided.add(tuple(sorted((agent_id, o))))
            elif nearest_enemy > self.out_of_bounds_ft:
                out_of_bounds_p = -50.0 * self.reward_weights["out_of_bounds_penalty"]
                step_reward += out_of_bounds_p
                terminations[agent_id] = True
                died.add(agent_id)
            elif self.shared_damage:  # the kills are decided once every blue's shots are in
                for e, area in shots.items():
                    hits_on_red.setdefault(e, {})[agent_id] = area
            else:
                for e in enemies:
                    if e not in died and self._kill_ctr[(agent_id, e)] >= self.tracking_steps_to_win:
                        vic_reward += 100.0 * self.reward_weights["victory_reward"] * kill_scale
                        died.add(e)
                        kills.append((agent_id, e))
                        self._kill_ctr[(agent_id, e)] = 0
                step_reward += vic_reward
            self.reward_components[agent_id]["crash_penalty"] = crash_p
            self.reward_components[agent_id]["out_of_bounds_penalty"] = out_of_bounds_p
            self.reward_components[agent_id]["victory_reward"] = vic_reward

            # proximity: the closest call among all other aircraft (the target term is the 1v1 one)
            proximities = [self._proximity_penalty(agent_id, g, current_dist, closure_fps)]
            prox_friend = [False]  # the target term is an enemy's
            for o in others:
                if o == tgt:
                    continue
                go = geo[o][0] if o in geo else self._pair_geometry(agent_id, o, d_other[o])
                opp_ata_o = np.pi - go["aa_rad"]
                close = self.proximity_close_severity(d_other[o], opp_ata_o, self.proximity_all_aspects,
                                                      self.proximity_inner_ft, self.proximity_outer_ft)
                risk = (self.cpa_severity(go["los_vector"], go["v2_vector"] - go["v1_vector"], self.cpa_full_ft, self.cpa_zero_ft)
                        if self.collision_risk == "cpa" else 0.0)
                proximities.append(-10.0 * max(close, risk) * self.reward_weights.get("proximity_penalty", 0.0))
                prox_friend.append(self.team[o] == "blue")
            prox_p = self._worst_plus(proximities, self.proximity_others)
            if self.reward_breakdown:  # each term at its weight in prox_p (the worst at 1, the others at proximity_others)
                worst = int(np.argmin(proximities))
                part = [v if i == worst else self.proximity_others * v for i, v in enumerate(proximities)]
                self.reward_components[agent_id]["proximity_friend"] = sum(v for v, f in zip(part, prox_friend) if f)
                self.reward_components[agent_id]["proximity_enemy"] = sum(v for v, f in zip(part, prox_friend) if not f)
            step_reward += prox_p
            self.reward_components[agent_id]["collision_penalty"] = col_p
            self.reward_components[agent_id]["proximity_penalty"] = prox_p

            if fdm.get_sim_time() > self.episode_time_s:
                truncations[agent_id] = True
                if not terminations[agent_id]:  # Exp 24.1's timeout price (weight 0 in Exp 22)
                    trunc_p = -100.0 * self.reward_weights.get("truncation_penalty", 0.0)
                    step_reward += trunc_p
                    self.reward_components[agent_id]["truncation_penalty"] = trunc_p
            rewards[agent_id] += step_reward

        # the red team's kills (the 1v1 symmetric_wez rule, against every living blue), after the blues. With the
        # opponent lock at or below the kill cone (Exp 25) a red shot down this step still completes its kill in
        # the same step: on the blue that shot it, a tie for that pair (both lost, its victory reward taken back,
        # no defeat penalty), as the 1v1 mutual_kill; otherwise (lock > cone, Exp 22) the blue's kill comes first.
        if self.shared_damage:
            for e in self.red:
                if e not in self._alive:
                    continue
                total = self._add_damage(e, self.blue, hits_on_red.get(e, {}))
                if e not in hits_on_red or e in died or total < self.tracking_steps_to_win:
                    continue
                parts = self._take_damage(e, self.blue)
                died.add(e)
                contributors[e], paid[e] = set(parts), {}
                for b, part in parts.items():
                    if b in self._alive and b not in died:  # a blue that has left the fight is not paid
                        vic = part * 100.0 * self.reward_weights["victory_reward"] * kill_scale
                        paid[e][b] = vic
                        rewards[b] += vic
                        self.reward_components[b]["victory_reward"] += vic
                kills.append((max(parts, key=parts.get), e))
                self.team_stats["blue_shared_kills"] += len(parts) > 1
            for b in self.blue:
                if b in self._alive and self._targets.get(b) is not None:
                    self.tracking_time[b] = self._kill_ctr[(b, self._targets[b])]

        mutual_possible = self.opp_lock_deg <= self.KILL_CONE_DEG
        shot_down = {e: s for s, e in kills}
        if self.shared_damage:
            self._shared_red_fire(dist, rewards, terminations, truncations, died, kills, shot_down,
                                  mutual_possible, contributors, paid)
        for r in (() if self.shared_damage else self.red):
            if r not in self._alive or (r in died and not (mutual_possible and r in shot_down)):
                continue
            for b in self.blue:
                if b not in self._alive or b in died or terminations.get(b) or truncations.get(b):
                    continue
                d_rb = dist(r, b)
                gr = self._pair_geometry(r, b, d_rb)
                ok = (self.WEZ_MIN_FT <= d_rb < self.WEZ_MAX_FT and np.degrees(gr["ata_n"]) < self.KILL_CONE_DEG
                      and np.degrees(gr["opp_ata_n"]) >= self.opp_lock_deg)
                self._kill_ctr[(r, b)] = (self._kill_ctr[(r, b)] + gr["area_opp"] if ok
                                          else max(0, self._kill_ctr[(r, b)] - 1))
                if self._kill_ctr[(r, b)] >= self.tracking_steps_to_win and shot_down.get(r) == b:
                    vic = 100.0 * self.reward_weights["victory_reward"]
                    rewards[b] -= vic
                    self.reward_components[b]["victory_reward"] -= vic
                    self.reward_components[b]["mutual_kill"] = 1.0
                    kills.remove((b, r))
                    terminations[b] = True
                    died.add(b)
                    self.team_stats["mutual_kills"] += 1
                    self._kill_ctr[(r, b)] = 0
                elif self._kill_ctr[(r, b)] >= self.tracking_steps_to_win:
                    defeat_p = -100.0 * self.reward_weights["defeat_penalty"]
                    rewards[b] += defeat_p
                    self.reward_components[b]["defeat_penalty"] = defeat_p
                    terminations[b] = True
                    died.add(b)
                    kills.append((r, b))
                    self._kill_ctr[(r, b)] = 0
        # red crashes and red-red collisions
        reds = [r for r in self.red if r in self._alive and r not in died]
        for i, r in enumerate(reds):
            if self.fdms[r]["position/h-sl-ft"] < 1000.0:
                died.add(r)
                self.team_stats["crashes"] += 1
                self.team_stats["red_crashes"] += 1
                for b in self.blue:  # telemetry marker of the 1v1 env (an opponent crash, no reward)
                    if b in self._alive and b not in died and not terminations.get(b) and not truncations.get(b):
                        self.reward_components[b]["opponent_crash"] = 1.0
            for r2 in reds[i + 1:]:
                if collides(r, r2):
                    died |= {r, r2}
                    collided.add(tuple(sorted((r, r2))))
        self._prev_pos = pos
        for a, b in collided:
            self.team_stats["friendly_collisions" if self.team[a] == self.team[b] else "enemy_collisions"] += 1
            if self.team[a] == self.team[b]:  # the two sides apart (eval_team.py): blues' own vs the reds' mistakes
                self.team_stats[f"{self.team[a]}_friendly_collisions"] += 1

        # deaths, team terms, end of the episode
        for s, e in kills:
            self.team_stats["blue_kills" if self.team[s] == "blue" else "red_kills"] += 1
        for d in died:
            if d in self._alive:
                self._alive.discard(d)
                self.team_stats["blue_lost" if self.team[d] == "blue" else "red_lost"] += 1
                if not self.compat_1v1:
                    self._remove_next.add(d)
        living_blue = [b for b in self.blue if b in self._alive]
        for b in living_blue:
            if self.shared_damage:  # a contributor's own part counts towards its team_kill_share of that kill
                team_r = sum(max(0.0, self.team_kill_share - paid[e].get(b, 0.0)) if self.team_kill_share > 0
                             else self.team_kill_share for s, e in kills if self.team[s] == "blue")
            else:
                team_r = self.team_kill_share * sum(1 for s, e in kills if self.team[s] == "blue" and s != b)
            team_r += self.team_death_share * loss_scale * sum(1 for d in died if d in self.blue and d != b)
            if not any(r in self._alive for r in self.red) and not self.team_stats["red_crashes"]:
                team_r += self.team_win_bonus
            rewards[b] += team_r
            self.reward_components[b]["team_reward"] = team_r
        if not any(r in self._alive for r in self.red) or not living_blue:
            for b in living_blue:
                if not truncations.get(b):
                    terminations[b] = True
        self._update_targets()

        self._step_done = {a: bool(terminations.get(a) or truncations.get(a)) for a in self.possible_agents}
        return rewards, terminations, truncations

    def _shared_red_fire(self, dist, rewards, terminations, truncations, died, kills, shot_down, mutual_possible,
                         contributors, paid):
        """shared_damage: the reds' hits on every blue, and the blues they destroy this step."""
        shooters = [r for r in self.red if r in self._alive
                    and not (r in died and not (mutual_possible and r in shot_down))]
        for b in self.blue:
            if b not in self._alive or b in died or terminations.get(b) or truncations.get(b):
                continue
            hits = {}
            for r in shooters:
                d_rb = dist(r, b)
                gr = self._pair_geometry(r, b, d_rb)
                if (self.WEZ_MIN_FT <= d_rb < self.WEZ_MAX_FT and np.degrees(gr["ata_n"]) < self.KILL_CONE_DEG
                        and np.degrees(gr["opp_ata_n"]) >= self.opp_lock_deg):
                    hits[r] = gr["area_opp"]
            total = self._add_damage(b, self.red, hits)
            if not hits or total < self.tracking_steps_to_win:
                continue
            self.team_stats["red_shared_kills"] += len(self._take_damage(b, self.red)) > 1
            terminations[b] = True
            died.add(b)
            if all(r in contributors and b in contributors[r] for r in hits):  # a tie: only reds b shot down
                for r in hits:
                    vic = paid[r].pop(b, 0.0)
                    rewards[b] -= vic
                    self.reward_components[b]["victory_reward"] -= vic
                    if not paid[r]:  # nobody else did it: neither side's kill, as in 1v1
                        kills[:] = [k for k in kills if k[1] != r]
                self.reward_components[b]["mutual_kill"] = 1.0
                self.team_stats["mutual_kills"] += 1
            else:
                defeat_p = -100.0 * self.reward_weights["defeat_penalty"]
                rewards[b] += defeat_p
                self.reward_components[b]["defeat_penalty"] = defeat_p
                kills.append((max(hits, key=hits.get), b))
