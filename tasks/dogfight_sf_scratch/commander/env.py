"""The commander's environment (Exp 26 / Exp 27 / Exp 31 League): a single Sample Factory agent that assigns a target
(or Dubins Navigation trajectory) to every blue aircraft of a TeamDogfightEnv every `decision_steps` env steps.

Exp 26 / 27 mode (`ccfg.league is None`): red teams fly with TeamDogfightEnv's built-in rule-based assigner.
Exp 31 league mode (`ccfg.league` configured): red aircraft fly the frozen team policy commanded by a per-episode
draw from the commander league — frozen past snapshots of the learner (`commander_pool/snap_*.pt`) plus classical
anchor commanders (`hungarian`, `rule_nearest`, `rule_mixed`), with optional symmetric `alpha=0.25` actuator lag
on Red so Blue and Red physics are 100% identical.
"""

from __future__ import annotations

from collections import OrderedDict
import glob
import os
from pathlib import Path
import tempfile

import gymnasium as gym
import numpy as np
import yaml

from tasks.dogfight_sf_scratch.commander.baselines import make_baseline_commander
from tasks.dogfight_sf_scratch.commander.config import load_commander_config
from .formation import FormationReward
from .history import CommanderHistory, DIMS
from .starts import commander_starts
from tasks.dogfight_sf_scratch.commander.nav_follower import NavDubinsFollower
from tasks.dogfight_sf_scratch.experiment_config import CONFIG_DIR as ENV_CONFIG_DIR, load_experiment_config
from tasks.dogfight_sf_scratch.observation import nose_ned, read_state, relative_ned
from tasks.dogfight_sf_scratch.policy_net import load_policy
from tasks.dogfight_sf_scratch.team_dogfight import TeamDogfightEnv
from tasks.dogfight_sf_scratch.team_env_wrapper import team_outcome

MAX_SIDE = 10
TOKEN_DIM = 12
PAIR_DIM = 10
N_TOKENS = 2 * MAX_SIDE
OBS_DIM = N_TOKENS * TOKEN_DIM + MAX_SIDE * MAX_SIDE * PAIR_DIM + 2 * MAX_SIDE

# Exp 27 / Exp 31 (Nav + E_bb) layout constants
DETR_TOKEN_DIM = 14
BB_PAIR_DIM = 4
NAV_PARAM_DIM = 5
NAV_CHOICE = MAX_SIDE
N_CAND = MAX_SIDE + 1
DETR_OBS_DIM = (N_TOKENS * DETR_TOKEN_DIM + MAX_SIDE * N_CAND * PAIR_DIM
                + MAX_SIDE * MAX_SIDE * BB_PAIR_DIM + 2 * MAX_SIDE)
TASK_AGE_SCALE_S = 60.0
LEAGUE_CACHE_CAP = 12


def unpack_obs(obs):
    """(..., OBS_DIM) -> tokens (..., 20, TOKEN_DIM), pairs (..., 10, 10, PAIR_DIM), blue_present (..., 10),
    red_alive (..., 10). Works on numpy arrays and torch tensors."""
    lead = obs.shape[:-1]
    a = N_TOKENS * TOKEN_DIM
    b = a + MAX_SIDE * MAX_SIDE * PAIR_DIM
    tokens = obs[..., :a].reshape(*lead, N_TOKENS, TOKEN_DIM)
    pairs = obs[..., a:b].reshape(*lead, MAX_SIDE, MAX_SIDE, PAIR_DIM)
    return tokens, pairs, obs[..., b:b + MAX_SIDE], obs[..., b + MAX_SIDE:b + 2 * MAX_SIDE]


def unpack_detr_obs(obs, dims=(DETR_TOKEN_DIM, PAIR_DIM, BB_PAIR_DIM)):
    """(..., DETR_OBS_DIM) -> tokens (..., 20, 14), br_pairs (..., 10, 11, 10), bb_pairs (..., 10, 10, 4),
    blue_present (..., 10), red_alive (..., 10). Works on numpy arrays and torch tensors."""
    lead = obs.shape[:-1]
    a = N_TOKENS * dims[0]
    b = a + MAX_SIDE * N_CAND * dims[1]
    c = b + MAX_SIDE * MAX_SIDE * dims[2]
    tokens = obs[..., :a].reshape(*lead, N_TOKENS, dims[0])
    br_pairs = obs[..., a:b].reshape(*lead, MAX_SIDE, N_CAND, dims[1])
    bb_pairs = obs[..., b:c].reshape(*lead, MAX_SIDE, MAX_SIDE, dims[2])
    return tokens, br_pairs, bb_pairs, obs[..., c:c + MAX_SIDE], obs[..., c + MAX_SIDE:c + 2 * MAX_SIDE]


def observe_commander(
    env: TeamDogfightEnv,
    team: str = "blue",
    nav_enabled: bool = False,
    navigating: dict | None = None,
    task_age_s: dict | None = None,
    side_cap: int = MAX_SIDE,
    obs_noise_std: float = 0.0,
    noise_rng: np.random.Generator | None = None,
    history=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Build structured commander observations from `team`'s perspective for any `side_cap >= max(n_own, n_opp)`.

    When `team == 'blue'`, `side_cap == 10` and `obs_noise_std == 0`, concatenating
    `[tokens.ravel(), br_pairs.ravel(), (bb_pairs.ravel(),) own_present, opp_alive]` matches the flat
    observation layout of Exp 26 / Exp 27 bit-for-bit.
    """
    own_list = list(env.blue) if team == "blue" else list(env.red)
    opp_list = list(env.red) if team == "blue" else list(env.blue)
    n_own, n_opp = len(own_list), len(opp_list)
    if side_cap < max(n_own, n_opp):
        raise ValueError(f"side_cap ({side_cap}) < max(n_own={n_own}, n_opp={n_opp})")

    navigating = navigating or {}
    task_age_s = task_age_s or {}
    if history is not None:
        if obs_noise_std:
            raise ValueError("Observation noise is only supported for legacy checkpoints")
        return history.observe(env, own_list, opp_list, navigating, task_age_s, side_cap)
    tok_dim = DETR_TOKEN_DIM if nav_enabled else TOKEN_DIM
    n_cand = side_cap + 1 if nav_enabled else side_cap

    tokens = np.zeros((2 * side_cap, tok_dim), np.float32)
    br_pairs = np.zeros((side_cap, n_cand, PAIR_DIM), np.float32)
    bb_pairs = np.zeros((side_cap, side_cap, BB_PAIR_DIM), np.float32) if nav_enabled else None
    own_present = np.zeros(side_cap, np.float32)
    opp_alive = np.zeros(side_cap, np.float32)

    st = {a: read_state(env.fdms[a]) for a in env.sim_agents if a in env._alive and a in env.fdms}
    living_own = [a for a in own_list if a in st]
    if not living_own:
        return tokens, br_pairs, bb_pairs, own_present, opp_alive

    ref = living_own[0]
    pos = {a: relative_ned(st[ref], s)[:2] for a, s in st.items()}
    centre = np.mean([pos[a] for a in living_own], axis=0)
    hdg = np.arctan2(
        np.mean([np.sin(st[a]["psi"]) for a in living_own]),
        np.mean([np.cos(st[a]["psi"]) for a in living_own]),
    )
    c, s_ = np.cos(hdg), np.sin(hdg)
    alt_own = np.mean([st[a]["alt"] for a in living_own])
    energy = {a: x["alt"] + (x["vt_fps"] ** 2) / (2 * 32.174) for a, x in st.items()}
    e_own = np.mean([energy[a] for a in living_own])

    for k, a in enumerate(own_list + opp_list):
        is_own = k < n_own
        slot = k if is_own else side_cap + (k - n_own)
        if a not in st:
            continue
        x = st[a]
        dn, de = pos[a] - centre
        fwd, right = dn * c + de * s_, -dn * s_ + de * c
        rel = x["psi"] - hdg
        base = [
            float(is_own), 1.0, fwd / 1e5, right / 1e5, (x["alt"] - alt_own) / 2e4,
            x["alt"] / 4e4, np.sin(rel), np.cos(rel), x["theta"] / (np.pi / 2), x["vc_kts"] / 1000.0,
            (energy[a] - e_own) / 3e4, x["phi"] / np.pi,
        ]
        if nav_enabled:
            if is_own:
                base += [
                    float(navigating.get(a, False)),
                    min(task_age_s.get(a, 0.0), TASK_AGE_SCALE_S) / TASK_AGE_SCALE_S,
                ]
            else:
                base += [0.0, 0.0]
        tokens[slot] = base

    on_target: dict[str | None, int] = {}
    for a in living_own:
        if nav_enabled and navigating.get(a, False):
            continue
        t = env._targets.get(a)
        on_target[t] = on_target.get(t, 0) + 1

    for i, a in enumerate(own_list):
        own_present[i] = float(a in st)
    for j, e in enumerate(opp_list):
        opp_alive[j] = float(e in st)

    vel = {
        a: np.array([
            env.fdms[a]["velocities/v-north-fps"],
            env.fdms[a]["velocities/v-east-fps"],
            env.fdms[a]["velocities/v-down-fps"],
        ])
        for a in st
    }

    for i, a in enumerate(own_list):
        if a not in st:
            continue
        a_nav = nav_enabled and navigating.get(a, False)
        na = nose_ned(st[a]["phi"], st[a]["theta"], st[a]["psi"])
        for j, e in enumerate(opp_list):
            if e not in st:
                continue
            los = relative_ned(st[a], st[e])
            d = float(np.linalg.norm(los)) + 1e-6
            ne = nose_ned(st[e]["phi"], st[e]["theta"], st[e]["psi"])
            ata_own = np.arccos(np.clip(na @ los / d, -1, 1))
            ata_opp = np.arccos(np.clip(-ne @ los / d, -1, 1))
            closure = float((vel[a] - vel[e]) @ los / d)
            is_cur = float((not a_nav) and env._targets.get(a) == e)
            br_pairs[i, j] = [
                d / 1e5, np.log(d / 1000.0) / 5.0, ata_own / np.pi, ata_opp / np.pi, closure / 2000.0,
                (st[e]["alt"] - st[a]["alt"]) / 2e4, is_cur, on_target.get(e, 0) / 5.0,
                float(env._kill_ctr.get((a, e), 0.0)) / 5.0, float(env._kill_ctr.get((e, a), 0.0)) / 5.0,
            ]
        if nav_enabled:
            for k, a2 in enumerate(own_list):
                if k == i or a2 not in st:
                    continue
                los = relative_ned(st[a], st[a2])
                d = float(np.linalg.norm(los)) + 1e-6
                closure = float((vel[a] - vel[a2]) @ los / d)
                bb_pairs[i, k] = [
                    d / 1e5, np.log(d / 1000.0) / 5.0, closure / 2000.0,
                    (st[a2]["alt"] - st[a]["alt"]) / 2e4,
                ]

    if obs_noise_std > 0.0:
        rng = noise_rng if noise_rng is not None else np.random.default_rng()
        alive_tok = np.concatenate([own_present, opp_alive]) > 0
        if alive_tok.any():
            tokens[alive_tok, 2:12] += rng.normal(0.0, obs_noise_std, size=(int(alive_tok.sum()), 10)).astype(np.float32)
        own_m = own_present[:, None] > 0
        opp_m = opp_alive[None, :] > 0
        br_mask = own_m & opp_m
        if br_mask.any():
            br_pairs[:, :side_cap, :6] += (
                rng.normal(0.0, obs_noise_std, size=(side_cap, side_cap, 6)).astype(np.float32)
                * br_mask[:, :, None]
            )
        if nav_enabled and bb_pairs is not None:
            bb_mask = own_m & (own_present[None, :] > 0) & (~np.eye(side_cap, dtype=bool))
            if bb_mask.any():
                bb_pairs += (
                    rng.normal(0.0, obs_noise_std, size=bb_pairs.shape).astype(np.float32)
                    * bb_mask[:, :, None]
                )

    return tokens, br_pairs, bb_pairs, own_present, opp_alive


def target_order(values, enemies):
    """Read normalized enemy slots in descending logit order, skipping padding."""
    return [enemies[j] for v in values if 0 <= (j := round(float(v) * MAX_SIDE)) < len(enemies)]


class DualCommanderTeamEnv(TeamDogfightEnv):
    """TeamDogfightEnv subclass adding optional Red commander targets, Red Dubins navigation overrides,
    and optional symmetric `alpha = 0.25` actuator lag on Red (matching Blue's BaseEnv.step filter).

    When `red_commander_targets is None`, `red_nav_actions` is empty, and `symmetric_red_lag=False`,
    behavior is 100% identical to TeamDogfightEnv.
    """

    def __init__(self, *args, symmetric_red_lag: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.symmetric_red_lag = bool(symmetric_red_lag)
        self.red_commander_targets: dict[str, str | None] | None = None
        self.red_nav_actions: dict[str, np.ndarray] = {}
        self._red_actual_actions: dict[str, list[float]] = {}
        self.target_orders: dict[str, list[str]] = {}  # stacked commanders: next targets when the commanded one dies

    def reset(self, *args, **kwargs):
        self._red_actual_actions = {}
        self.red_nav_actions = {}
        self.target_orders = {}
        return super().reset(*args, **kwargs)

    direct_nav = False

    def _get_initial_conditions(self):
        return commander_starts(self) if self.formation_style == "commander" else super()._get_initial_conditions()

    def _min_sep_ft(self):
        return self.MIN_START_SEP_FT if self.formation_style == "commander" else super()._min_sep_ft()

    def _control_alpha(self, agent):
        return 1.0 if self.direct_nav and self.commander_targets.get(agent, False) is None else 0.25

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
            cmd_map = self.commander_targets if self.team[a] == "blue" else self.red_commander_targets
            if cmd_map is not None:
                new = next((e for e in [cmd_map.get(a), *self.target_orders.get(a, ())] if e in enemies), None)
                if new is None:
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

    def _apply_red_controls(self, r: str, action):
        """Write a 4-dim [-1, 1] control vector to Red FDM `r`, applying Blue's alpha=0.25 lag if enabled."""
        if self.symmetric_red_lag:
            if r not in self._red_actual_actions:
                self._red_actual_actions[r] = self._initial_actuator_state()
            alpha = 1.0 if self.direct_nav and r in self.red_nav_actions else 0.25
            act_dim = min(self.action_dim, len(action))
            for i in range(act_dim):
                self._red_actual_actions[r][i] = alpha * float(action[i]) + (1.0 - alpha) * self._red_actual_actions[r][i]
            cmd = self._red_actual_actions[r]
        else:
            cmd = action
        f = self.fdms[r]
        f["fcs/aileron-cmd-norm"] = float(cmd[0])
        f["fcs/elevator-cmd-norm"] = float(cmd[1])
        f["fcs/throttle-cmd-norm[0]"] = float((cmd[2] + 1.0) / 2.0)
        if self.use_rudder and len(cmd) > 3:
            f["fcs/rudder-cmd-norm"] = float(np.clip(cmd[3], -1.0, 1.0))

    def _drive_reds(self):
        if not self.red_nav_actions and not self.symmetric_red_lag:
            return super()._drive_reds()
        for r in self.red:
            if r not in self._alive:
                continue
            if r in self.red_nav_actions:
                self._apply_red_controls(r, self.red_nav_actions[r])
                continue
            if self._targets.get(r) is None:
                continue
            if self._red_kind == "bots":
                blues = [b for b in self.blue if b in self._alive]
                own = self._ecef(r)
                d = {b: np.linalg.norm(self._ecef(b) - own) for b in blues}
                threat = min(blues, key=d.get)
                behavior, state = self._red_bots[r]
                if behavior in self.PURSUIT_BEHAVIORS:
                    cmd = state.step(self.fdms[r], self.fdms[threat])
                    f = self.fdms[r]
                    f["fcs/aileron-cmd-norm"], f["fcs/elevator-cmd-norm"] = cmd["aileron"], cmd["elevator"]
                    f["fcs/rudder-cmd-norm"], f["fcs/throttle-cmd-norm[0]"] = cmd["rudder"], cmd["throttle"]
                    continue
                self.scripted_controls(self.fdms[r], self.fdms[threat], behavior, state, d[threat])
                continue
            obs = self._get_obs(r)
            action, _ = self._red_policy.predict(obs, deterministic=self.red_deterministic)
            self._apply_red_controls(r, action)


def load_team_env_config(name_or_path: str):
    """Load an experiment config for TeamDogfightEnv rules + `team` geometry/shared_damage settings without
    requiring predecessor `init_from_checkpoint` / `pool_history` training directories to exist on disk."""
    cfg = load_experiment_config(name_or_path, eval_only=True)
    path = Path(name_or_path)
    if not path.exists():
        path = ENV_CONFIG_DIR / f"{name_or_path}.yaml"
    raw = yaml.safe_load(path.read_text())
    cfg.team = raw.get("team")
    return cfg


def team_env_kwargs(cfg, ccfg):
    """TeamDogfightEnv settings from the team experiment config (training rules: collision radius, out of bounds)."""
    t = cfg.team or {}
    return dict(reward_weights=cfg.reward_weights, offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
                offensive_gate_span_ft=cfg.offensive_gate_span_ft, symmetric_wez=True, ic_mode="mixed",
                temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version, use_rudder=cfg.use_rudder,
                tracking_steps_to_win=cfg.tracking_steps_to_win, engagement_rules=cfg.engagement_rules,
                opp_lock_deg=cfg.opp_lock_deg, proximity_all_aspects=cfg.proximity_all_aspects,
                collision_risk=cfg.collision_risk, collision_radius_ft=cfg.collision_radius_ft,
                proximity_inner_ft=cfg.proximity_inner_ft, proximity_outer_ft=cfg.proximity_outer_ft,
                cpa_full_ft=cfg.cpa_full_ft, cpa_zero_ft=cfg.cpa_zero_ft, bot_wez=cfg.bot_wez,
                scripted_behaviors=cfg.scripted_behaviors, scripted_weights=cfg.scripted_weights,
                kill_rule=cfg.kill_rule, kill_area_ref_m2=cfg.kill_area_ref_m2, info_mode="episode",
                team_kill_share=t.get("team_kill_share", 50.0), team_death_share=t.get("team_death_share", -50.0),
                team_win_bonus=t.get("team_win_bonus", 100.0), episode_time_s=t.get("episode_time_s", 450.0),
                retarget_s=tuple(t.get("retarget_s", (10.0, 20.0))),
                target_mix=tuple(t.get("target_mix", (0.5, 0.25, 0.25))),
                time_penalty_ratio=t.get("time_penalty_ratio", False), ic_mix=t.get("ic_mix"),
                ic_noise=t.get("ic_noise"), energy_advantage=t.get("energy_advantage"),
                shared_damage=t.get("shared_damage", False), offtarget_wez=t.get("offtarget_wez", 0.0),
                danger_others=t.get("danger_others", 0.0), proximity_others=t.get("proximity_others", 0.0))


def time_penalty_rate(blue, red):
    """Signed reward per second by live team advantage."""
    if not blue or not red:
        return 0.0
    ratio = (blue - red) / max(blue, red)
    for threshold, rate in ((0.6, -0.004), (0.4, -0.003), (0.2, -0.002), (0.1, -0.001), (0, -0.0005)):
        if ratio >= threshold:
            return rate
    if ratio <= -0.4:
        return 0.0005
    return 0.0 if ratio <= -0.2 else -0.00025


class CommanderEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, commander_config, seed=None, eval_rules=False, league_pool_dir=None):
        if seed is not None:
            np.random.seed(seed)
        self.ccfg = load_commander_config(commander_config) if isinstance(commander_config, str) else commander_config
        self.cfg = load_team_env_config(self.ccfg.env_config)
        self._kw = team_env_kwargs(self.cfg, self.ccfg)
        if eval_rules:
            self._kw["collision_radius_ft"] = self.cfg.eval_radius_ft()
        self._obs_dim = DETR_OBS_DIM if self.ccfg.nav_enabled else OBS_DIM
        if self.ccfg.stacked:
            self._obs_dim = N_TOKENS * (DIMS[0] + 1) + MAX_SIDE * (N_CAND * DIMS[1] + MAX_SIDE * DIMS[2])
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self._obs_dim,), np.float32)
        if self.ccfg.nav_enabled:
            self.action_space = gym.spaces.Tuple(
                [gym.spaces.Discrete(N_CAND)] * MAX_SIDE
                + [gym.spaces.Box(-1.0, 1.0, (NAV_PARAM_DIM,), np.float32)] * MAX_SIDE
            )
        else:
            self.action_space = gym.spaces.Tuple([gym.spaces.Discrete(MAX_SIDE)] * MAX_SIDE)
        self.blue_policy = load_policy(self.ccfg.blue_policy)
        w = np.asarray(self.ccfg.red_weights or [1.0] * len(self.ccfg.reds), dtype=float)
        self._red_probs = w / w.sum()
        self._pools = {}
        for r in self.ccfg.reds:
            if r["kind"] == "league":
                d = tempfile.mkdtemp(prefix="commander_red_")
                dest = os.path.join(d, "snap_000000000001.pt")
                if os.name == "nt":
                    import shutil
                    shutil.copyfile(r["path"], dest)
                else:
                    os.symlink(os.path.abspath(r["path"]), dest)
                self._pools[r["name"]] = d
        self._envs = {}
        self.env = None
        self.red = None
        self.force_sizes = None
        self.force_red = None
        # Commander league state (Exp 31)
        self.league_pool_dir = league_pool_dir
        self._league_cache: OrderedDict[str, object] = OrderedDict()
        self._league_rng = np.random.default_rng(seed if seed is not None else 0)
        self._red_cmd_kind: str | None = None
        self._red_cmd_net = None
        self._red_cmd_baseline = None
        self._red_navigating: dict[str, bool] = {}
        self._red_task_age_s: dict[str, float] = {}
        self._red_prev_task: dict[str, str | None] = {}
        self._red_nav_followers: dict[str, NavDubinsFollower] = {}
        self._pool_count = 0

    # ------------------------------------------------------------------ setup
    def _team_env(self, nb, nr):
        if (nb, nr) not in self._envs:
            sym_lag = bool((self.ccfg.league or {}).get("symmetric_red_lag", False))
            e = DualCommanderTeamEnv(
                n_blue=nb, n_red=nr, red_mix={"bots": 1.0}, symmetric_red_lag=sym_lag, **self._kw
            )
            e.direct_nav = self.ccfg.stacked
            e.formation_style = self.ccfg.formation_style
            self._envs[(nb, nr)] = e
        return self._envs[(nb, nr)]

    def _draw_size(self):
        c = self.ccfg
        lo, hi = c.small if np.random.random() < c.p_small else c.large
        return int(np.random.randint(lo, hi + 1))

    def _draw_sizes(self):
        sm = self.ccfg.size_mix
        if not sm:
            return self._draw_size(), self._draw_size()
        keys = ["even", "close", "wide"]
        probs = np.array([float(sm.get(k, 0.0)) for k in keys], dtype=float)
        probs /= probs.sum()
        kind = keys[int(np.random.choice(len(keys), p=probs))]
        lo, hi = int(self.ccfg.small[0]), int(self.ccfg.large[1])
        if kind == "even":
            n = int(np.random.randint(max(2, lo), hi + 1))
            return n, n
        if kind == "close":
            nb = int(np.random.randint(max(2, lo), hi + 1))
            deltas = [d for d in (-2, -1, 1, 2) if lo <= nb + d <= hi]
            nr = nb + int(np.random.choice(deltas))
            return nb, nr
        return self._draw_size(), self._draw_size()

    def _set_red(self, env, red):
        kinds = {"league": [1.0, 0.0, 0.0], "anchor": [0.0, 1.0, 0.0], "bots": [0.0, 0.0, 1.0]}[red["kind"]]
        env.red_mix = np.asarray(kinds)
        env.league_pool_dir = self._pools.get(red["name"], "")
        env.red_anchor_paths = (red["path"],) if red["kind"] == "anchor" else ()

    def _list_league_snapshots(self) -> list[str]:
        if not self.league_pool_dir or not os.path.isdir(self.league_pool_dir):
            return []
        return sorted(glob.glob(os.path.join(self.league_pool_dir, "snap_*.pt")))

    def _load_league_snapshot(self, path: str):
        if path in self._league_cache:
            self._league_cache.move_to_end(path)
            return self._league_cache[path]
        from tasks.dogfight_sf_scratch.commander.model import load_commander

        net = load_commander(path)
        self._league_cache[path] = net
        while len(self._league_cache) > LEAGUE_CACHE_CAP:
            self._league_cache.popitem(last=False)
        return net

    def _sample_red_commander(self):
        lg = self.ccfg.league
        self._red_cmd_kind = None
        self._red_cmd_net = None
        self._red_cmd_baseline = None
        self._red_navigating = {r: False for r in self.env.red}
        self._red_task_age_s = {r: 0.0 for r in self.env.red}
        self._red_prev_task = {r: None for r in self.env.red}
        self._red_nav_followers = {}
        if not lg:
            self.env.red_commander_targets = None
            return

        snaps = self._list_league_snapshots()
        self._pool_count = len(snaps)
        kinds = ["selfplay", "hungarian", "nearest", "rule"]
        weights = np.array([float(lg.get(k, 0.0)) for k in kinds], dtype=float)
        if not snaps:
            weights[0] = 0.0
        if weights.sum() <= 0:
            chosen = "rule"
        else:
            chosen = kinds[int(np.random.choice(len(kinds), p=weights / weights.sum()))]
        self._red_cmd_kind = chosen

        if chosen == "selfplay":
            latest_share = float(lg.get("latest_share", 0.5))
            if len(snaps) > 3 and np.random.random() < latest_share:
                pool = snaps[-3:]
            else:
                pool = snaps
            path = pool[int(np.random.randint(len(pool)))]
            self._red_cmd_net = self._load_league_snapshot(path)
            if getattr(self._red_cmd_net, "nav_enabled", False):
                self._red_nav_followers = {
                    r: NavDubinsFollower(
                        stacked=getattr(self._red_cmd_net, 'stacked', False),
                        floor_ft=self.env.crash_alt_ft,
                        speed_fps=self.ccfg.nav_speed_fps,
                        alt_band_ft=self.ccfg.nav_alt_band_ft,
                        dpsi_deg=self.ccfg.nav_dpsi_deg,
                    )
                    for r in self.env.red
                }
            self.env.red_commander_targets = {}
        elif chosen == "hungarian":
            self._red_cmd_baseline = make_baseline_commander("hungarian")
            self.env.red_commander_targets = {}
        elif chosen == "nearest":
            self._red_cmd_baseline = make_baseline_commander("rule_nearest")
            self.env.red_commander_targets = {}
        else:
            self._red_cmd_baseline = make_baseline_commander("rule_mixed")
            self.env.red_commander_targets = {}

    def _decide_red_commander(self):
        if self._red_cmd_kind is None:
            return
        env = self.env
        dt_dec = self.ccfg.decision_steps / 15.0
        if self._red_cmd_baseline is not None:
            env.red_commander_targets = self._red_cmd_baseline.select_targets(env, "red", self._league_rng)
            return

        net = self._red_cmd_net
        red_nav = bool(getattr(net, "nav_enabled", False))
        tokens, br, bb, own_p, opp_a = observe_commander(
            env, team="red", nav_enabled=red_nav, history=self._red_history,
            navigating=self._red_navigating, task_age_s=self._red_task_age_s, side_cap=MAX_SIDE,
        )
        red_det = bool((self.ccfg.league or {}).get("red_deterministic", True))
        disc, cont = net.act_structured(tokens, br, bb, own_p, opp_a, deterministic=red_det, allow_nav=red_nav)
        alive_blue = {b for b in env.blue if b in env._alive}
        targets = {}
        for i, r in enumerate(env.red):
            j = int(disc[i])
            if red_nav and j == NAV_CHOICE:
                if r in env._alive:
                    was = self._red_navigating.get(r, False)
                    self._red_navigating[r] = True
                    self._red_task_age_s[r] = (self._red_task_age_s.get(r, 0.0) + dt_dec) if was else dt_dec
                    self._red_prev_task[r] = "nav"
                    self._red_nav_followers[r].set_command(env.fdms[r], cont[i])
                targets[r] = None
            else:
                ok = j < len(env.blue) and env.blue[j] in alive_blue
                chosen = env.blue[j] if ok else None
                if r in env._alive and red_nav:
                    self._red_navigating[r] = False
                    prev = self._red_prev_task.get(r)
                    self._red_task_age_s[r] = (
                        (self._red_task_age_s.get(r, 0.0) + dt_dec) if (prev == chosen and chosen is not None) else dt_dec
                    )
                    self._red_prev_task[r] = chosen
                targets[r] = chosen
                if self._red_history:
                    env.target_orders[r] = target_order(cont[i], env.blue)
        env.red_commander_targets = targets

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
            self._league_rng = np.random.default_rng(seed ^ 0x5A5A5A5A)
        if self.env is not None:
            self.env.fdms = {}
        nb, nr = self.force_sizes or self._draw_sizes()
        self.env = self._team_env(nb, nr)
        names = [r["name"] for r in self.ccfg.reds]
        self.red = (self.ccfg.reds[names.index(self.force_red)] if self.force_red
                    else self.ccfg.reds[np.random.choice(len(names), p=self._red_probs)])
        self._set_red(self.env, self.red)
        self.env.commander_targets = {}
        self.env.red_commander_targets = {} if self.ccfg.league else None
        self._obs, _ = self.env.reset()
        self._start_dist = min(float(np.linalg.norm(self.env._ecef(b) - self.env._ecef(r))) for b in self.env.blue for r in self.env.red)
        self._sample_red_commander()
        self._red_history = CommanderHistory(self._red_nav_followers) if getattr(self._red_cmd_net, "stacked", False) else None
        self._lost = (0, 0)
        self._time_penalty = 0.0
        self._prev_blue_fc = 0
        self._choices = self._invalid = 0
        self._navigating = {b: False for b in self.env.blue}
        self._task_age_s = {b: 0.0 for b in self.env.blue}
        self._prev_task = {b: None for b in self.env.blue}
        self._nav_choices = self._engage_choices = self._target_switches = 0
        self._nav_age_sum, self._nav_age_count = 0.0, 0
        if self.ccfg.nav_enabled:
            self._nav_followers = {
                b: NavDubinsFollower(
                    stacked=self.ccfg.stacked,
                    floor_ft=self.env.crash_alt_ft,
                    speed_fps=self.ccfg.nav_speed_fps,
                    alt_band_ft=self.ccfg.nav_alt_band_ft,
                    dpsi_deg=self.ccfg.nav_dpsi_deg,
                )
                for b in self.env.blue
            }
        else:
            self._nav_followers = {}
        self.history = CommanderHistory(self._nav_followers) if self.ccfg.stacked else None
        self.formation = FormationReward(self.env, self.ccfg.r_formation) if self.ccfg.r_formation else None
        return self._observe(), {}

    def step(self, action):
        env = self.env
        alive_red = [r for r in env.red if r in env._alive]
        dt_dec = self.ccfg.decision_steps / 15.0
        targets = {}
        for i, b in enumerate(env.blue):
            j = int(action[i])
            if self.ccfg.nav_enabled and j == NAV_CHOICE:
                if b in env._alive:
                    self._choices += 1
                    self._nav_choices += 1
                    was_nav = self._navigating.get(b, False)
                    self._navigating[b] = True
                    self._task_age_s[b] = (self._task_age_s.get(b, 0.0) + dt_dec) if was_nav else dt_dec
                    self._prev_task[b] = "nav"
                    self._nav_followers[b].set_command(env.fdms[b], action[MAX_SIDE + i])
                targets[b] = None
            else:
                ok = j < len(env.red) and env.red[j] in alive_red
                chosen = env.red[j] if ok else None
                if b in env._alive:
                    self._choices += 1
                    self._invalid += not ok
                    if self.ccfg.nav_enabled:
                        if self._navigating.get(b, False):
                            self._nav_age_sum += self._task_age_s.get(b, 0.0)
                            self._nav_age_count += 1
                        self._navigating[b] = False
                        prev = self._prev_task.get(b)
                        self._engage_choices += 1
                        if prev is not None and prev != "nav" and chosen is not None and chosen != prev:
                            self._target_switches += 1
                        self._task_age_s[b] = (
                            (self._task_age_s.get(b, 0.0) + dt_dec) if (prev == chosen and chosen is not None) else dt_dec
                        )
                        self._prev_task[b] = chosen
                targets[b] = chosen
                if self.ccfg.stacked:
                    env.target_orders[b] = target_order(action[MAX_SIDE + i], env.red)
        env.commander_targets = targets
        self._decide_red_commander()
        env._update_targets()
        reward, done = 0.0, False
        blue_alive, red_alive = env.n_blue - self._lost[0], env.n_red - self._lost[1]
        steps = 0
        for _ in range(self.ccfg.decision_steps):
            if not env.agents:
                done = True
                break
            acts = {}
            for a in env.agents:
                if self.ccfg.nav_enabled and self._navigating.get(a, False):
                    acts[a] = self._nav_followers[a].step_nav(env.fdms[a])
                else:
                    acts[a] = self.blue_policy.predict(self._obs[a], deterministic=self.ccfg.blue_deterministic)[0]
            if self._red_nav_followers:
                env.red_nav_actions = {
                    r: self._red_nav_followers[r].step_nav(env.fdms[r])
                    for r in env.red
                    if r in env._alive and self._red_navigating.get(r, False)
                }
            else:
                env.red_nav_actions = {}
            self._obs, _, _, _, _ = env.step(acts)
            steps += 1
            st = env.team_stats
            bfc = st.get("blue_friendly_collisions", 0)
            reward += (self.ccfg.r_red_lost * (st["red_lost"] - self._lost[1])
                       + self.ccfg.r_blue_lost * (st["blue_lost"] - self._lost[0])
                       + self.ccfg.r_blue_friendly_collision * (bfc - self._prev_blue_fc))
            self._lost = (st["blue_lost"], st["red_lost"])
            self._prev_blue_fc = bfc
        done = done or not env.agents
        if self.ccfg.team_time_penalty:
            penalty = time_penalty_rate(blue_alive, red_alive) * steps / 15.0
            reward += penalty
            self._time_penalty += penalty
        if self.formation and not done:
            reward += self.formation.step()
        info = {}
        if done:
            if self.ccfg.nav_enabled:
                for b in env.blue:
                    if self._navigating.get(b, False):
                        self._nav_age_sum += self._task_age_s.get(b, 0.0)
                        self._nav_age_count += 1
            st = env.team_stats
            outcome = team_outcome(st, env.n_blue, env.n_red)
            timeout = outcome == "draw" and st["blue_lost"] < env.n_blue and st["red_lost"] < env.n_red
            reward += {"win": self.ccfg.r_win, "loss": self.ccfg.r_loss}.get(outcome, self.ccfg.r_timeout if timeout else 0.0)
            info["episode_extra_stats"] = self._stats(outcome, timeout)
        obs = self._observe() if not done else np.zeros(self._obs_dim, np.float32)
        return obs, float(reward), done, False, info

    def _stats(self, outcome, timeout):
        env, st = self.env, self.env.team_stats
        size = "large" if max(env.n_blue, env.n_red) > self.ccfg.small[1] else "small"
        bal = "even" if env.n_blue == env.n_red else ("outnumbering" if env.n_blue > env.n_red else "outnumbered")
        out = {"cmd/win": float(outcome == "win"), "cmd/loss": float(outcome == "loss"), "cmd/timeout": float(timeout),
               "cmd/blue_lost_frac": st["blue_lost"] / env.n_blue, "cmd/red_lost_frac": st["red_lost"] / env.n_red,
               "cmd/blue_friendly_collisions": float(st.get("blue_friendly_collisions", 0)),
               "cmd/red_friendly_collisions": float(st.get("red_friendly_collisions", 0)),
               "cmd/invalid_choice_share": self._invalid / max(self._choices, 1),
               "cmd/episode_s": float(env._sim_time()), "cmd/n_blue": float(env.n_blue), "cmd/n_red": float(env.n_red)}
        if self.ccfg.nav_enabled:
            out["cmd/nav_share"] = self._nav_choices / max(self._choices, 1)
            out["cmd/nav_age_mean"] = self._nav_age_sum / max(self._nav_age_count, 1)
            out["cmd/target_switch_rate"] = self._target_switches / max(self._engage_choices, 1)
        if self.ccfg.team_time_penalty:
            out["cmd/time_penalty"] = self._time_penalty
        if self.formation:
            out.update(self.formation.stats())
            if env._active_ic_kind in ("pairs", "pincer"):
                out[f"cmd/start_nearest_enemy_ft_{env._active_ic_kind}"] = self._start_dist
        for tag in (f"size_{size}", f"bal_{bal}", f"red_{self.red['name']}"):
            out[f"cmd/{tag}_win"] = float(outcome == "win")
        if self._red_cmd_kind is not None:
            out[f"cmd/opp_{self._red_cmd_kind}_win"] = float(outcome == "win")
            out["cmd/pool_size"] = float(self._pool_count)
        return out

    # ------------------------------------------------------------------ observation
    def _observe(self):
        nav = self.ccfg.nav_enabled
        tokens, br_pairs, bb_pairs, blue_present, red_alive = observe_commander(
            self.env, team="blue", nav_enabled=nav, history=self.history,
            navigating=self._navigating, task_age_s=self._task_age_s, side_cap=MAX_SIDE,
        )
        parts = [tokens.ravel(), br_pairs.ravel()]
        if nav:
            parts.append(bb_pairs.ravel())
        parts += [blue_present, red_alive]
        return np.concatenate(parts).astype(np.float32)
