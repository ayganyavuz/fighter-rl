"""The commander's environment (Exp 26): a single Sample Factory agent that assigns a target to every blue aircraft of a
TeamDogfightEnv every `decision_steps` env steps. The blues fly the frozen team policy (Exp 25 T4) towards their
assigned targets, the reds fly one red team per episode (a team-trained policy, a 1v1 anchor or bots) with the env's
rule-based target assigner.

Observation (flat, OBS_DIM): MAX_SIDE blue then MAX_SIDE red aircraft tokens (TOKEN_DIM each, zero when absent or dead),
MAX_SIDE x MAX_SIDE (blue, red) pair features (PAIR_DIM each), then the blue-present and red-alive masks. Positions and
headings are relative to the living blues' centroid and mean heading, so the picture does not depend on where or which
way the fight happens. unpack_obs() splits the vector back (the model uses it).

Action: one target slot (0 .. MAX_SIDE - 1) per blue slot (gymnasium Tuple of Discrete). The model masks dead / absent
reds; the env still guards: a blue whose chosen red is not a living enemy goes for its nearest living enemy.

Reward: r_red_lost per red lost, r_blue_lost per blue lost (shot, crash, collision), r_win / r_loss / r_timeout at the end.
"""

import os
import tempfile

import gymnasium as gym
import numpy as np

from tasks.dogfight_sf_scratch.commander.config import load_commander_config
from tasks.dogfight_sf_scratch.commander.nav_follower import NavDubinsFollower
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.observation import nose_ned, read_state, relative_ned
from tasks.dogfight_sf_scratch.policy_net import load_policy
from tasks.dogfight_sf_scratch.team_dogfight import TeamDogfightEnv
from tasks.dogfight_sf_scratch.team_env_wrapper import team_outcome

MAX_SIDE = 10
TOKEN_DIM = 12
PAIR_DIM = 10
N_TOKENS = 2 * MAX_SIDE
OBS_DIM = N_TOKENS * TOKEN_DIM + MAX_SIDE * MAX_SIDE * PAIR_DIM + 2 * MAX_SIDE

# Exp 27 (DETR + Dubins Navigation) layout constants
DETR_TOKEN_DIM = 14
BB_PAIR_DIM = 4
NAV_PARAM_DIM = 5
NAV_CHOICE = MAX_SIDE
N_CAND = MAX_SIDE + 1
DETR_OBS_DIM = (N_TOKENS * DETR_TOKEN_DIM + MAX_SIDE * N_CAND * PAIR_DIM
                + MAX_SIDE * MAX_SIDE * BB_PAIR_DIM + 2 * MAX_SIDE)
TASK_AGE_SCALE_S = 60.0


def unpack_obs(obs):
    """(..., OBS_DIM) -> tokens (..., 20, TOKEN_DIM), pairs (..., 10, 10, PAIR_DIM), blue_present (..., 10),
    red_alive (..., 10). Works on numpy arrays and torch tensors."""
    lead = obs.shape[:-1]
    a = N_TOKENS * TOKEN_DIM
    b = a + MAX_SIDE * MAX_SIDE * PAIR_DIM
    tokens = obs[..., :a].reshape(*lead, N_TOKENS, TOKEN_DIM)
    pairs = obs[..., a:b].reshape(*lead, MAX_SIDE, MAX_SIDE, PAIR_DIM)
    return tokens, pairs, obs[..., b:b + MAX_SIDE], obs[..., b + MAX_SIDE:b + 2 * MAX_SIDE]


def unpack_detr_obs(obs):
    """(..., DETR_OBS_DIM) -> tokens (..., 20, 14), br_pairs (..., 10, 11, 10), bb_pairs (..., 10, 10, 4),
    blue_present (..., 10), red_alive (..., 10). Works on numpy arrays and torch tensors."""
    lead = obs.shape[:-1]
    a = N_TOKENS * DETR_TOKEN_DIM
    b = a + MAX_SIDE * N_CAND * PAIR_DIM
    c = b + MAX_SIDE * MAX_SIDE * BB_PAIR_DIM
    tokens = obs[..., :a].reshape(*lead, N_TOKENS, DETR_TOKEN_DIM)
    br_pairs = obs[..., a:b].reshape(*lead, MAX_SIDE, N_CAND, PAIR_DIM)
    bb_pairs = obs[..., b:c].reshape(*lead, MAX_SIDE, MAX_SIDE, BB_PAIR_DIM)
    return tokens, br_pairs, bb_pairs, obs[..., c:c + MAX_SIDE], obs[..., c + MAX_SIDE:c + 2 * MAX_SIDE]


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
                ic_noise=t.get("ic_noise"), energy_advantage=t.get("energy_advantage"))


class CommanderEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, commander_config, seed=None, eval_rules=False):
        if seed is not None:
            np.random.seed(seed)
        self.ccfg = load_commander_config(commander_config) if isinstance(commander_config, str) else commander_config
        self.cfg = load_experiment_config(self.ccfg.env_config, eval_only=False)
        self._kw = team_env_kwargs(self.cfg, self.ccfg)
        if eval_rules:  # evaluations at the evaluation collision radius
            self._kw["collision_radius_ft"] = self.cfg.eval_radius_ft()
        self._obs_dim = DETR_OBS_DIM if self.ccfg.nav_enabled else OBS_DIM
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
        self._pools = {}  # league red teams: a one-snapshot pool dir each
        for r in self.ccfg.reds:
            if r["kind"] == "league":
                d = tempfile.mkdtemp(prefix="commander_red_")
                os.symlink(os.path.abspath(r["path"]), os.path.join(d, "snap_000000000001.pt"))
                self._pools[r["name"]] = d
        self._envs = {}
        self.env = None
        self.red = None
        self.force_sizes = None  # (n_blue, n_red) for evaluation; None = the config's draw
        self.force_red = None  # a red team name for evaluation

    # ------------------------------------------------------------------ setup
    def _team_env(self, nb, nr):
        if (nb, nr) not in self._envs:
            e = TeamDogfightEnv(n_blue=nb, n_red=nr, red_mix={"bots": 1.0}, **self._kw)
            e.formation_style = self.ccfg.formation_style
            self._envs[(nb, nr)] = e
        return self._envs[(nb, nr)]

    def _draw_size(self):
        c = self.ccfg
        lo, hi = c.small if np.random.random() < c.p_small else c.large
        return int(np.random.randint(lo, hi + 1))

    def _set_red(self, env, red):
        kinds = {"league": [1.0, 0.0, 0.0], "anchor": [0.0, 1.0, 0.0], "bots": [0.0, 0.0, 1.0]}[red["kind"]]
        env.red_mix = np.asarray(kinds)
        env.league_pool_dir = self._pools.get(red["name"], "")
        env.red_anchor_paths = (red["path"],) if red["kind"] == "anchor" else ()

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        if self.env is not None:
            self.env.fdms = {}  # free the finished episode's JSBSim instances (the env object stays cached)
        nb, nr = self.force_sizes or (self._draw_size(), self._draw_size())
        self.env = self._team_env(nb, nr)
        names = [r["name"] for r in self.ccfg.reds]
        self.red = (self.ccfg.reds[names.index(self.force_red)] if self.force_red
                    else self.ccfg.reds[np.random.choice(len(names), p=self._red_probs)])
        self._set_red(self.env, self.red)
        self.env.commander_targets = {}
        self._obs, _ = self.env.reset()
        self._lost = (0, 0)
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
                    floor_ft=self.env.crash_alt_ft,
                    speed_fps=self.ccfg.nav_speed_fps,
                    alt_band_ft=self.ccfg.nav_alt_band_ft,
                    dpsi_deg=self.ccfg.nav_dpsi_deg,
                )
                for b in self.env.blue
            }
        else:
            self._nav_followers = {}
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
                chosen = env.red[j] if ok else None  # None: the env falls back to the nearest living enemy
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
        env.commander_targets = targets
        env._update_targets()
        reward, done = 0.0, False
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
            self._obs, _, _, _, _ = env.step(acts)
            st = env.team_stats
            bfc = st.get("blue_friendly_collisions", 0)
            reward += (self.ccfg.r_red_lost * (st["red_lost"] - self._lost[1])
                       + self.ccfg.r_blue_lost * (st["blue_lost"] - self._lost[0])
                       + self.ccfg.r_blue_friendly_collision * (bfc - self._prev_blue_fc))
            self._lost = (st["blue_lost"], st["red_lost"])
            self._prev_blue_fc = bfc
        done = done or not env.agents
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
        for tag in (f"size_{size}", f"bal_{bal}", f"red_{self.red['name']}"):
            out[f"cmd/{tag}_win"] = float(outcome == "win")
        return out

    # ------------------------------------------------------------------ observation
    def _observe(self):
        env = self.env
        nav = self.ccfg.nav_enabled
        tok_dim = DETR_TOKEN_DIM if nav else TOKEN_DIM
        tokens = np.zeros((N_TOKENS, tok_dim), np.float32)
        pairs = np.zeros((MAX_SIDE, N_CAND if nav else MAX_SIDE, PAIR_DIM), np.float32)
        bb_pairs = np.zeros((MAX_SIDE, MAX_SIDE, BB_PAIR_DIM), np.float32) if nav else None
        blue_present = np.zeros(MAX_SIDE, np.float32)
        red_alive = np.zeros(MAX_SIDE, np.float32)
        st = {a: read_state(env.fdms[a]) for a in env.sim_agents if a in env._alive and a in env.fdms}
        blues = [b for b in env.blue if b in st]
        if not blues:
            return np.zeros(self._obs_dim, np.float32)
        ref = blues[0]
        pos = {a: relative_ned(st[ref], s)[:2] for a, s in st.items()}  # north / east of the first living blue (ft)
        centre = np.mean([pos[b] for b in blues], axis=0)
        hdg = np.arctan2(np.mean([np.sin(st[b]["psi"]) for b in blues]), np.mean([np.cos(st[b]["psi"]) for b in blues]))
        c, s_ = np.cos(hdg), np.sin(hdg)
        alt_b = np.mean([st[b]["alt"] for b in blues])
        energy = {a: x["alt"] + (x["vt_fps"] ** 2) / (2 * 32.174) for a, x in st.items()}
        e_b = np.mean([energy[b] for b in blues])
        for k, a in enumerate(list(env.blue) + list(env.red)):
            slot = k if k < env.n_blue else MAX_SIDE + (k - env.n_blue)
            if a not in st:
                continue
            x = st[a]
            dn, de = pos[a] - centre
            fwd, right = dn * c + de * s_, -dn * s_ + de * c  # in the blues' mean-heading frame
            rel = x["psi"] - hdg
            base = [float(env.team[a] == "blue"), 1.0, fwd / 1e5, right / 1e5, (x["alt"] - alt_b) / 2e4,
                    x["alt"] / 4e4, np.sin(rel), np.cos(rel), x["theta"] / (np.pi / 2), x["vc_kts"] / 1000.0,
                    (energy[a] - e_b) / 3e4, x["phi"] / np.pi]
            if nav:
                if env.team[a] == "blue":
                    base += [float(self._navigating.get(a, False)),
                             min(self._task_age_s.get(a, 0.0), TASK_AGE_SCALE_S) / TASK_AGE_SCALE_S]
                else:
                    base += [0.0, 0.0]
            tokens[slot] = base
        on_target = {}
        for b in blues:
            if nav and self._navigating.get(b, False):
                continue
            on_target[env._targets.get(b)] = on_target.get(env._targets.get(b), 0) + 1
        for i, b in enumerate(env.blue):
            blue_present[i] = float(b in st)
        for j, r in enumerate(env.red):
            red_alive[j] = float(r in st)
        vel = {a: np.array([env.fdms[a]["velocities/v-north-fps"], env.fdms[a]["velocities/v-east-fps"],
                            env.fdms[a]["velocities/v-down-fps"]]) for a in st}
        for i, b in enumerate(env.blue):
            if b not in st:
                continue
            b_nav = nav and self._navigating.get(b, False)
            nb_ = nose_ned(st[b]["phi"], st[b]["theta"], st[b]["psi"])
            for j, r in enumerate(env.red):
                if r not in st:
                    continue
                los = relative_ned(st[b], st[r])
                d = float(np.linalg.norm(los)) + 1e-6
                nr_ = nose_ned(st[r]["phi"], st[r]["theta"], st[r]["psi"])
                ata_b = np.arccos(np.clip(nb_ @ los / d, -1, 1))
                ata_r = np.arccos(np.clip(-nr_ @ los / d, -1, 1))
                closure = float((vel[b] - vel[r]) @ los / d)  # > 0: closing (ft/s)
                is_cur = float((not b_nav) and env._targets.get(b) == r)
                pairs[i, j] = [d / 1e5, np.log(d / 1000.0) / 5.0, ata_b / np.pi, ata_r / np.pi, closure / 2000.0,
                               (st[r]["alt"] - st[b]["alt"]) / 2e4, is_cur, on_target.get(r, 0) / 5.0,
                               float(env._kill_ctr.get((b, r), 0.0)) / 5.0, float(env._kill_ctr.get((r, b), 0.0)) / 5.0]
            if nav:
                for k, b2 in enumerate(env.blue):
                    if k == i or b2 not in st:
                        continue
                    los = relative_ned(st[b], st[b2])
                    d = float(np.linalg.norm(los)) + 1e-6
                    closure = float((vel[b] - vel[b2]) @ los / d)
                    bb_pairs[i, k] = [d / 1e5, np.log(d / 1000.0) / 5.0, closure / 2000.0,
                                      (st[b2]["alt"] - st[b]["alt"]) / 2e4]
        parts = [tokens.ravel(), pairs.ravel()]
        if nav:
            parts.append(bb_pairs.ravel())
        parts += [blue_present, red_alive]
        return np.concatenate(parts).astype(np.float32)
