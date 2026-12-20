"""Parallel paired-start evaluation suite for Exp 26 / Exp 27 / Exp 31 commanders and non-RL baselines.

Two evaluation modes (both run cleanly on UHEM 128-core CPU nodes via multiprocessing):

1. `vs-fixed`: evaluate commanders (neural checkpoints or baselines) against fixed red teams (team-trained RL
   policies with the env's rule-based target assigner, 1v1 anchors, or scripted bots) on paired initial conditions.
2. `h2h`: side-swapped round-robin Commander-vs-Commander evaluation where BOTH sides fly the exact same frozen
   low-level aircraft policy (e.g. Exp 25 T4), eliminating any low-level piloting confound, with Elo ratings.

Supports:
  - Exp 26 (`CommanderNet`: transformer, deepsets), Exp 27 (`DETRCommanderNet`), Exp 31 (`TR`/`DETR`/`GNN` with nav)
  - Non-RL baselines (`baseline:rule_mixed`, `baseline:rule_nearest`, `baseline:rule_threat`, `baseline:hungarian`)
  - Eval-time Navigation masking (`:nonav`), stochastic sampling (`:stoch`), dynamic fleet sizes (`>10`, zero-shot)
  - Optional symmetric Red `alpha=0.25` actuator lag (`--symmetric-red-lag`), observation noise (`--obs-noise`),
    decision cadence sweep (`--decision-steps`), and inference latency measurement.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import tempfile
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from tasks.dogfight_sf_scratch.commander.baselines import BASELINE_CLASSES, make_baseline_commander
from tasks.dogfight_sf_scratch.commander.env import (
    DualCommanderTeamEnv,
    MAX_SIDE,
    load_team_env_config,
    observe_commander,
    CommanderHistory,
    target_order,
    team_env_kwargs,
)
from tasks.dogfight_sf_scratch.commander.model import load_commander
from tasks.dogfight_sf_scratch.commander.nav_follower import (
    DEFAULT_ALT_BAND_FT,
    DEFAULT_DPSI_DEG,
    DEFAULT_SPEED_FPS,
    NavDubinsFollower,
)
from tasks.dogfight_sf_scratch.policy_net import load_policy
from tasks.dogfight_sf_scratch.team_env_wrapper import team_outcome

DEFAULT_BLUE_POLICY = "tasks/dogfight_sf_scratch/eval_pool/targets/e29_t3_best.pt"
DEFAULT_SCENARIOS = (
    "2v2", "4v4", "6v6", "8v8", "10v10",
    "2v3", "3v4", "4v6", "6v8",
    "3v2", "4v3", "6v4",
)
DEFAULT_H2H_SCENARIOS = ("2v2", "4v4", "6v6", "8v8", "10v10", "3v4", "4v3")
BOT_SETS = {"pursuit": ["pure_pursuit", "lead_pursuit"]}


# --------------------------------------------------------------------------- spec parsing
def parse_commander_spec(raw: str) -> dict:
    """Parse `NAME=SPEC` where SPEC is `baseline:<kind>` or `<path.pt>[:nonav][:stoch]`."""
    if "=" not in raw:
        raise ValueError(f"Expected NAME=SPEC, got: {raw}")
    name, spec = raw.split("=", 1)
    if spec.startswith("baseline:"):
        kind = spec[len("baseline:"):]
        if kind not in BASELINE_CLASSES:
            raise ValueError(f"Unknown baseline '{kind}' in {raw}")
        return {"name": name, "type": "baseline", "kind": kind, "path": None, "allow_nav": False, "deterministic": True}
    parts = spec.split(":")
    path = parts[0]
    flags = set(parts[1:])
    unknown = flags - {"nonav", "stoch", "det"}
    if unknown:
        raise ValueError(f"Unknown flags {unknown} in {raw}")
    return {
        "name": name,
        "type": "neural",
        "kind": None,
        "path": path,
        "allow_nav": "nonav" not in flags,
        "deterministic": "stoch" not in flags,
    }


def parse_red_spec(raw: str) -> dict:
    """Parse `NAME=PATH[:team]` or `NAME=bots=pursuit`."""
    if "=" not in raw:
        raise ValueError(f"Expected NAME=SPEC for red team, got: {raw}")
    name, spec = raw.split("=", 1)
    if spec.startswith("bots="):
        behaviors = BOT_SETS.get(spec[5:], spec[5:].split(","))
        return {"name": name, "kind": "bots", "path": None, "behaviors": behaviors}
    if spec.endswith(":team"):
        return {"name": name, "kind": "team", "path": spec[:-len(":team")], "behaviors": None}
    return {"name": name, "kind": "anchor", "path": spec, "behaviors": None}


def cell_seed(base_seed: int, key: str) -> int:
    return (base_seed + zlib.crc32(key.encode("utf-8"))) & 0x7FFFFFFF


def act_flexible(
    net,
    tokens: np.ndarray,
    br_pairs: np.ndarray,
    bb_pairs: np.ndarray | None,
    own_present: np.ndarray,
    opp_alive: np.ndarray,
    deterministic: bool = True,
    allow_nav: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Size-agnostic inference delegating to each network's unified `act_structured()`."""
    return net.act_structured(
        tokens, br_pairs, bb_pairs, own_present, opp_alive,
        deterministic=deterministic, allow_nav=allow_nav,
    )


# --------------------------------------------------------------------------- Commander side controller
class SideController:
    """Runs one commander (neural or baseline) for either the Blue or Red side of a DualCommanderTeamEnv."""

    def __init__(self, spec: dict, team: str, env: DualCommanderTeamEnv, decision_steps: int,
                 obs_noise_std: float = 0.0, net=None):
        self.spec = spec
        self.team = team
        self.env = env
        self.decision_steps = int(decision_steps)
        self.dt_dec = self.decision_steps / 15.0
        self.obs_noise_std = float(obs_noise_std)
        self.own_list = list(env.blue) if team == "blue" else list(env.red)
        self.opp_list = list(env.red) if team == "blue" else list(env.blue)
        self.side_cap = max(MAX_SIDE, len(self.own_list), len(self.opp_list))

        self.net = net
        self.baseline = make_baseline_commander(spec["kind"]) if spec["type"] == "baseline" else None
        self.nav_enabled = bool(self.net is not None and getattr(self.net, "nav_enabled", self.net.kind == "detr_nav"))
        self.allow_nav = bool(spec.get("allow_nav", True) and self.nav_enabled)
        self.deterministic = bool(spec.get("deterministic", True))

        self.navigating = {a: False for a in self.own_list}
        self.task_age_s = {a: 0.0 for a in self.own_list}
        self.prev_task: dict[str, str | None] = {a: None for a in self.own_list}
        stacked = getattr(net, 'stacked', False)
        self.nav_followers = {
            a: NavDubinsFollower(
                stacked=stacked, floor_ft=env.crash_alt_ft,
                speed_fps=DEFAULT_SPEED_FPS,
                alt_band_ft=(2000, 35000) if stacked else DEFAULT_ALT_BAND_FT,
                dpsi_deg=180 if stacked else DEFAULT_DPSI_DEG,
            )
            for a in self.own_list
        } if self.nav_enabled else {}

        self.history = CommanderHistory(self.nav_followers) if stacked else None
        self.choices = 0
        self.nav_choices = 0
        self.engage_choices = 0
        self.target_switches = 0
        self.latency_ms_sum = 0.0
        self.decisions_count = 0

    def decide(self, rng: np.random.Generator) -> dict[str, str | None]:
        t0 = time.perf_counter()
        env = self.env
        alive_opp = {e for e in self.opp_list if e in env._alive}
        targets: dict[str, str | None] = {}

        if self.baseline is not None:
            raw = self.baseline.select_targets(env, self.team, rng)
            for a in self.own_list:
                chosen = raw.get(a)
                if a in env._alive:
                    self.choices += 1
                    self.engage_choices += 1
                    prev = self.prev_task.get(a)
                    if prev is not None and chosen is not None and chosen != prev:
                        self.target_switches += 1
                    self.task_age_s[a] = (self.task_age_s[a] + self.dt_dec) if (prev == chosen and chosen) else self.dt_dec
                    self.prev_task[a] = chosen
                targets[a] = chosen
        else:
            tokens, br, bb, own_p, opp_a = observe_commander(
                env, team=self.team, nav_enabled=self.nav_enabled, history=self.history,
                navigating=self.navigating, task_age_s=self.task_age_s,
                side_cap=self.side_cap, obs_noise_std=self.obs_noise_std, noise_rng=rng,
            )
            disc, cont = act_flexible(
                self.net, tokens, br, bb, own_p, opp_a,
                deterministic=self.deterministic, allow_nav=self.allow_nav,
            )
            nav_choice = self.side_cap
            for i, a in enumerate(self.own_list):
                j = int(disc[i])
                if self.nav_enabled and j == nav_choice:
                    if a in env._alive:
                        self.choices += 1
                        self.nav_choices += 1
                        was_nav = self.navigating[a]
                        self.navigating[a] = True
                        self.task_age_s[a] = (self.task_age_s[a] + self.dt_dec) if was_nav else self.dt_dec
                        self.prev_task[a] = "nav"
                        self.nav_followers[a].set_command(env.fdms[a], cont[i])
                    targets[a] = None
                else:
                    ok = j < len(self.opp_list) and self.opp_list[j] in alive_opp
                    chosen = self.opp_list[j] if ok else None
                    if a in env._alive:
                        self.choices += 1
                        self.navigating[a] = False
                        prev = self.prev_task.get(a)
                        self.engage_choices += 1
                        if prev is not None and prev != "nav" and chosen is not None and chosen != prev:
                            self.target_switches += 1
                        self.task_age_s[a] = (
                            (self.task_age_s[a] + self.dt_dec) if (prev == chosen and chosen is not None) else self.dt_dec
                        )
                        self.prev_task[a] = chosen
                    targets[a] = chosen
                    if self.history:
                        env.target_orders[a] = target_order(cont[i], self.opp_list)

        self.latency_ms_sum += (time.perf_counter() - t0) * 1000.0
        self.decisions_count += 1
        return targets

    def stats(self) -> dict[str, float]:
        return {
            "nav_share": self.nav_choices / max(self.choices, 1),
            "switch_rate": self.target_switches / max(self.engage_choices, 1),
            "latency_ms": self.latency_ms_sum / max(self.decisions_count, 1),
        }


# --------------------------------------------------------------------------- Worker cache & episode runner
_CACHE: dict[str, object] = {}


def _get_blue_policy(path: str):
    key = f"pol:{path}"
    if key not in _CACHE:
        _CACHE[key] = load_policy(path)
    return _CACHE[key]


def _get_commander_net(path: str):
    key = f"cmd:{path}"
    if key not in _CACHE:
        _CACHE[key] = load_commander(path)
    return _CACHE[key]


def _get_red_pool_dir(path: str) -> str:
    """Cached single-snapshot pool directory for loading a team-trained red policy without zeroing team inputs
    (compatible with both pre-Exp28 and post-Exp28 TeamDogfightEnv)."""
    key = f"pool:{os.path.abspath(path)}"
    if key not in _CACHE:
        d = tempfile.mkdtemp(prefix="eval_cmd_red_")
        os.symlink(os.path.abspath(path), os.path.join(d, "snap_000000000001.pt"))
        _CACHE[key] = d
    return _CACHE[key]


def _make_dual_env(
    env_cfg_name: str,
    nb: int,
    nr: int,
    red_spec: dict,
    formation_style: str = "commander",
    symmetric_red_lag: bool = True,
) -> DualCommanderTeamEnv:
    cfg = load_team_env_config(env_cfg_name)
    kw = team_env_kwargs(cfg, None)
    kw["collision_radius_ft"] = cfg.eval_radius_ft()
    kw["red_deterministic"] = True
    kw["info_mode"] = "episode"
    if red_spec["kind"] == "bots":
        kw["red_mix"] = {"bots": 1.0}
        kw["scripted_behaviors"] = red_spec["behaviors"]
        kw["scripted_weights"] = None
    elif red_spec["kind"] == "team":
        kw["red_mix"] = {"league": 1.0}
        kw["red_pool_dir"] = _get_red_pool_dir(red_spec["path"])
    else:
        kw["red_mix"] = {"anchors": 1.0}
        kw["red_anchor_paths"] = [red_spec["path"]]
    env = DualCommanderTeamEnv(n_blue=nb, n_red=nr, symmetric_red_lag=symmetric_red_lag, **kw)
    env.formation_style = formation_style
    env.direct_nav = formation_style == "commander"  # alpha 1.00 in NAV on both sides
    return env


def run_episode(
    env_cfg_name: str,
    blue_policy_path: str,
    blue_cmd_spec: dict,
    red_spec: dict,
    red_cmd_spec: dict | None,
    nb: int,
    nr: int,
    seed: int,
    decision_steps: int = 15,
    obs_noise_std: float = 0.0,
    symmetric_red_lag: bool = True,
) -> dict:
    """Run one deterministic-seed episode and return a flat metrics dict."""
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = _make_dual_env(env_cfg_name, nb, nr, red_spec, symmetric_red_lag=symmetric_red_lag)
    env.commander_targets = {}
    env.red_commander_targets = {} if red_cmd_spec is not None else None
    obs, _ = env.reset()

    blue_pol = _get_blue_policy(blue_policy_path)
    b_net = _get_commander_net(blue_cmd_spec["path"]) if blue_cmd_spec["type"] == "neural" else None
    b_ctrl = SideController(blue_cmd_spec, "blue", env, decision_steps, obs_noise_std=obs_noise_std, net=b_net)

    r_ctrl = None
    if red_cmd_spec is not None:
        r_net = _get_commander_net(red_cmd_spec["path"]) if red_cmd_spec["type"] == "neural" else None
        r_ctrl = SideController(red_cmd_spec, "red", env, decision_steps, obs_noise_std=obs_noise_std, net=r_net)

    rng_b = np.random.default_rng(seed ^ 0x5A5A5A5A)
    rng_r = np.random.default_rng(seed ^ 0x3C3C3C3C)

    while env.agents:
        env.commander_targets = b_ctrl.decide(rng_b)
        if r_ctrl is not None:
            env.red_commander_targets = r_ctrl.decide(rng_r)
        env._update_targets()

        for _ in range(decision_steps):
            if not env.agents:
                break
            acts = {}
            for a in env.agents:
                if b_ctrl.nav_enabled and b_ctrl.navigating.get(a, False):
                    acts[a] = b_ctrl.nav_followers[a].step_nav(env.fdms[a])
                else:
                    acts[a] = blue_pol.predict(obs[a], deterministic=True)[0]
            if r_ctrl is not None and r_ctrl.nav_enabled:
                env.red_nav_actions = {
                    r: r_ctrl.nav_followers[r].step_nav(env.fdms[r])
                    for r in env.red
                    if r in env._alive and r_ctrl.navigating.get(r, False)
                }
            else:
                env.red_nav_actions = {}
            obs, _, _, _, _ = env.step(acts)

    st = env.team_stats
    outcome = team_outcome(st, nb, nr)
    timeout = outcome == "draw" and st["blue_lost"] < nb and st["red_lost"] < nr
    red_fc = int(st.get("red_friendly_collisions", 0))
    blue_fc = int(st.get("blue_friendly_collisions", 0))
    b_st = b_ctrl.stats()
    r_st = r_ctrl.stats() if r_ctrl is not None else {}

    return {
        "n_blue": nb,
        "n_red": nr,
        "scenario": f"{nb}v{nr}",
        "seed": seed,
        "outcome": outcome,
        "win": int(outcome == "win"),
        "clean_win": int(outcome == "win" and red_fc == 0),
        "loss": int(outcome == "loss"),
        "timeout": int(timeout),
        "blue_lost": int(st["blue_lost"]),
        "red_lost": int(st["red_lost"]),
        "blue_lost_frac": st["blue_lost"] / nb,
        "red_lost_frac": st["red_lost"] / nr,
        "blue_fc": blue_fc,
        "red_fc": red_fc,
        "blue_crashes": int(st.get("crashes", 0)),
        "red_crashes": int(st.get("red_crashes", 0)),
        "enemy_collisions": int(st.get("enemy_collisions", 0)),
        "episode_s": float(env._sim_time()),
        "nav_share": b_st["nav_share"],
        "switch_rate": b_st["switch_rate"],
        "latency_ms": b_st["latency_ms"],
        "red_nav_share": r_st.get("nav_share", 0.0),
        "red_switch_rate": r_st.get("switch_rate", 0.0),
    }


def _worker_fixed(task):
    env_cfg, blue_pol, cmd_spec, red_spec, nb, nr, seed, dec_steps, noise, sym_lag = task
    row = run_episode(env_cfg, blue_pol, cmd_spec, red_spec, None, nb, nr, seed, dec_steps, noise, sym_lag)
    row["commander"] = cmd_spec["name"]
    row["red"] = red_spec["name"]
    return row


def _worker_h2h(task):
    env_cfg, blue_pol, cmd_b, cmd_r, nb, nr, seed, dec_steps, noise, sym_lag = task
    red_spec = {"name": cmd_r["name"], "kind": "team", "path": blue_pol, "behaviors": None}
    row = run_episode(env_cfg, blue_pol, cmd_b, red_spec, cmd_r, nb, nr, seed, dec_steps, noise, sym_lag)
    row["blue_cmd"] = cmd_b["name"]
    row["red_cmd"] = cmd_r["name"]
    return row


# --------------------------------------------------------------------------- aggregation & reporting
def _agg(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    b_lost = sum(r["blue_lost"] for r in rows)
    r_lost = sum(r["red_lost"] for r in rows)
    return {
        "n": n,
        "win": 100.0 * sum(r["win"] for r in rows) / n,
        "clean_win": 100.0 * sum(r["clean_win"] for r in rows) / n,
        "loss": 100.0 * sum(r["loss"] for r in rows) / n,
        "timeout": 100.0 * sum(r["timeout"] for r in rows) / n,
        "blue_lost_pct": 100.0 * float(np.mean([r["blue_lost_frac"] for r in rows])),
        "red_lost_pct": 100.0 * float(np.mean([r["red_lost_frac"] for r in rows])),
        "exch": r_lost / max(b_lost, 1),
        "blue_fc": float(np.mean([r["blue_fc"] for r in rows])),
        "red_fc": float(np.mean([r["red_fc"] for r in rows])),
        "nav_pct": 100.0 * float(np.mean([r["nav_share"] for r in rows])),
        "switch_pct": 100.0 * float(np.mean([r["switch_rate"] for r in rows])),
        "ep_s": float(np.mean([r["episode_s"] for r in rows])),
        "lat_ms": float(np.mean([r["latency_ms"] for r in rows])),
    }


def _regime(r: dict) -> str:
    if r["n_blue"] == r["n_red"]:
        return "even"
    return "outnumbered" if r["n_blue"] < r["n_red"] else "outnumbering"


def render_fixed_markdown(data: dict) -> str:
    rows = data["episodes"]
    cmds = data["commanders"]
    reds = data["reds"]
    scenarios = data["scenarios"]
    by_c = defaultdict(list)
    for r in rows:
        by_c[r["commander"]].append(r)

    lines = [
        f"# Commander Evaluation vs. Fixed Red Teams ({len(rows)} episodes)",
        "",
        f"- **Low-level Blue policy:** `{data['blue_policy']}`",
        f"- **Red teams:** {', '.join(reds)}",
        f"- **Scenarios:** {', '.join(scenarios)} ({data['episodes_per_cell']} paired eps/cell, seed {data['seed']})",
        f"- **Decision cadence:** {data['decision_steps']} steps ({15.0 / data['decision_steps']:.2f} Hz) | **Obs noise:** {data['obs_noise_std']} | **Sym Red Lag:** {data.get('symmetric_red_lag', False)}",
        "",
        "## 1. Overall & Regime Summary",
        "",
        "| Commander | Win% | CleanW% | Loss% | TO% | Even W% | Outnum'd W% | Outnum'g W% | Small(<=6) | Large(>6) | bLost% | rLost% | Exch | bFC/ep | Nav% | Sw% | ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cmds:
        cr = by_c[c]
        a = _agg(cr)
        ev = _agg([r for r in cr if _regime(r) == "even"])
        on = _agg([r for r in cr if _regime(r) == "outnumbered"])
        og = _agg([r for r in cr if _regime(r) == "outnumbering"])
        sm = _agg([r for r in cr if max(r["n_blue"], r["n_red"]) <= 6])
        lg = _agg([r for r in cr if max(r["n_blue"], r["n_red"]) > 6])
        f = lambda d: f"{d['win']:.1f}" if d["n"] else "-"
        lines.append(
            f"| **{c}** | **{a['win']:.1f}** | {a['clean_win']:.1f} | {a['loss']:.1f} | {a['timeout']:.1f} | "
            f"{f(ev)} | {f(on)} | {f(og)} | {f(sm)} | {f(lg)} | "
            f"{a['blue_lost_pct']:.1f} | {a['red_lost_pct']:.1f} | {a['exch']:.2f} | "
            f"{a['blue_fc']:.3f} | {a['nav_pct']:.1f} | {a['switch_pct']:.1f} | {a['lat_ms']:.2f} |"
        )

    lines += ["", "## 2. Win% by Red Team", "", "| Commander | " + " | ".join(reds) + " |", "|---|" + "---:|" * len(reds)]
    for c in cmds:
        vals = []
        for rd in reds:
            sub = [r for r in by_c[c] if r["red"] == rd]
            a = _agg(sub)
            vals.append(f"{a['win']:.1f} ({a['blue_fc']:.2f}fc)" if a["n"] else "-")
        lines.append(f"| **{c}** | " + " | ".join(vals) + " |")

    lines += ["", "## 3. Win% by Scenario", "", "| Commander | " + " | ".join(scenarios) + " |", "|---|" + "---:|" * len(scenarios)]
    for c in cmds:
        vals = []
        for sc in scenarios:
            sub = [r for r in by_c[c] if r["scenario"] == sc]
            a = _agg(sub)
            vals.append(f"{a['win']:.1f}" if a["n"] else "-")
        lines.append(f"| **{c}** | " + " | ".join(vals) + " |")

    pairs = [(c, f"{c}_nonav") for c in cmds if f"{c}_nonav" in by_c]
    if pairs:
        value = {"win": 1.0, "loss": 0.0}
        lines += ["", "## 4. Full - NoNAV Score on the Same Starts", "", "| Commander | Full score% | NoNAV score% | Difference |", "|---|---:|---:|---:|"]
        for full, nonav in pairs:
            a, b = ({(r["red"], r["scenario"], r["seed"]): value.get(r["outcome"], 0.5) for r in by_c[c]} for c in (full, nonav))
            keys = a.keys() & b.keys()
            fa, fb = (100.0 * float(np.mean([x[k] for k in keys])) for x in (a, b))
            lines.append(f"| **{full}** | {fa:.1f} | {fb:.1f} | {fa - fb:+.1f} |")

    return "\n".join(lines) + "\n"


def _compute_elo(names: list[str], wins_mat: np.ndarray, games_mat: np.ndarray, iters: int = 400) -> dict[str, float]:
    """Iterative Bradley-Terry MLE converted to 1500-centered Elo.
    `games_mat[i, j]` is the total games played between i and j (symmetric), and
    `wins_mat[i, j] + wins_mat[j, i] == games_mat[i, j]`."""
    n = len(names)
    p = np.ones(n, dtype=np.float64)
    w_tot = wins_mat.sum(axis=1)
    for _ in range(iters):
        p_new = np.empty_like(p)
        for i in range(n):
            denom = 0.0
            for j in range(n):
                if i != j and games_mat[i, j] > 0:
                    denom += games_mat[i, j] / (p[i] + p[j])
            p_new[i] = max(w_tot[i] + 1e-6, 1e-6) / max(denom, 1e-9)
        p = p_new / np.exp(np.mean(np.log(p_new)))
    elo = 1500.0 + 400.0 * np.log10(p)
    return {names[i]: float(elo[i]) for i in range(n)}


def render_h2h_markdown(data: dict) -> str:
    rows = data["episodes"]
    cmds = data["commanders"]
    idx = {c: i for i, c in enumerate(cmds)}
    n = len(cmds)
    score = np.zeros((n, n), dtype=np.float64)
    games = np.zeros((n, n), dtype=np.float64)
    blue_w = defaultdict(list)
    red_w = defaultdict(list)
    own_fc = defaultdict(list)
    own_nav = defaultdict(list)

    for r in rows:
        ib, ir = idx[r["blue_cmd"]], idx[r["red_cmd"]]
        sb = 1.0 if r["outcome"] == "win" else (0.0 if r["outcome"] == "loss" else 0.5)
        sr = 1.0 - sb
        score[ib, ir] += sb
        score[ir, ib] += sr
        games[ib, ir] += 1.0
        games[ir, ib] += 1.0
        blue_w[r["blue_cmd"]].append(sb)
        red_w[r["red_cmd"]].append(sr)
        own_fc[r["blue_cmd"]].append(r["blue_fc"])
        own_fc[r["red_cmd"]].append(r["red_fc"])
        own_nav[r["blue_cmd"]].append(r["nav_share"])
        own_nav[r["red_cmd"]].append(r["red_nav_share"])

    elo = _compute_elo(cmds, score, games)
    order = sorted(cmds, key=lambda c: elo[c], reverse=True)

    lines = [
        f"# Head-to-Head Commander Round-Robin ({len(rows)} episodes, identical frozen pilots)",
        "",
        f"- **Low-level policy (both sides):** `{data['blue_policy']}` | **Sym Red Lag:** {data.get('symmetric_red_lag', False)}",
        f"- **Scenarios:** {', '.join(data['scenarios'])} ({data['episodes_per_pair']} side-swapped pairs/scenario, seed {data['seed']})",
        "",
        "## 1. Leaderboard (Side-Swapped Paired Matches)",
        "",
        "| Rank | Commander | Elo | Overall Score% | Blue-Side% | Red-Side% | Own FC/ep | Nav% |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, c in enumerate(order, 1):
        i = idx[c]
        tot_g = games[i].sum()
        ov = 100.0 * score[i].sum() / max(tot_g, 1.0)
        bw = 100.0 * float(np.mean(blue_w[c])) if blue_w[c] else 0.0
        rw = 100.0 * float(np.mean(red_w[c])) if red_w[c] else 0.0
        fc = float(np.mean(own_fc[c])) if own_fc[c] else 0.0
        nv = 100.0 * float(np.mean(own_nav[c])) if own_nav[c] else 0.0
        lines.append(f"| {rank} | **{c}** | **{elo[c]:.0f}** | **{ov:.1f}** | {bw:.1f} | {rw:.1f} | {fc:.3f} | {nv:.1f} |")

    lines += [
        "",
        "## 2. Pairwise Score% Matrix (Row vs. Column; 100% = Row sweeps both sides)",
        "",
        "| Row \\ Col | " + " | ".join(order) + " |",
        "|---|" + "---:|" * len(order),
    ]
    for c1 in order:
        i = idx[c1]
        cells = []
        for c2 in order:
            j = idx[c2]
            if i == j:
                cells.append("—")
            elif games[i, j] == 0:
                cells.append("-")
            else:
                cells.append(f"{100.0 * score[i, j] / games[i, j]:.1f}")
        lines.append(f"| **{c1}** | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def _run_pool(fn, tasks: list, procs: int):
    if procs <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    try:
        ctx = mp.get_context("fork")
    except ValueError:
        ctx = mp.get_context("spawn")
    with ctx.Pool(min(procs, len(tasks))) as pool:
        return pool.map(fn, tasks)


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    def add_common(p):
        p.add_argument("--env-config", default="exp29_team_t3")
        p.add_argument("--blue-policy", default=DEFAULT_BLUE_POLICY)
        p.add_argument("--commanders", nargs="+", required=True, help="NAME=baseline:<kind> or NAME=<path.pt>[:nonav][:stoch]")
        p.add_argument("--decision-steps", type=int, default=15)
        p.add_argument("--obs-noise", type=float, default=0.0)
        p.add_argument("--symmetric-red-lag", action=argparse.BooleanOptionalAction, default=True, help="Apply Blue's alpha=0.25 actuator filter to Red too")
        p.add_argument("--seed", type=int, default=20261217)
        p.add_argument("--procs", type=int, default=min(os.cpu_count() or 4, 120))
        p.add_argument("--out", required=True, help="Output JSON path")
        p.add_argument("--md", default=None, help="Output Markdown path (defaults to <out>.md)")

    p_fix = sub.add_parser("vs-fixed", help="Evaluate commanders against fixed rule-based red teams")
    add_common(p_fix)
    p_fix.add_argument("--reds", nargs="+", required=True, help="NAME=PATH[:team] or NAME=bots=pursuit")
    p_fix.add_argument("--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS))
    p_fix.add_argument("--episodes", type=int, default=10, help="Paired episodes per (scenario, red)")

    p_h2h = sub.add_parser("h2h", help="Side-swapped round-robin Commander vs. Commander on identical T4 pilots")
    add_common(p_h2h)
    p_h2h.add_argument("--scenarios", nargs="+", default=list(DEFAULT_H2H_SCENARIOS))
    p_h2h.add_argument("--episodes", type=int, default=6, help="Paired side-swapped matches per (pair, scenario)")

    p_rep = sub.add_parser("report", help="Render Markdown report from saved JSON")
    p_rep.add_argument("json_path")
    p_rep.add_argument("--md", default=None)

    args = ap.parse_args()

    if args.mode == "report":
        data = json.loads(Path(args.json_path).read_text())
        md = render_h2h_markdown(data) if data.get("mode") == "h2h" else render_fixed_markdown(data)
        if args.md:
            Path(args.md).write_text(md)
        print(md)
        return

    cmd_specs = [parse_commander_spec(s) for s in args.commanders]
    checkpoints = {c["name"]: {"path": c["path"], "decisions": torch.load(c["path"], map_location="cpu", weights_only=False).get("steps")}
                   for c in cmd_specs if c["path"]}
    t0 = time.time()

    if args.mode == "vs-fixed":
        red_specs = [parse_red_spec(s) for s in args.reds]
        tasks = []
        for cs in cmd_specs:
            for rs in red_specs:
                for sc in args.scenarios:
                    nb, nr = (int(x) for x in sc.lower().split("v"))
                    for ep in range(args.episodes):
                        sd = cell_seed(args.seed, f"fix|{rs['name']}|{sc}|{ep}")
                        tasks.append((
                            args.env_config, args.blue_policy, cs, rs, nb, nr, sd,
                            args.decision_steps, args.obs_noise, args.symmetric_red_lag,
                        ))
        print(f"[vs-fixed] {len(cmd_specs)} commanders x {len(red_specs)} reds x {len(args.scenarios)} scenarios x {args.episodes} eps = {len(tasks)} episodes on {args.procs} procs", flush=True)
        episodes = _run_pool(_worker_fixed, tasks, args.procs)
        data = {
            "mode": "vs-fixed",
            "env_config": args.env_config,
            "blue_policy": args.blue_policy,
            "commanders": [c["name"] for c in cmd_specs],
            "checkpoints": checkpoints,
            "reds": [r["name"] for r in red_specs],
            "scenarios": list(args.scenarios),
            "episodes_per_cell": args.episodes,
            "decision_steps": args.decision_steps,
            "obs_noise_std": args.obs_noise,
            "symmetric_red_lag": args.symmetric_red_lag,
            "seed": args.seed,
            "elapsed_s": round(time.time() - t0, 1),
            "episodes": episodes,
        }
        md = render_fixed_markdown(data)
    else:
        tasks = []
        for i, c1 in enumerate(cmd_specs):
            for j, c2 in enumerate(cmd_specs):
                if i >= j:
                    continue
                for sc in args.scenarios:
                    nb, nr = (int(x) for x in sc.lower().split("v"))
                    for ep in range(args.episodes):
                        sd = cell_seed(args.seed, f"h2h|{sc}|{ep}")
                        tasks.append((
                            args.env_config, args.blue_policy, c1, c2, nb, nr, sd,
                            args.decision_steps, args.obs_noise, args.symmetric_red_lag,
                        ))
                        tasks.append((
                            args.env_config, args.blue_policy, c2, c1, nb, nr, sd,
                            args.decision_steps, args.obs_noise, args.symmetric_red_lag,
                        ))
        print(f"[h2h] {len(cmd_specs)} commanders ({len(cmd_specs)*(len(cmd_specs)-1)//2} pairs) x {len(args.scenarios)} scenarios x {args.episodes} swapped pairs = {len(tasks)} episodes on {args.procs} procs", flush=True)
        episodes = _run_pool(_worker_h2h, tasks, args.procs)
        data = {
            "mode": "h2h",
            "env_config": args.env_config,
            "blue_policy": args.blue_policy,
            "commanders": [c["name"] for c in cmd_specs],
            "checkpoints": checkpoints,
            "scenarios": list(args.scenarios),
            "episodes_per_pair": args.episodes,
            "decision_steps": args.decision_steps,
            "obs_noise_std": args.obs_noise,
            "symmetric_red_lag": args.symmetric_red_lag,
            "seed": args.seed,
            "elapsed_s": round(time.time() - t0, 1),
            "episodes": episodes,
        }
        md = render_h2h_markdown(data)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2))
    md_path = Path(args.md) if args.md else out_path.with_suffix(".md")
    md_path.write_text(md)
    print(f"Saved {out_path} and {md_path} in {data['elapsed_s']:.1f}s\n", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
