"""Parallel fixed-opponent evaluation for v2-observation policies (DogfightPolicyNet .pt).

Plays every target against every opponent (RL checkpoints and/or scripted bots)
from each starting geometry, with the same match rules as eval_advanced.py:
deterministic actions, 3000-step cap, outcome via eval_advanced.classify.
Policies load through DogfightPolicyNet (Sample Factory snapshots / final_policy.pt).

Every policy must take the observation layout of --config (its `obs_version`: v2 =
observation.obs_dim() inputs, v1 = the original 28 x 4); one match cannot mix layouts.
Noise presets are not ported (sensor noise is not implemented in the v2 env).

    python -m tasks.dogfight_sf_scratch.eval_matchups --config exp13.0_sf_parity \
        --targets A=path/to/final_policy.pt B=path/to/snap.pt \
        --opponents C=path/to/other_final_policy.pt --bots \
        --episodes 20 --procs 100 --out results.json
"""

import argparse
import copy
import glob
import json
import multiprocessing as mp
import os
import re
import time
import zlib
from collections import Counter

import numpy as np
import torch

from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.eval_report import METRIC_FIELDS, write_reports
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.noise_config import noise_presets
from tasks.dogfight_sf_scratch.observation import DEFAULT_LAGS, LEGACY_DIMS, obs_dim, obs_dim_v1
from tasks.dogfight_sf_scratch.policy_net import load_policy

IC_MODES = ("random", "neutral", "offensive", "defensive")
BOTS = ("straight", "weaving", "defensive", "aggressive", "jinking", "break_extend")
PURSUIT_BOTS = ("pure_pursuit", "lead_pursuit")
MAX_STEPS = 3000

_POLICIES = {}


def _policy(path):
    if path not in _POLICIES:
        _POLICIES[path] = load_policy(path)  # an SB3 zip's activation comes from its run config / its own data
    return _POLICIES[path]


def classify(rc_a, rc_b=None):
    """Same rules as eval_advanced.classify (kept dependency-free: that module
    imports SB3 and patches torch.load at import time), plus the tie of a same-step mutual hold
    (env `mutual_kill`: han_rules, or the v2 rules with the opponent lock off)."""
    if rc_a.get("mutual_kill", 0.0) > 0:
        return "mutual_kill"
    if rc_a.get("victory_reward", 0.0) > 0:
        return "victory"
    if rc_a.get("defeat_penalty", 0.0) < 0:
        return "defeat"
    if rc_a.get("collision_penalty", 0.0) < 0:
        return "collision"
    a_crashed = rc_a.get("crash_penalty", 0.0) < 0
    b_crashed = (rc_b is not None and rc_b.get("crash_penalty", 0.0) < 0) or rc_a.get("opponent_crash", 0.0) > 0
    if a_crashed and b_crashed:
        return "mutual_crash"
    if a_crashed:
        return "crash"
    if rc_a.get("out_of_bounds_penalty", 0.0) < 0:
        return "out_of_bounds"
    if b_crashed:
        return "opp_crash"
    return "truncation"


def play_cell(task):
    """One (target, opponent, ic) cell: n episodes -> outcome counts.

    task = (config, target, opponent, ic, n, seed[, opts]); opts (all optional): `noise` (a noise_config.noise_presets()
    name, on the target only; wind and turbulence on both), `paired` (seed every episode from (opts["seed"], ic, episode):
    the starts are the same for every target, opponent and noise level), `opp_lock_deg` (0 = lock off, a same-step mutual
    hold is a tie "mutual_kill"), `collision_radius_ft`, `episode_time_s` (default 180), `snapshot_s` (also count the
    outcome a snapshot_s-long episode would have had, in `counts_at_snapshot`)."""
    config_name, target, opponent, ic, n, seed = task[:6]
    opts = task[6] if len(task) > 6 else {}
    # One process per core: single-sample forwards gain nothing from intra-op
    # threads, and torch's default (one per core) across all procs oversubscribes.
    torch.set_num_threads(1)
    np.random.seed(seed)
    noise = opts.get("noise")
    override = None if noise in (None, "clean") else copy.deepcopy(noise_presets()[noise])
    snapshot_s = opts.get("snapshot_s")
    episode_time_s = opts.get("episode_time_s")
    max_steps = MAX_STEPS if episode_time_s is None else int(float(episode_time_s) * 15) + 200  # 15 steps per second
    cfg = load_experiment_config(config_name, eval_only=True)
    net_a = _policy(target)
    is_bot = opponent.startswith("bot:")
    net_b = None if is_bot else _policy(opponent)
    expected = obs_dim_v1() if cfg.obs_version == "v1" else obs_dim(cfg.temporal_stack_lags or DEFAULT_LAGS, cfg.obs_version)
    if net_a.arch["obs_dim"] != expected:
        raise ValueError(f"{target}: obs_dim {net_a.arch['obs_dim']} != {expected} ({cfg.obs_version} layout)")
    # An opponent may be a pre-v2 checkpoint (112 / 140 / 168 inputs, see legacy.py): the env then
    # builds its original observation. Pre-v2 policies can only be opponents.
    legacy_b = None
    if net_b is not None and net_b.arch["obs_dim"] != expected:
        if net_b.arch["obs_dim"] not in LEGACY_DIMS:
            raise ValueError(f"{opponent}: obs_dim {net_b.arch['obs_dim']} is neither {expected} nor a legacy width {LEGACY_DIMS}")
        legacy_b = net_b.arch["obs_dim"]
    env = SelfPlayDogfightEnv(
        render_mode="none",
        reward_weights=cfg.reward_weights,
        dummy_opponent=is_bot,
        opponent_behavior=opponent[4:] if is_bot else "straight",
        offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
        offensive_gate_span_ft=cfg.offensive_gate_span_ft,
        temporal_stack_lags=cfg.temporal_stack_lags,
        obs_version=cfg.obs_version,
        use_rudder=cfg.use_rudder,
        tracking_steps_to_win=cfg.tracking_steps_to_win,
        engagement_rules=cfg.engagement_rules,
        opp_lock_deg=cfg.opp_lock_deg if opts.get("opp_lock_deg") is None else float(opts["opp_lock_deg"]),
        proximity_all_aspects=cfg.proximity_all_aspects,
        ic_geometry=cfg.ic_geometry,  # Exp 24.9: the start sets of this config (None = the fixed geometry)
        collision_risk=cfg.collision_risk,
        collision_radius_ft=(cfg.eval_radius_ft() if opts.get("collision_radius_ft") is None
                             else float(opts["collision_radius_ft"])),
        proximity_inner_ft=cfg.proximity_inner_ft, proximity_outer_ft=cfg.proximity_outer_ft,
        cpa_full_ft=cfg.cpa_full_ft, cpa_zero_ft=cfg.cpa_zero_ft,
        bot_wez=cfg.bot_wez,
        kill_rule=cfg.kill_rule, kill_area_ref_m2=cfg.kill_area_ref_m2,
        episode_time_s=180.0 if episode_time_s is None else float(episode_time_s),
        noise_override=override,
        legacy_obs={"agent_2": legacy_b} if legacy_b else None,
    )
    env.ic_mode = ic

    counts, counts_snap, rows = Counter(), Counter(), []
    for ep in range(n):
        if opts.get("paired"):
            ep_seed = zlib.crc32(f"{opts['seed']}|{ic}|{ep}".encode()) & 0x7FFFFFFF
            np.random.seed(ep_seed)
            if override is not None:
                override["seed"] = ep_seed  # the wind from its own generator: the starts stay those of the clean run
        obs, _ = env.reset()
        in_a = obs["agent_1"]
        in_b = None if is_bot else obs["agent_2"]
        last_a = last_b = None
        steps, done, snap = 0, False, None
        while not done and steps < max_steps:
            actions = {"agent_1": net_a.predict(in_a, deterministic=True)[0]}
            if not is_bot:
                act_b = np.asarray(net_b.predict(in_b, deterministic=True)[0])
                if act_b.shape[0] < env.action_dim:  # pre-rudder policy: rudder stays centred
                    act_b = np.concatenate([act_b, np.zeros(env.action_dim - act_b.shape[0])])
                actions["agent_2"] = act_b
            obs, _, terms, truncs, infos = env.step(actions)
            steps += 1
            if infos.get("agent_1", {}).get("reward_components"):
                last_a = infos["agent_1"]
            if infos.get("agent_2", {}).get("reward_components"):
                last_b = infos["agent_2"]
            if "agent_1" in obs:
                in_a = obs["agent_1"]
            if not is_bot and "agent_2" in obs:
                in_b = obs["agent_2"]
            done = any(terms.values()) or any(truncs.values())
            if snapshot_s and snap is None and env.fdms["agent_1"].get_sim_time() > snapshot_s:
                # the step where a snapshot_s episode truncates (the env's own test): its outcome
                snap = classify(last_a["reward_components"], last_b.get("reward_components") if last_b else None) if done \
                    else "truncation"
        rc_b = last_b.get("reward_components") if last_b else None
        counts[classify(last_a["reward_components"], rc_b)] += 1
        if snapshot_s:
            counts_snap[snap if snap is not None else classify(last_a["reward_components"], rc_b)] += 1
        # eval_advanced's per-episode extras: final specific energy (us / opponent), dominance and
        # WEZ time, Fine (<3 deg) / VeryFine (<1 deg) aim time of both sides
        em = last_a["eval_metrics"]
        energy = lambda f: f["position/h-sl-ft"] + f["velocities/vt-fps"] ** 2 / (2 * 32.174)  # alt + v^2 / 2g
        a, o = em["agent_1"], em["agent_2"]
        rows.append((steps, energy(env.fdms["agent_1"]), energy(env.fdms["agent_2"]), a["dominance_time"], o["dominance_time"],
                     a["total_wez_time"], o["total_wez_time"], a["fine_aim_time"], o["fine_aim_time"],
                     a["very_fine_aim_time"], o["very_fine_aim_time"]))
    env.close()
    metrics = dict(zip(METRIC_FIELDS, (float(x) for x in np.mean(rows, axis=0))))
    cell = {"target": target, "opponent": opponent, "ic": ic, "counts": dict(counts),
            "mean_len": metrics["adim"], "metrics": metrics}
    if noise is not None:
        cell["noise"] = noise
    if snapshot_s:
        cell["counts_at_snapshot"] = dict(counts_snap)
    return cell


def _parse_specs(specs):
    out = {}
    for spec in specs or []:
        label, path = spec.split("=", 1) if "=" in spec else (os.path.basename(spec), spec)
        out[label] = path
    return out


def _expand_pool(spec, expected_dims):
    """NAME=DIR -> {"NAME/<ckpt stem>": path}: every ppo_dogfight_*_steps.zip / snap_*.pt in DIR in
    step order (eval_advanced's "run folder"). Checkpoints whose input width is neither the env's
    nor a legacy one are skipped."""
    name, directory = spec.split("=", 1)
    paths = glob.glob(os.path.join(directory, "ppo_dogfight_*_steps.zip")) + glob.glob(os.path.join(directory, "snap_*.pt"))
    paths = [p for p in paths if not os.path.basename(p).startswith("snap_000000000000")]
    key = lambda p: int(re.findall(r"(\d+)(?:_steps)?\.(?:zip|pt)$", p)[0])
    out = {}
    for p in sorted(paths, key=key):
        if _policy(p).arch["obs_dim"] in expected_dims:
            out[f"{name}/{os.path.splitext(os.path.basename(p))[0]}"] = p
        else:
            print(f"  [skipped] {p}: {_policy(p).arch['obs_dim']} inputs")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="experiment yaml (reward weights / gates for the match env)")
    ap.add_argument("--targets", nargs="+", required=True, help="label=path (.pt)")
    ap.add_argument("--opponents", nargs="*", default=[], help="label=path (.pt)")
    ap.add_argument("--bots", action="store_true", help="also play the config's training bots (scripted_behaviors, "
                    "default the 6 scripted bots)")
    ap.add_argument("--only-bots", nargs="+", choices=BOTS + PURSUIT_BOTS, help="play just these bots")
    ap.add_argument("--no-self", action="store_true", help="skip target-vs-same-path matches")
    ap.add_argument("--skip-cell", action="append", default=[], metavar="OPPONENT:IC",
                    help="do not play this (opponent label, start set) cell, e.g. S1.2-start:offensive (repeatable; Exp 24.8: "
                    "the rollback score never uses it). Paired seeds do not depend on which cells are played")
    ap.add_argument("--episodes", type=int, default=20, help="episodes per (target, opponent, ic) cell")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", action="append", default=[], metavar="NAME=DIR",
                    help="opponent pool: every ppo_dogfight_*_steps.zip / snap_*.pt in DIR (repeatable; pre-v2 "
                    "checkpoints are fine). Reported as 'Rakip Havuzu: NAME'")
    ap.add_argument("--report-dir", help="also write one eval_advanced-style text report per target here")
    ap.add_argument("--out", required=True)
    # Exp 23 protocol (all optional; without them the match rules are the training ones, as before)
    ap.add_argument("--noise-levels", nargs="+", metavar="PRESET", help="noise_config.noise_presets() names, e.g. clean "
                    "eval_half eval_train eval_x2: every cell is played once per level, as target label 'NAME~level'")
    ap.add_argument("--paired", action="store_true", help="seed every episode from (--seed, start set, episode): the same "
                    "starts for every target, opponent and noise level")
    ap.add_argument("--opp-lock-deg", type=float, default=None, help="0 = the 45 deg opponent lock off (default: the config's)")
    ap.add_argument("--collision-radius-ft", type=float, default=None, help="default: the training rule")
    ap.add_argument("--episode-time-s", type=float, default=None, help="default 180")
    ap.add_argument("--snapshot-s", type=float, default=None, help="also count the outcome at this time (180)")
    args = ap.parse_args()
    cfg = load_experiment_config(args.config, eval_only=True)
    v2_dim = obs_dim_v1() if cfg.obs_version == "v1" else obs_dim(cfg.temporal_stack_lags or DEFAULT_LAGS, cfg.obs_version)
    targets, opponents = _parse_specs(args.targets), _parse_specs(args.opponents)
    for spec in args.pool:
        opponents.update(_expand_pool(spec, (v2_dim,) + LEGACY_DIMS))
    rl_labels = list(opponents)
    bots = tuple(cfg.scripted_behaviors or BOTS) if args.bots else (args.only_bots or ())
    bot_labels = [f"bot_{b}" for b in bots]
    opponents.update({f"bot_{b}": f"bot:{b}" for b in bots})
    tasks = []
    base_opts = {k: v for k, v in (("opp_lock_deg", args.opp_lock_deg), ("collision_radius_ft", args.collision_radius_ft),
                                   ("episode_time_s", args.episode_time_s), ("snapshot_s", args.snapshot_s)) if v is not None}
    if args.paired:
        base_opts.update(paired=True, seed=args.seed)
    levels = args.noise_levels or [None]
    for level in levels:
        opts = dict(base_opts, **({"noise": level} if level is not None else {}))
        for t_label, t_path in targets.items():
            for o_label, o_path in opponents.items():
                if args.no_self and o_path == t_path:
                    continue
                for ic in IC_MODES:
                    if f"{o_label}:{ic}" in args.skip_cell:
                        continue
                    task = (args.config, t_path, o_path, ic, args.episodes, args.seed + len(tasks))
                    tasks.append(task + (opts,) if opts else task)
    print(f"{len(tasks)} cells x {args.episodes} episodes on {args.procs} procs")

    t0 = time.time()
    with mp.get_context("fork").Pool(args.procs) as pool:
        cells = pool.map(play_cell, tasks, chunksize=1)
    labels = {**{v: k for k, v in opponents.items()}, **{v: k for k, v in targets.items()}}
    for cell in cells:
        cell["target_label"], cell["opponent_label"] = labels[cell["target"]], labels[cell["opponent"]]
        if "noise" in cell:  # one target label per noise level, so summarize / the reports keep them apart
            cell["target_label"] += f"~{cell['noise']}"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": args.config, "episodes": args.episodes, "targets": targets,
                   "opponents": opponents, "protocol": base_opts, "noise_levels": args.noise_levels, "cells": cells},
                  f, indent=1)
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")
    if args.report_dir:
        for path in write_reports(args.report_dir, cells, list(targets), bot_labels, rl_labels):
            print("report ->", path)
    summarize(cells)


def summarize(cells):
    """Win/defeat % per target vs each opponent (all ICs pooled) and per IC."""
    by = {}
    for c in cells:
        by.setdefault((c["target_label"], c["opponent_label"]), Counter()).update(c["counts"])
    by_ic = {}
    for c in cells:
        by_ic.setdefault((c["target_label"], c["ic"]), Counter()).update(c["counts"])
    for (t, o), cnt in sorted(by.items()):
        n = sum(cnt.values())
        print(f"{t:>12} vs {o:<18} n={n:<4} win {100*cnt['victory']/n:5.1f}%  defeat {100*cnt['defeat']/n:5.1f}%"
              f"  crash {100*(cnt['crash']+cnt['mutual_crash'])/n:5.1f}%  timeout {100*cnt['truncation']/n:5.1f}%")
    for (t, ic), cnt in sorted(by_ic.items()):
        n = sum(cnt.values())
        print(f"{t:>12} [{ic:<9}] n={n:<4} win {100*cnt['victory']/n:5.1f}%  defeat {100*cnt['defeat']/n:5.1f}%")


if __name__ == "__main__":
    main()
