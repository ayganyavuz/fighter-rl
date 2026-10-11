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
import json
import multiprocessing as mp
import os
import time
from collections import Counter

import numpy as np
import torch

from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.observation import DEFAULT_LAGS, LEGACY_DIMS, obs_dim, obs_dim_v1
from tasks.dogfight_sf_scratch.policy_net import load_policy

IC_MODES = ("random", "neutral", "offensive", "defensive")
BOTS = ("straight", "weaving", "defensive", "aggressive", "jinking", "break_extend")
MAX_STEPS = 3000

_POLICIES = {}


def _policy(path):
    if path not in _POLICIES:
        _POLICIES[path] = load_policy(path, "relu" if path.endswith(".zip") else None)
    return _POLICIES[path]


def classify(rc_a, rc_b=None):
    """Same rules as eval_advanced.classify (kept dependency-free: that module
    imports SB3 and patches torch.load at import time)."""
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
    """One (target, opponent, ic) cell: n episodes -> outcome counts."""
    config_name, target, opponent, ic, n, seed = task
    # One process per core: single-sample forwards gain nothing from intra-op
    # threads, and torch's default (one per core) across all procs oversubscribes.
    torch.set_num_threads(1)
    np.random.seed(seed)
    cfg = load_experiment_config(config_name, eval_only=True)
    net_a = _policy(target)
    is_bot = opponent.startswith("bot:")
    net_b = None if is_bot else _policy(opponent)
    expected = obs_dim_v1() if cfg.obs_version == "v1" else obs_dim(cfg.temporal_stack_lags or DEFAULT_LAGS)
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
        legacy_obs={"agent_2": legacy_b} if legacy_b else None,
    )
    env.ic_mode = ic

    counts, lengths = Counter(), []
    for _ in range(n):
        obs, _ = env.reset()
        in_a = obs["agent_1"]
        in_b = None if is_bot else obs["agent_2"]
        last_a = last_b = None
        steps, done = 0, False
        while not done and steps < MAX_STEPS:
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
        rc_b = last_b.get("reward_components") if last_b else None
        counts[classify(last_a["reward_components"], rc_b)] += 1
        lengths.append(steps)
    env.close()
    return {"target": target, "opponent": opponent, "ic": ic,
            "counts": dict(counts), "mean_len": float(np.mean(lengths))}


def _parse_specs(specs):
    out = {}
    for spec in specs or []:
        label, path = spec.split("=", 1) if "=" in spec else (os.path.basename(spec), spec)
        out[label] = path
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="experiment yaml (reward weights / gates for the match env)")
    ap.add_argument("--targets", nargs="+", required=True, help="label=path (.pt)")
    ap.add_argument("--opponents", nargs="*", default=[], help="label=path (.pt)")
    ap.add_argument("--bots", action="store_true", help="also play the 6 scripted bots")
    ap.add_argument("--only-bots", nargs="+", choices=BOTS, help="play just these scripted bots")
    ap.add_argument("--no-self", action="store_true", help="skip target-vs-same-path matches")
    ap.add_argument("--episodes", type=int, default=20, help="episodes per (target, opponent, ic) cell")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    targets, opponents = _parse_specs(args.targets), _parse_specs(args.opponents)
    bots = BOTS if args.bots else (args.only_bots or ())
    opponents.update({f"bot_{b}": f"bot:{b}" for b in bots})
    tasks = []
    for t_label, t_path in targets.items():
        for o_label, o_path in opponents.items():
            if args.no_self and o_path == t_path:
                continue
            for ic in IC_MODES:
                tasks.append((args.config, t_path, o_path, ic, args.episodes, args.seed + len(tasks)))
    print(f"{len(tasks)} cells x {args.episodes} episodes on {args.procs} procs")

    t0 = time.time()
    with mp.get_context("fork").Pool(args.procs) as pool:
        cells = pool.map(play_cell, tasks, chunksize=1)
    labels = {**{v: k for k, v in opponents.items()}, **{v: k for k, v in targets.items()}}
    for cell in cells:
        cell["target_label"], cell["opponent_label"] = labels[cell["target"]], labels[cell["opponent"]]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": args.config, "episodes": args.episodes, "targets": targets,
                   "opponents": opponents, "cells": cells}, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")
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
