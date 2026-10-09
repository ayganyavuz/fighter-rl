"""Parallel fixed-opponent evaluation for any mix of SB3 .zip and DogfightPolicyNet .pt.

Plays every target against every opponent (RL checkpoints and/or scripted bots)
from each starting geometry, with the same match rules as eval_advanced.py:
deterministic actions, 3000-step cap, outcome via eval_advanced.classify.
Policies load through DogfightPolicyNet, so Sample Factory snapshots and SB3
checkpoints are evaluated by the same code (identical deterministic actions to
SB3's predict), and the script runs in either venv.

Observation formats are inferred from each net's input width: 112 = legacy
4-frame stack, 140 = lags (100,3,2,1,0), 168 = (100,50,3,2,1,0). If either side
is temporal the env runs temporal and a 112-dim model gets the trailing
[t-3,t-2,t-1,t] block, exactly like eval_advanced.py.

    python -m tasks.dogfight.eval_matchups --config exp13.0_sf_parity \
        --targets A90=path/to/ckpt.zip C90=path/to/snap.pt \
        --opponents S3=path/to/stage3/ppo_dogfight_99998720_steps.zip --bots \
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

from tasks.dogfight.dogfight import SelfPlayDogfightEnv
from tasks.dogfight.experiment_config import load_experiment_config
from tasks.dogfight.noise_config import noise_presets
from tasks.dogfight.policy_net import load_policy

IC_MODES = ("random", "neutral", "offensive", "defensive")
BOTS = ("straight", "weaving", "defensive", "aggressive", "jinking", "break_extend")
LAGS_BY_DIM = {140: (100, 3, 2, 1, 0), 168: (100, 50, 3, 2, 1, 0)}
LEGACY_DIM = 112
MAX_STEPS = 3000

_POLICIES = {}


def _policy(path):
    if path not in _POLICIES:
        _POLICIES[path] = load_policy(path)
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


class _ObsFeeder:
    """Per-agent model input: a slice of the temporal vector, or a manual
    4-frame stack (oldest first, zeros at reset) for legacy envs."""

    def __init__(self, model_dim, env_temporal):
        self.model_dim, self.env_temporal = model_dim, env_temporal
        self.stack = None

    def reset(self, raw):
        if not self.env_temporal:
            self.stack = np.zeros(LEGACY_DIM, dtype=np.float32)
        return self.update(raw)

    def update(self, raw):
        if self.env_temporal:
            return raw if self.model_dim == raw.shape[0] else raw[-self.model_dim:]
        self.stack[:-28] = self.stack[28:]
        self.stack[-28:] = raw
        return self.stack


def _env_format(dims):
    temporal_dims = {d for d in dims if d != LEGACY_DIM}
    if len(temporal_dims) > 1:
        raise ValueError(f"cannot mix temporal formats {sorted(temporal_dims)} in one match")
    if not temporal_dims:
        return False, None
    dim = temporal_dims.pop()
    return True, LAGS_BY_DIM[dim]


def play_cell(task):
    """One (target, opponent, ic) cell: n episodes -> outcome counts."""
    config_name, target, opponent, ic, n, seed, noise_label, opp_noisy = task
    # One process per core: single-sample forwards gain nothing from intra-op
    # threads, and torch's default (one per core) across all procs oversubscribes.
    torch.set_num_threads(1)
    np.random.seed(seed)
    cfg = load_experiment_config(config_name)
    net_a = _policy(target)
    is_bot = opponent.startswith("bot:")
    net_b = None if is_bot else _policy(opponent)
    dims = [net_a.arch["obs_dim"]] + ([] if is_bot else [net_b.arch["obs_dim"]])
    temporal, lags = _env_format(dims)

    override = noise_presets()[noise_label]
    if override is not None and opp_noisy and not is_bot and "agent_1" in override:
        override = {**override, "agent_2": dict(override["agent_1"])}
    env = SelfPlayDogfightEnv(
        render_mode="none",
        reward_weights=cfg.reward_weights,
        noise_override=override,
        dummy_opponent=is_bot,
        opponent_behavior=opponent[4:] if is_bot else "straight",
        offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
        offensive_gate_span_ft=cfg.offensive_gate_span_ft,
        stack_size=1,
        use_temporal_stack=temporal,
        temporal_stack_lags=lags,
    )
    env.ic_mode = ic
    feed_a = _ObsFeeder(net_a.arch["obs_dim"], temporal)
    feed_b = None if is_bot else _ObsFeeder(net_b.arch["obs_dim"], temporal)

    counts, lengths = Counter(), []
    for _ in range(n):
        obs, _ = env.reset()
        in_a = feed_a.reset(obs["agent_1"])
        in_b = None if is_bot else feed_b.reset(obs["agent_2"])
        last_a = last_b = None
        steps, done = 0, False
        while not done and steps < MAX_STEPS:
            actions = {"agent_1": net_a.predict(in_a, deterministic=True)[0]}
            if not is_bot:
                actions["agent_2"] = net_b.predict(in_b, deterministic=True)[0]
            obs, _, terms, truncs, infos = env.step(actions)
            steps += 1
            if infos.get("agent_1", {}).get("reward_components"):
                last_a = infos["agent_1"]
            if infos.get("agent_2", {}).get("reward_components"):
                last_b = infos["agent_2"]
            if "agent_1" in obs:
                in_a = feed_a.update(obs["agent_1"])
            if not is_bot and "agent_2" in obs:
                in_b = feed_b.update(obs["agent_2"])
            done = any(terms.values()) or any(truncs.values())
        rc_b = last_b.get("reward_components") if last_b else None
        counts[classify(last_a["reward_components"], rc_b)] += 1
        lengths.append(steps)
    env.close()
    return {"target": target, "opponent": opponent, "ic": ic, "noise": noise_label,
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
    ap.add_argument("--targets", nargs="+", required=True, help="label=path (.zip or .pt)")
    ap.add_argument("--opponents", nargs="*", default=[], help="label=path (.zip or .pt)")
    ap.add_argument("--bots", action="store_true", help="also play the 6 scripted bots")
    ap.add_argument("--no-self", action="store_true", help="skip target-vs-same-path matches")
    ap.add_argument("--episodes", type=int, default=20, help="episodes per (target, opponent, ic) cell")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", nargs="*", default=["clean"],
                    help='noise presets (names from noise_config.noise_presets()) or "sweep"')
    ap.add_argument("--opp-noisy", action="store_true",
                    help="give an RL opponent the target's sensor/control noise too")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    presets = noise_presets()
    noise_labels = list(presets) if args.noise == ["sweep"] else args.noise
    unknown = [n for n in noise_labels if n not in presets]
    if unknown:
        ap.error(f"unknown noise presets {unknown}; choose from {list(presets)}")

    targets, opponents = _parse_specs(args.targets), _parse_specs(args.opponents)
    if args.bots:
        opponents.update({f"bot_{b}": f"bot:{b}" for b in BOTS})
    tasks = []
    for t_label, t_path in targets.items():
        for o_label, o_path in opponents.items():
            if args.no_self and o_path == t_path:
                continue
            for noise_label in noise_labels:
                for ic in IC_MODES:
                    tasks.append((args.config, t_path, o_path, ic, args.episodes, args.seed + len(tasks),
                                  noise_label, args.opp_noisy))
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
    """Win/defeat % per target vs each opponent (all ICs pooled) and per IC. With a
    noise axis the clean cells keep the classic tables and a per-noise table follows."""
    noise_labels = sorted({c.get("noise", "clean") for c in cells})
    if noise_labels != ["clean"]:
        by_noise = {}
        for c in cells:
            by_noise.setdefault((c["target_label"], c.get("noise", "clean")), Counter()).update(c["counts"])
        print("\n-- noise sweep (all opponents and ICs pooled) --")
        for (t, nz), cnt in sorted(by_noise.items()):
            n = sum(cnt.values())
            print(f"{t:>12} {nz:<12} n={n:<5} win {100*cnt['victory']/n:5.1f}%  defeat {100*cnt['defeat']/n:5.1f}%"
                  f"  crash {100*(cnt['crash']+cnt['mutual_crash'])/n:5.1f}%  timeout {100*cnt['truncation']/n:5.1f}%")
        print()
        cells = [c for c in cells if c.get("noise", "clean") == "clean"]
        if not cells:
            return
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
