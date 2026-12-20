"""Team evaluation against fixed red teams (Exp 25): deterministic blue policies in every scenario and start kind,
paired starts (the episode seed depends only on the scenario, the start kind and the episode index, so every
target and red team meets the same starts).

    python -m tasks.dogfight_sf_scratch.eval_team run --config exp25_team_t1 \
        --targets T0=eval_pool/targets/e24_3_s14_50M.pt:zero T4=.../final_policy.pt \
        --reds E24.3@50M=path.pt E24.2=path.pt bots=pursuit --episodes 10 --procs 64 --out R.json
    python -m tasks.dogfight_sf_scratch.eval_team report --results R.json

A target path ending in ":zero" is a 1v1 policy entering a team setup: its extra enemy / friend input weights are
zeroed (team_start_policy), as the learner's own start. A red team is one checkpoint flying every red aircraft
(deterministic) or "bots=<a,b,...>" (pursuit = pure_pursuit,lead_pursuit; each red draws one). A red checkpoint is
taken as a 1v1 policy (team inputs zeroed, team_start_policy) unless its path ends in ":team" (team-trained, flown as it
is). Rules are the config's (kill rule, lock, team rewards); collisions at its evaluation radius.

"Clean win" is the win share without the episodes in which two reds collided with each other: a lower bound of what the
blues did themselves.
"""

import argparse
import json
import multiprocessing as mp
import os
import time
import zlib
from collections import Counter, defaultdict

import numpy as np
import torch

from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.noise_config import noise_presets
from tasks.dogfight_sf_scratch.observation import DEFAULT_LAGS, nose_ned, read_state, relative_ned
from tasks.dogfight_sf_scratch.policy_net import load_policy
from tasks.dogfight_sf_scratch.team_dogfight import TeamDogfightEnv, team_start_policy
from tasks.dogfight_sf_scratch.team_env_wrapper import MAX_SIDE, parse_scenarios, team_outcome

SCENARIOS = ("1v1", "2v1", "3v1", "2v2", "3v2", "3v3", "1v2", "2v3", "1v3")
GROUPS = {"outnumbering (2v1, 3v1, 3v2)": ("2v1", "3v1", "3v2"), "even (1v1, 2v2, 3v3)": ("1v1", "2v2", "3v3"),
          "outnumbered (1v2, 2v3, 1v3)": ("1v2", "2v3", "1v3")}
START_KINDS = ("formation", "pairs", "energy", "pincer")  # pincer: not in 1v1
BOT_SETS = {"pursuit": ["pure_pursuit", "lead_pursuit"]}
STATS = ("blue_kills", "red_kills", "blue_lost", "red_lost", "friendly_collisions", "enemy_collisions", "crashes",
         "red_crashes", "mutual_kills", "blue_friendly_collisions", "red_friendly_collisions", "blue_shared_kills",
         "red_shared_kills")
LOG_STEPS = 60  # --collision-log: the last 4 s of every same-team pair before a friendly collision


def make_env(cfg, scenario, kind, red, noise=None):
    nb, nr = (int(x) for x in scenario.split("v"))
    t = cfg.team
    kw = dict(reward_weights=cfg.reward_weights, offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
              offensive_gate_span_ft=cfg.offensive_gate_span_ft, symmetric_wez=True, ic_mode="mixed",
              temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version, use_rudder=cfg.use_rudder,
              tracking_steps_to_win=cfg.tracking_steps_to_win, engagement_rules=cfg.engagement_rules,
              opp_lock_deg=cfg.opp_lock_deg, proximity_all_aspects=cfg.proximity_all_aspects,
              collision_risk=cfg.collision_risk, collision_radius_ft=cfg.eval_radius_ft(),
              proximity_inner_ft=cfg.proximity_inner_ft, proximity_outer_ft=cfg.proximity_outer_ft,
              cpa_full_ft=cfg.cpa_full_ft, cpa_zero_ft=cfg.cpa_zero_ft, bot_wez=cfg.bot_wez, kill_rule=cfg.kill_rule,
              kill_area_ref_m2=cfg.kill_area_ref_m2, info_mode="full",
              team_kill_share=t.get("team_kill_share", 50.0), team_death_share=t.get("team_death_share", -50.0),
              team_win_bonus=t.get("team_win_bonus", 100.0), episode_time_s=t.get("episode_time_s", 450.0),
              retarget_s=tuple(t.get("retarget_s", (10.0, 20.0))), target_mix=tuple(t.get("target_mix", (0.5, 0.25, 0.25))),
              time_penalty_ratio=t.get("time_penalty_ratio", False), ic_mix={kind: 1.0}, ic_noise=t.get("ic_noise"),
              energy_advantage=t.get("energy_advantage"), red_deterministic=True,
              shared_damage=t.get("shared_damage", False), offtarget_wez=t.get("offtarget_wez", 0.0),
              danger_others=t.get("danger_others", 0.0), proximity_others=t.get("proximity_others", 0.0),
              noise_override=None if noise in (None, "clean") else dict(noise_presets()[noise]))
    if red.startswith("bots="):
        behaviors = BOT_SETS.get(red[5:], red[5:].split(","))
        return TeamDogfightEnv(n_blue=nb, n_red=nr, red_mix={"bots": 1.0}, scripted_behaviors=behaviors, **kw)
    path, as_is = (red[:-len(":team")], True) if red.endswith(":team") else (red, False)
    anchors = {"red_team_anchor_paths" if as_is else "red_anchor_paths": [path]}
    return TeamDogfightEnv(n_blue=nb, n_red=nr, red_mix={"anchors": 1.0}, scripted_behaviors=cfg.scripted_behaviors,
                           **anchors, **kw)


_POLICIES = {}


def blue_policy(spec, lags):
    if spec not in _POLICIES:
        path, _, mode = spec.partition(":")
        pol = load_policy(path)
        _POLICIES[spec] = team_start_policy(pol, lags) if mode == "zero" else pol
    return _POLICIES[spec]


def _pair_row(env, a, b, prev):
    """One step of a blue pair: distance, closure, each nose angle to the other, targets and their distances, kill
    counters on the targets, proximity penalties (band + CPA warning), altitudes and speeds."""
    sa, sb = read_state(env.fdms[a]), read_state(env.fdms[b])
    r = relative_ned(sa, sb)
    d = float(np.linalg.norm(r))
    na, nb = nose_ned(sa["phi"], sa["theta"], sa["psi"]), nose_ned(sb["phi"], sb["theta"], sb["psi"])
    ang = lambda n, v: float(np.degrees(np.arccos(np.clip(n @ v / max(np.linalg.norm(v), 1e-9), -1, 1))))
    ta, tb = env._targets.get(a), env._targets.get(b)

    def tdist(x, s):
        if x is None or x not in env.fdms:
            return None
        return float(np.linalg.norm(relative_ned(s, read_state(env.fdms[x]))))
    return {"t": round(env._sim_time(), 2), "d": round(d, 1), "closure": round((prev - d) * 15.0, 1) if prev else 0.0,
            "ata_a": round(ang(na, r), 1), "ata_b": round(ang(nb, -r), 1), "tgt_a": ta, "tgt_b": tb,
            "tdist_a": tdist(ta, sa), "tdist_b": tdist(tb, sb),
            "kill_a": round(float(env._kill_ctr.get((a, ta), 0.0)), 2) if ta else 0.0,
            "kill_b": round(float(env._kill_ctr.get((b, tb), 0.0)), 2) if tb else 0.0,
            "prox_a": round(env.reward_components.get(a, {}).get("proximity_penalty", 0.0), 2),
            "prox_b": round(env.reward_components.get(b, {}).get("proximity_penalty", 0.0), 2),
            "alt_a": round(sa["alt"]), "alt_b": round(sb["alt"]), "kts_a": round(sa["vc_kts"]), "kts_b": round(sb["vc_kts"])}


def run_cell(task):
    config, target, red, scenario, kind, n, seed = task[:7]
    log = len(task) > 7 and task[7]
    noise = task[8] if len(task) > 8 else None  # a noise_config.noise_presets() name (blue sensors / controls, everybody's wind)
    torch.set_num_threads(1)
    cfg = load_experiment_config(config)
    env = make_env(cfg, scenario, kind, red, noise)
    pol = blue_policy(target, cfg.temporal_stack_lags or DEFAULT_LAGS)
    nb, nr = env.n_blue, env.n_red
    outcomes, sums, lens, events = Counter(), Counter(), [], []
    red_coll_episodes = red_coll_wins = 0
    for ep in range(n):
        s = zlib.crc32(f"{seed}|{scenario}|{kind}|{ep}".encode()) & 0x7FFFFFFF
        np.random.seed(s)
        torch.manual_seed(s)
        if env._noise_override is not None:
            env._noise_override["seed"] = s  # the wind from its own generator: the starts stay those of the clean run
        obs, _ = env.reset()
        steps = 0
        hist = {}  # (a, b) -> recent rows
        while env.agents:
            alive_before = set(env._alive)
            before = {t: env.team_stats.get(f"{t}_friendly_collisions", 0) for t in ("blue", "red")}
            obs, _, _, _, _ = env.step({a: pol.predict(obs[a], deterministic=True)[0] for a in env.agents})
            steps += 1
            if not log:
                continue
            for team in ("blue", "red"):
                members = [x for x in (env.blue if team == "blue" else env.red) if x in env.fdms and x in alive_before]
                for i, a in enumerate(members):
                    for b in members[i + 1:]:
                        rows = hist.setdefault((a, b), [])
                        rows.append(_pair_row(env, a, b, rows[-1]["d"] if rows else None))
                        del rows[:-LOG_STEPS]
                if env.team_stats.get(f"{team}_friendly_collisions", 0) > before[team]:
                    gone = [x for x in members if x not in env._alive]
                    pair = min(((a, b) for i, a in enumerate(gone) for b in gone[i + 1:]),
                               key=lambda p: hist[p][-1]["d"] if p in hist else 1e12, default=None)
                    if pair in hist:
                        events.append({"team": team, "episode": ep, "pair": pair, "t": round(env._sim_time(), 2),
                                       "red_alive": sum(1 for r in env.red if r in env._alive),
                                       "blue_alive": sum(1 for b in env.blue if b in env._alive), "rows": hist[pair]})
        st = env.team_stats
        oc = team_outcome(st, nb, nr)
        if oc == "draw" and st["blue_lost"] < nb and st["red_lost"] < nr:
            oc = "timeout"
        outcomes[oc] += 1
        if st.get("red_friendly_collisions", 0) > 0:
            red_coll_episodes += 1
            red_coll_wins += oc == "win"
        sums.update({k: st.get(k, 0) for k in STATS})
        lens.append(steps / 15.0)
    env.close()
    out = {"target": target, "red": red, "scenario": scenario, "kind": kind, "n": n, "outcomes": dict(outcomes),
           "sums": dict(sums), "mean_s": float(np.mean(lens)), "red_coll_episodes": red_coll_episodes,
           "red_coll_wins": int(red_coll_wins)}
    if noise is not None:
        out["noise"] = noise
    if log:
        out["collision_events"] = events
    return out


def cmd_run(args):
    targets = dict(s.split("=", 1) for s in args.targets)
    reds = dict(s.split("=", 1) if not s.startswith("bots=") else (s, s) for s in args.reds)
    scenarios = args.scenarios or SCENARIOS
    parse_scenarios({s: 1.0 for s in scenarios}, MAX_SIDE, MAX_SIDE)  # validates the sizes
    tasks = [(args.config, tp, rp, sc, k, args.episodes, args.seed, args.collision_log, args.noise)
             for tp in targets.values() for rp in reds.values() for sc in scenarios for k in START_KINDS
             if not (k == "pincer" and sc == "1v1")]
    labels = {v: k for k, v in targets.items()}
    rlabels = {v: k for k, v in reds.items()}
    print(f"{len(tasks)} cells x {args.episodes} episodes on {args.procs} procs", flush=True)
    t0, cells = time.time(), []
    with mp.get_context("forkserver").Pool(args.procs) as pool:
        for i, c in enumerate(pool.imap_unordered(run_cell, tasks), 1):
            c["target_label"], c["red_label"] = labels[c["target"]], rlabels[c["red"]]
            cells.append(c)
            if i % 20 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"[{i}/{len(tasks)}] {el / 60:.1f} min, eta {el / i * (len(tasks) - i) / 60:.0f} min", flush=True)
    json.dump({"config": args.config, "targets": targets, "reds": reds, "episodes": args.episodes, "seed": args.seed,
               "cells": cells}, open(args.out, "w"), indent=1)


def _agg(cells):
    oc, su, n = Counter(), Counter(), 0
    for c in cells:
        oc.update(c["outcomes"])
        su.update(c["sums"])
        n += c["n"]
    return oc, su, n


def _clean_win(cells):
    """(win %, clean win %, % of episodes with a red-red collision); None for results from before these counts."""
    if not cells or any("red_coll_wins" not in c for c in cells):
        return None
    n = sum(c["n"] for c in cells)
    wins = sum(c["outcomes"].get("win", 0) for c in cells)
    return (100.0 * wins / n, 100.0 * (wins - sum(c["red_coll_wins"] for c in cells)) / n,
            100.0 * sum(c["red_coll_episodes"] for c in cells) / n)


def cmd_report(args):
    d = json.load(open(args.results))
    cells = d["cells"]
    targets = list(d["targets"])
    reds = list(d["reds"]) if isinstance(d["reds"], dict) else d["reds"]
    rl = sorted({c["red_label"] for c in cells}, key=lambda r: [c["red_label"] for c in cells].index(r))

    def pct(oc, n, k):
        return 100.0 * oc.get(k, 0) / max(n, 1)

    print(f"# Team evaluation `{os.path.basename(args.results)}` ({d['episodes']} episodes per target / red / scenario / "
          f"start kind, paired)\n")
    print("## Win % per scenario (all red teams and start kinds pooled)\n")
    scs_all = [s for s in SCENARIOS if any(c["scenario"] == s for c in cells)]
    scs_all += sorted({c["scenario"] for c in cells} - set(scs_all), key=lambda s: tuple(int(x) for x in s.split("v")))
    print("| target | " + " | ".join(scs_all) + " | all | loss | timeout | blue-blue coll. / ep | red-red coll. / ep | crashes / ep |")
    print("|---" * (len(scs_all) + 7) + "|")
    for t in targets:
        row = []
        for sc in scs_all:
            oc, su, n = _agg([c for c in cells if c["target_label"] == t and c["scenario"] == sc])
            row.append(f"{pct(oc, n, 'win'):.0f}" if n else "-")
        oc, su, n = _agg([c for c in cells if c["target_label"] == t])
        print(f"| {t} | " + " | ".join(row) + f" | **{pct(oc, n, 'win'):.1f}** | {pct(oc, n, 'loss'):.1f} | "
              f"{pct(oc, n, 'timeout'):.1f} | {su['blue_friendly_collisions'] / max(n, 1):.3f} | "
              f"{su['red_friendly_collisions'] / max(n, 1):.3f} | {su['crashes'] / max(n, 1):.3f} |")
    if _clean_win(cells):
        print("\n## Clean win % per scenario (episodes with a red-red collision not counted as wins)\n")
        print("| target | " + " | ".join(scs_all) + " | all | win with them | episodes with red-red coll. % |")
        print("|---" * (len(scs_all) + 4) + "|")
        for t in targets:
            row = [_clean_win([c for c in cells if c["target_label"] == t and c["scenario"] == sc]) for sc in scs_all]
            win, clean, coll = _clean_win([c for c in cells if c["target_label"] == t])
            print(f"| {t} | " + " | ".join(f"{r[1]:.0f}" if r else "-" for r in row)
                  + f" | **{clean:.1f}** | {win:.1f} | {coll:.1f} |")
    print("\n## Win % per scenario group and red team\n")
    print("| target | group | " + " | ".join(rl) + " |")
    print("|---" * (len(rl) + 2) + "|")
    for t in targets:
        for g, scs in GROUPS.items():
            row = []
            for r in rl:
                oc, su, n = _agg([c for c in cells if c["target_label"] == t and c["red_label"] == r and c["scenario"] in scs])
                row.append(f"{pct(oc, n, 'win'):.0f}")
            print(f"| {t} | {g} | " + " | ".join(row) + " |")
    print("\n## Win % per start kind\n")
    kinds = [k for k in START_KINDS if any(c["kind"] == k for c in cells)]
    print("| target | " + " | ".join(kinds) + " |")
    print("|---" * (len(kinds) + 1) + "|")
    for t in targets:
        row = []
        for k in kinds:
            oc, su, n = _agg([c for c in cells if c["target_label"] == t and c["kind"] == k])
            row.append(f"{pct(oc, n, 'win'):.1f}")
        print(f"| {t} | " + " | ".join(row) + " |")
    print("\n## Per episode (all pooled)\n")
    print("| target | blue kills | blue lost | red lost | friendly coll. | enemy coll. | crashes | red crashes | mutual "
          "| blue shared kills | red shared kills | mean s |")
    print("|---" * 12 + "|")
    for t in targets:
        sel = [c for c in cells if c["target_label"] == t]
        oc, su, n = _agg(sel)
        ms = np.average([c["mean_s"] for c in sel], weights=[c["n"] for c in sel])
        print(f"| {t} | " + " | ".join(f"{su[k] / n:.2f}" for k in ("blue_kills", "blue_lost", "red_lost")) + " | "
              + " | ".join(f"{su[k] / n:.3f}" for k in ("friendly_collisions", "enemy_collisions", "crashes", "red_crashes",
                                                        "mutual_kills", "blue_shared_kills", "red_shared_kills"))
              + f" | {ms:.0f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--targets", nargs="+", required=True, help="label=path[.pt][:zero]")
    r.add_argument("--reds", nargs="+", required=True, help="label=path.pt[:team] or bots=<set|a,b>")
    r.add_argument("--scenarios", nargs="+", help=f"NvM up to {MAX_SIDE}v{MAX_SIDE} (default: the nine 1-3 a side)")
    r.add_argument("--episodes", type=int, default=10, help="per (target, red, scenario, start kind)")
    r.add_argument("--seed", type=int, default=20261026)
    r.add_argument("--procs", type=int, default=os.cpu_count())
    r.add_argument("--out", required=True)
    r.add_argument("--noise", default=None, help="a noise_config.noise_presets() name, e.g. eval_train_b05 (same starts)")
    r.add_argument("--collision-log", action="store_true", help="keep the last 4 s of every blue-blue collision")
    p = sub.add_parser("report")
    p.add_argument("--results", required=True)
    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
