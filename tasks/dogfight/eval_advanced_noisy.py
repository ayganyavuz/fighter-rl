"""Paired, noise-aware evaluation of many checkpoints (eval_advanced.py style).

Plays every TARGET (agent_1, deterministic) against every OPPONENT (scripted bots
and/or RL checkpoints, deterministic) from each starting geometry under each noise
CONDITION, N episodes per (target, opponent, condition, scenario) cell, and stores the
per-episode outcome + metrics in a JSONL file. `report` turns that file into tables.

    python -m tasks.dogfight.eval_advanced_noisy run    --spec SPEC.json --out R.jsonl [--workers 8]
    python -m tasks.dogfight.eval_advanced_noisy report --results R.jsonl --spec SPEC.json [--baseline N100] [--out R.md]
    python -m tasks.dogfight.eval_advanced_noisy selftest

Fairness rules (checked by `selftest`)
  * PAIRED episodes: the RNG seed of an episode depends only on (seed_base, opponent,
    scenario, episode index) -- never on the target or the noise condition -- so every
    target meets the same initial geometry, wind vector, turbulence seeds, sensor
    bias and per-step noise stream for a given episode, and the noise conditions of
    one episode share the geometry. Differences between targets are therefore not
    luck of the draw; `report` uses paired differences with bootstrap intervals.
  * Noise (sensor, bias, delay, control) is applied to the TARGET only; the opponent
    stays clean. Wind and turbulence are physical: the same wind vector for both
    aircraft, independent turbulence realisations.
  * Same rules for everybody: deterministic actions, 3000-step cap, outcome from the
    reward components (eval_advanced.classify), same reward weights/gates, target is
    always agent_1, 168-dim temporal observations (lags 100,50,3,2,1,0). Older
    opponents get exactly the observation slice their own env would have produced
    (140-dim: lags 100,3,2,1,0; 112-dim legacy: lags 3,2,1,0).
  * Noise conditions are fixed, absolute levels (not "relative to each model's own
    training"): `train` = every training noise at its training maximum simultaneously,
    `train2x` = twice that (severity: 4 -> 6, which is ~2x the turbulence sigma).
"""
import argparse
import json
import os
import sys
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np

IC_MODES = ("random", "neutral", "offensive", "defensive")
MAX_STEPS = 3000
ENV_LAGS = (100, 50, 3, 2, 1, 0)
TARGET_DIM = 28 * len(ENV_LAGS)
OUTCOMES = ("victory", "defeat", "collision", "crash", "mutual_crash", "out_of_bounds", "opp_crash", "truncation")

# Agent noise is on agent_1 (the target); wind/turbulence are shared. wind_sigma_kts is the
# sigma of each horizontal component (the speed is Rayleigh distributed).
TRAIN_NOISE = {
    "agent_1": {"sensor_eps": 0.1, "sensor_beta": 0.1, "delay": 2, "ctrl_bias": 0.05, "ctrl_noise": 0.05},
    "wind_sigma_kts": 10.0,
    "severity": 4,
}
TRAIN_NOISE_2X = {
    "agent_1": {"sensor_eps": 0.2, "sensor_beta": 0.2, "delay": 4, "ctrl_bias": 0.1, "ctrl_noise": 0.1},
    "wind_sigma_kts": 20.0,
    "severity": 6,
}
CONDITIONS = {"clean": None, "train": TRAIN_NOISE, "train2x": TRAIN_NOISE_2X}

_POLICIES = {}


# ----------------------------------------------------------------------------- helpers
def classify(rc_a, rc_b=None):
    """Same rules as eval_advanced.classify / eval_matchups.classify."""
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


def episode_seed(seed_base, opponent, ic, ep):
    """Depends on neither the target nor the noise condition (paired design)."""
    return zlib.crc32(f"{seed_base}|{opponent}|{ic}|{ep}".encode()) & 0x7FFFFFFF


def obs_view(raw168, dim):
    """The observation a model of width `dim` would have received in its own env."""
    if dim == 168:
        return raw168
    if dim == 140:  # lags (100,3,2,1,0) = frames 0,2,3,4,5 of (100,50,3,2,1,0)
        return np.concatenate([raw168[:28], raw168[56:]])
    if dim == 112:  # legacy 4-frame stack = lags (3,2,1,0)
        return raw168[-112:]
    raise ValueError(f"unsupported observation width {dim}")


def build_override(cond, rs):
    """Concrete noise_override for one episode: the wind vector is drawn from a private
    RandomState so it is identical across targets and does not consume global draws."""
    if cond is None:
        return None
    ovr = {k: dict(v) if isinstance(v, dict) else v for k, v in cond.items()}
    sigma_fps = float(ovr.pop("wind_sigma_kts", 0.0)) * 1.68781
    ovr["wind_ned_fps"] = tuple(float(x) for x in rs.normal(0.0, sigma_fps, 2)) if sigma_fps > 0 else (0.0, 0.0)
    return ovr


def _policy(path):
    if path not in _POLICIES:
        from tasks.dogfight.policy_net import load_policy

        _POLICIES[path] = load_policy(path)
    return _POLICIES[path]


def _make_env(cfg, bot, cond, lags=ENV_LAGS):
    from tasks.dogfight.dogfight import SelfPlayDogfightEnv

    return SelfPlayDogfightEnv(
        render_mode="none",
        reward_weights=cfg.reward_weights,
        dummy_opponent=bot is not None,
        opponent_behavior=bot or "straight",
        offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
        offensive_gate_span_ft=cfg.offensive_gate_span_ft,
        stack_size=1,
        use_temporal_stack=True,
        temporal_stack_lags=lags,
        # placeholder so the noise code is active; the real per-episode dict replaces it
        noise_override=({} if cond is not None else None),
    )


# ------------------------------------------------------------------------------ worker
def run_cell(task):
    """One (target, opponent, condition, scenario) cell -> per-episode records."""
    import torch

    from tasks.dogfight.experiment_config import load_experiment_config

    torch.set_num_threads(1)
    cfg = load_experiment_config(task["config"])
    net_a = _policy(task["target_path"])
    dim_a = net_a.arch["obs_dim"]
    bot = task["opponent_path"][4:] if task["opponent_path"].startswith("bot:") else None
    net_b = None if bot else _policy(task["opponent_path"])
    cond = task["cond_spec"]
    env = _make_env(cfg, bot, cond)
    env.ic_mode = task["ic"]

    records = []
    for ep in range(task["episodes"]):
        seed = episode_seed(task["seed_base"], task["opponent"], task["ic"], ep)
        np.random.seed(seed)
        rs = np.random.RandomState(seed ^ 0x5EED5)
        if cond is not None:
            env._noise_override = build_override(cond, rs)
        obs, _ = env.reset()
        done, steps, g_steps = False, 0, 0
        last_a = last_b = None
        while not done and steps < MAX_STEPS:
            actions = {"agent_1": net_a.predict(obs_view(obs["agent_1"], dim_a), deterministic=True)[0]}
            if net_b is not None:
                actions["agent_2"] = net_b.predict(obs_view(obs["agent_2"], net_b.arch["obs_dim"]), deterministic=True)[0]
            obs, _, terms, truncs, infos = env.step(actions)
            steps += 1
            ia = infos.get("agent_1", {})
            if ia.get("reward_components"):
                last_a = ia
                if ia["reward_components"].get("g_limit_penalty", 0.0) < 0:
                    g_steps += 1
            ib = infos.get("agent_2", {})
            if ib.get("reward_components"):
                last_b = ib
            done = any(terms.values()) or any(truncs.values())
        rc_b = last_b.get("reward_components") if last_b else None
        em = last_a.get("eval_metrics", {})
        a, o = em.get("agent_1", {}), em.get("agent_2", {})
        records.append([
            classify(last_a["reward_components"], rc_b), steps, g_steps,
            a.get("total_wez_time", 0), o.get("total_wez_time", 0),
            a.get("fine_aim_time", 0), a.get("dominance_time", 0), o.get("dominance_time", 0),
            round(float(last_a.get("energy", 0.0)), 0),
        ])
    env.close()
    return {k: task[k] for k in ("target", "opponent", "cond", "ic")} | {"eps": records}


REC_FIELDS = ("outcome", "steps", "g_steps", "wez_a", "wez_o", "fine_a", "dom_a", "dom_o", "energy_a")


# ------------------------------------------------------------------------------- driver
def cell_key(target, opponent, cond, ic):
    return f"{target}|{opponent}|{cond}|{ic}"


def build_cells(spec):
    conds = spec.get("conditions") or CONDITIONS
    opps = spec["opponents"]
    cells = []
    # opponent-major order: after k opponents every target has a complete paired set
    for opp, opath in opps.items():
        is_bot = opath.startswith("bot:")
        allowed = spec.get("bot_conditions") if is_bot else spec.get("pool_conditions")
        for cond, cspec in conds.items():
            if allowed is not None and cond not in allowed:
                continue
            if is_bot and cspec and "agent_2" in cspec:
                continue  # a scripted bot has no sensors/actuators to disturb: "opponent noisy" is meaningless
            for ic in spec.get("scenarios", IC_MODES):
                for tgt, tpath in spec["targets"].items():
                    if tpath == opath:  # a checkpoint does not play itself
                        continue
                    cells.append({
                        "config": spec["config"], "target": tgt, "target_path": tpath, "opponent": opp,
                        "opponent_path": opath, "cond": cond, "cond_spec": cspec, "ic": ic,
                        "episodes": spec.get("episodes", 20), "seed_base": spec.get("seed_base", 12345),
                    })
    return cells


def load_results(path):
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    out[cell_key(r["target"], r["opponent"], r["cond"], r["ic"])] = r
    return out


def cmd_run(args):
    spec = json.load(open(args.spec, encoding="utf-8"))
    if args.episodes:
        spec["episodes"] = args.episodes
    cells = build_cells(spec)
    done_keys = set(load_results(args.out))
    pending = [c for c in cells if cell_key(c["target"], c["opponent"], c["cond"], c["ic"]) not in done_keys]
    print(f"{len(cells)} cells total, {len(cells) - len(pending)} already done, {len(pending)} to run "
          f"({spec.get('episodes', 20)} episodes each) on {args.workers} workers", flush=True)
    t0, finished, retries = time.time(), 0, 0
    while pending and retries <= 8:
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as ex, open(args.out, "a", encoding="utf-8") as fout:
                futures = {ex.submit(run_cell, c): c for c in pending}
                for fut in as_completed(futures):
                    r = fut.result()
                    fout.write(json.dumps(r) + "\n")
                    fout.flush()
                    finished += 1
                    key = cell_key(r["target"], r["opponent"], r["cond"], r["ic"])
                    done_keys.add(key)
                    if finished % 25 == 0 or finished == len(pending):
                        el = time.time() - t0
                        rate = finished / el
                        print(f"[{finished}/{len(pending)}] {el/60:.1f} min elapsed, eta {(len(pending)-finished)/max(rate,1e-9)/60:.0f} min", flush=True)
            pending = []
        except BrokenProcessPool:
            retries += 1
            pending = [c for c in pending if cell_key(c["target"], c["opponent"], c["cond"], c["ic"]) not in done_keys]
            print(f"worker pool died (memory?), restarting with {len(pending)} cells left (retry {retries})", flush=True)
    print("done" if not pending else "STOPPED with cells left", f"in {(time.time()-t0)/60:.1f} min", flush=True)


# ------------------------------------------------------------------------------ report
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def _group_of(label):
    return "bots" if label.startswith("bot_") else "pool"


def cmd_report(args):
    spec = json.load(open(args.spec, encoding="utf-8")) if args.spec else {}
    res = {}
    for path in args.results:  # several result files can be merged (e.g. extra conditions run later)
        res.update(load_results(path))
    if spec.get("opponents") and spec.get("targets"):  # ignore stale cells of opponents/targets no longer in the spec
        res = {k: r for k, r in res.items() if r["opponent"] in spec["opponents"] and r["target"] in spec["targets"]}
    if not res:
        raise SystemExit("no results")
    targets = list(spec.get("targets") or dict.fromkeys(r["target"] for r in res.values()))
    found = {r["cond"] for r in res.values()}
    order = ["clean", "train", "train_both", "train2x", "train2x_both"]
    conds = [c for c in order if c in found] + sorted(c for c in found if c not in order)
    groups = ("bots", "pool")
    base = args.baseline or targets[0]
    lines = []
    w = lines.append

    # episode table keyed by (target, opponent, cond, ic) -> list of records
    def eps(t, opp=None, cond=None, ic=None, group=None):
        out = []
        for r in res.values():
            if r["target"] != t:
                continue
            if opp and r["opponent"] != opp:
                continue
            if cond and r["cond"] != cond:
                continue
            if ic and r["ic"] != ic:
                continue
            if group and _group_of(r["opponent"]) != group:
                continue
            out += [(r["opponent"], r["cond"], r["ic"], i, e) for i, e in enumerate(r["eps"])]
        return out

    def rates(rows):
        c = Counter(e[0] for *_, e in rows)
        n = len(rows)
        if not n:
            return None
        own_crash = c["crash"] + c["mutual_crash"] + c["collision"]
        return {"n": n, "win": 100 * c["victory"] / n, "defeat": 100 * c["defeat"] / n, "crash": 100 * own_crash / n,
                "timeout": 100 * c["truncation"] / n, "opp_crash": 100 * c["opp_crash"] / n,
                "ci": wilson(c["victory"], n), "g": 100 * sum(e[2] for *_, e in rows) / max(1, sum(e[1] for *_, e in rows)),
                "wsteps": float(np.mean([e[1] for *_, e in rows if e[0] == "victory"])) if c["victory"] else float("nan")}

    w("# Noisy evaluation report\n")
    w(f"Results: `{', '.join(os.path.basename(x) for x in args.results)}`; baseline for paired differences: **{base}**. "
      f"Cells found: {len(res)}; episodes: {sum(len(r['eps']) for r in res.values())}.\n")
    n_opp = {g: len({r['opponent'] for r in res.values() if _group_of(r['opponent']) == g}) for g in groups}
    w(f"Opponents in file: {n_opp['bots']} bots, {n_opp['pool']} pool members. Win% = target victory; "
      f"crash% = own crash/collision; timeout% = neither side won. 95% CI = Wilson.\n")

    for g in groups:
        if not n_opp[g]:
            continue
        w(f"\n## {g.upper()}: summary per target and condition\n")
        w("| target | condition | n | win % [95% CI] | defeat % | own crash % | timeout % | G>9 steps % | steps to win |")
        w("|---|---|---|---|---|---|---|---|---|")
        for t in targets:
            for c in conds:
                r = rates(eps(t, cond=c, group=g))
                if r:
                    w(f"| {t} | {c} | {r['n']} | {r['win']:.1f} [{r['ci'][0]:.1f}, {r['ci'][1]:.1f}] | {r['defeat']:.1f} | "
                      f"{r['crash']:.1f} | {r['timeout']:.1f} | {r['g']:.2f} | {r['wsteps']:.0f} |")

        w(f"\n## {g.upper()}: win % matrix (rows = target, columns = condition) and paired difference vs {base}\n")
        w("Paired difference = mean over matching episodes (same opponent, scenario, episode index, condition) of "
          "[target win - baseline win], in percentage points, with a 95% bootstrap interval.\n")
        head = "| target | " + " | ".join(f"{c} win | {c} d vs {base}" for c in conds) + " |"
        w(head)
        w("|---|" + "---|---|" * len(conds))
        rng = np.random.RandomState(1)
        base_map = {}
        for c in conds:
            for opp, cc, ic, i, e in eps(base, cond=c, group=g):
                base_map[(opp, cc, ic, i)] = 1.0 if e[0] == "victory" else 0.0
        for t in targets:
            row = f"| {t} |"
            for c in conds:
                rows = eps(t, cond=c, group=g)
                if not rows:
                    row += " - | - |"
                    continue
                win = 100 * np.mean([1.0 if e[0] == "victory" else 0.0 for *_, e in rows])
                diffs = np.array([(1.0 if e[0] == "victory" else 0.0) - base_map[(opp, cc, ic, i)]
                                  for opp, cc, ic, i, e in rows if (opp, cc, ic, i) in base_map])
                if t == base or len(diffs) == 0:
                    row += f" {win:.1f} | - |"
                else:
                    bs = [diffs[rng.randint(0, len(diffs), len(diffs))].mean() for _ in range(1000)]
                    lo, hi = 100 * np.percentile(bs, [2.5, 97.5])
                    row += f" {win:.1f} | {100*diffs.mean():+.1f} [{lo:+.1f}, {hi:+.1f}] |"
            w(row)

        w(f"\n## {g.upper()}: win % by scenario\n")
        w("| target | condition | " + " | ".join(IC_MODES) + " |")
        w("|---|---|" + "---|" * len(IC_MODES))
        for t in targets:
            for c in conds:
                cells = []
                for ic in IC_MODES:
                    r = rates(eps(t, cond=c, ic=ic, group=g))
                    cells.append(f"{r['win']:.1f}" if r else "-")
                w(f"| {t} | {c} | " + " | ".join(cells) + " |")

        opps = sorted({r["opponent"] for r in res.values() if _group_of(r["opponent"]) == g})
        w(f"\n## {g.upper()}: win % by opponent\n")
        for c in conds:
            w(f"\n**condition: {c}**\n")
            w("| opponent | " + " | ".join(targets) + " |")
            w("|---|" + "---|" * len(targets))
            for o in opps:
                vals = []
                for t in targets:
                    r = rates(eps(t, opp=o, cond=c))
                    vals.append(f"{r['win']:.0f}" if r else "-")
                w(f"| {o} | " + " | ".join(vals) + " |")

    subgroups = spec.get("subgroups") or {}
    if subgroups:
        w("\n## Opponent subgroups: win % / own crash % per target and condition\n")
        for name, labs in subgroups.items():
            labs = set(labs)
            w(f"\n**{name}** ({len(labs)} opponents)\n")
            w("| target | " + " | ".join(f"{c} win / crash" for c in conds) + " |")
            w("|---|" + "---|" * len(conds))
            for t in targets:
                cellvals = []
                for c in conds:
                    r = rates([x for x in eps(t, cond=c) if x[0] in labs])
                    cellvals.append(f"{r['win']:.1f} / {r['crash']:.1f}" if r else "-")
                w(f"| {t} | " + " | ".join(cellvals) + " |")

    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"report written to {args.out}")
    else:
        print(text)


# ----------------------------------------------------------------------------- selftest
def cmd_selftest(_):
    """Fairness / correctness checks that do not need trained models."""
    from tasks.dogfight.experiment_config import load_experiment_config

    cfg = load_experiment_config("exp12.3.5_stage4_ent_coef")
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name, flush=True)
        ok &= bool(cond)

    # 1. observation views == what a native env of that width produces
    envs = {168: _make_env(cfg, "straight", None, ENV_LAGS),
            140: _make_env(cfg, "straight", None, (100, 3, 2, 1, 0)),
            112: _make_env(cfg, "straight", None, (3, 2, 1, 0))}
    obs = {}
    for dim, env in envs.items():
        np.random.seed(77)
        env.ic_mode = "neutral"
        obs[dim], _ = env.reset()
    act_rng = np.random.RandomState(5)
    worst = {140: 0.0, 112: 0.0}
    for step in range(140):  # long enough for the lag-100 frame to exist
        a = act_rng.uniform(-1, 1, 3) * 0.5
        for dim, env in envs.items():
            obs[dim], *_ = env.step({"agent_1": a})
        for dim in (140, 112):
            worst[dim] = max(worst[dim], float(np.abs(obs_view(obs[168]["agent_1"], dim) - obs[dim]["agent_1"]).max()))
    for e in envs.values():
        e.close()
    check(f"obs_view(168->140) equals a native 140 env (max abs diff {worst[140]:.2e})", worst[140] < 1e-6)
    check(f"obs_view(168->112) equals a native 112 env (max abs diff {worst[112]:.2e})", worst[112] < 1e-6)

    # 2. pairing: same (opponent, scenario, episode) -> same geometry/wind/noise draws for any
    #    target and for every noise condition
    def episode_state(cond_name, ic, ep, action_scale):
        cond = CONDITIONS[cond_name]
        env = _make_env(cfg, "weaving", cond)
        env.ic_mode = ic
        seed = episode_seed(12345, "bot_weaving", ic, ep)
        np.random.seed(seed)
        rs = np.random.RandomState(seed ^ 0x5EED5)
        if cond is not None:
            env._noise_override = build_override(cond, rs)
        env.reset()
        f1, f2 = env.fdms["agent_1"], env.fdms["agent_2"]
        # geometry = what the scenario draws (altitude, heading, position); the airspeed is checked
        # separately because a non-zero wind legitimately shifts it (IC speed is ground speed)
        state = {"ic": [f1[k] for k in ("position/h-sl-ft", "attitude/psi-rad", "position/lat-geod-deg", "position/long-gc-deg")]
                 + [f2[k] for k in ("position/h-sl-ft", "attitude/psi-rad", "position/lat-geod-deg", "position/long-gc-deg")],
                 "vc": (f1["velocities/vc-kts"], f2["velocities/vc-kts"])}
        if cond is not None:
            plan = env._noise_plan
            state.update(wind=plan.wind_ned_fps, sev=plan.severity,
                         bias=env._sensor_models["agent_1"].bias.copy(), cbias=env._ctrl_models["agent_1"].bias.copy(),
                         turb=(f1["atmosphere/randomseed"], f2["atmosphere/randomseed"]))
        env.close()
        return state

    s_a = episode_state("train", "offensive", 3, 0.0)
    s_b = episode_state("train", "offensive", 3, 1.0)  # "another target" = same draws, nothing target-specific
    s_clean = episode_state("clean", "offensive", 3, 0.0)
    s_2x = episode_state("train2x", "offensive", 3, 0.0)
    s_other = episode_state("train", "offensive", 4, 0.0)
    check("same cell/episode twice -> identical geometry, airspeed, wind, bias, turbulence seeds",
          s_a["ic"] == s_b["ic"] and s_a["vc"] == s_b["vc"] and s_a["wind"] == s_b["wind"]
          and np.array_equal(s_a["bias"], s_b["bias"]) and s_a["turb"] == s_b["turb"])
    check("clean, train and train2x share the episode's initial geometry", s_clean["ic"] == s_a["ic"] == s_2x["ic"])
    check("airspeed differs between clean and windy only by the wind (IC speed is ground speed)",
          abs(s_clean["vc"][0] - s_a["vc"][0]) <= np.hypot(*s_a["wind"]) / 1.68781 + 1.0)
    check("train2x wind is the train wind scaled by 2 (same underlying draw)",
          np.allclose(np.array(s_2x["wind"]), 2 * np.array(s_a["wind"])))
    check("a different episode index changes geometry and wind", s_other["ic"] != s_a["ic"] and s_other["wind"] != s_a["wind"])
    check("the two aircraft get different turbulence seeds", s_a["turb"][0] != s_a["turb"][1])

    # 3. noise lands on the target only
    env = _make_env(cfg, "weaving", CONDITIONS["train"])
    np.random.seed(1)
    env._noise_override = build_override(CONDITIONS["train"], np.random.RandomState(1))
    env.reset()
    check("agent_1 has sensor+control noise active, agent_2 is clean",
          env._sensor_models["agent_1"].active and env._ctrl_models["agent_1"].active
          and not env._sensor_models["agent_2"].active and not env._ctrl_models["agent_2"].active)
    check("noise levels equal the fixed condition (eps 0.1, delay 2, ctrl 0.05)",
          env._sensor_models["agent_1"].eps == 0.1 and env._sensor_models["agent_1"].delay == 2
          and env._ctrl_models["agent_1"].noise_sigma == 0.05)
    env.close()
    print("ALL PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--spec", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)))
    p.add_argument("--episodes", type=int, default=0, help="override spec episodes per cell")
    p = sub.add_parser("report")
    p.add_argument("--results", required=True, nargs="+")
    p.add_argument("--spec")
    p.add_argument("--baseline")
    p.add_argument("--out")
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "report":
        cmd_report(args)
    else:
        sys.exit(cmd_selftest(args))


if __name__ == "__main__":
    main()
