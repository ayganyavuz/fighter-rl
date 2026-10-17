"""Evaluation of checkpoints against the decision-tree opponent of Han et al. (arXiv 2407.01571).

Every TARGET (agent_1, deterministic) plays the eight variants `han_<SP><ES><YY>` of the tree
(tasks/dogfight/han_bot.py) from N episodes of the paper's random initial conditions
(`ic_mode="han"`, see han_bot.HAN_MACH / HAN_ALT_M); the bot is agent_2. Table I of the paper lists the win / loss / tie rate of its
DDQN agent against the same eight variants (400 episodes each). Termination and kill rules are the
env's own (see HAN_BASELINE.md); the bot re-selects its maneuver every step (15 Hz).

    python -m tasks.dogfight.eval_han run    --spec SPEC.json --out R.jsonl [--workers 6] [--only T1,T2]
    python -m tasks.dogfight.eval_han report --results R.jsonl --spec SPEC.json [--out R.md]

Start sets: `ic_mode="han"` by default; a spec with `ic_episodes` ({"random": 30, "neutral": 10, ...}) runs our own
training start sets with that many episodes each instead. Runs resume: finished (target, variant, start set) cells in
--out are skipped, so more targets can be added to the same results file later.

Paired design: the episode seed depends only on (seed_base, episode index), never on the target or
the variant, so every target meets the same initial conditions against every variant.

Win / Loss / Tie follow the paper's bookkeeping: Win = we kill it or it crashes; Loss = it kills us
or we hit the ground; Tie = timeout, mid-air collision (both fail, as in the paper), mutual crash,
out of bounds. The full outcome classes are kept in the report.
"""
import argparse
import json
import os
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from tasks.dogfight.eval_advanced_noisy import ENV_LAGS, MAX_STEPS, _make_env, _policy, classify, obs_view
from tasks.dogfight.han_bot import MODE_NAMES

# Table I of the paper (win, loss, tie %, DDQN agent, 400 random initial conditions per variant),
# rows in the order of the paper's table. The row-to-switch mapping was checked against the ticks of
# the PDF table (protection matters most, escape only together with protection, yo-yo hardly matters).
HAN_TABLE_I = {
    "han_000": (54.00, 30.50, 15.50),
    "han_100": (70.75, 15.25, 14.00),
    "han_010": (56.50, 30.50, 13.00),
    "han_001": (53.00, 31.50, 15.50),
    "han_011": (55.75, 31.25, 13.50),
    "han_101": (70.00, 15.25, 14.75),
    "han_110": (85.50, 9.50, 5.00),
    "han_111": (85.75, 9.25, 5.00),
}
VARIANTS = tuple(HAN_TABLE_I)
WIN_CLASSES = ("victory", "opp_crash")
LOSS_CLASSES = ("defeat", "crash")


def wlt(outcome):
    if outcome in WIN_CLASSES:
        return "W"
    if outcome in LOSS_CLASSES:
        return "L"
    return "T"


def episode_seed(seed_base, ep):
    return zlib.crc32(f"{seed_base}|han|{ep}".encode()) & 0x7FFFFFFF


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * (c - h), 100 * (c + h))


# ------------------------------------------------------------------------------ worker
def run_cell(task):
    import torch

    from tasks.dogfight.experiment_config import load_experiment_config

    torch.set_num_threads(1)
    cfg = load_experiment_config(task["config"])
    net_a = _policy(task["target_path"])
    dim_a = net_a.arch["obs_dim"]
    env = _make_env(cfg, task["variant"], None)
    env.ic_mode = task["ic"]
    env.symmetric_wez = True  # the bot scores a kill with the same rule as a league opponent
    records = []
    for ep in range(task["episodes"]):
        np.random.seed(episode_seed(task["seed_base"], ep))
        obs, _ = env.reset()
        done, steps, g_steps, bot_g_steps, last_a = False, 0, 0, 0, None
        while not done and steps < MAX_STEPS:
            action = net_a.predict(obs_view(obs["agent_1"], dim_a), deterministic=True)[0]
            obs, _, terms, truncs, infos = env.step({"agent_1": action})
            steps += 1
            nz_bot = env.fdms["agent_2"]["accelerations/Nz"]
            if nz_bot > 9.0 or nz_bot < -3.0:  # same condition as our g_limit_penalty
                bot_g_steps += 1
            ia = infos.get("agent_1", {})
            if ia.get("reward_components"):
                last_a = ia
                if ia["reward_components"].get("g_limit_penalty", 0.0) < 0:
                    g_steps += 1
            done = any(terms.values()) or any(truncs.values())
        em = last_a.get("eval_metrics", {})
        a, o = em.get("agent_1", {}), em.get("agent_2", {})
        mc = env._han_bot.mode_counts
        records.append([
            classify(last_a["reward_components"], None), steps, g_steps,
            a.get("total_wez_time", 0), o.get("total_wez_time", 0), round(float(a.get("min_dist", 0.0)), 0),
            [mc[m] for m in sorted(MODE_NAMES)], bot_g_steps,
        ])
    env.close()
    return {"target": task["target"], "variant": task["variant"], "ic": task["ic"], "eps": records}


REC_FIELDS = ("outcome", "steps", "g_steps", "wez_a", "wez_o", "min_dist_ft", "bot_modes", "bot_g_steps")


# ------------------------------------------------------------------------------- driver
def ic_plan(spec):
    """{start set: episodes per (target, variant)}. Default: one start set, ic_mode "han" (the paper's generator on
    the Mach / altitude / separation range shared with our training). `ic_episodes` (e.g. {"random": 30, "neutral": 10,
    "offensive": 10, "defensive": 10}) selects our own training start sets with their own episode counts instead."""
    if spec.get("ic_episodes"):
        return dict(spec["ic_episodes"])
    return {ic: spec.get("episodes", 20) for ic in spec.get("ic_modes", ["han"])}


def build_cells(spec, only=None):
    """`only`: optional list of target names to run (the rest of the spec's targets are skipped)."""
    targets = {t: p for t, p in spec["targets"].items() if not only or t in only}
    return [
        {"config": spec["config"], "target": t, "target_path": p, "variant": v, "ic": ic,
         "episodes": n, "seed_base": spec.get("seed_base", 20261017)}
        for ic, n in ic_plan(spec).items() for v in spec.get("variants", VARIANTS)
        for t, p in targets.items()
    ]


def cell_key(r):
    return (r["target"], r["variant"], r.get("ic", "han"))


def load_results(path):
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    out[cell_key(r)] = r
    return out


def cmd_run(args):
    spec = json.load(open(args.spec, encoding="utf-8"))
    if args.episodes:
        spec["episodes"] = args.episodes
    only = [t for t in args.only.split(",") if t] if args.only else None
    unknown = [t for t in (only or []) if t not in spec["targets"]]
    if unknown:
        raise SystemExit(f"unknown target(s) {unknown}; spec has {list(spec['targets'])}")
    cells = build_cells(spec, only)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = set(load_results(args.out))
    pending = [c for c in cells if cell_key(c) not in done]
    plan = ", ".join(f"{ic} x{n}" for ic, n in ic_plan(spec).items())
    print(f"{len(cells)} cells, {len(cells) - len(pending)} done, {len(pending)} to run "
          f"(start sets: {plan}) on {args.workers} workers", flush=True)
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
                    done.add(cell_key(r))
                    if finished % 10 == 0 or finished == len(pending):
                        el = time.time() - t0
                        print(f"[{finished}/{len(pending)}] {el/60:.1f} min, eta "
                              f"{(len(pending)-finished)/max(finished/el,1e-9)/60:.0f} min", flush=True)
            pending = []
        except BrokenProcessPool:
            retries += 1
            pending = [c for c in pending if cell_key(c) not in done]
            print(f"worker pool died, restarting with {len(pending)} cells (retry {retries})", flush=True)
    print("done" if not pending else "STOPPED with cells left", f"in {(time.time()-t0)/60:.1f} min", flush=True)


# ------------------------------------------------------------------------------ report
def cmd_report(args):
    spec = json.load(open(args.spec, encoding="utf-8"))
    all_res = load_results(args.results)
    targets = list(spec["targets"])
    variants = list(spec.get("variants", VARIANTS))
    plan = ic_plan(spec)
    lines = ["# Han et al. decision-tree opponent: results", "",
             f"Results `{os.path.basename(args.results)}`; episodes per (target, variant): "
             + ", ".join(f"{n} `{ic}`" for ic, n in plan.items())
             + ", paired across targets and variants (the seed depends only on the episode index). "
             "Win/Loss/Tie as in the paper (collision and timeout = tie). 95% CI = Wilson. "
             "Start set `han`: the paper's generator (+-3 km box, random headings, level start, pairs > 2220 m apart) on "
             "Mach 0.5-0.9 and 10-20k ft, the range shared with our training distribution (the paper uses 0.3-0.9, 3-8 km "
             "and 500 m); `random` / `neutral` / `offensive` / `defensive` are our own training start sets.", ""]
    if len(plan) > 1:  # pooled over the start sets first: the headline numbers
        pooled = {}
        for (t, v, i_), r in all_res.items():
            if i_ in plan:
                pooled.setdefault((t, v), {"eps": []})["eps"] += r["eps"]
        lines += [f"# All start sets pooled ({sum(plan.values())} episodes per target and variant)", ""]
        lines += _report_body(pooled, targets, variants)
    for ic in plan:
        res = {(t, v): r for (t, v, i_), r in all_res.items() if i_ == ic}
        lines += [f"# Start set: `{ic}` ({plan[ic]} episodes per cell)", ""]
        lines += _report_body(res, targets, variants)
    text = "\n".join(lines) + "\n"
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        open(args.out, "w", encoding="utf-8").write(text)
    print(text)


def _report_body(res, targets, variants):
    lines = []

    def counts(t, v):
        r = res.get((t, v))
        if not r:
            return None
        return Counter(wlt(e[0]) for e in r["eps"]), len(r["eps"])

    lines += ["## Win % per target and variant (n per cell in the header)", "",
              "| target | " + " | ".join(v.split("_", 1)[1] for v in variants) + " | pooled win % [95% CI] | pooled loss | pooled tie | G>9 steps % |",
              "|---|" + "---|" * (len(variants) + 4)]
    for t in targets:
        row, W, L, T, N, gs, st = [], 0, 0, 0, 0, 0, 0
        for v in variants:
            c = counts(t, v)
            if c is None:
                row.append("-")
                continue
            cn, n = c
            row.append(f"{100*cn['W']/n:.0f}")
            W, L, T, N = W + cn["W"], L + cn["L"], T + cn["T"], N + n
            gs += sum(e[2] for e in res[(t, v)]["eps"])
            st += sum(e[1] for e in res[(t, v)]["eps"])
        if N:
            lo, hi = wilson(W, N)
            lines.append(f"| {t} | " + " | ".join(row) + f" | {100*W/N:.1f} [{lo:.0f}, {hi:.0f}] | {100*L/N:.1f} | "
                         f"{100*T/N:.1f} | {100*gs/max(st,1):.2f} |")
    if set(variants) == set(VARIANTS):
        mean_w = np.mean([w for w, _, _ in HAN_TABLE_I.values()])
        mean_l = np.mean([l for _, l, _ in HAN_TABLE_I.values()])
        mean_t = np.mean([t for _, _, t in HAN_TABLE_I.values()])
        lines.append("| **Han DDQN (Table I)** | " + " | ".join(f"{HAN_TABLE_I[v][0]:.0f}" for v in variants)
                     + f" | {mean_w:.1f} (mean of the 8 rows) | {mean_l:.1f} | {mean_t:.1f} | - |")
    lines += ["", "Variant columns: SP (height + velocity protection) ES (escape) YY (yo-yo) as bits, 1 = on.", ""]

    lines += ["## Full Win / Loss / Tie (%) of the full tree (`han_111`) and the weakest tree (`han_000`)", "",
              "| target | variant | win | loss | tie | victory | opp_crash | defeat | crash | collision | mutual_crash | out_of_bounds | timeout |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in targets:
        for v in ("han_111", "han_000"):
            r = res.get((t, v))
            if not r:
                continue
            n = len(r["eps"])
            oc = Counter(e[0] for e in r["eps"])
            w = sum(oc[k] for k in WIN_CLASSES)
            lo_ = sum(oc[k] for k in LOSS_CLASSES)
            lines.append(f"| {t} | {v} | {100*w/n:.0f} | {100*lo_/n:.0f} | {100*(n-w-lo_)/n:.0f} | "
                         + " | ".join(f"{100*oc[k]/n:.0f}" for k in ("victory", "opp_crash", "defeat", "crash", "collision",
                                                                    "mutual_crash", "out_of_bounds", "truncation")) + " |")
    lines += ["", "## Outcome mix per variant (%, all targets pooled): who ends the episode", "",
              "| variant | n | victory (our kill) | opp_crash (bot hit the ground) | defeat (bot kill) | crash (we hit the ground) | collision | timeout | other | G>9 steps %: ours | G>9 steps %: bot |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in variants:
        oc, n, g_o, g_b, st = Counter(), 0, 0, 0, 0
        for t in targets:
            r = res.get((t, v))
            if r:
                for e in r["eps"]:
                    oc[e[0]] += 1
                    n += 1
                    g_o, st = g_o + e[2], st + e[1]
                    g_b += e[7] if len(e) > 7 else 0
        if n:
            other = n - sum(oc[k] for k in ("victory", "opp_crash", "defeat", "crash", "collision", "truncation"))
            lines.append(f"| {v} | {n} | " + " | ".join(f"{100*oc[k]/n:.1f}" for k in ("victory", "opp_crash", "defeat", "crash", "collision", "truncation"))
                         + f" | {100*other/n:.1f} | {100*g_o/max(st,1):.2f} | {100*g_b/max(st,1):.2f} |")
    lines += ["", "## Bot maneuver usage (share of steps, all targets pooled)", "",
              "| variant | " + " | ".join(MODE_NAMES[m] for m in sorted(MODE_NAMES)) + " |", "|---|" + "---|" * len(MODE_NAMES)]
    for v in variants:
        tot = np.zeros(len(MODE_NAMES))
        for t in targets:
            r = res.get((t, v))
            if r:
                for e in r["eps"]:
                    tot += np.array(e[6], dtype=float)
        if tot.sum():
            lines.append(f"| {v} | " + " | ".join(f"{100*x/tot.sum():.1f}" for x in tot) + " |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--spec", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--episodes", type=int, default=0, help="episodes per cell (ignored when the spec has ic_episodes)")
    r.add_argument("--only", default="", help="comma-separated target names to run, e.g. R50@50,R50@110")
    p = sub.add_parser("report")
    p.add_argument("--results", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--out", default="")
    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
