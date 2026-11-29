"""Exp 24.9 against opponents from outside the league lineage: Han et al.'s decision tree and NASA's AMLB, for every 5M
snapshot and the final of the six arms (a..f), with E22@100 and the 24.8.3 final as references. Runs with eval_han.py.

    python -m tasks.dogfight_sf_scratch.external_eval spec  --out DIR [--train-dir D] [--only-arms a f]
    python -m tasks.dogfight_sf_scratch.external_eval table --results R.jsonl --out R.md

Rules: exp24_9_eval_wide (the area kill rule of Eval X3 / X4, randomised neutral / offensive / defensive starts), 50 ft
collisions, paired episode seeds. Start sets: "han" (the paper's generator), random, neutral, offensive, defensive.
Per model: Han 8 variants x 5 start sets x 8 = 320 episodes, AMLB 5 start sets x 30 = 150.
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict

ARMS = {
    "a": "exp24_9a_stage1_4_plain",
    "b": "exp24_9b_stage1_4_pfsp",
    "c": "exp24_9c_stage1_4_switch",
    "d": "exp24_9d_stage1_4_pfsp_switch",
    "e": "exp24_9e_stage1_4_pfsp_switch_rollback",
    "f": "exp24_9f_stage1_4_pfsp_switch_rollback_t0",
}
REFERENCES = {
    "E22@100": "eval_pool/targets/e22_100M.pt",
    "E24.8.3-final": "train_dir/exp24_8_3_stage1_4_rollback_holdout/final_policy.pt",
}
START_SETS = ("han", "random", "neutral", "offensive", "defensive")
HAN_VARIANTS = ["han_111", "han_110", "han_101", "han_100", "han_011", "han_010", "han_001", "han_000"]
OPPONENTS = {"han": (HAN_VARIANTS, 8), "aml": (["aml_b"], 30)}  # variants, episodes per (variant, start set)
STEPS = list(range(5, 101, 5))  # 100 = the final policy
WIN = ("victory", "opp_crash")
LOSS = ("defeat", "crash", "mutual_crash", "out_of_bounds")
ROOT = "tasks/dogfight_sf_scratch"


def targets(train_dir, arms):
    """{label: policy path}: "<arm>@5M" .. "<arm>@95M" from the pool snapshots, "<arm>@100M" the final, then the references."""
    out = {}
    for arm in arms:
        run = os.path.join(train_dir, ARMS[arm])
        snaps = {}
        for path in glob.glob(os.path.join(run, "opponent_pool", "snap_*.pt")):
            steps = int(os.path.basename(path)[len("snap_"):-len(".pt")])
            if steps:
                snaps[5 * round(steps / 5_000_000)] = path
        snaps[100] = os.path.join(run, "final_policy.pt")
        missing = [m for m in STEPS if m not in snaps or not os.path.exists(snaps[m])]
        if missing:
            raise SystemExit(f"{ARMS[arm]}: no policy for {missing} M")
        out.update({f"{arm}@{m}M": snaps[m].replace(os.sep, "/") for m in STEPS})
    for label, rel in REFERENCES.items():
        path = f"{ROOT}/{rel}"
        if not os.path.exists(path):
            raise SystemExit(f"missing reference {path}")
        out[label] = path
    return out


def write_specs(out_dir, train_dir, arms):
    found = targets(train_dir, arms)
    os.makedirs(out_dir, exist_ok=True)
    for name, (variants, episodes) in OPPONENTS.items():
        spec = {"config": "exp24_9_eval_wide", "engagement_rules": "v2", "collision_radius_ft": 50.0, "seed_base": 20261017,
                "ic_episodes": {s: episodes for s in START_SETS}, "variants": variants, "targets": found}
        path = os.path.join(out_dir, f"exp24_9_{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=1)
        print(f"{path}: {len(found)} targets, {len(found) * len(variants) * len(START_SETS) * episodes} episodes")


def wlt(counts):
    n = sum(counts.values())
    if not n:
        return "-"
    return "%.0f / %.0f / %.0f" % tuple(100 * sum(counts[k] for k in keys) / n for keys in (WIN, LOSS, ("truncation",)))


def table(results, out):
    counts = defaultdict(Counter)  # (target, start set) -> outcomes
    with open(results, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                counts[r["target"], r["ic"].split("#")[0]].update(e[0] for e in r["eps"])
    labels = {t for t, _ in counts}
    arms = [a for a in ARMS if f"{a}@100M" in labels]
    refs = [r for r in REFERENCES if r in labels]
    total = lambda ts, sets=START_SETS: sum((counts[t, s] for t in ts for s in sets), Counter())
    head = lambda first, cols: ["| " + " | ".join([first] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    lines = [f"# {os.path.basename(results)}: win / loss / timeout % (the rest are collisions)", "",
             "## All start sets, per 5M step", ""] + head("step", arms)
    for m in STEPS:
        lines.append(f"| {m}M | " + " | ".join(wlt(total([f"{a}@{m}M"])) for a in arms) + " |")
    for title, steps in (("30M..final", [m for m in STEPS if m >= 30]), ("final model", [100])):
        lines += ["", f"## Per start set, {title}", ""] + head("model", list(START_SETS) + ["all"])
        for a in arms:
            ts = [f"{a}@{m}M" for m in steps]
            lines.append(f"| {a} | " + " | ".join(wlt(total(ts, (s,))) for s in START_SETS) + f" | {wlt(total(ts))} |")
        for r in refs:
            lines.append(f"| {r} | " + " | ".join(wlt(total([r], (s,))) for s in START_SETS) + f" | {wlt(total([r]))} |")
    for s in START_SETS:
        lines += ["", f"## Start set {s}, per 5M step", ""] + head("step", arms)
        for m in STEPS:
            lines.append(f"| {m}M | " + " | ".join(wlt(total([f"{a}@{m}M"], (s,))) for a in arms) + " |")
    text = "\n".join(lines) + "\n"
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n".join(lines[: lines.index(f"## Start set {START_SETS[0]}, per 5M step")]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spec")
    s.add_argument("--out", required=True)
    s.add_argument("--train-dir", default=f"{ROOT}/train_dir")
    s.add_argument("--only-arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    t = sub.add_parser("table")
    t.add_argument("--results", required=True)
    t.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "spec":
        write_specs(args.out, args.train_dir, args.only_arms)
    else:
        table(args.results, args.out)


if __name__ == "__main__":
    main()
