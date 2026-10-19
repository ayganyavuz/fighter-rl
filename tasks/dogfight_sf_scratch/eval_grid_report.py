"""Exp 23 grid report: policy x noise level tables and a degradation plot.

Reads eval_han results (a spec with `noise_levels`: target labels "<policy>~<level>") and/or eval_matchups results
(`--noise-levels`, the scripted bots), pools every start set / variant / bot, and prints, for the end of the episode
("final", 300 s) and for the outcome at the snapshot time ("snapshot", 180 s; fields 10-12 / counts_at_snapshot):
win % (victory + the bot's crash) with a Wilson 95% interval, loss %, collision %, mutual-kill % (the tie of a same-step
hold with the lock off) and timeout %.

    python -m tasks.dogfight_sf_scratch.eval_grid_report --han R.jsonl --spec SPEC.json [--bots B.json] \
        [--out R.md] [--png R.png]
"""

import argparse
import json
import os
from collections import Counter

from tasks.dogfight.eval_han import wilson

LEVELS = {"clean": "clean", "eval_half": "1/2", "eval_train": "1x", "eval_x2": "2x", "-": "-"}
WIN = ("victory", "opp_crash")
LOSS = ("defeat", "crash")
METRICS = (("Win % [95% CI]", WIN, True), ("Loss %", LOSS, False), ("Collision %", ("collision",), False),
           ("Mutual-kill % (tie)", ("mutual_kill",), False), ("Timeout %", ("truncation",), False))
VIEWS = (("final", "end of the episode"), ("snapshot", "outcome at the snapshot time"))


def split_label(label):
    policy, _, level = label.partition("~")
    return policy, level or "-"


def load_han(path):
    """{view: {(policy, level): Counter}} from an eval_han results file."""
    out = {v: {} for v, _ in VIEWS}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = split_label(r["target"])
            for e in r["eps"]:
                out["final"].setdefault(key, Counter())[e[0]] += 1
                out["snapshot"].setdefault(key, Counter())[e[10] if len(e) > 12 else e[0]] += 1
    return out


def load_bots(path):
    """({view: {(policy, level): Counter}}, {(policy, level, bot): Counter}) from an eval_matchups results file."""
    out, per_bot = {v: {} for v, _ in VIEWS}, {}
    for c in json.load(open(path, encoding="utf-8"))["cells"]:
        key = split_label(c["target_label"])
        out["final"].setdefault(key, Counter()).update(c["counts"])
        out["snapshot"].setdefault(key, Counter()).update(c.get("counts_at_snapshot", c["counts"]))
        per_bot.setdefault(key + (c["opponent_label"],), Counter()).update(c["counts"])
    return out, per_bot


def cell(c, keys, ci):
    n = sum(c.values())
    if not n:
        return "-"
    k = sum(c[x] for x in keys)
    if not ci:
        return f"{100 * k / n:.1f}"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f} [{lo:.0f}, {hi:.0f}]"


def tables(title, data, policies, levels):
    lines = []
    for view, view_name in VIEWS:
        d = data[view]
        n = max((sum(c.values()) for c in d.values()), default=0)
        lines += [f"## {title}: {view_name} (up to {n} episodes per cell)", ""]
        for name, keys, ci in METRICS:
            lines += [f"**{name}**", "", "| policy | " + " | ".join(LEVELS.get(lv, lv) for lv in levels) + " |",
                      "|---|" + "---|" * len(levels)]
            for p in policies:
                lines.append(f"| {p} | " + " | ".join(cell(d.get((p, lv), Counter()), keys, ci) for lv in levels) + " |")
            lines.append("")
    return lines


def per_bot_tables(per_bot, policies, levels):
    bots = sorted({k[2] for k in per_bot})
    lines = ["## Scripted bots, win % per bot (end of the episode, all start sets pooled)", ""]
    for lv in levels:
        lines += [f"**noise {LEVELS.get(lv, lv)}**", "", "| policy | " + " | ".join(b.replace("bot_", "") for b in bots) + " |",
                  "|---|" + "---|" * len(bots)]
        for p in policies:
            lines.append(f"| {p} | " + " | ".join(cell(per_bot.get((p, lv, b), Counter()), WIN, False) for b in bots) + " |")
        lines.append("")
    return lines


def plot(png, panels, policies, levels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.6), squeeze=False)
    xs = list(range(len(levels)))
    for ax, (title, data) in zip(axes[0], panels):
        for p in policies:
            ys, lo, hi = [], [], []
            for lv in levels:
                c = data["final"].get((p, lv), Counter())
                n = sum(c.values())
                k = sum(c[x] for x in WIN)
                a, b = wilson(k, n)
                ys.append(100 * k / n if n else float("nan"))
                lo.append(ys[-1] - a if n else 0.0)
                hi.append(b - ys[-1] if n else 0.0)
            color = "#4c72b0" if p.startswith("E21") else "#dd8452"
            style = "--" if "-N" not in p else (":" if p.endswith("@50") else "-")
            ax.errorbar(xs, ys, yerr=[lo, hi], color=color, ls=style, marker="o", capsize=3, label=p)
        ax.set_xticks(xs)
        ax.set_xticklabels([LEVELS.get(lv, lv) for lv in levels])
        ax.set_xlabel("noise level (1x = the training maxima)")
        ax.set_ylabel("win % (end of the episode)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(png, dpi=140)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--han", help="eval_han results (.jsonl)")
    ap.add_argument("--spec", help="the spec of --han (policy and level order)")
    ap.add_argument("--bots", help="eval_matchups results (.json)")
    ap.add_argument("--out", default="")
    ap.add_argument("--png", default="")
    args = ap.parse_args()
    lines, panels, per_bot = ["# Exp 23 grid report", ""], [], {}
    policies, levels = [], []
    if args.han:
        spec = json.load(open(args.spec, encoding="utf-8"))
        policies, levels = list(spec["targets"]), list(spec.get("noise_levels") or ["-"])
        han = load_han(args.han)
        lines += tables("Han decision tree", han, policies, levels)
        panels.append(("Han decision tree (8 variants)", han))
    if args.bots:
        bots, per_bot = load_bots(args.bots)
        if not policies:
            policies = list(dict.fromkeys(k[0] for k in bots["final"]))
            levels = [lv for lv in LEVELS if any(k[1] == lv for k in bots["final"])]
        lines += tables("Scripted bots", bots, policies, levels) + per_bot_tables(per_bot, policies, levels)
        panels.append(("Scripted bots (6)", bots))
    text = "\n".join(lines) + "\n"
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        open(args.out, "w", encoding="utf-8").write(text)
    print(text)
    if args.png and panels:
        plot(args.png, panels, policies, levels)
        print("plot ->", args.png)


if __name__ == "__main__":
    main()
