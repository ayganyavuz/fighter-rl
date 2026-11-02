"""Checkpoint-selection tables (Eval X3 style) from an eval_matchups JSON: every target against each RL opponent and the bots.

    python -m tasks.dogfight_sf_scratch.eval_ckpt_select eval_results/x3/exp24_4_ckpt_select.json [out.md]
    python -m tasks.dogfight_sf_scratch.eval_ckpt_select a.json b.json [...] [out.md]    (several runs of the same seed in one table)

Win = victory + the opponent's crash; L = defeat + crash + out of bounds; C = collision; T = timeout (all in %).
  * Table 1, per RL opponent (every opponent that is not a bot), the equal starts (neutral and random: the ones that favour nobody,
    Exp 24.3's "equal-start" row): W / L / C / T %; then the bots, all starts, counts of the episodes played (Exp 24.3's "of 200":
    W / L / C / T).
  * Table 2, per RL opponent, the defensive starts (where the passivity drift of Exp 24.3 sits): W / T %.
Targets keep the order of the JSON. Two short rankings follow: by the mean equal-start win % over the RL opponents (ties: fewer
timeouts) and by bot wins (ties: fewer collisions).
"""

import json
import sys
from collections import Counter, defaultdict

EQUAL_STARTS = ("neutral", "random")
WIN = ("victory", "opp_crash")
LOSS = ("defeat", "crash", "mutual_crash", "out_of_bounds")


def split(cnt):
    """(episodes, win, loss, collision, timeout) of a Counter of outcomes."""
    return (sum(cnt.values()), sum(cnt[k] for k in WIN), sum(cnt[k] for k in LOSS), cnt["collision"], cnt["truncation"])


def pct(part, n):
    return 100.0 * part / n if n else float("nan")


def collect(cells):
    """{target: {(opponent, start set): Counter}}"""
    agg = defaultdict(lambda: defaultdict(Counter))
    for c in cells:
        agg[c["target_label"]][(c["opponent_label"], c["ic"])].update(c["counts"])
    return agg


def rows(agg, order, rl_opponents):
    out = []
    for t in order:
        a = agg.get(t)
        if a is None:
            continue
        r = dict(target=t, eq={}, dfn={})
        for o in rl_opponents:
            r["eq"][o] = split(sum((a[(o, ic)] for ic in EQUAL_STARTS), Counter()))
            r["dfn"][o] = split(a[(o, "defensive")])
        r["bots"] = split(sum((v for (o, _), v in a.items() if o.startswith("bot_")), Counter()))
        out.append(r)
    return out


def mean_eq_win(r):
    wins = [pct(v[1], v[0]) for v in r["eq"].values() if v[0]]
    return sum(wins) / len(wins) if wins else float("nan")


def mean_eq_timeout(r):
    t = [pct(v[4], v[0]) for v in r["eq"].values() if v[0]]
    return sum(t) / len(t) if t else float("nan")


def render(results, rl_opponents):
    head = ["target"] + [f"vs {o}, equal starts (n) W / L / C / T %" for o in rl_opponents] + ["bots (n) W / L / C / T"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in results:
        cols = [f"({v[0]}) {pct(v[1], v[0]):.1f} / {pct(v[2], v[0]):.1f} / {pct(v[3], v[0]):.1f} / {pct(v[4], v[0]):.1f}"
                for v in (r["eq"][o] for o in rl_opponents)]
        n, w, l, c, t = r["bots"]
        lines.append("| " + " | ".join([r["target"]] + cols + [f"({n}) {w} / {l} / {c} / {t}"]) + " |")
    head2 = ["target"] + [f"vs {o}, defensive starts W / T %" for o in rl_opponents]
    lines += ["", "| " + " | ".join(head2) + " |", "|" + "|".join("---" for _ in head2) + "|"]
    for r in results:
        cols = [f"{pct(v[1], v[0]):.1f} / {pct(v[4], v[0]):.1f}" for v in (r["dfn"][o] for o in rl_opponents)]
        lines.append("| " + " | ".join([r["target"]] + cols) + " |")
    ranked = sorted(results, key=lambda r: (mean_eq_win(r), -mean_eq_timeout(r)), reverse=True)[:5]
    lines += ["", "Top 5 by the mean equal-start win % over " + ", ".join(rl_opponents) + ":"]
    lines += [f"  {r['target']}: {mean_eq_win(r):.1f}% (mean T {mean_eq_timeout(r):.1f}%)" for r in ranked]
    ranked = sorted(results, key=lambda r: (r["bots"][1], -r["bots"][3]), reverse=True)[:5]
    lines += ["", "Top 5 by bot wins (ties: fewer collisions):"]
    lines += [f"  {r['target']}: {r['bots'][1]} of {r['bots'][0]} (L {r['bots'][2]}, C {r['bots'][3]}, T {r['bots'][4]})" for r in ranked]
    return "\n".join(lines) + "\n"


def merge(paths):
    """One eval_matchups JSON out of several (same seed, so the tables are comparable): the targets and opponents of all, the cells
    of the first file for a (target, opponent, start set) that is in more than one."""
    out = dict(targets={}, opponents={}, cells=[])
    seen = set()
    for path in paths:
        d = json.load(open(path, encoding="utf-8"))
        out["targets"].update({k: v for k, v in d["targets"].items() if k not in out["targets"]})
        out["opponents"].update({k: v for k, v in d["opponents"].items() if k not in out["opponents"]})
        for c in d["cells"]:
            key = (c["target_label"], c["opponent_label"], c["ic"])
            if key not in seen:
                seen.add(key)
                out["cells"].append(c)
    return out


def main():
    args = sys.argv[1:]
    out = args.pop() if len(args) > 1 and args[-1].endswith(".md") else None
    d = merge(args)
    rl_opponents = [o for o in d["opponents"] if not o.startswith("bot_")]
    text = render(rows(collect(d["cells"]), list(d["targets"]), rl_opponents), rl_opponents)
    if out:
        open(out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
