"""Markdown summary of an eval_matchups JSON: targets side by side, per starting geometry, per pool run,
per bot, hardest opponents.

    python -m tasks.dogfight_sf_scratch.eval_summary eval_results/pool78_eval_20261011.json [out.md]
"""

import json
import sys
from collections import Counter, defaultdict

IC_ORDER = ("random", "neutral", "offensive", "defensive")
OUT_KEYS = (("victory", "Win"), ("defeat", "Defeat"), ("collision", "Çarpışma"), ("crash", "Çakılma"),
            ("opp_crash", "RakipÇak"), ("truncation", "Timeout"))
METRICS = (("enerji", "Enerji (biz vs rakip)"), ("ustunluk", "Üstünlük (adım)"), ("wez", "WEZ (adım)"),
           ("fine", "Fine <3° (adım)"), ("vfine", "VeryFine <1° (adım)"))


def pct(cnt, key):
    n = sum(cnt.values())
    return 100.0 * cnt.get(key, 0) / n if n else float("nan")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def main():
    d = json.load(open(sys.argv[1]))
    targets = list(d["targets"])
    cells = d["cells"]
    is_bot = lambda c: c["opponent_label"].startswith("bot_")
    lines = [f"# Eval summary — {sys.argv[1].split('/')[-1]}", "",
             f"Config `{d['config']}`, {d['episodes']} episodes per (target, opponent, geometry) cell, deterministic. "
             f"Targets: {', '.join(targets)}.", ""]

    for title, sel in (("Botlara karşı (6 scripted bot)", is_bot), ("RL havuzuna karşı", lambda c: not is_bot(c))):
        part = [c for c in cells if sel(c)]
        n_opp = len({c["opponent_label"] for c in part})
        lines += [f"## {title} — {n_opp} rakip", ""]
        rows = []
        for t in targets:
            tot = Counter()
            for c in part:
                if c["target_label"] == t:
                    tot.update(c["counts"])
            rows.append([t, sum(tot.values())] + [f"{pct(tot, k):.1f}" for k, _ in OUT_KEYS])
        lines += table(["Hedef", "n"] + [f"{lab}%" for _, lab in OUT_KEYS], rows) + [""]
        rows = []
        for ic in IC_ORDER:
            row = [ic.upper()]
            for t in targets:
                cnt = Counter()
                for c in part:
                    if c["target_label"] == t and c["ic"] == ic:
                        cnt.update(c["counts"])
                row.append(f"{pct(cnt,'victory'):.1f} / {pct(cnt,'defeat'):.1f} / {pct(cnt,'collision'):.1f} / {pct(cnt,'crash'):.1f}")
            rows.append(row)
        lines += ["Başlangıca göre Win% / Defeat% / Çarpışma% / Çakılma%:", ""] + table(["Başlangıç"] + targets, rows) + [""]
        rows = []
        for ic in IC_ORDER + ("ALL",):
            row = [ic.upper()]
            for t in targets:
                cs = [c for c in part if c["target_label"] == t and (ic == "ALL" or c["ic"] == ic)]
                mean = lambda k: sum(c["metrics"][k] for c in cs) / len(cs)
                row.append(f"E {mean('enerji_a'):.0f} vs {mean('enerji_o'):.0f}; Üst. {mean('ustunluk_a'):.0f} vs {mean('ustunluk_o'):.0f}; "
                           f"WEZ {mean('wez_a'):.1f} vs {mean('wez_o'):.1f}; Fine {mean('fine_a'):.1f} vs {mean('fine_o'):.1f}; "
                           f"VF {mean('vfine_a'):.1f} vs {mean('vfine_o'):.1f}")
            rows.append(row)
        lines += ["Ort. metrikler (biz vs rakip, maç başına):", ""] + table(["Başlangıç"] + targets, rows) + [""]

    # per bot
    lines += ["## Bot bazında Win% (tüm geometriler)", ""]
    bots = sorted({c["opponent_label"] for c in cells if is_bot(c)})
    rows = []
    for b in bots:
        row = [b.removeprefix("bot_")]
        for t in targets:
            cnt = Counter()
            for c in cells:
                if c["opponent_label"] == b and c["target_label"] == t:
                    cnt.update(c["counts"])
            row.append(f"{pct(cnt,'victory'):.1f} ({cnt.get('collision',0)} çarpışma)")
        rows.append(row)
    lines += table(["Bot"] + targets, rows) + [""]

    # per pool run + hardest opponents
    by_run, by_ck = defaultdict(Counter), defaultdict(Counter)
    for c in cells:
        if not is_bot(c):
            by_run[(c["target_label"], c["opponent_label"].split("/")[0])].update(c["counts"])
            by_ck[(c["target_label"], c["opponent_label"])].update(c["counts"])
    runs = sorted({k[1] for k in by_run})
    if runs:
        lines += ["## Havuz koşusuna göre Win% / Defeat%", ""]
        rows = [[r] + [f"{pct(by_run[(t, r)],'victory'):.1f} / {pct(by_run[(t, r)],'defeat'):.1f}" for t in targets] for r in runs]
        lines += table(["Koşu"] + targets, rows) + [""]
        lines += ["## En zor 5 rakip (Win%)", ""]
        for t in targets:
            hard = sorted((pct(c, "victory"), o) for (tt, o), c in by_ck.items() if tt == t)[:5]
            lines.append(f"- **{t}**: " + ", ".join(f"{o.split('/')[0][:15]}/{o.split('/')[1].replace('ppo_dogfight_','').replace('_steps','')} ({w:.0f}%)" for w, o in hard))
        lines.append("")
    text = "\n".join(lines)
    if len(sys.argv) > 2:
        open(sys.argv[2], "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
