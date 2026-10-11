"""eval_advanced-style text report from eval_matchups cells (same layout, so summarize_results.py
parses it unchanged): per target, part 1 against the scripted bots, part 2 against the RL
opponents grouped by pool (`--pool NAME=DIR` -> "Rakip Havuzu: NAME"), each x the four starting
geometries with outcome counts, steps, final specific energy (us vs opponent), dominance time,
WEZ time and the Fine (<3 deg) / VeryFine (<1 deg) aim times."""

import os

IC_ORDER = ("random", "neutral", "offensive", "defensive")
METRIC_FIELDS = ("adim", "enerji_a", "enerji_o", "ustunluk_a", "ustunluk_o", "wez_a", "wez_o",
                 "fine_a", "fine_o", "vfine_a", "vfine_o")
SEP = "=" * 58


def _ic_block(cell, indent):
    c, m = cell["counts"], cell["metrics"]
    g = lambda k: c.get(k, 0)
    pad = " " * indent
    return (
        f"  Başlangıç: {cell['ic'].upper():<10} | Win: {g('victory'):<2} | Defeat: {g('defeat'):<2} | "
        f"Çarpışma: {g('collision'):<2} | Çakılma: {g('crash'):<2} | Karşılıklı Çak.: {g('mutual_crash'):<2} | "
        f"M.Kill (Rakip Çak.): {g('opp_crash'):<2} | OOB: {g('out_of_bounds'):<2} | Timeout: {g('truncation'):<2}\n"
        f"{pad}Ort. Adım: {m['adim']:<4.0f} | Ort. Enerji: {m['enerji_a']:.0f} vs {m['enerji_o']:.0f} | "
        f"Ort. Üstünlük: {m['ustunluk_a']:.1f} adım vs {m['ustunluk_o']:.1f} adım\n"
        f"{pad}Ort. WEZ: {m['wez_a']:.1f} adım vs {m['wez_o']:.1f} adım | Ort. Fine(<3°): {m['fine_a']:.1f} adım vs "
        f"{m['fine_o']:.1f} adım | Ort. VeryFine(<1°): {m['vfine_a']:.1f} adım vs {m['vfine_o']:.1f} adım\n"
    )


def group_of(label):
    """'pool/ckpt' -> 'pool'; a bare label is its own group."""
    return label.split("/", 1)[0] if "/" in label else label


def write_report(path, target_label, cells, bot_labels, rl_labels):
    """cells: this target's cells. bot_labels / rl_labels: opponent labels in report order."""
    by = {(c["opponent_label"], c["ic"]): c for c in cells}
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"=== TEST EDİLEN MODEL: {target_label} ===\ndeterministic=True\n\n")
        f.write(f"{SEP}\nBÖLÜM 1: KURAL TABANLI BOTLARA (DUMMY) KARŞI PERFORMANS\n{SEP}\n\n")
        for label in bot_labels:
            f.write(f"\n--- Rakip Bot: {label.removeprefix('bot_').upper()} ---\n")
            for ic in IC_ORDER:
                if (label, ic) in by:
                    f.write(_ic_block(by[(label, ic)], 4))
        f.write(f"\n{SEP}\nBÖLÜM 2: GEÇMİŞ MODELLERE (RL) KARŞI ÇAPRAZ TEST\n{SEP}\n")
        current = None
        for label in rl_labels:
            if group_of(label) != current:
                current = group_of(label)
                f.write(f"\n--- Rakip Havuzu: {current} ---\n")
            f.write(f"\n  Rakip Checkpoint: {label.split('/', 1)[1] if '/' in label else label}\n")
            for ic in IC_ORDER:
                if (label, ic) in by:
                    f.write(_ic_block(by[(label, ic)], 6))


def write_reports(report_dir, cells, targets, bot_labels, rl_labels):
    os.makedirs(report_dir, exist_ok=True)
    paths = []
    for t in targets:
        path = os.path.join(report_dir, f"{t}_eval_results.txt")
        write_report(path, t, [c for c in cells if c["target_label"] == t], bot_labels, rl_labels)
        paths.append(path)
    return paths
