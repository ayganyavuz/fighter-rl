"""Final evaluation of Exp 33 (the Exp 29 T3 policy fine-tuned under noise), on starts no rollback decision used.

    python -m tasks.dogfight_sf_scratch.exp33_eval files  [--missing]      the model files the training and this need
    python -m tasks.dogfight_sf_scratch.exp33_eval run    --out DIR [--procs N] [--episodes 10] [--v1-episodes 150]
    python -m tasks.dogfight_sf_scratch.exp33_eval report --out DIR        tables and the hypothesis check (also DIR/report.md)

Models: T3 (the start policy), final (final_policy.pt, the 50M slice) and best (rollback_best.pt, the last accepted slice; left
out when it is the same file as the final or the start). Noise conditions (noise_config.noise_presets()):
    clean                no noise
    eval_train_b05       the training maxima on our aircraft only (what the rollback used)
    eval_train_b05_both  the same on both sides
    eval_x2              twice the maxima (sensor bias four times) on our aircraft: a stress test outside the training range
Others can be given with --conditions, e.g. the single channels sensor_0.1 delay_2 ctrl_train wind_10 turb_4.

Team: the 8 team scenarios x every start kind x 5 red teams. E25T4 and E28T2b never were in training; E22, E24.3@50M and the
pursuit bots were. Score as the rollback's (team_rollback_eval.c1_score: win - timeout %, minus the blues lost while outnumbering,
the mean of the three groups). 1v1: the rollback's 1v1 evaluation (run_c2) with another seed. All models meet the same starts.
A stopped run goes on where it was: finished cells are read from DIR.
"""
from __future__ import annotations

import argparse
import filecmp
import json
import multiprocessing as mp
import os
import time

import numpy as np

CONFIG = "exp33_team_t3_noise"
ROOT = "tasks/dogfight_sf_scratch"
RUN_DIR = f"{ROOT}/train_dir/{CONFIG}"
START = f"{ROOT}/train_dir/exp29_team_t3/rollback_best.pt"
TEAM_SEED, V1_SEED = 20261220, 20261221  # the rollback's: 20261213 and 20261017
CONDITIONS = ("clean", "eval_train_b05", "eval_train_b05_both", "eval_x2")
NOISY = "eval_train_b05"
SCENARIOS = ("2v1", "3v1", "3v2", "2v2", "3v3", "1v2", "2v3", "1v3")
REDS = {
    "E25T4": f"{ROOT}/eval_pool/targets/e25_t4_final.pt:team",
    "E28T2b": f"{ROOT}/eval_pool/targets/e28_t2b_final.pt:team",
    "E22": f"{ROOT}/eval_pool/targets/e22_100M.pt:team",
    "E24.3@50M": f"{ROOT}/eval_pool/targets/e24_3_s14_50M.pt",
    "bots": "bots=pursuit",
}
GAIN, LOSS = 3.0, 3.0  # the hypothesis: noisy team score at least + GAIN, clean scores at most - LOSS


# ---------------------------------------------------------------------- the files
def config_files(config=CONFIG):
    """Every checkpoint and pool folder the config names (read as plain YAML: nothing has to exist)."""
    import yaml

    def walk(o):
        if isinstance(o, str):
            path = o.split(":")[0]
            if path.startswith((f"{ROOT}/train_dir/", f"{ROOT}/eval_pool/")):
                yield path
        elif isinstance(o, (dict, list)):
            for v in (o.values() if isinstance(o, dict) else o):
                yield from walk(v)
    with open(config if config.endswith(".yaml") else f"{ROOT}/configs/{config}.yaml", encoding="utf-8") as f:
        found = set(walk(yaml.safe_load(f)))
    return sorted(found | {r.split(":")[0] for r in REDS.values() if not r.startswith("bots=")})


# ---------------------------------------------------------------------- run
def models(run_dir, start):
    out = {"T3": start, "final": os.path.join(run_dir, "final_policy.pt")}
    best = os.path.join(run_dir, "rollback_best.pt")
    for path in out.values():
        if not os.path.exists(path):
            raise SystemExit(f"missing {path} (is the training finished?)")
    if os.path.exists(best) and not any(filecmp.cmp(best, p, shallow=False) for p in out.values()):
        out["best"] = best
    return out


def key_of(c):
    return c["target_label"], c["condition"], c["red_label"], c["scenario"], c["kind"]


def team_tasks(config, targets, conditions, reds, scenarios, kinds, episodes):
    """[(key, run_cell task)]"""
    return [((t, cond, r, sc, k), (config, tp, rp, sc, k, episodes, TEAM_SEED, False, None if cond == "clean" else cond))
            for cond in conditions for t, tp in targets.items() for r, rp in reds.items() for sc in scenarios for k in kinds]


def _cell(item):
    from tasks.dogfight_sf_scratch.eval_team import run_cell
    key, task = item
    return key, run_cell(task)


def read_cells(path):
    if not os.path.exists(path):
        return {}
    cells = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                c = json.loads(line)
            except json.JSONDecodeError:  # the line a killed run was writing
                continue
            cells[key_of(c)] = c
    return cells


def run_team(path, tasks, procs):
    done = read_cells(path)
    left = [t for t in tasks if t[0] not in done]
    print(f"team: {len(tasks)} cells, {len(tasks) - len(left)} already done, {procs} processes", flush=True)
    if not left:
        return
    if os.path.exists(path):  # drop a half-written last line
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(c) + "\n" for c in done.values())
    t0 = time.time()
    method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
    with mp.get_context(method).Pool(min(procs, len(left))) as pool, open(path, "a", encoding="utf-8") as f:
        for i, (key, c) in enumerate(pool.imap_unordered(_cell, left), 1):
            c.update(zip(("target_label", "condition", "red_label", "scenario", "kind"), key))
            f.write(json.dumps(c) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(left):
                el = time.time() - t0
                print(f"team [{i}/{len(left)}] {el / 60:.0f} min, about {el / i * (len(left) - i) / 60:.0f} min left", flush=True)


def check_settings(out, settings):
    """The same output folder only goes on with the same models and settings."""
    path = os.path.join(out, "settings.json")
    settings = json.loads(json.dumps(settings))
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        changed = [k for k in settings if old.get(k) != settings[k]]
        if changed:
            raise SystemExit(f"{out} holds results with other settings ({', '.join(changed)}): use a new --out")
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=1)


def run(args):
    import hashlib

    from tasks.dogfight_sf_scratch.eval_team import START_KINDS
    from tasks.dogfight_sf_scratch.experiment_config import TEAM_ROLLBACK_DEFAULTS, load_experiment_config
    from tasks.dogfight_sf_scratch.noise_config import noise_presets

    unknown = [c for c in args.conditions if c not in noise_presets()]
    if unknown:
        raise SystemExit(f"unknown noise conditions {unknown}; known: {', '.join(noise_presets())}")
    cfg = load_experiment_config(args.config)
    targets = models(args.run_dir, args.start)
    os.makedirs(args.out, exist_ok=True)
    digest = {}
    for label, path in targets.items():
        with open(path, "rb") as f:
            digest[label] = [path, hashlib.sha256(f.read()).hexdigest()]
    check_settings(args.out, {"models": digest, "episodes": args.episodes, "v1_episodes": args.v1_episodes,
                              "seeds": [TEAM_SEED, V1_SEED], "reds": REDS})
    print("models: " + ", ".join(f"{k} = {v}" for k, v in targets.items()), flush=True)
    run_team(os.path.join(args.out, "team.jsonl"),
             team_tasks(args.config, targets, args.conditions, REDS, SCENARIOS, START_KINDS, args.episodes), args.procs)
    if args.v1_episodes:
        run_v1(args.out, targets, args.conditions, {**TEAM_ROLLBACK_DEFAULTS, **cfg.team_rollback}["c2"], args.v1_episodes, args.procs)
    report(args)


def run_v1(out, targets, conditions, c2, episodes, procs):
    from tasks.dogfight_sf_scratch import rollback_eval, team_rollback_eval
    rollback_eval.EVAL_SEED = V1_SEED
    path = os.path.join(out, "v1.json")
    res = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
    for cond in conditions:
        for label, policy in targets.items():
            if label in res.get(cond, {}):
                continue
            score, rates = team_rollback_eval.run_c2(policy, {**c2, "episodes": episodes}, os.path.join(out, "v1"),
                                                     f"{label}_{cond}", procs, None if cond == "clean" else cond)
            res.setdefault(cond, {})[label] = {"score": score, "groups": rates}
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1)
            os.replace(path + ".tmp", path)
            print(f"1v1 {cond} {label}: {score:.1f}", flush=True)


# ---------------------------------------------------------------------- report
def score(cells):
    from tasks.dogfight_sf_scratch.team_rollback_eval import c1_score
    return c1_score([{"scenario": c["scenario"], "n": c["n"], "counts": c["outcomes"], "sums": c["sums"]} for c in cells])


def difference(cells, a, b, n_boot=1000):
    """(score a - score b, half the width of its 95% bootstrap interval): the cells (red team x start kind), the same for both
    models, are drawn again within every scenario."""
    by = {}
    for c in cells:
        if c["target_label"] in (a, b):
            by.setdefault(c["scenario"], {}).setdefault((c["red_label"], c["kind"]), {})[c["target_label"]] = c
    pairs = {sc: [p for p in d.values() if a in p and b in p] for sc, d in by.items()}
    pairs = {sc: p for sc, p in pairs.items() if p}
    diff = lambda ps: score([p[a] for p in ps])[0] - score([p[b] for p in ps])[0]
    rng = np.random.default_rng(0)
    boot = [diff([p[i] for p in pairs.values() for i in rng.integers(len(p), size=len(p))]) for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return diff([x for p in pairs.values() for x in p]), (hi - lo) / 2.0


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|---" * len(head) + "|", *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def report(args):
    cells = list(read_cells(os.path.join(args.out, "team.jsonl")).values())
    v1_path = os.path.join(args.out, "v1.json")
    v1 = {}
    if os.path.exists(v1_path):
        with open(v1_path, encoding="utf-8") as f:
            v1 = json.load(f)
    labels = [m for m in ("T3", "final", "best") if any(c["target_label"] == m for c in cells)]
    conds = list(dict.fromkeys(c["condition"] for c in cells))
    sel = lambda **kw: [c for c in cells if all(c[k] == v for k, v in kw.items())]
    out = [f"# Exp 33 final evaluation ({cells[0]['n']} episodes per model, noise, red team, scenario and start kind; same starts)", ""]

    out += ["## Scores", "", "Team score and 1v1 score; in brackets the difference to T3 (team: +- 95% bootstrap interval).", ""]
    rows, team_diff = [], {}
    for cond in conds:
        for kind in ("team", "1v1"):
            row = [cond, kind]
            for m in labels:
                if kind == "team":
                    s = score(sel(condition=cond, target_label=m))[0]
                    if m == "T3":
                        row.append(f"{s:.1f}")
                    else:
                        d, e = team_diff[cond, m] = difference(sel(condition=cond), m, "T3")
                        row.append(f"{s:.1f} ({d:+.1f} +- {e:.1f})")
                else:
                    r = v1.get(cond, {})
                    row.append("-" if m not in r else f"{r[m]['score']:.1f}" if m == "T3" or "T3" not in r
                               else f"{r[m]['score']:.1f} ({r[m]['score'] - r['T3']['score']:+.1f})")
            rows.append(row)
    out += table(["noise", "score", *labels], rows)

    out += ["## Hypothesis (final against T3)", ""]
    checks = []
    if (NOISY, "final") in team_diff:
        d, e = team_diff[NOISY, "final"]
        checks.append((f"(a) noisy team score at least +{GAIN:.0f}", d, f" +- {e:.1f}", d >= GAIN))
    if ("clean", "final") in team_diff:
        d, e = team_diff["clean", "final"]
        checks.append((f"(b) clean team score at most -{LOSS:.0f}", d, f" +- {e:.1f}", d >= -LOSS))
    if {"T3", "final"} <= set(v1.get("clean", {})):
        d = v1["clean"]["final"]["score"] - v1["clean"]["T3"]["score"]
        checks.append((f"(b) clean 1v1 score at most -{LOSS:.0f}", d, "", d >= -LOSS))
    out += table(["check", "measured", "holds"], [(n, f"{d:+.1f}{e}", "yes" if ok else "**no**") for n, d, e, ok in checks])
    out += ["(c) `train/anchor_kl` below ~0.2: read it from the TensorBoard log of the run.", ""]

    for cond in conds:
        out += [f"## Team, {cond}", ""]
        rows = []
        for m in labels:
            cs = sel(condition=cond, target_label=m)
            n = sum(c["n"] for c in cs)
            rate = lambda k: 100.0 * sum(c["outcomes"].get(k, 0) for c in cs) / n
            per = lambda k: sum(c["sums"].get(k, 0) for c in cs) / n
            win = lambda **kw: _win(sel(condition=cond, target_label=m, **kw))
            rows.append([m, *(win(scenario=s) for s in SCENARIOS), f"**{rate('win'):.1f}**", f"{rate('loss'):.1f}",
                         f"{rate('timeout'):.1f}", f"{per('crashes'):.3f}", f"{per('blue_friendly_collisions'):.3f}",
                         f"{per('enemy_collisions'):.3f}"])
        out += ["Win % per scenario:", ""]
        out += table(["model", *SCENARIOS, "win", "loss", "timeout", "crashes / ep", "own-team coll. / ep", "enemy coll. / ep"], rows)
        reds = list(dict.fromkeys(c["red_label"] for c in cells))
        kinds = list(dict.fromkeys(c["kind"] for c in cells))
        out += ["Win % per red team and start kind:", ""]
        out += table(["model", *reds, *kinds], [[m, *(_win(sel(condition=cond, target_label=m, red_label=r)) for r in reds),
                                                 *(_win(sel(condition=cond, target_label=m, kind=k)) for k in kinds)] for m in labels])
        if v1.get(cond):
            groups = list(next(iter(v1[cond].values()))["groups"])
            out += ["1v1, win / timeout % per group:", ""]
            out += table(["model", *groups], [[m, *(f"{v1[cond][m]['groups'][g]['win']:.0f} / {v1[cond][m]['groups'][g]['timeout']:.0f}"
                                                     for g in groups)] for m in labels if m in v1[cond]])
    text = "\n".join(out)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


def _win(cells):
    n = sum(c["n"] for c in cells)
    return "-" if not n else f"{100.0 * sum(c['outcomes'].get('win', 0) for c in cells) / n:.0f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("files")
    f.add_argument("--missing", action="store_true", help="only what is not on this machine; exit code 1 when something is missing")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--config", default=CONFIG)
    r.add_argument("--run-dir", default=RUN_DIR)
    r.add_argument("--start", default=START)
    r.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    r.add_argument("--episodes", type=int, default=10, help="per model, noise, red team, scenario and start kind")
    r.add_argument("--v1-episodes", type=int, default=150, help="per model, noise, opponent and start set (0: no 1v1)")
    r.add_argument("--procs", type=int, default=os.cpu_count())
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "files":
        paths = [x for x in config_files() if not (args.missing and os.path.exists(x))]
        print("\n".join(paths))
        raise SystemExit(1 if args.missing and paths else 0)
    {"run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
