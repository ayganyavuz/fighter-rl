"""The two evaluations of a team curriculum slice (Exp 29, TEAM_CHANGES_EXP28.md section 9.6).

c1, the team score: the slice's policy as the blue team against held-out team opponents (`reds`, flown as they are) in the
outnumbering (2v1, 3v1, 3v2), even (2v2, 3v3) and outnumbered (1v2, 2v3, 1v3) scenarios, `episodes` per (opponent, scenario),
start kinds in the training ratio, deterministic, fixed starts (team_pfsp_eval / eval_team.run_cell). Per scenario
win % - timeout %, minus, in the outnumbering scenarios, loss % = 100 x blues lost / (blues x episodes); the score is the mean
of the three groups' means (each group's scenarios equally weighted).

c2, the 1v1 score: the 1v1 rollback evaluation of the 1v1 runs (rollback_eval.py) on the slice's policy: held-out 1v1
opponents, the Stage 1.2 start policy and the two pursuit bots, defensive starts weighted.

Exp 33 (noise_preset): both a second time under a fixed noise level, on the same starts; `combine` gives the scores the rules
use (the means of clean and noisy) and the four parts.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess

from tasks.dogfight_sf_scratch import rollback_eval, team_pfsp_eval
from tasks.dogfight_sf_scratch.team_pfsp_gate import team_jobs

C1_SEED = 20261213
GROUPS = ("outnumbering", "even", "outnumbered")


def group_of(scenario):
    nb, nr = (int(x) for x in scenario.split("v"))
    return "outnumbering" if nb > nr else "even" if nb == nr else "outnumbered"


def c1_jobs(target_spec, reds, scenarios, episodes, ic_mix):
    return [j for label, spec in reds.items()
            for j in team_jobs("policy", target_spec, label, spec, scenarios, episodes, ic_mix)]


def c1_score(lines, outnumbering_loss=True):
    """(score, details) of team_pfsp_eval result lines (one target)."""
    per = {}
    for r in lines:
        d = per.setdefault(r["scenario"], {"n": 0, "win": 0, "timeout": 0, "blue_lost": 0})
        d["n"] += r["n"]
        d["win"] += r["counts"].get("win", 0)
        d["timeout"] += r["counts"].get("timeout", 0)
        d["blue_lost"] += r["sums"].get("blue_lost", 0)
    scores = {}
    for sc, d in per.items():
        nb = int(sc.split("v")[0])
        s = 100.0 * (d["win"] - d["timeout"]) / d["n"]
        if outnumbering_loss and group_of(sc) == "outnumbering":
            s -= 100.0 * d["blue_lost"] / (nb * d["n"])
        scores[sc] = s
    groups = {g: [scores[sc] for sc in scores if group_of(sc) == g] for g in GROUPS}
    means = {g: sum(v) / len(v) for g, v in groups.items() if v}
    return sum(means.values()) / len(means), {"scenarios": scores, "groups": means}


def combine(clean, noisy):
    """(team, v1) scores without and with noise -> (mean team, mean v1, the four parts)."""
    parts = {"team_clean": clean[0], "team_noisy": noisy[0], "v1_clean": clean[1], "v1_noisy": noisy[1]}
    return (clean[0] + noisy[0]) / 2.0, (clean[1] + noisy[1]) / 2.0, parts


def run_c1(config, target_spec, c1, ic_mix, out_dir, tag, procs, noise=None):
    os.makedirs(out_dir, exist_ok=True)
    spec_path, out_path = os.path.join(out_dir, f"{tag}_c1.json"), os.path.join(out_dir, f"{tag}_c1.jsonl")
    jobs = c1_jobs(target_spec, c1["reds"], c1["scenarios"], c1.get("episodes", 10), ic_mix)
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump({"config": config, "seed": C1_SEED, "jobs": jobs, **({"noise": noise} if noise else {})}, f, indent=1)
    subprocess.run(team_pfsp_eval.command(spec_path, out_path, procs), check=True)
    lines = team_pfsp_eval.read_results(out_path)
    if sum(r["n"] for r in lines) < sum(j["episodes"] for j in jobs):
        raise RuntimeError(f"c1 evaluation incomplete: {out_path}")
    return c1_score(lines, c1.get("outnumbering_loss", True))


def run_c2(policy_path, c2, out_dir, tag, procs, noise=None):
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{tag}_c2.json")
    holdouts = dict(c2.get("holdouts", {}))
    # a copy under its own name: eval_matchups --no-self skips a target whose path is an opponent's (T0 = c1s1, a holdout)
    target = os.path.join(out_dir, f"{tag}_policy.pt")
    shutil.copy2(policy_path, target)
    subprocess.run(rollback_eval.eval_command(c2["eval_config"], target, c2["start"], out, c2.get("episodes", 150),
                                              procs, holdouts, noise), check=True)
    with open(out, encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    return rollback_eval.rollback_score(cells, rollback_eval.build_groups(list(holdouts), c2.get("defensive_weight", 1.5)))
