"""The evaluation of the sliced rollback training (ROLLBACK_DESIGN.md section 2): one score per slice.

The slice's snapshot plays the Stage 1.2 start policy (the league anchor), the two pursuit bots and, since Exp 24.8.3, held-out
frozen RL opponents (policies that never were in the league pool: a stand-in for the E22@100 side), Eval X3's protocol (paired
starts of the Exp 23 seed, 50 ft collision radius, deterministic policy). E22@100 is deliberately not here: it stays the
untouched reference of the final report.

score = the weighted mean over the groups of (win % - timeout %). Groups (opponent, start sets, weight):
    S1.2-start        random + neutral starts (1)        defensive starts (defensive_weight)
    pure pursuit      random + neutral + offensive (1)   defensive starts (defensive_weight)
    lead pursuit      random + neutral + offensive (1)   defensive starts (defensive_weight)
    each held-out RL  random + neutral starts (1)        defensive starts (defensive_weight)
(the offensive starts against an RL opponent are not played: no group uses them). Exp 24.8 had four groups of weight 1 (the
bots' four start sets in one group each, no held-out opponents).
"""
from __future__ import annotations

import sys
from collections import Counter

EVAL_SEED = 20261017  # the base of the Exp 23 grids, as Eval X3 and the pools' gates
START = "S1.2-start"
DEFENSIVE_WEIGHT = 1.5
EQUAL_ICS = ("random", "neutral")
BOT_ICS = ("random", "neutral", "offensive")
DEFENSIVE_ICS = ("defensive",)


def build_groups(holdouts=(), defensive_weight=DEFENSIVE_WEIGHT):
    """{group: (opponent label, start sets, weight)}; holdouts = the labels of the held-out RL opponents."""
    groups = {}
    for key, label, equal in (("S12", START, EQUAL_ICS), ("pure", "bot_pure_pursuit", BOT_ICS),
                              ("lead", "bot_lead_pursuit", BOT_ICS), *((f"H:{h}", h, EQUAL_ICS) for h in holdouts)):
        groups[f"{key}_equal"] = (label, equal, 1.0)
        groups[f"{key}_defensive"] = (label, DEFENSIVE_ICS, float(defensive_weight))
    return groups


def skipped_cells(holdouts=()):
    """The cells nobody uses: the offensive starts against the Stage 1.2 policy and against every held-out opponent."""
    return tuple(f"{label}:offensive" for label in (START, *holdouts))


def group_rates(cells, groups=None):
    """{group: {"win": %, "timeout": %, "defeat": %, "n": episodes, "weight": w}} of eval_matchups cells."""
    groups = build_groups() if groups is None else groups
    counts = {g: Counter() for g in groups}
    for c in cells:
        for g, (opponent, ics, _) in groups.items():
            if c["opponent_label"] == opponent and c["ic"] in ics:
                counts[g].update(c["counts"])
    out = {}
    for g, cnt in counts.items():
        n = sum(cnt.values())
        if n == 0:
            raise ValueError(f"no episodes of group {g} in the evaluation")
        out[g] = {"win": 100.0 * cnt["victory"] / n, "timeout": 100.0 * cnt["truncation"] / n,
                  "defeat": 100.0 * cnt["defeat"] / n, "n": n, "weight": groups[g][2]}
    return out


def rollback_score(cells, groups=None):
    """(score, group rates): the weighted mean of win % - timeout % over the groups."""
    rates = group_rates(cells, groups)
    total = sum(r["weight"] for r in rates.values())
    return sum(r["weight"] * (r["win"] - r["timeout"]) for r in rates.values()) / total, rates


def eval_command(config, snapshot_path, start_path, out_json, episodes, procs, holdouts=None, noise=None):
    """holdouts = {label: policy path} of the held-out RL opponents (none: the Exp 24.8 opponents).
    noise: a noise_config.noise_presets() name (the snapshot's sensors / controls, wind and turbulence for both)."""
    holdouts = holdouts or {}
    return [
        sys.executable, "-m", "tasks.dogfight_sf_scratch.eval_matchups",
        "--config", config, "--targets", f"policy={snapshot_path}",
        "--opponents", f"{START}={start_path}", *[f"{label}={path}" for label, path in holdouts.items()],
        "--only-bots", "pure_pursuit", "lead_pursuit", "--no-self",
        "--episodes", str(episodes), "--procs", str(procs), "--seed", str(EVAL_SEED), "--paired",
        "--collision-radius-ft", "50", *[a for cell in skipped_cells(holdouts) for a in ("--skip-cell", cell)],
        *(["--noise-levels", noise] if noise else []), "--out", out_json,
    ]
