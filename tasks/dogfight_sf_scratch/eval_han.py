"""Han et al. decision-tree opponent (tasks/dogfight/han_bot.py, HAN_BASELINE.md) against v2 / v3 policies.

The scratch-env twin of tasks/dogfight/eval_han.py: same eight bot variants, start sets, paired episode
seeds, W/L/T bookkeeping, results format and report (the report is that module's), but the episodes are
played in tasks/dogfight_sf_scratch's env, so policies with the v2 / v3 observation and the rudder can play.

    .venv/bin/python -m tasks.dogfight_sf_scratch.eval_han run --spec SPEC.json --out R.jsonl [--workers 16]
    .venv/bin/python -m tasks.dogfight_sf_scratch.eval_han report --results R.jsonl --spec SPEC.json [--out R.md]

Spec as tasks/dogfight/eval_specs/*.json (`config`, `targets`, `ic_episodes` or `episodes` + `ic_modes`,
`variants`, `seed_base`), plus optional `engagement_rules`: "v2" (the config's own: 500-3000 ft, 3 deg
nose cone, `opp_lock_deg`, `tracking_steps_to_win` of the config) or "v1" (the old env's rules the
tasks/dogfight results use: 0-3000 ft, 15 deg velocity ATA, face-shot rule, 16 steps). The bot scores
a kill with the same rule as we do (symmetric_wez). Optional `collision_radius_ft` (default: the training
rule, < 200 ft at the step end; a number: that radius on the closest approach within each step).
"han_code" = 1:1 with the authors' evaluation code (github.com/Han-Adam/Dogfight, train/Env + train/transform.py):
ATA < 2 deg from the nose (their `heading` is the body x axis), 100 < d < 1000 m, 1 s of damage in total, a stall
(alpha > 45 deg) or < 10 m is a crash, collision < 10 m (both down, a tie), no out-of-bounds, 300 s, the bot deciding
once per second, attitude tracking whenever within 3 km, height protection 1000 m; use with the start set han_full
and the `summary` command (their bookkeeping: timeouts go to the side with less damage taken).
"han" = the paper's own rules (Eq. 7 and Sec. IV-A): 100-1000 m, ATA <= 1 deg from the nose (their point-mass heading), 1 s of
damage in total (not in a row), no face-shot rule, crash below 10 m, 300 s episodes; the bot's height protection
is `bot_h_protect_m` (the paper's 1000 m; default han_bot's 1500 m). Use it with collision_radius_ft 32.8 (10 m) and the start set han_full (3-8 km, Mach 0.3-0.9).
"""

import argparse
import json
import os

import numpy as np

from tasks.dogfight import eval_han as han_eval
from tasks.dogfight.eval_han import episode_seed
from tasks.dogfight.han_bot import MODE_NAMES
from tasks.dogfight_sf_scratch.eval_matchups import classify

V1_STEPS_TO_WIN = 16  # tasks/dogfight: tracking_time > WEZ_HOLD_STEPS (15)
MAX_STEPS = 5000  # safety cap above 300 s (4500 steps)
_base_build_cells = han_eval.build_cells


HAN_CODE_DECISION_STEPS = 15  # the authors' 1 s decision period at our 15 Hz step


def make_env(cfg, variant, rules, collision_radius_ft=None, bot_h_protect_m=None):
    han = rules in ("han", "han_code")
    code = rules == "han_code"  # 1:1 with the authors' evaluation code (train/Env), see the module docstring
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv

    return SelfPlayDogfightEnv(
        render_mode="none",
        reward_weights=cfg.reward_weights,
        dummy_opponent=True,
        opponent_behavior=variant,
        offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
        offensive_gate_span_ft=cfg.offensive_gate_span_ft,
        symmetric_wez=True,
        temporal_stack_lags=cfg.temporal_stack_lags,
        obs_version=cfg.obs_version,
        use_rudder=cfg.use_rudder,
        tracking_steps_to_win=V1_STEPS_TO_WIN if rules == "v1" else cfg.tracking_steps_to_win,
        engagement_rules="v2" if han else rules,
        han_rules=han, episode_time_s=300.0 if han else 180.0, crash_alt_ft=10.0 / 0.3048 if han else 1000.0,
        han_bot_h_protect_m=1000.0 if code else bot_h_protect_m,
        han_strict=code, han_ata_deg=2.0 if code else 1.0,
        han_bot_decision_steps=HAN_CODE_DECISION_STEPS if code else None, han_bot_close_attitude=code,
        opp_lock_deg=cfg.opp_lock_deg,
        proximity_all_aspects=cfg.proximity_all_aspects,
        collision_risk=cfg.collision_risk,
        collision_radius_ft=10.0 / 0.3048 if code else collision_radius_ft,
    )


def run_cell(task):
    import torch

    from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
    from tasks.dogfight_sf_scratch.policy_net import load_policy

    torch.set_num_threads(1)
    cfg = load_experiment_config(task["config"], eval_only=True)
    net_a = load_policy(task["target_path"])
    env = make_env(cfg, task["variant"], task["rules"], task.get("collision_radius_ft"), task.get("bot_h_protect_m"))
    env.ic_mode = task.get("ic_mode", task["ic"])
    records = []
    for ep in range(task.get("ep_offset", 0), task.get("ep_offset", 0) + task["episodes"]):
        np.random.seed(episode_seed(task["seed_base"], ep))
        obs, _ = env.reset()
        done, steps, g_steps, bot_g_steps, last_a = False, 0, 0, 0, None
        while not done and steps < MAX_STEPS:  # the env truncates first (180 s, or 300 s under han)
            action = net_a.predict(obs["agent_1"], deterministic=True)[0]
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
        bot = env._han_bot if env._han_bot is not None else env._aml_bot
        mc = bot.mode_counts
        records.append([
            classify(last_a["reward_components"], None), steps, g_steps,
            a.get("total_wez_time", 0), o.get("total_wez_time", 0), round(float(a.get("min_dist", 0.0)), 0),
            [mc[m] for m in sorted(mc)], bot_g_steps,  # Han: MODE_NAMES order; AML: aml_bot.MODES order
            int(getattr(env, "_han_dealt", 0)), int(getattr(env, "_han_taken", 0)),  # han damage, steps in the zone
        ])
    env.close()
    return {"target": task["target"], "variant": task["variant"], "ic": task["ic"], "rules": task["rules"],
            "eps": records}


def build_cells(spec, only=None):
    rules = spec.get("engagement_rules", "v2")
    radius = spec.get("collision_radius_ft")
    cells = [dict(c, rules=rules, collision_radius_ft=radius, bot_h_protect_m=spec.get("bot_h_protect_m"))
             for c in _base_build_cells(spec, only)]
    chunks = int(spec.get("chunks", 1))
    if chunks <= 1:
        return cells
    # `chunks`: each (target, variant, start set) cell split into that many runs over consecutive episode indices,
    # so few cells still use every worker; the seeds (episode index) are the same, the start set is tagged "#k"
    out = []
    for c in cells:
        n = c["episodes"]
        bounds = np.linspace(0, n, chunks + 1).astype(int)
        for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            if b > a:
                out.append(dict(c, ic=f"{c['ic']}#{k}", ic_mode=c["ic"], ep_offset=int(a), episodes=int(b - a)))
    return out


def cmd_run(args):
    # tasks/dogfight/eval_han's driver with this module's cells and worker (it looks both up as module globals)
    han_eval.build_cells, han_eval.run_cell = build_cells, run_cell
    spec = json.load(open(args.spec, encoding="utf-8"))
    if spec.get("engagement_rules", "v2") not in ("v1", "v2", "han", "han_code"):
        raise SystemExit(f"engagement_rules must be v1, v2, han or han_code, got {spec['engagement_rules']}")
    han_eval.cmd_run(args)


def han_wlt(e):
    """The authors' bookkeeping (train/transform.py): the opponent down (kill, crash, stall) = win, we down = loss, both
    = tie; at the time limit the side that took less damage wins, equal damage is a tie."""
    o = e[0]
    if o in ("victory", "opp_crash"):
        return "W"
    if o in ("defeat", "crash"):
        return "L"
    if o == "truncation" and len(e) > 9:
        return "W" if e[8] > e[9] else "L" if e[8] < e[9] else "T"
    return "T"


def cmd_summary(args):
    """Per target: the strict W/L/T (timeout = tie), the authors' bookkeeping and the outcome split, overall and per
    variant, next to Table I."""
    from collections import Counter

    rows = [json.loads(line) for line in open(args.results, encoding="utf-8") if line.strip()]
    targets = list(dict.fromkeys(r["target"] for r in rows))
    lines = [f"# Han et al. opponent, {os.path.basename(args.results)}", "",
             "Han W / L / T: the authors' bookkeeping (at the time limit the side with less damage taken wins). "
             "Strict: every timeout is a tie.", "",
             "| target | variant | n | Han W | Han L | Han T | strict W | kill | bot crash/stall | bot kill | own crash | "
             "collision | timeout | timeout won on damage |", "|---|" * 14]
    for t in targets:
        for v in list(han_eval.VARIANTS) + ["all"]:
            eps = [e for r in rows if r["target"] == t and (v == "all" or r["variant"] == v) for e in r["eps"]]
            if not eps:
                continue
            n = len(eps)
            h = Counter(han_wlt(e) for e in eps)
            o = Counter(e[0] for e in eps)
            tw = sum(1 for e in eps if e[0] == "truncation" and han_wlt(e) == "W")
            pct = lambda k: f"{100 * k / n:.1f}"
            name = f"**{v}**" if v == "all" else v[4:]
            lines.append(f"| {t} | {name} | {n} | {pct(h['W'])} | {pct(h['L'])} | {pct(h['T'])} | "
                         f"{pct(o['victory'] + o['opp_crash'])} | {pct(o['victory'])} | {pct(o['opp_crash'])} | "
                         f"{pct(o['defeat'])} | {pct(o['crash'])} | {pct(o['collision'])} | {pct(o['truncation'])} | {pct(tw)} |")
    w, l, ti = (np.mean([row[k] for row in han_eval.HAN_TABLE_I.values()]) for k in range(3))
    lines += ["", "Table I (Han DDQN, 400 per variant): " + ", ".join(
        f"{v[4:]} {han_eval.HAN_TABLE_I[v][0]:.2f}/{han_eval.HAN_TABLE_I[v][1]:.2f}/{han_eval.HAN_TABLE_I[v][2]:.2f}"
        for v in han_eval.VARIANTS) + f"; mean W {w:.1f} / L {l:.1f} / T {ti:.1f}"]
    text = "\n".join(lines) + "\n"
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--spec", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--episodes", type=int, default=0, help="episodes per cell (ignored when the spec has ic_episodes)")
    r.add_argument("--only", default="", help="comma-separated target names to run")
    p = sub.add_parser("report")
    p.add_argument("--results", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--out", default="")
    q = sub.add_parser("summary", help="authors' bookkeeping (timeouts decided on damage) next to the strict one")
    q.add_argument("--results", required=True)
    q.add_argument("--out", default="")
    args = ap.parse_args()
    {"run": cmd_run, "report": han_eval.cmd_report, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
