"""Team matches for the Exp 29 PFSP gate (team_pfsp_gate.py) and the team rollback evaluation (team_rollback_eval.py).

    python -m tasks.dogfight_sf_scratch.team_pfsp_eval run --spec SPEC.json --out R.jsonl [--workers 16]

Spec: {"config": team experiment yaml, "seed": int, "jobs": [{"target": label, "target_spec": blue spec, "opponent": label,
"red_spec": red spec, "scenario": "2v2", "kind": "formation", "episodes": n}, ...], "noise": preset name (optional,
noise_config.noise_presets(): the same starts with noise)}. Specs as eval_team.py: a blue
"path[:zero]", a red "path" (a 1v1 policy, team inputs zeroed), "path:team" (team-trained, as it is) or "bots=<set>".
Every job is one eval_team.run_cell: deterministic blues and reds, the config's rules at its evaluation collision radius,
the starts seeded from (seed, scenario, start kind, episode) so every target and opponent meets the same starts.
Results, one line per job: {"target", "opponent", "scenario", "kind", "n", "counts": {outcome: n}, "sums": {stat: total}}.
"""

import argparse
import json
import multiprocessing as mp


def build_tasks(spec):
    """[(run_cell task, job)], the biggest jobs first (they balance the workers best)."""
    jobs = sorted((j for j in spec["jobs"] if j["episodes"] > 0), key=lambda j: -j["episodes"])
    return [((spec["config"], j["target_spec"], j["red_spec"], j["scenario"], j["kind"], int(j["episodes"]),
              int(spec["seed"]), *((False, spec["noise"]) if spec.get("noise") else ())), j) for j in jobs]


def run(spec, out_path, workers):
    from tasks.dogfight_sf_scratch.eval_team import run_cell  # the env and torch: only the worker side needs them

    tasks = build_tasks(spec)
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    with mp.get_context(method).Pool(max(1, min(int(workers), len(tasks)))) as pool, \
            open(out_path, "w", encoding="utf-8") as f:
        for (_, job), cell in zip(tasks, pool.imap(run_cell, [t for t, _ in tasks], chunksize=1)):
            f.write(json.dumps({"target": job["target"], "opponent": job["opponent"], "scenario": job["scenario"],
                                "kind": job["kind"], "n": cell["n"], "counts": cell["outcomes"], "sums": cell["sums"]}) + "\n")
            f.flush()


def command(spec_path, out_path, workers):
    import sys
    return [sys.executable, "-m", "tasks.dogfight_sf_scratch.team_pfsp_eval", "run", "--spec", spec_path, "--out", out_path,
            "--workers", str(workers)]


def read_results(path):
    """The result lines of a run (missing file: none)."""
    try:
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except OSError:
        return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--spec", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    with open(args.spec, encoding="utf-8") as f:
        run(json.load(f), args.out, args.workers)


if __name__ == "__main__":
    main()
