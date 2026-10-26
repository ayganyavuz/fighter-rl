"""Student-vs-opponent matches for the PFSP gate (pfsp_gate.py): a list of (target, opponent, episodes per start set) jobs.

    .venv/bin/python -m tasks.dogfight_sf_scratch.pfsp_eval run --spec SPEC.json --out R.jsonl [--workers 16]

Spec: {"config": experiment yaml, "seed": int, "jobs": [{"target": label, "target_path": .pt, "opponent": label,
"opponent_path": .pt or "bot:<behavior>", "episodes": {"random": 33, ...}}, ...]}, optionally "collision_radius_ft",
"episode_time_s", "opp_lock_deg" (default: the config's evaluation rules, as eval_matchups). Every (job, start set) is one
eval_matchups.play_cell: deterministic actions, the starts seeded from (seed, start set, episode) so every opponent meets the same
starts. Results, one line per (job, start set): {"target", "opponent", "ic", "counts": {outcome: n}}.
"""

import argparse
import json
import multiprocessing as mp


def build_tasks(spec):
    """[(play_cell task, (target label, opponent label, start set))], the biggest cells first (they balance the workers best)."""
    opts = {"paired": True, "seed": int(spec["seed"])}
    for key in ("collision_radius_ft", "episode_time_s", "opp_lock_deg"):
        if spec.get(key) is not None:
            opts[key] = spec[key]
    cells = [(n, job, ic) for job in spec["jobs"] for ic, n in job["episodes"].items() if n > 0]
    cells.sort(key=lambda cell: -cell[0])
    return [((spec["config"], job["target_path"], job["opponent_path"], ic, n, int(spec["seed"]) + i, dict(opts)),
             (job["target"], job["opponent"], ic)) for i, (n, job, ic) in enumerate(cells)]


def run(spec, out_path, workers):
    from tasks.dogfight_sf_scratch.eval_matchups import play_cell  # the env and torch: only the worker side needs them

    tasks = build_tasks(spec)
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    with mp.get_context(method).Pool(max(1, min(int(workers), len(tasks)))) as pool, \
            open(out_path, "w", encoding="utf-8") as f:
        for (_, (target, opponent, ic)), cell in zip(tasks, pool.imap(play_cell, [t for t, _ in tasks], chunksize=1)):
            f.write(json.dumps({"target": target, "opponent": opponent, "ic": ic, "counts": cell["counts"]}) + "\n")
            f.flush()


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
