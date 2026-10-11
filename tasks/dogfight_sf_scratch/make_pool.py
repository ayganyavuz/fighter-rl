"""Rebuild an evaluation pool exactly as an old eval_advanced report used it.

    python -m tasks.dogfight_sf_scratch.make_pool --from-report <eval_results/..._eval_results.txt> \
        --source tasks/dogfight_sf_scratch/eval_pool --dest tasks/dogfight_sf_scratch/eval_pool_78

The report's "Rakip Havuzu: <run>" / "Rakip Checkpoint: <name>" lines are the exact opponent list.
<dest>/<run>/ gets a symlink per listed checkpoint (taken from <source>/<run>/), so a pool
argument `<run>=<dest>/<run>` of the matchup evaluator plays precisely that pool. Fails if a listed
checkpoint is missing (the pool must be exact, not approximated).
"""

import argparse
import os
import re
from collections import OrderedDict


def parse_pool(report_path):
    pool, current = OrderedDict(), None
    section2 = open(report_path, encoding="utf-8").read().split("BÖLÜM 2", 1)[1]
    for line in section2.splitlines():
        m = re.match(r"--- Rakip Havuzu: (\S+) ---", line)
        if m:
            current = m.group(1)
            pool[current] = []
        m = re.match(r"\s+Rakip Checkpoint: (\S+)", line)
        if m and current:
            pool[current].append(m.group(1).removesuffix(".zip"))
    return pool


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-report", required=True)
    ap.add_argument("--source", required=True, help="directory with <run>/ppo_dogfight_*_steps.zip")
    ap.add_argument("--dest", required=True)
    args = ap.parse_args()
    pool = parse_pool(args.from_report)
    missing = []
    for run, names in pool.items():
        os.makedirs(os.path.join(args.dest, run), exist_ok=True)
        for name in names:
            src = os.path.abspath(os.path.join(args.source, run, name + ".zip"))
            if not os.path.exists(src):
                missing.append(src)
                continue
            link = os.path.join(args.dest, run, name + ".zip")
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(src, link)
    if missing:
        raise SystemExit(f"{len(missing)} listed checkpoints are missing, e.g. {missing[0]}")
    print(f"pool of {sum(len(v) for v in pool.values())} checkpoints in {len(pool)} runs -> {args.dest}")
    for run, names in pool.items():
        print(f"  {run}: {len(names)}")


if __name__ == "__main__":
    main()
