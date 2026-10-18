"""Glue between the Stage 5 noise ramp and the Sample Factory trainer (train.py / league.py).

No Sample Factory import, so it can be unit-tested anywhere (test_noise_wiring.py):
  * the ramp position: the learner writes the env-step count into <run_dir>/noise_progress.txt, every env worker
    reads it at each reset (SelfPlayDogfightEnv._read_noise_progress), exactly like the SB3 trainer's callback;
  * the clean-trained "legacy" opponents (config league_extra_seeds) copied into the pool as snap_legacy_<name>.pt
    (noise_config.opponent_group puts them, and the step-0 snapshot, in the "legacy" group).
"""
import os

from tasks.dogfight_sf_scratch.policy_net import load_policy


def progress_path(pool_dir):
    """<run_dir>/noise_progress.txt for the pool dir <run_dir>/opponent_pool"""
    return os.path.join(os.path.dirname(os.path.normpath(pool_dir)), "noise_progress.txt")


def write_progress(path, steps):
    tmp = path + ".tmp"  # atomic: workers read the file while the learner rewrites it
    with open(tmp, "w") as f:
        f.write(str(int(steps)))
    os.replace(tmp, path)


def seed_legacy_opponents(pool_dir, paths, activation="relu"):
    """Copy the given policies into the pool as snap_legacy_<file stem>.pt; returns the written paths."""
    out, seen = [], set()
    for path in paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem in seen:
            raise ValueError(f"two league_extra_seeds share the file name {stem}")
        seen.add(stem)
        dest = os.path.join(pool_dir, f"snap_legacy_{stem}.pt")
        load_policy(path, activation).save_pt(dest)
        out.append(dest)
    return out
