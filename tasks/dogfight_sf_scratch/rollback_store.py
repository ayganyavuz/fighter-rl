"""Step store of the sliced rollback training (ROLLBACK_DESIGN.md, Exp 24.8).

After every slice the controller saves what a resume needs under <run_dir>/rollback/store/a<attempt>_s<step>/:

    checkpoint/<checkpoint_*.pth>   the learner (weights, optimizer, env steps) as Sample Factory wrote it
    opponent_pool/*.pt              the league pool at that moment
    pool_staging/*.pt               the newest snapshot, staged for the PFSP gate (the next slice submits it)
    pfsp_state.json                 the PFSP members (bot score, running win rate), PfspGate.load_state reads it
    snapshot.pt                     the staged snapshot of this slice: the policy the evaluation plays and the run may end with

`restore` puts one of them back as the run's state (Sample Factory then resumes from the checkpoint, `train.py --resume`
from the pool and the members) and can raise the policy's log_std first. The pool snapshots never change once written, so
they are hard-linked (copied where the file system cannot).
"""
from __future__ import annotations

import glob
import json
import os
import shutil

CAP_LOG_STD = -0.6
LOG_STD_KEY = "net.log_std"  # DogfightActorCritic keeps the DogfightPolicyNet as .net


def capped_raise(values, delta, cap=CAP_LOG_STD):
    """log_std + delta per action dimension, but never past `cap`, and never lower than it was:
    max(v, min(v + delta, cap)). A dimension that is already wider than the cap stays as it is."""
    return [max(v, min(v + delta, cap)) for v in values]


def raise_log_std(checkpoint_path, delta, cap=CAP_LOG_STD):
    """Rewrite the policy's log_std in a Sample Factory checkpoint (atomic); returns (old, new) lists, None for delta 0."""
    if not delta:
        return None
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)  # our own file (optimizer state, stats)
    tensor = checkpoint["model"][LOG_STD_KEY]
    old = [float(v) for v in tensor.tolist()]
    new = capped_raise(old, delta, cap)
    checkpoint["model"][LOG_STD_KEY] = torch.tensor(new, dtype=tensor.dtype)
    tmp = checkpoint_path + ".tmp"
    torch.save(checkpoint, tmp)
    os.replace(tmp, checkpoint_path)
    return old, new


# ---------------------------------------------------------------------- layout
def checkpoint_dir(run_dir):
    return os.path.join(run_dir, "checkpoint_p0")


def pool_dir(run_dir):
    return os.path.join(run_dir, "opponent_pool")


def staging_dir(run_dir):
    return os.path.join(run_dir, "pool_staging")


def state_path(run_dir):
    return os.path.join(run_dir, "pfsp_state.json")


def store_path(run_dir, attempt, step):
    return os.path.join(run_dir, "rollback", "store", f"a{attempt:02d}_s{step:03d}")


def checkpoint_env_steps(path):
    """checkpoint_<train_step:09d>_<env_steps>.pth -> env steps"""
    return int(os.path.basename(path)[: -len(".pth")].split("_")[-1])


def latest_checkpoint(directory):
    paths = glob.glob(os.path.join(directory, "checkpoint_*.pth"))
    return max(paths, key=checkpoint_env_steps) if paths else None


# ---------------------------------------------------------------------- files
def _put(src, dst):
    """Hard link where possible (the file is never rewritten in place), else a copy."""
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _fill(src_dir, dst_dir, pattern):
    os.makedirs(dst_dir, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(src_dir, pattern))):
        _put(path, os.path.join(dst_dir, os.path.basename(path)))


def _empty(directory, pattern="*"):
    os.makedirs(directory, exist_ok=True)
    for path in glob.glob(os.path.join(directory, pattern)):
        if os.path.isfile(path):
            os.remove(path)


# ---------------------------------------------------------------------- save / restore
def save_slice(run_dir, attempt, step):
    """Copy the state after a finished slice into the store; returns the checkpoint's env steps."""
    ckpt = latest_checkpoint(checkpoint_dir(run_dir))
    if ckpt is None:
        raise FileNotFoundError(f"no checkpoint in {checkpoint_dir(run_dir)}")
    dst = store_path(run_dir, attempt, step)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.join(dst, "checkpoint"))
    shutil.copy2(ckpt, os.path.join(dst, "checkpoint", os.path.basename(ckpt)))
    _fill(pool_dir(run_dir), os.path.join(dst, "opponent_pool"), "*.pt")
    _fill(staging_dir(run_dir), os.path.join(dst, "pool_staging"), "*.pt")
    if os.path.exists(state_path(run_dir)):
        shutil.copy2(state_path(run_dir), os.path.join(dst, "pfsp_state.json"))
    staged = sorted(glob.glob(os.path.join(staging_dir(run_dir), "snap_*.pt")))
    if staged:
        shutil.copy2(staged[-1], os.path.join(dst, "snapshot.pt"))
    env_steps = checkpoint_env_steps(ckpt)
    with open(os.path.join(dst, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"attempt": attempt, "step": step, "env_steps": env_steps, "checkpoint": os.path.basename(ckpt)}, f)
    return env_steps


def snapshot_path(run_dir, attempt, step):
    """The slice's snapshot (what the evaluation plays); None if the slice staged none."""
    path = os.path.join(store_path(run_dir, attempt, step), "snapshot.pt")
    return path if os.path.exists(path) else None


def restore(run_dir, attempt, step, delta=0.0, cap=CAP_LOG_STD):
    """Make the stored state of (attempt, step) the run's state; delta > 0 raises the log_std first (capped per dimension).
    Returns {"env_steps": ..., "log_std": (old, new) or None}."""
    src = store_path(run_dir, attempt, step)
    if not os.path.isdir(src):
        raise FileNotFoundError(f"nothing stored for attempt {attempt}, step {step}: {src}")
    _empty(checkpoint_dir(run_dir))
    stored = sorted(glob.glob(os.path.join(src, "checkpoint", "checkpoint_*.pth")))
    if len(stored) != 1:
        raise FileNotFoundError(f"expected one checkpoint in {src}/checkpoint, found {len(stored)}")
    ckpt = os.path.join(checkpoint_dir(run_dir), os.path.basename(stored[0]))
    shutil.copy2(stored[0], ckpt)  # a copy: raise_log_std rewrites it, the stored one stays as it was
    _empty(pool_dir(run_dir), "*.pt")
    _empty(pool_dir(run_dir), "*.tmp")
    _fill(os.path.join(src, "opponent_pool"), pool_dir(run_dir), "*.pt")
    _empty(staging_dir(run_dir))
    _fill(os.path.join(src, "pool_staging"), staging_dir(run_dir), "*.pt")
    if os.path.exists(os.path.join(src, "pfsp_state.json")):
        shutil.copy2(os.path.join(src, "pfsp_state.json"), state_path(run_dir))
    elif os.path.exists(state_path(run_dir)):
        os.remove(state_path(run_dir))
    changed = raise_log_std(ckpt, delta, cap)
    return {"env_steps": checkpoint_env_steps(ckpt), "log_std": changed}
