"""League self-play for Sample Factory: grow the opponent pool during training.

Sample Factory equivalent of tasks.callbacks.LeagueSnapshotCallback. Every
`snapshot_freq` env steps the runner asks the learner for a checkpoint; once it
lands, the policy weights are exported as a DogfightPolicyNet snap_<steps>.pt
into the pool dir that env workers sample opponents from on each reset. The
snapshots are kept (never pruned), so they double as the run's evaluation
checkpoints.
"""

import glob
import os

import torch

from sample_factory.algo.learning.learner import Learner
from sample_factory.algo.runners.runner import AlgoObserver, Runner
from sample_factory.utils.utils import log

from tasks.dogfight_sf_scratch.noise_wiring import write_progress
from tasks.dogfight_sf_scratch.policy_net import DogfightPolicyNet

MODEL_PREFIX = "net."  # DogfightActorCritic keeps the DogfightPolicyNet as .net


def export_checkpoint(checkpoint_path, out_path, activation="relu"):
    """Sample Factory checkpoint (.pth) -> DogfightPolicyNet .pt (atomic write)."""
    # Our own training run's file; it holds non-tensor objects (optimizer state,
    # stats), so weights_only=True rejects it -- Sample Factory loads it the same way.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = {
        key[len(MODEL_PREFIX):]: value
        for key, value in checkpoint["model"].items()
        if key.startswith(MODEL_PREFIX)
    }
    net = DogfightPolicyNet.from_state_dict(state, activation, source=checkpoint_path)
    tmp = out_path + ".tmp"  # env workers glob snap_*.pt, never the .tmp
    net.save_pt(tmp)
    os.replace(tmp, out_path)
    return checkpoint["env_steps"]


def _checkpoint_env_steps(path):
    # checkpoint_<train_step:09d>_<env_steps>.pth
    return int(os.path.basename(path)[: -len(".pth")].split("_")[-1])


def export_latest_checkpoint(checkpoint_dir, out_path, activation="relu"):
    """Export the newest checkpoint_*.pth of a run as a DogfightPolicyNet .pt; returns
    its env-step count (None if the run left no checkpoint)."""
    paths = glob.glob(os.path.join(checkpoint_dir, "checkpoint_*.pth"))
    if not paths:
        return None
    return export_checkpoint(max(paths, key=_checkpoint_env_steps), out_path, activation)


class LeagueSnapshotObserver(AlgoObserver):
    def __init__(self, pool_dir, snapshot_freq, activation="relu", policy_id=0, gate=None):
        self.pool_dir = pool_dir
        self.snapshot_freq = snapshot_freq
        self.activation = activation
        self.policy_id = policy_id
        self.gate = gate  # pool_gate.PoolGate or None: snapshots then join the pool only once they pass it
        self.next_boundary = None  # set on the first step (handles resumed runs)
        self.pending = None  # boundary whose checkpoint we're waiting for

    def on_training_step(self, runner: Runner, training_iteration_since_resume: int) -> None:
        if self.gate is not None:
            self.gate.poll()
        steps = runner.env_steps.get(self.policy_id, 0)
        if self.next_boundary is None:
            self.next_boundary = (steps // self.snapshot_freq + 1) * self.snapshot_freq

        if self.pending is not None:
            self._try_export(runner)
        elif steps >= self.next_boundary:
            self.pending = self.next_boundary
            while self.next_boundary <= steps:
                self.next_boundary += self.snapshot_freq
            runner.save_periodic.emit()  # learner writes a fresh checkpoint

    def _try_export(self, runner: Runner) -> None:
        checkpoint_dir = Learner.checkpoint_dir(runner.cfg, self.policy_id)
        for path in sorted(glob.glob(os.path.join(checkpoint_dir, "checkpoint_*.pth")), reverse=True):
            if _checkpoint_env_steps(path) < self.pending:
                break  # newest first: nothing newer than the boundary yet
            name = f"snap_{_checkpoint_env_steps(path):012d}.pt"
            out = os.path.join(self.pool_dir if self.gate is None else self.gate.staging_dir, name)
            env_steps = export_checkpoint(path, out, self.activation)
            if self.gate is None:
                log.info(f"[league] snapshotted learner @ {env_steps} env steps into pool -> {out}")
            else:  # the gate moves it into the pool (or to pool_rejected) once the evaluation is in
                log.info(f"[league] snapshotted learner @ {env_steps} env steps -> pool gate ({out})")
                self.gate.submit(os.path.splitext(name)[0], out, os.path.join(self.pool_dir, name))
            self.pending = None
            return


class NoiseProgressObserver(AlgoObserver):
    """Stage 5: publish the learner's env-step count for the noise ramp (the env workers read the file at each
    reset). Written at most every `every` steps."""

    def __init__(self, path, every=100_000, policy_id=0):
        self.path = path
        self.every = every
        self.policy_id = policy_id
        self.last = None

    def on_training_step(self, runner: Runner, training_iteration_since_resume: int) -> None:
        steps = runner.env_steps.get(self.policy_id, 0)
        if self.last is None or steps - self.last >= self.every:
            write_progress(self.path, steps)
            self.last = steps
