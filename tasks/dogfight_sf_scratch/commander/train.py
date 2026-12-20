"""Train the commander (Exp 26 / Exp 27 / Exp 31 League) with Sample Factory (PPO, synchronous).

    .venv-sf/bin/python -m tasks.dogfight_sf_scratch.commander.train exp31_league_detr --num-workers 128 \
        [--total-decisions N] [--run-name NAME] [--seed 0]

One Sample Factory agent per CommanderEnv (one decision = one Sample Factory env step).
Every `snapshot_every` decisions the newest checkpoint is exported as `commander_snapshots/commander_<decisions>.pt`
(and symlinked into `commander_pool/snap_<decisions>.pt` when `league` is enabled so workers sample it live),
and the final model is exported as `commander_final.pt`.
"""

import argparse
import glob
import json
import multiprocessing
import os
import shutil
import sys
from collections import deque
from dataclasses import asdict
from datetime import datetime
from typing import Dict, Optional

import torch
from torch import Tensor

from sample_factory.algo.learning.learner import Learner
from sample_factory.algo.runners.runner import AlgoObserver
from sample_factory.algo.utils.action_distributions import TupleActionDistribution, get_action_distribution
from sample_factory.algo.utils.context import global_model_factory
from sample_factory.algo.utils.misc import EPISODIC, ExperimentStatus
from sample_factory.algo.utils.tensor_dict import TensorDict
from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.model.actor_critic import ActorCritic
from sample_factory.model.model_utils import model_device
from sample_factory.train import make_runner
from sample_factory.utils.utils import log

from tasks.dogfight_sf_scratch.commander.config import load_commander_config
from tasks.dogfight_sf_scratch.commander.env import MAX_SIDE, N_CAND, NAV_CHOICE, NAV_PARAM_DIM, CommanderEnv
from tasks.dogfight_sf_scratch.commander.model import (
    CommanderNet,
    DETRCommanderNet,
    GNNCommanderNet,
    top_targets,
    save_commander,
)
from tasks.run_metadata import write_run_metadata

ENV_NAME = "dogfight_commander"
TRAIN_DIR = "tasks/dogfight_sf_scratch/commander/train_dir"


def make_env(full_env_name, sf_cfg, env_config, render_mode=None):
    env_id = getattr(env_config, "env_id", None) if env_config is not None else None
    seed = None if env_id is None else (sf_cfg.seed or 0) * 100_003 + env_id
    pool_dir = getattr(sf_cfg, "commander_pool_dir", "") or None
    return CommanderEnv(sf_cfg.commander_config, seed=seed, league_pool_dir=pool_dir)


def _build_net(ccfg):
    if ccfg.model == "detr_nav":
        return DETRCommanderNet(
            d=ccfg.d_model, enc_layers=ccfg.n_layers, dec_layers=ccfg.n_dec_layers, stacked=ccfg.stacked,
            heads=ccfg.n_heads, nav_init_log_std=ccfg.nav_init_log_std,
        )
    if ccfg.model == "gnn":
        return GNNCommanderNet(
            d=ccfg.d_model, layers=ccfg.n_layers, heads=ccfg.n_heads,
            nav_enabled=ccfg.nav_enabled, nav_init_log_std=ccfg.nav_init_log_std,
        )
    return CommanderNet(
        ccfg.model, ccfg.d_model, ccfg.n_layers, ccfg.n_heads,
        nav_enabled=ccfg.nav_enabled, nav_init_log_std=ccfg.nav_init_log_std,
    )


class HybridCommanderDistribution(TupleActionDistribution):
    """Conditional hybrid distribution (10 Discrete(11) + 10 Box(5)) shared identically by TR, DETR, and GNN:
    - continuous Navigation log_prob for slot i is included ONLY when a_disc[i] == NAV_CHOICE (absent/dead blue
      slots are locked to slot 0 != NAV_CHOICE, so they never activate the continuous head);
    - entropy() sums ONLY the discrete heads (prevents free continuous-entropy drift toward Navigation)."""

    def __init__(self, action_space, logits, stacked=False):
        super().__init__(action_space, logits)
        self.target_order = top_targets(logits[:, :MAX_SIDE * N_CAND].view(-1, MAX_SIDE, N_CAND)) if stacked else None

    def sample_actions_log_probs(self):
        actions, log_probs = super().sample_actions_log_probs()
        if self.target_order is not None:  # only unused NAV values change, log_prob ignores them
            cont = actions[:, MAX_SIDE:].view(-1, MAX_SIDE, NAV_PARAM_DIM)
            cont.copy_(torch.where(actions[:, :MAX_SIDE, None] == NAV_CHOICE, cont, self.target_order))
        return actions, log_probs

    def _calc_log_probs(self, list_of_action_batches):
        total = None
        for i in range(MAX_SIDE):
            a_disc = list_of_action_batches[i]
            a_cont = list_of_action_batches[MAX_SIDE + i]
            lp_disc = self.distributions[i].log_prob(a_disc)
            nav_mask = (a_disc.squeeze(-1).round().long() == NAV_CHOICE).to(lp_disc.dtype)
            lp_cont = self.distributions[MAX_SIDE + i].log_prob(a_cont)
            lp = lp_disc + nav_mask * lp_cont
            total = lp if total is None else total + lp
        return total

    def entropy(self):
        entropies = [self.distributions[i].entropy().unsqueeze(dim=1) for i in range(MAX_SIDE)]
        return torch.cat(entropies, dim=1).sum(dim=1)


class CommanderActorCritic(ActorCritic):
    def __init__(self, obs_space, action_space, cfg):
        super().__init__(obs_space, action_space, cfg)
        name = multiprocessing.current_process().name  # Sample Factory pins these to 1 torch thread
        if name.startswith("learner_proc"):
            torch.set_num_threads(cfg.commander_learner_threads)
        elif name.startswith("inference_proc"):
            torch.set_num_threads(cfg.commander_inference_threads)
        ccfg = load_commander_config(cfg.commander_config)
        self._is_hybrid = bool(ccfg.nav_enabled)
        self.net = _build_net(ccfg)
        self.stacked = ccfg.stacked

    def device_for_input_tensor(self, input_tensor_name: str) -> torch.device:
        return model_device(self)

    def type_for_input_tensor(self, input_tensor_name: str) -> torch.dtype:
        return torch.float32

    def forward_head(self, normalized_obs_dict: Dict[str, Tensor]) -> Tensor:
        return normalized_obs_dict["obs"]

    def forward_core(self, head_output, rnn_states):
        return head_output, rnn_states

    def forward_tail(self, core_output, values_only: bool, sample_actions: bool,
                     action_mask: Optional[Tensor] = None) -> TensorDict:
        logits, values = self.net(core_output)
        result = TensorDict(values=values)
        if values_only:
            return result
        if self._is_hybrid:
            self.last_action_distribution = HybridCommanderDistribution(self.action_space, logits, self.stacked)
        else:
            self.last_action_distribution = get_action_distribution(self.action_space, logits)
        result["action_logits"] = logits
        self._maybe_sample_actions(sample_actions, result)
        return result

    def forward(self, normalized_obs_dict, rnn_states, values_only=False, action_mask: Optional[Tensor] = None):
        x, new_rnn_states = self.forward_core(self.forward_head(normalized_obs_dict), rnn_states)
        result = self.forward_tail(x, values_only, sample_actions=True)
        result["new_rnn_states"] = new_rnn_states
        return result


def make_actor_critic(cfg, obs_space, action_space):
    return CommanderActorCritic(obs_space, action_space, cfg)


def export_checkpoint(checkpoint_path, out_path, ccfg):
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    net = _build_net(ccfg)
    net.load_state_dict({k[len("net."):]: v for k, v in ck["model"].items() if k.startswith("net.")})
    tmp = out_path + ".tmp"
    save_commander(net, tmp, ck["env_steps"])
    os.replace(tmp, out_path)
    return ck["env_steps"]


def _ck_steps(path):
    return int(os.path.basename(path)[:-len(".pth")].split("_")[-1])


class SnapshotObserver(AlgoObserver):
    """Every `every` decisions: export `commander_<steps>.pt` and (if league is active) expose `snap_<steps>.pt`; the
    first one past each milestone keeps its full checkpoint. With `best_weights`, the training win rates against the
    fixed opponents are scored every 250k decisions and the best model is kept as best_training.{pt,pth,json}."""

    BEST_FIRST, BEST_EVERY, BEST_WINDOW = 1_000_000, 250_000, 5000

    def __init__(self, out_dir, ccfg, pool_dir=None):
        self.out_dir, self.every, self.ccfg, self.pool_dir = out_dir, ccfg.snapshot_every, ccfg, pool_dir
        self.next, self.pending, self.next_best, self.pending_best = None, None, None, None
        self.episodes = deque(maxlen=self.BEST_WINDOW)  # (opponent, win)
        self.best_path = os.path.join(os.path.dirname(out_dir), "best_training")
        self.best = -1.0
        if os.path.exists(self.best_path + ".json"):
            with open(self.best_path + ".json") as f:
                self.best = json.load(f)["score"]

    def on_episode(self, runner, msg, policy_id):
        for key, win in msg[EPISODIC].get("episode_extra_stats", {}).items():
            if key.startswith("cmd/opp_"):
                self.episodes.append((key[len("cmd/opp_"):-len("_win")], win))

    def _score(self):
        wins = {k: [w for o, w in self.episodes if o == k] for k in self.ccfg.best_weights}
        if not all(wins.values()):
            return None
        return float(sum(p * sum(wins[k]) / len(wins[k]) for k, p in self.ccfg.best_weights.items()))

    def keep_milestone(self, path):
        """Keep the model and the full checkpoint if it is the first one at or past a milestone."""
        kept = [_ck_steps(p) for p in glob.glob(os.path.join(self.out_dir, "milestone_*.pth"))]
        step = _ck_steps(path)
        if any(m <= step and not any(k >= m for k in kept) for m in self.ccfg.milestones):
            out = os.path.join(self.out_dir, f"milestone_{step:012d}")
            export_checkpoint(path, out + ".pt", self.ccfg)
            shutil.copyfile(path, out + ".pth")

    def on_training_step(self, runner, training_iteration_since_resume):
        steps = runner.env_steps.get(0, 0)
        if self.next is None:
            self.next = (steps // self.every + 1) * self.every
            self.next_best = max(self.BEST_FIRST, (steps // self.BEST_EVERY + 1) * self.BEST_EVERY)
        if self.pending is not None or self.pending_best is not None:
            path = max(glob.glob(os.path.join(Learner.checkpoint_dir(runner.cfg, 0), "checkpoint_*.pth")), key=_ck_steps, default=None)
            ck_step = _ck_steps(path) if path else -1
            if self.pending is not None and ck_step >= self.pending:
                out = os.path.join(self.out_dir, f"commander_{ck_step:012d}.pt")
                export_checkpoint(path, out, self.ccfg)
                self.keep_milestone(path)
                if self.pool_dir:
                    snap = os.path.join(self.pool_dir, f"snap_{ck_step:012d}.pt")
                    tmp_link = snap + ".tmp"
                    if os.path.lexists(tmp_link):
                        os.unlink(tmp_link)
                    os.symlink(os.path.abspath(out), tmp_link)
                    os.replace(tmp_link, snap)
                log.info(f"[commander] snapshot -> {out}")
                self.pending = None
            if self.pending_best is not None and ck_step >= self.pending_best[0]:
                export_checkpoint(path, self.best_path + ".pt", self.ccfg)
                shutil.copyfile(path, self.best_path + ".pth")
                with open(self.best_path + ".json", "w") as f:
                    json.dump({"score": self.pending_best[1], "decisions": ck_step}, f)
                self.pending_best = None
            return
        if steps >= self.next:
            self.pending = self.next
            while self.next <= steps:
                self.next += self.every
        if self.ccfg.best_weights and steps >= self.next_best:
            self.next_best = (steps // self.BEST_EVERY + 1) * self.BEST_EVERY
            score = self._score()
            if score is not None and score > self.best:
                self.best, self.pending_best = score, (steps, score)
        if self.pending is not None or self.pending_best is not None:
            runner.save_periodic.emit()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="commander config name (commander/configs/<name>.yaml) or path")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--worker-num-splits", type=int, default=2)
    ap.add_argument("--total-decisions", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--learner-threads", type=int, default=16)
    ap.add_argument("--inference-threads", type=int, default=4)
    ap.add_argument("--train-dir", default=TRAIN_DIR)
    args = ap.parse_args()

    ccfg = load_commander_config(args.config)
    experiment = args.run_name or f"{ccfg.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join(args.train_dir, experiment)
    snap_dir = os.path.join(run_dir, "commander_snapshots")
    pool_dir = os.path.join(run_dir, "commander_pool") if ccfg.league else ""
    os.makedirs(snap_dir, exist_ok=True)
    if pool_dir:
        os.makedirs(pool_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "commander_run"), exist_ok=True)
    samples = ccfg.rollout * ccfg.num_vec_envs
    if samples % ccfg.batch_size or ccfg.num_vec_envs % args.num_workers:
        raise ValueError("rollout * num_vec_envs must divide by batch_size, num_vec_envs by --num-workers")
    envs_per_worker = ccfg.num_vec_envs // args.num_workers
    splits = args.worker_num_splits if envs_per_worker % args.worker_num_splits == 0 else 1
    argv = [
        f"--env={ENV_NAME}", f"--experiment={experiment}", f"--train_dir={args.train_dir}", "--device=cpu",
        f"--num_workers={args.num_workers}", f"--num_envs_per_worker={envs_per_worker}",
        f"--worker_num_splits={splits}", f"--rollout={ccfg.rollout}", f"--batch_size={ccfg.batch_size}",
        f"--num_batches_per_epoch={samples // ccfg.batch_size}", f"--num_epochs={ccfg.n_epochs}",
        f"--learning_rate={ccfg.lr}", f"--gamma={ccfg.gamma}", f"--gae_lambda={ccfg.gae_lambda}",
        "--ppo_clip_ratio=0.2", "--value_loss_coeff=0.5", f"--exploration_loss_coeff={ccfg.ent_coef}",
        "--max_grad_norm=0.5", "--normalize_input=False", "--normalize_returns=True", "--use_rnn=False",
        "--decorrelate_envs_on_one_worker=False", "--async_rl=False",
        f"--train_for_env_steps={args.total_decisions or ccfg.total_decisions}",
        "--save_every_sec=900", f"--keep_checkpoints={5 if ccfg.stacked else 3}", f"--seed={args.seed}",
        f"--commander_config={args.config}", f"--commander_pool_dir={pool_dir}",
        f"--commander_learner_threads={args.learner_threads}",
        f"--commander_inference_threads={args.inference_threads}",
    ]
    write_run_metadata(os.path.join(run_dir, "commander_run"), asdict(ccfg),
                       extra={"trainer": "sample_factory", "env": "commander.env", "sf_argv": argv, "cli": vars(args)})
    register_env(ENV_NAME, make_env)
    global_model_factory().register_actor_critic_factory(make_actor_critic)
    parser, _ = parse_sf_args(argv=argv, evaluation=False)
    parser.add_argument("--commander_config", type=str, required=True)
    parser.add_argument("--commander_pool_dir", type=str, default="")
    parser.add_argument("--commander_learner_threads", type=int, default=16)
    parser.add_argument("--commander_inference_threads", type=int, default=4)
    sf_cfg = parse_full_cfg(parser, argv=argv)
    sf_cfg, runner = make_runner(sf_cfg)
    snapshots = SnapshotObserver(snap_dir, ccfg, pool_dir=pool_dir or None)
    runner.register_observer(snapshots)
    if ccfg.best_weights:
        runner.register_episodic_stats_handler(snapshots.on_episode)
    status = runner.init()
    if status == ExperimentStatus.SUCCESS:
        status = runner.run()
    paths = glob.glob(os.path.join(Learner.checkpoint_dir(sf_cfg, 0), "checkpoint_*.pth"))
    if paths:
        last = max(paths, key=_ck_steps)
        steps = export_checkpoint(last, os.path.join(run_dir, "commander_final.pt"), ccfg)
        snapshots.keep_milestone(last)
        for m in ccfg.milestones:
            if steps < m:
                print(f"WARNING: milestone {m} not reached")
        print(f"final commander ({steps} decisions) -> {os.path.join(run_dir, 'commander_final.pt')}")
    return status


if __name__ == "__main__":
    sys.exit(main())
