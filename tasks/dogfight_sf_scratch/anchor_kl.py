"""Exp 33: keep a fine-tuning run near a frozen policy (config `anchor_kl`).

The learner's loss gets coeff * mean KL(anchor || learner), both Gaussians evaluated on the learner's own (noisy) observations
of the minibatch. It limits how differently the policy ACTS, not how far its weights move; the value network is free. The
learning rate only sets how fast it drifts and PPO's clipping only compares with the policy of the last update, so without
this term many small updates add up.

No Sample Factory import here: `install` gets the Learner class (model.py calls it in the learner process). Summaries:
`train/anchor_kl` is the KL without the coefficient (nats per sample, summed over the action channels); the term itself is in
Sample Factory's `train/kl_loss` (its own --kl_loss_coeff is 0).
"""
import torch

from tasks.dogfight_sf_scratch.policy_net import load_policy


def gaussian_kl(mean_a, log_std_a, mean_b, log_std_b):
    """KL(a || b) of diagonal Gaussians, summed over the last dimension."""
    var_ratio = torch.exp(2.0 * (log_std_a - log_std_b))
    shift = ((mean_a - mean_b) / torch.exp(log_std_b)) ** 2
    return 0.5 * (var_ratio + shift - 1.0 - 2.0 * (log_std_a - log_std_b)).sum(dim=-1)


class AnchorKL:
    def __init__(self, policy_path, coeff, activation="relu"):
        self.coeff = float(coeff)
        self.net = load_policy(policy_path, activation)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def kl(self, obs, means, log_std, valids=None):
        """Mean KL(anchor || learner) over the valid samples (0 without any); gradients reach means and log_std only."""
        with torch.no_grad():
            anchor_means = self.net.action_mean(obs)
        kl = gaussian_kl(anchor_means, self.net.log_std, means, log_std)
        if valids is None:
            return kl.mean()
        weight = valids.to(kl.dtype).reshape(-1)
        return (kl * weight).sum() / weight.sum().clamp_min(1.0)


def install(learner_cls, anchor):
    """Add the term to Sample Factory's Learner (patched on the class, like model._count_valid_samples_only)."""
    if getattr(learner_cls, "_dogfight_anchor", None) is not None:
        return
    losses, record = learner_cls._calculate_losses, learner_cls._record_summaries

    def _calculate_losses(self, mb, num_invalids):
        dist, policy_loss, exploration_loss, kl_old, kl_loss, value_loss, summaries = losses(self, mb, num_invalids)
        kl = anchor.kl(mb.normalized_obs["obs"], dist.means, dist.log_std, mb.valids)
        self._dogfight_anchor_kl = float(kl.detach())
        return dist, policy_loss, exploration_loss, kl_old, kl_loss + anchor.coeff * kl, value_loss, summaries

    def _record_summaries(self, train_loop_vars):
        stats = record(self, train_loop_vars)
        stats["anchor_kl"] = self._dogfight_anchor_kl
        return stats

    learner_cls._calculate_losses, learner_cls._record_summaries = _calculate_losses, _record_summaries
    learner_cls._dogfight_anchor = anchor
