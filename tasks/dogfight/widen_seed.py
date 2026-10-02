"""Widen an SB3 checkpoint's observation input for a longer temporal stack.

The "widening surgery" used to build Stage 4 warm-start seeds (Exp 12.3.2's
stage3_widened_seed, 12.3.4's stage3_widened_seed_168): the first Linear layer
of the policy and value nets grows from the donor's obs width to NEW_DIM; the
new leading columns (the extra older frames, e.g. t-100 / t-50) are
zero-initialized and the donor's columns are copied unchanged into the trailing
block, so the seed acts exactly like the donor on equivalent state. The
donor's VecNormalize .pkl is copied alongside (reward-only stats, independent
of obs width).

    python -m tasks.dogfight.widen_seed <donor_prefix> <out_dir> <new_obs_dim>

e.g. the Stage3 self-play checkpoint (ppo_dogfight_99998720_steps) -> 140 for
temporal_stack_lags=[100,3,2,1,0]. Optimizer state is not carried over (its
moments have the old shapes); warm-start runs reset log_std anyway.
"""

import os
import shutil
import sys

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO


def widen(donor_prefix, out_dir, new_dim):
    donor = PPO.load(donor_prefix, device="cpu")
    old_dim = donor.observation_space.shape[0]
    pad = new_dim - old_dim
    if pad <= 0:
        raise ValueError(f"new_dim={new_dim} must exceed the donor's obs width {old_dim}")

    new_space = gym.spaces.Box(-1.0, 1.0, (new_dim,), np.float32)
    policy = donor.policy.__class__(new_space, donor.action_space, donor.lr_schedule, **donor.policy_kwargs)
    old_sd, new_sd = donor.policy.state_dict(), policy.state_dict()
    widened = []
    for key, value in old_sd.items():
        if value.shape == new_sd[key].shape:
            new_sd[key] = value.clone()
        else:  # first Linear of an input net: (out, old_dim) -> (out, new_dim)
            assert value.shape[1] == old_dim and new_sd[key].shape[1] == new_dim, key
            weight = torch.zeros_like(new_sd[key])
            weight[:, pad:] = value
            new_sd[key] = weight
            widened.append(key)
    policy.load_state_dict(new_sd)

    # Behavior check: whatever the new leading block holds, actions/values
    # must equal the donor's on the trailing (original) block.
    rng = np.random.default_rng(0)
    x_old = rng.uniform(-1, 1, (256, old_dim)).astype(np.float32)
    x_new = np.concatenate([rng.uniform(-1, 1, (256, pad)).astype(np.float32), x_old], axis=1)
    a_old, _ = donor.policy.predict(x_old, deterministic=True)
    a_new, _ = policy.predict(x_new, deterministic=True)
    with torch.no_grad():
        v_old = donor.policy.predict_values(torch.as_tensor(x_old))
        v_new = policy.predict_values(torch.as_tensor(x_new))
    action_diff = float(np.abs(a_old - a_new).max())
    value_diff = float((v_old - v_new).abs().max())
    if action_diff or value_diff:
        raise RuntimeError(f"widening changed behavior: action diff {action_diff}, value diff {value_diff}")

    donor.policy = policy
    donor.observation_space = new_space
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(donor_prefix)
    donor.save(os.path.join(out_dir, name))
    vecnorm = os.path.join(
        os.path.dirname(donor_prefix), name.replace("ppo_dogfight_", "ppo_dogfight_vecnormalize_") + ".pkl"
    )
    shutil.copy(vecnorm, out_dir)
    print(f"widened {widened}: {old_dim} -> {new_dim}; action/value diff vs donor: {action_diff}/{value_diff}")
    print(f"saved {os.path.join(out_dir, name)}.zip (+ vecnormalize .pkl)")


if __name__ == "__main__":
    widen(sys.argv[1], sys.argv[2], int(sys.argv[3]))
