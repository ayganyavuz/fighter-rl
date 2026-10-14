"""Framework-agnostic copy of the SB3 MlpPolicy used for the dogfight task.

Parameter names match SB3's ActorCriticPolicy state_dict exactly
(mlp_extractor.policy_net.*, mlp_extractor.value_net.*, action_net, value_net,
log_std), so SB3 checkpoints load without renaming and the same weights can be
trained by Sample Factory (tasks/dogfight_sf_scratch) or run as a frozen league opponent.

Only plain torch is imported: SB3 zips are read for their policy.pth tensors and
never unpickled, so a checkpoint saved under numpy 2 / SB3 loads fine in the
numpy<2 Sample Factory environment.
"""

import io
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "elu": nn.ELU}


def _mlp(in_dim, layers, activation):
    modules, last = [], in_dim
    for size in layers:
        modules += [nn.Linear(last, size), ACTIVATIONS[activation]()]
        last = size
    return nn.Sequential(*modules)


class _MlpExtractor(nn.Module):
    def __init__(self, obs_dim, pi_layers, vf_layers, activation):
        super().__init__()
        self.policy_net = _mlp(obs_dim, pi_layers, activation)
        self.value_net = _mlp(obs_dim, vf_layers, activation)


class DogfightPolicyNet(nn.Module):
    """Separate policy/value MLPs, Gaussian actions with a state-independent
    log_std, unsquashed means -- SB3 MlpPolicy with net_arch=dict(pi=..., vf=...)."""

    def __init__(self, obs_dim, act_dim, pi_layers, vf_layers, activation="relu"):
        super().__init__()
        self.arch = {
            "obs_dim": int(obs_dim),
            "act_dim": int(act_dim),
            "pi_layers": [int(x) for x in pi_layers],
            "vf_layers": [int(x) for x in vf_layers],
            "activation": activation,
        }
        self.mlp_extractor = _MlpExtractor(obs_dim, pi_layers, vf_layers, activation)
        self.action_net = nn.Linear(pi_layers[-1] if pi_layers else obs_dim, act_dim)
        self.value_net = nn.Linear(vf_layers[-1] if vf_layers else obs_dim, 1)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def action_mean(self, obs):
        return self.action_net(self.mlp_extractor.policy_net(obs))

    def value(self, obs):
        return self.value_net(self.mlp_extractor.value_net(obs))

    @torch.no_grad()
    def predict(self, obs, deterministic=False):
        """SB3 policy.predict() equivalent for a single unbatched observation:
        returns (action clipped to [-1, 1], None)."""
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        mean = self.action_mean(obs_t)
        action = mean if deterministic else mean + torch.randn_like(mean) * self.log_std.exp()
        return np.clip(action[0].numpy(), -1.0, 1.0), None

    @torch.no_grad()
    def zero_input_columns(self, columns):
        """Zero the first-layer weights (policy and value) of the given inputs: a 1v1 policy never saw
        its extra enemy / friend inputs non-zero, so those weights are still at their random init."""
        idx = torch.as_tensor(list(columns), dtype=torch.long)
        for mlp in (self.mlp_extractor.policy_net, self.mlp_extractor.value_net):
            mlp[0].weight[:, idx] = 0.0

    # --- serialization -------------------------------------------------------

    def save_pt(self, path):
        torch.save({"arch": self.arch, "state_dict": self.state_dict()}, path)

    @classmethod
    def load_pt(cls, path):
        blob = torch.load(path, map_location="cpu", weights_only=True)
        net = cls(**blob["arch"])
        net.load_state_dict(blob["state_dict"])
        return net

    @classmethod
    def from_sb3_zip(cls, path, activation="relu"):
        """Build from an SB3 PPO .zip. Layer sizes are inferred from the weight
        shapes; the activation isn't stored as plain tensors, so pass it."""
        with zipfile.ZipFile(path) as zf:
            state = torch.load(io.BytesIO(zf.read("policy.pth")), map_location="cpu", weights_only=True)
        return cls.from_state_dict(state, activation, source=path)

    @classmethod
    def from_state_dict(cls, state, activation="relu", source="state_dict"):
        """Build from SB3-named tensors (extra keys, e.g. SB3 feature extractors
        or Sample Factory normalizers, are ignored); sizes inferred from shapes."""

        def layers(prefix):
            sizes, i = [], 0
            while f"{prefix}.{i}.weight" in state:
                sizes.append(state[f"{prefix}.{i}.weight"].shape[0])
                i += 2  # Linear, activation, Linear, ...
            return sizes

        pi = layers("mlp_extractor.policy_net")
        vf = layers("mlp_extractor.value_net")
        obs_dim = state["mlp_extractor.policy_net.0.weight"].shape[1]
        act_dim = state["action_net.weight"].shape[0]
        net = cls(obs_dim, act_dim, pi, vf, activation)
        own = {k: v for k, v in state.items() if k in net.state_dict()}
        missing = set(net.state_dict()) - set(own)
        if missing:
            raise ValueError(f"{source}: policy weights are missing {sorted(missing)}")
        net.load_state_dict(own)
        return net


def _zip_activation(zip_path):
    """Activation an SB3 zip was trained with, read from its own `data` entry: the JSON stores
    policy_kwargs["activation_fn"] as the string "<class 'torch.nn.modules.activation.ReLU'>"
    (plain text, nothing is unpickled). None if it does not say."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            text = str(json.loads(z.read("data").decode()).get("policy_kwargs", {}).get("activation_fn", ""))
    except (ValueError, OSError, zipfile.BadZipFile, KeyError):
        return None
    found = [name for name, tag in (("tanh", "Tanh"), ("relu", "ReLU"), ("elu", "ELU")) if tag in text]
    return found[0] if len(found) == 1 else None


def _run_activation(zip_path):
    """Activation an SB3 run was trained with: the config.json that write_run_metadata leaves next
    to its checkpoints, else the zip's own data (None if neither says)."""
    cfg_path = Path(zip_path).parent / "config.json"
    if cfg_path.exists():
        found = json.loads(cfg_path.read_text()).get("activation_fn")
        if found:
            return found
    return _zip_activation(zip_path)


def load_policy(path, activation=None):
    """Load a frozen policy from either an SB3 .zip or a DogfightPolicyNet .pt.

    An SB3 zip doesn't store its activation as tensors, so unless one is passed
    it comes from the run's config.json (relu, with a warning, if the run has
    none). An explicit activation that disagrees with config.json also warns:
    the weights were trained for the other one."""
    if str(path).endswith(".pt"):
        return DogfightPolicyNet.load_pt(path)
    run_activation = _run_activation(path)
    if activation is None:
        if run_activation is None:
            warnings.warn(f"no config.json next to {path}; assuming relu activation")
        activation = run_activation or "relu"
    elif run_activation is not None and run_activation != activation:
        warnings.warn(
            f"{path} was trained with {run_activation} (config.json) but is being loaded with {activation}"
        )
    return DogfightPolicyNet.from_sb3_zip(path, activation)
