from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml

from tasks.dogfight.dogfight import SelfPlayDogfightEnv
from tasks.dogfight.noise_config import NoiseConfig

CONFIG_DIR = Path(__file__).parent / "configs"

ACTIVATIONS = {
    "tanh": torch.nn.Tanh,
    "relu": torch.nn.ReLU,
}


@dataclass
class DogfightExperimentConfig:
    """Everything that varies between dogfight training experiments. One YAML
    file under tasks/dogfight/configs/ per experiment; the file IS the
    experiment log entry's config."""

    name: str
    reward_weights: dict = field(default_factory=dict)
    offensive_gate_outer_ft: float = 50000.0
    offensive_gate_span_ft: float = 44000.0
    activation_fn: type = torch.nn.Tanh
    net_arch: dict = field(default_factory=dict)
    lr: float = 3e-4
    n_steps: int = 4096
    n_epochs: int = 5
    ent_coef: float = 0.01
    batch_size: int = 16384
    gamma: float = 0.99
    total_timesteps: int = 50_000_000
    dummy_opponent: bool = True
    stack_size: int = 4
    num_vec_envs: int = 64
    clip_reward: float = 10.0
    device: str = "auto"  # SB3 PPO device: "auto" (CUDA if available), "cpu", "cuda"
    # One of SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS, or "mixed" to sample a
    # behavior uniformly at each episode reset.
    opponent_behavior: str = "straight"
    # "random" | "neutral" | "offensive" | "defensive" | "mixed" -- which
    # _get_initial_conditions geometry each episode starts from. "mixed" (Exp
    # 11.9+) samples per-reset using SelfPlayDogfightEnv.IC_MIXED_WEIGHTS.
    ic_mode: str = "random"
    # Checkpoint prefix (no .zip) to warm-start from: model weights + optimizer
    # state are loaded, and the matching VecNormalize .pkl (derived from the
    # prefix) if it exists. Empty = cold start. PPO hyperparameters always come
    # from this config, never from the checkpoint.
    init_from_checkpoint: str = ""
    # Dynamic-league self-play: agent_2 is driven by a frozen policy sampled
    # (uniform, stochastic) from a growing pool of past learner snapshots.
    # ppo_training derives the pool dir under the run's checkpoint dir, seeds it
    # with init_from_checkpoint, and snapshots the learner into it every
    # league_snapshot_freq global env-steps. Mutually exclusive with
    # dummy_opponent (both put agent_2 outside possible_agents, but the driving
    # differs). See SelfPlayDogfightEnv league mode.
    league: bool = False
    league_snapshot_freq: int = 10_000_000
    # Symmetric WEZ (league only): let the frozen opponent also score a WEZ kill
    # on the learner (15-step hold) -> episode ends and the learner takes
    # defeat_penalty, making the self-play signal two-sided.
    symmetric_wez: bool = False
    # One-shot exploration kick for a warm start: after loading the checkpoint,
    # re-inflate the policy's log_std to log(reset_log_std) so a collapsed,
    # near-deterministic policy regains exploration (ent_coef stays as configured;
    # this is a single kick, not a sustained bonus). None = leave the loaded std
    # untouched. Requires init_from_checkpoint.
    reset_log_std: float | None = None
    # Exp 12.3: swap the 4-frame observation stack's composition from the
    # uniform [t-3,t-2,t-1,t] to [t-100,t-2,t-1,t] -- see
    # SelfPlayDogfightEnv.TEMPORAL_STACK_LAGS. When True, stack_size should be
    # 1 (the env itself returns the composed 112-dim vector; the outer
    # SuperSuit frame_stack_v1 becomes a no-op passthrough).
    use_temporal_stack: bool = False
    # Overrides SelfPlayDogfightEnv.TEMPORAL_STACK_LAGS -- which lags to
    # concatenate, and how many (28 dims each). None = the class default
    # (Exp 12.3's 4-frame replace, [100,2,1,0]). Exp 12.3.2 passes a 5-frame
    # additive set ([100,3,2,1,0], 140-dim) instead.
    temporal_stack_lags: list[int] | None = None
    # Stage 5 (STAGE5_DESIGN.md): sensor / control noise, wind and turbulence with a
    # ramp over the first `ramp_steps` env steps. A dict of NoiseConfig fields (any
    # omitted field takes the design default; `{}` = all defaults); None = no noise
    # (training identical to before). Needs league or dummy_opponent.
    noise: dict | None = None
    # Extra warm-start checkpoints (prefixes, no .zip) copied into the league pool at
    # step 0 as clean-trained "legacy" opponents (snap_legacy_<name>.zip), next to the
    # init_from_checkpoint snapshot. Their obs layout must match the learner's.
    league_extra_seeds: list[str] = field(default_factory=list)
    notes: str = ""

    def __post_init__(self):
        expected = set(SelfPlayDogfightEnv.DEFAULT_REWARD_WEIGHTS)
        actual = set(self.reward_weights)
        if actual != expected:
            raise ValueError(
                f"reward_weights keys don't match DEFAULT_REWARD_WEIGHTS: "
                f"missing={expected - actual}, extra={actual - expected}"
            )
        valid_behaviors = SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS + ("mixed",)
        if self.opponent_behavior not in valid_behaviors:
            raise ValueError(
                f"opponent_behavior '{self.opponent_behavior}' not in {valid_behaviors}"
            )
        valid_ic_modes = ("random", "neutral", "offensive", "defensive", "mixed")
        if self.ic_mode not in valid_ic_modes:
            raise ValueError(f"ic_mode '{self.ic_mode}' not in {valid_ic_modes}")
        if self.init_from_checkpoint and not Path(f"{self.init_from_checkpoint}.zip").exists():
            raise FileNotFoundError(
                f"init_from_checkpoint '{self.init_from_checkpoint}.zip' does not exist"
            )
        if self.league:
            if self.dummy_opponent:
                raise ValueError("league and dummy_opponent are mutually exclusive")
            if not self.init_from_checkpoint:
                raise ValueError(
                    "league requires init_from_checkpoint: it seeds the opponent pool "
                    "so an opponent exists from step 0"
                )
        if self.symmetric_wez and not self.league:
            raise ValueError("symmetric_wez requires league mode")
        if self.noise is not None:
            if not (self.league or self.dummy_opponent):
                raise ValueError("noise requires league or dummy_opponent")
            NoiseConfig.from_dict(self.noise)  # validates field values
        if self.league_extra_seeds:
            if not self.league:
                raise ValueError("league_extra_seeds requires league mode")
            for prefix in self.league_extra_seeds:
                if not Path(f"{prefix}.zip").exists():
                    raise FileNotFoundError(f"league_extra_seeds '{prefix}.zip' does not exist")
        if self.use_temporal_stack and self.stack_size != 1:
            raise ValueError(
                "use_temporal_stack composes its own observation stack "
                "internally; stack_size must be 1 so the outer SuperSuit "
                "frame_stack_v1 wrapper stays a no-op (got "
                f"stack_size={self.stack_size})"
            )
        if self.temporal_stack_lags is not None and not self.use_temporal_stack:
            raise ValueError("temporal_stack_lags requires use_temporal_stack: true")
        if self.reset_log_std is not None:
            if not self.init_from_checkpoint:
                raise ValueError(
                    "reset_log_std requires init_from_checkpoint (it re-inflates a "
                    "loaded policy's std; a cold start already initialises std=1.0)"
                )
            if self.reset_log_std <= 0:
                raise ValueError("reset_log_std must be > 0 (it is a standard deviation)")


def load_experiment_config(name_or_path: str) -> DogfightExperimentConfig:
    """Resolve an experiment name (looked up in tasks/dogfight/configs/<name>.yaml)
    or an explicit path to a YAML file, and return the parsed config."""
    path = Path(name_or_path)
    if not path.exists():
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No experiment config found for '{name_or_path}' ({path})")

    raw = yaml.safe_load(path.read_text())
    raw["activation_fn"] = ACTIVATIONS[raw["activation_fn"]]
    return DogfightExperimentConfig(**raw)


def config_to_dict(cfg: DogfightExperimentConfig) -> dict:
    """JSON-safe representation for persistence (activation_fn as its yaml string,
    not the resolved class)."""
    inv_activations = {v: k for k, v in ACTIVATIONS.items()}
    d = dict(cfg.__dict__)
    d["activation_fn"] = inv_activations[cfg.activation_fn]
    return d
