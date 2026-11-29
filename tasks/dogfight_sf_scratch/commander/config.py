"""Commander experiment configs (tasks/dogfight_sf_scratch/commander/configs/<name>.yaml).

The env side (reward weights, engagement rules, collisions, team settings, start kinds) comes from a team experiment
config (`env_config`, e.g. exp25_team_t1); this file holds what is the commander's own: the frozen blue policy, the
red teams, the team sizes, the decision period, the commander reward, the model and the PPO recipe.
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


@dataclass
class CommanderConfig:
    name: str
    env_config: str = "exp25_team_t1"
    blue_policy: str = "tasks/dogfight_sf_scratch/eval_pool/targets/e25_t4_final.pt"
    blue_deterministic: bool = True
    # red teams, one drawn per episode: {name, kind: league | anchor | bots, path (league / anchor)}. "league" =
    # a team-trained policy loaded as is (it sees its teammates), "anchor" = a 1v1 policy with its team inputs zeroed.
    reds: list = field(default_factory=list)
    red_weights: list | None = None
    # team sizes, each side drawn independently: with p_small uniform in small, else uniform in large
    small: tuple = (1, 6)
    large: tuple = (7, 10)
    p_small: float = 0.8
    formation_style: str = "tactical"
    decision_steps: int = 15  # env steps per decision (15 = 1 s)
    # reward: per red lost / per blue lost (shot, crash or collision alike), optional extra blue friendly collision
    # penalty, episode end
    r_red_lost: float = 1.0
    r_blue_lost: float = -1.0
    r_blue_friendly_collision: float = 0.0
    r_win: float = 2.0
    r_loss: float = -2.0
    r_timeout: float = -1.0
    # navigation (Exp 27: Dubins + V_plan via NavDubinsFollower)
    nav_enabled: bool = False
    nav_speed_fps: tuple = (500.0, 1200.0)
    nav_alt_band_ft: tuple = (6000.0, 35000.0)
    nav_dpsi_deg: float = 120.0
    # model
    model: str = "transformer"  # transformer | deepsets | detr_nav
    d_model: int = 64
    n_layers: int = 2
    n_dec_layers: int = 3
    n_heads: int = 4
    # PPO (Sample Factory); total_decisions counts commander decisions (= Sample Factory env steps)
    lr: float = 3e-4
    rollout: int = 64
    num_vec_envs: int = 256
    batch_size: int = 4096
    n_epochs: int = 4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    ent_coef: float = 0.003
    total_decisions: int = 10_000_000
    snapshot_every: int = 500_000
    notes: str = ""

    def __post_init__(self):
        if self.model not in ("transformer", "deepsets", "detr_nav"):
            raise ValueError(f"model must be transformer, deepsets or detr_nav, got {self.model}")
        if self.model == "detr_nav":
            self.nav_enabled = True
        self.nav_speed_fps = tuple(self.nav_speed_fps)
        self.nav_alt_band_ft = tuple(self.nav_alt_band_ft)
        if not self.reds:
            raise ValueError("reds: at least one red team")
        for r in self.reds:
            if r.get("kind") not in ("league", "anchor", "bots") or (r["kind"] != "bots" and not r.get("path")):
                raise ValueError(f"red team {r}: kind league / anchor (with a path) or bots")
        if self.red_weights is not None and len(self.red_weights) != len(self.reds):
            raise ValueError("red_weights: one weight per red team")
        self.small, self.large = tuple(self.small), tuple(self.large)
        if not (1 <= self.small[0] <= self.small[1] <= 10 and 1 <= self.large[0] <= self.large[1] <= 10):
            raise ValueError("team sizes within 1-10")


def load_commander_config(name_or_path):
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    raw = yaml.safe_load(path.read_text())
    return CommanderConfig(**raw)
