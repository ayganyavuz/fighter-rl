"""Commander experiment configs (tasks/dogfight_sf_scratch/commander/configs/<name>.yaml).

The env side (reward weights, engagement rules, collisions, team settings, start kinds) comes from a team experiment
config (`env_config`, e.g. exp25_team_t1); this file holds what is the commander's own: the frozen blue policy, the
red teams, the team sizes, the decision period, the commander reward, optional league settings, the model and the
PPO recipe.
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
VALID_MODELS = ("transformer", "deepsets", "detr_nav", "gnn")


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
    # team sizes: legacy mode draws each side independently (with p_small in `small`, else in `large`);
    # when `size_mix` is set (e.g. {"even": 0.50, "close": 0.35, "wide": 0.15}), draws balanced tactical sizes.
    small: tuple = (1, 6)
    large: tuple = (7, 10)
    p_small: float = 0.8
    size_mix: dict | None = None
    formation_style: str = "tactical"  # "commander": starts.py
    decision_steps: int = 15  # env steps per decision (15 = 1 s)
    # reward: per red lost / per blue lost (shot, crash or collision alike), optional extra blue friendly collision
    # penalty, episode end
    r_red_lost: float = 1.0
    r_blue_lost: float = -1.0
    r_blue_friendly_collision: float = 0.0
    r_win: float = 2.0
    r_loss: float = -2.0
    r_timeout: float = -1.0
    team_time_penalty: bool = False
    r_formation: float = 0.0  # weight of the in-flight formation score change (formation.py)
    # navigation (Dubins + V_plan via NavDubinsFollower); supported identically by transformer, detr_nav and gnn
    nav_enabled: bool = False
    nav_speed_fps: tuple = (500.0, 1200.0)
    nav_alt_band_ft: tuple = (6000.0, 35000.0)
    nav_dpsi_deg: float = 120.0
    nav_init_log_std: float = 0.0
    # commander league (Exp 31): when set, red aircraft are commanded by a mixture of frozen past commander snapshots
    # and classical baseline commanders (hungarian, rule_nearest, rule_mixed) instead of only the env's default rule.
    # Keys: selfplay, hungarian, nearest, rule (weights), latest_share (fraction of selfplay drawn from latest 3 snaps),
    # red_deterministic (bool), symmetric_red_lag (bool, apply Blue's alpha=0.25 actuator filter to Red too).
    league: dict | None = None
    # model
    stacked: bool = False
    model: str = "transformer"  # transformer | deepsets | detr_nav | gnn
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
    milestones: tuple = ()  # decisions whose first snapshot also keeps the full checkpoint (optimizer state)
    best_weights: dict | None = None  # best_training.pt by training win rate, e.g. {hungarian: 0.5, nearest: 0.3, rule: 0.2}
    notes: str = ""

    def __post_init__(self):
        if self.stacked and (self.model != "detr_nav" or self.decision_steps != 15):
            raise ValueError("stacked requires detr_nav at 1 Hz")
        if self.model not in VALID_MODELS:
            raise ValueError(f"model must be one of {VALID_MODELS}, got {self.model}")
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
        if self.size_mix is not None:
            unknown = set(self.size_mix) - {"even", "close", "wide"}
            if unknown or sum(self.size_mix.values()) <= 0:
                raise ValueError(f"size_mix must use keys in {{even, close, wide}} with positive sum, got {self.size_mix}")
        if self.league is not None:
            valid_lk = {"selfplay", "hungarian", "nearest", "rule", "latest_share", "red_deterministic", "symmetric_red_lag"}
            unknown = set(self.league) - valid_lk
            if unknown:
                raise ValueError(f"unknown league keys {unknown}")


def load_commander_config(name_or_path):
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    raw = yaml.safe_load(path.read_text())
    return CommanderConfig(**raw)
