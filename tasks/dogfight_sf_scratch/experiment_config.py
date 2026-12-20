from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml

from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.noise_config import NoiseConfig, noise_presets

CONFIG_DIR = Path(__file__).parent / "configs"

# pfsp_gate.DEFAULTS (test_pfsp_gate checks they agree), here so that loading a config does not import the gate
PFSP_DEFAULTS = dict(mix_bot=0.5, bot_base=0.7, bot_floor=0.02, bot_episodes=100, power=2.0, floor=0.02, episodes=60,
                     smoothing=0.5, prior=0.5, max_share=0.25, anchor_min_share=None)
PFSP_KEYS = tuple(PFSP_DEFAULTS) + ("workers",)
# Exp 29 team PFSP (team_pfsp_gate.py): the shared keys of the 1v1 gate plus how strength and difficulty are measured
TEAM_PFSP_DEFAULTS = dict(mix_bot=0.5, bot_floor=0.02, power=2.0, floor=0.02, episodes=80, smoothing=0.5, prior=0.5,
                          max_share=0.25, strength_episodes=8, strength_scenarios=["2v2", "3v3", "1v2", "2v3"],
                          scenarios=["2v2", "3v3", "1v2", "2v3"], strength_anchors=[], base_policy=None)
TEAM_PFSP_KEYS = tuple(TEAM_PFSP_DEFAULTS) + ("workers",)
# Exp 29 team rollback (team_rollback_policy.py / team_rollback_runner.py, TEAM_CHANGES_EXP28.md section 9)
TEAM_ROLLBACK_DEFAULTS = dict(slices=5, max_rollbacks=3, deltas=[0.0, 0.2, 0.4], top_k=3, max_v1_drop=5.0,
                              log_std_cap=-0.6, t0_policy=None, c1=None, c2=None,
                              t0_zero=True,  # false: t0_policy is team-trained, evaluated as it is (Exp 33)
                              # Exp 33 (team_rollback_policy.py): also evaluate at this fixed noise level and judge the means
                              noise_preset=None, noisy_drop=None, clean_drop=None, forced_every_slice=False,
                              team_drop=0.0)
ANCHOR_KL_KEYS = ("policy", "coeff")
# Sliced rollback training (rollback_policy.py / rollback_runner.py, Exp 24.8, ROLLBACK_DESIGN.md); the rules are
# rollback_policy.RollbackParams, the rest is the controller's: max_total_steps (env steps of all attempts together),
# eval_episodes (per opponent x start set), eval_config (the evaluation rules, as Eval X3), log_std_cap
ROLLBACK_DEFAULTS = dict(threshold=5.0, consecutive=2, max_rollbacks=3, deltas=[0.0, 0.2, 0.4], top_k=3,
                         max_total_steps=300_000_000, eval_episodes=100, eval_config="exp24_3_stage1_4_stage4",
                         log_std_cap=-0.6, holdouts={}, defensive_weight=1.5)  # Exp 24.8.3: held-out RL opponents {label: path}, weight of the defensive-start groups

ACTIVATIONS = {
    "tanh": torch.nn.Tanh,
    "relu": torch.nn.ReLU,
}


@dataclass
class DogfightExperimentConfig:
    """Everything that varies between dogfight training experiments. One YAML
    file under tasks/dogfight_sf_scratch/configs/ per experiment; the file IS the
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
    num_vec_envs: int = 64
    clip_reward: float = 10.0
    device: str = "auto"  # SB3 PPO device: "auto" (CUDA if available), "cpu", "cuda"
    # One of SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS, or "mixed" to sample a
    # behavior uniformly at each episode reset.
    opponent_behavior: str = "straight"
    # The bots "mixed", league-scripted episodes and early_exit.bots "all" use: None = the six SCRIPTED_BEHAVIORS;
    # Exp 24 adds SelfPlayDogfightEnv.PURSUIT_BEHAVIORS (pure_pursuit, lead_pursuit).
    scripted_behaviors: list[str] | None = None
    # Bots score kills with our rule (their kill counter runs in every bot episode, as symmetric_wez in league mode);
    # False = bots never win (Exp 23 and earlier). Also applied to the bot cells of eval_matchups / the early exit.
    bot_wez: bool = False
    # Draw probabilities of scripted_behaviors (same order, normalised); None = uniform. Exp 24.1: 1/3 lead_pursuit,
    # 1/3 pure_pursuit, 1/3 over the six old bots.
    scripted_weights: list[float] | None = None
    # League mode: share of the episodes played against a bot instead of a pool snapshot. None = the env default
    # (0.05, or the noise config's); Exp 24.1 uses 0.15.
    scripted_prob: float | None = None
    # "random" | "neutral" | "offensive" | "defensive" | "mixed" -- which
    # _get_initial_conditions geometry each episode starts from. "mixed" (Exp
    # 11.9+) samples per-reset using SelfPlayDogfightEnv.IC_MIXED_WEIGHTS.
    ic_mode: str = "random"
    # ic_mode "mixed" only (1v1): the shares of (random, offensive, neutral, defensive) starts, adding up to 1. None = the env's
    # IC_MIXED_WEIGHTS (0.55, 0.10, 0.15, 0.20). Exp 24.6 raises the defensive share to 0.40.
    ic_mixed_weights: list[float] | None = None
    # Exp 24.9: randomised neutral / offensive / defensive starts (SelfPlayDogfightEnv.IC_GEOMETRY_KEYS: dist_ft [lo, hi],
    # neutral_dist_ft [lo, hi], heading_deg, position_angle_deg), in training and in every evaluation that uses this config.
    # None = the fixed geometry of all earlier experiments. 1v1 only.
    ic_geometry: dict | None = None
    # Policy file to warm-start from: a DogfightPolicyNet .pt (a previous stage's
    # final_policy.pt or a snapshot) or an SB3 .zip. Weights only -- optimizer state is
    # never carried over; PPO hyperparameters always come from this config. Its obs
    # layout must match this env's (see observation.py). Empty = cold start.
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
    # Observation lags (frames of the own and target blocks); None = observation.DEFAULT_LAGS
    # (100, 50, 2, 1, 0). The env composes the stack itself, see observation.py.
    temporal_stack_lags: list[int] | None = None
    # "v2" (294-dim, default) or "v1" (the original 28-dim x 4 stacked frames, observation A/B).
    obs_version: str = "v2"
    # Rudder as a 4th action channel (aileron, elevator, throttle, rudder). False = the original
    # 3-dim action (Exp 16 and earlier runs).
    use_rudder: bool = True
    # Raw-action overshoot penalty coefficient (env_wrapper.DogfightSFEnv, Exp 17): reward -=
    # c * sum over aileron / elevator / rudder of max(0, |raw action| - 1)^2. 0 = off.
    action_bound_penalty: float = 0.0
    # Consecutive WEZ steps that count as a kill (and as a defeat under symmetric_wez); 16 = the
    # original `tracking_time > 15` rule, Exp 18 uses 32 (~2.1 s at 15 Hz).
    tracking_steps_to_win: int = 16
    # "v1" = the original WEZ geometry / rewards, "v2" = Exp 19 (nose-based ATA, 500-3000 ft kill cone
    # of 3 deg, graded WEZ reward / danger penalty, see dogfight.SelfPlayDogfightEnv).
    engagement_rules: str = "v1"
    # engagement_rules v2 only: opponent ATA (deg) below which a kill does not count and the WEZ reward
    # ramp starts (ramp width 10 deg). None = the env default 10 (Exp 19); Exp 20 uses 45.
    opp_lock_deg: float | None = None
    # engagement_rules v2 only: "steps" = +1 per step in the kill cone (-1 outside), "area" (Exp 24.3) = + the target's
    # presented area along the line of sight / kill_area_ref_m2 (None = the planform seen from above, 50.7 m^2), WEZ
    # reward and danger penalty scaled by the same fractions (dogfight.SelfPlayDogfightEnv, presented_area.py).
    kill_rule: str = "steps"
    kill_area_ref_m2: float | None = None
    # proximity_penalty's 200-500 ft term (up to -10 per step) in every aspect, also when we are behind the
    # opponent (Exp 20); False = only while the opponent's ATA < 90 deg (Exp 19 and earlier).
    proximity_all_aspects: bool = False
    # Early-warning part of proximity_penalty: "ttc" = mutual head-on time-to-collision (both noses < 30
    # deg, onset 3 s; Exp 20 and earlier), "cpa" = closest point of approach in any geometry (Exp 21).
    collision_risk: str = "ttc"
    # Collision radius (ft), tested on the closest approach within each step. None = the original rule, < 200 ft at
    # the step end (Exp 23 and earlier); Exp 24 uses 50.
    collision_radius_ft: float | None = None
    # Collision radius of every evaluation (eval_matchups: the early-exit gates and the final bot evaluation;
    # eval_han; watch.py) when it differs from training's. None = collision_radius_ft. Exp 24.2: trains at 200 ft,
    # evaluates at 50 ft (a safety margin learnt in training).
    eval_collision_radius_ft: float | None = None
    # proximity_penalty distances: the band runs from 0 at proximity_outer_ft to full at proximity_inner_ft, the CPA
    # warning from 0 at a cpa_zero_ft miss to full at cpa_full_ft. None = the env defaults 200 / 500 / 200 / 800 ft
    # (made for the 200 ft collision); Exp 24 shifts them by -150 ft to 50 / 350 / 50 / 650 for its 50 ft radius.
    proximity_inner_ft: float | None = None
    proximity_outer_ft: float | None = None
    cpa_full_ft: float | None = None
    cpa_zero_ft: float | None = None
    # Early exit (bot_eval.EarlyExitObserver): every `every_steps` env steps the newest policy
    # snapshot is played deterministically against the scripted `bots` (list of names, or "all"),
    # `episodes` per (bot, initial-condition) cell; once the win rate is >= `min_win_rate`
    # (default 1.0) in `consecutive` evaluations in a row the stage stops and exports its final
    # policy. Keys: bots, every_steps, episodes, consecutive, min_win_rate. None = train to
    # total_timesteps. every_steps should be a multiple of league_snapshot_freq (the snapshots
    # are what gets evaluated).
    early_exit: dict | None = None
    # Stage 5 (STAGE5_DESIGN.md): sensor / control noise, wind and turbulence with a
    # ramp over the first `ramp_steps` env steps. A dict of NoiseConfig fields (any
    # omitted field takes the design default; `{}` = all defaults); None = no noise
    # (training identical to before). Needs league or dummy_opponent.
    noise: dict | None = None
    # Extra warm-start checkpoint files copied into the league pool at
    # step 0 as clean-trained "legacy" opponents (snap_legacy_<name>.zip), next to the
    # init_from_checkpoint snapshot. Their obs layout must match the learner's.
    league_extra_seeds: list[str] = field(default_factory=list)
    # Pool gate (pool_gate.py, Exp 23.1): a league snapshot joins the opponent pool only if it wins >= `min_win` of its
    # games against the Han decision tree (clean env, training rules); the league_extra_seeds get the same test before
    # training (with seed_min_win, default min_win: the seeds are there for variety, so their bar can be lower).
    # Keys: min_win [0-1] (0 = nobody is rejected; with `weighting` the score then only sets the sampling weight), seed_min_win, workers (processes of the background evaluation, default --eval-procs),
    # ic_episodes (start sets and episodes per Han variant, default pool_gate.IC_EPISODES), weighting ({base, floor}: the
    # opponents in the pool are then drawn with weight max(win - base, floor) instead of uniformly, pool_weights.py).
    # None = every snapshot joins.
    pool_gate: dict | None = None
    # PFSP league (pfsp_gate.py, Exp 24.4, SELFPLAY_DESIGN.md): the pool is drawn with 0.5 * P_bot (a member's own win rate
    # against the pursuit bots and the six old bots, measured once when it joins) + 0.5 * P_PFSP (how hard it is for the
    # learner now: the newest snapshot plays every member each league_snapshot_freq steps). Nobody is rejected. Keys (all
    # optional, defaults in pfsp_gate.DEFAULTS): mix_bot, bot_base, bot_floor, bot_episodes, power, floor, episodes, smoothing,
    # prior, max_share, anchor_min_share (Exp 24.7: the learner's start policy is a fixed anchor with max(this, 1 / n) of the
    # pool draws, outside the PFSP weights and the cap; None = no anchor), workers (processes of the background evaluation,
    # default --eval-procs). Excludes pool_gate.
    pfsp: dict | None = None
    # Switching (dogfight.py, Exp 24.4): with probability `prob` an episode is a switching episode, its opponent changes at
    # random times (segments of bot_s seconds [lo, hi] for the six old scripted bots, other_s for the pursuit bots and the pool
    # snapshots); every new opponent is a fresh draw from the usual distribution (scripted_prob, the pool weights). Needs
    # league and no noise. None = one opponent per episode.
    switching: dict | None = None
    # Exp 24.8: train in league_snapshot_freq slices, evaluate after each one and roll back when the scores drift (keys and
    # defaults: ROLLBACK_DEFAULTS). Needs pfsp. Run with rollback_runner.py, not train.py. None = off.
    rollback: dict | None = None
    # Exp 29: the team curriculum's sliced training with rollbacks (keys and defaults: TEAM_ROLLBACK_DEFAULTS; c1 = the team
    # evaluation, c2 = the 1v1 one). Needs team and pfsp. Run with team_rollback_runner.py. None = off.
    team_rollback: dict | None = None
    # Team training (Exp 22, TEAM_TRAINING_DESIGN.md): N blue learners (shared policy, Sample Factory
    # multi-agent, team_env_wrapper.TeamDogfightSFEnv) against M red aircraft flown by the league.
    # Keys: scenarios ({"2v1": weight, ...}, drawn per episode) plus TeamDogfightEnv arguments
    # (red_anchor_paths, red_mix, team_kill_share, team_death_share, team_win_bonus,
    # episode_time_s, retarget_s, target_mix). None = 1v1 (DogfightSFEnv). Needs league and v2 rules.
    team: dict | None = None
    # Exp 33 (anchor_kl.py): keeps a fine-tuning run near a frozen policy: the loss gets coeff * KL(policy || learner) on the
    # learner's own observations. Keys: policy (path), coeff (> 0). None = off.
    anchor_kl: dict | None = None
    notes: str = ""

    def eval_radius_ft(self):
        """The collision radius evaluations use (eval_collision_radius_ft, else the training one)."""
        return self.collision_radius_ft if self.eval_collision_radius_ft is None else self.eval_collision_radius_ft

    def __post_init__(self):
        expected = set(SelfPlayDogfightEnv.DEFAULT_REWARD_WEIGHTS)
        # Components added after the configs were written default to weight 0 when a config omits them
        # (truncation_penalty, Exp 24.1), so every earlier config keeps its exact reward.
        for key in SelfPlayDogfightEnv.OPTIONAL_REWARD_WEIGHTS:
            self.reward_weights.setdefault(key, 0.0)
        actual = set(self.reward_weights)
        if actual != expected:
            raise ValueError(
                f"reward_weights keys don't match DEFAULT_REWARD_WEIGHTS: "
                f"missing={expected - actual}, extra={actual - expected}"
            )
        training_bots = SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS + SelfPlayDogfightEnv.PURSUIT_BEHAVIORS
        valid_behaviors = training_bots + ("mixed",)
        if self.opponent_behavior not in valid_behaviors:
            raise ValueError(
                f"opponent_behavior '{self.opponent_behavior}' not in {valid_behaviors}"
            )
        valid_ic_modes = ("random", "neutral", "offensive", "defensive", "mixed")
        if self.ic_mode not in valid_ic_modes:
            raise ValueError(f"ic_mode '{self.ic_mode}' not in {valid_ic_modes}")
        if self.ic_mixed_weights is not None:
            w = self.ic_mixed_weights
            if self.ic_mode != "mixed" or self.team is not None:
                raise ValueError("ic_mixed_weights needs ic_mode mixed and no team")
            if len(w) != len(SelfPlayDogfightEnv.IC_MIXED_MODES) or min(w) < 0 or abs(sum(w) - 1.0) > 1e-6:
                raise ValueError("ic_mixed_weights: 4 non-negative shares (random, offensive, neutral, defensive) adding up to 1")
        if self.ic_geometry is not None:
            g = self.ic_geometry
            if self.team is not None or set(g) != set(SelfPlayDogfightEnv.IC_GEOMETRY_KEYS):
                raise ValueError(f"ic_geometry: keys {SelfPlayDogfightEnv.IC_GEOMETRY_KEYS}, no team")
            for key in ("dist_ft", "neutral_dist_ft"):
                if len(g[key]) != 2 or not 1000.0 <= g[key][0] <= g[key][1]:
                    raise ValueError(f"ic_geometry.{key} must be [lo, hi] feet with 1000 <= lo <= hi")
            if not 0.0 <= g["heading_deg"] <= 180.0 or not 0.0 <= g["position_angle_deg"] <= 90.0:
                raise ValueError("ic_geometry: heading_deg in [0, 180], position_angle_deg in [0, 90]")
        if self.init_from_checkpoint and not Path(self.init_from_checkpoint).exists():
            raise FileNotFoundError(f"init_from_checkpoint '{self.init_from_checkpoint}' does not exist")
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
            for path in self.league_extra_seeds:
                if not Path(path).exists():
                    raise FileNotFoundError(f"league_extra_seeds '{path}' does not exist")
        if self.scripted_behaviors is not None and (
                not self.scripted_behaviors or not set(self.scripted_behaviors) <= set(training_bots)):
            raise ValueError(f"scripted_behaviors must be a non-empty list of {training_bots}, got {self.scripted_behaviors!r}")
        if self.scripted_weights is not None:
            n_bots = len(self.scripted_behaviors or SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS)
            if len(self.scripted_weights) != n_bots or min(self.scripted_weights) < 0 or sum(self.scripted_weights) <= 0:
                raise ValueError(f"scripted_weights must be {n_bots} non-negative weights with a positive sum")
        if self.scripted_prob is not None and not 0.0 <= self.scripted_prob <= 1.0:
            raise ValueError("scripted_prob must be in [0, 1]")
        if self.obs_version not in ("v1", "v2", "v3"):
            raise ValueError(f"obs_version '{self.obs_version}' not in ('v1', 'v2', 'v3')")
        if self.collision_risk not in ("ttc", "cpa"):
            raise ValueError(f"collision_risk '{self.collision_risk}' not in ('ttc', 'cpa')")
        if self.engagement_rules not in ("v1", "v2"):
            raise ValueError(f"engagement_rules '{self.engagement_rules}' not in ('v1', 'v2')")
        if self.early_exit is not None:
            unknown = set(self.early_exit) - {"bots", "every_steps", "episodes", "consecutive", "min_win_rate", "min_bot_win_rate"}
            if unknown:
                raise ValueError(f"early_exit: unknown keys {sorted(unknown)}")
            bots = self.early_exit.get("bots")
            valid = training_bots
            if bots != "all" and not (isinstance(bots, list) and bots and set(bots) <= set(valid)):
                raise ValueError(f"early_exit.bots must be 'all' or a non-empty list of {valid}, got {bots!r}")
            if self.early_exit.get("every_steps", 0) % self.league_snapshot_freq:
                raise ValueError("early_exit.every_steps must be a multiple of league_snapshot_freq")
        if self.pool_gate is not None:
            unknown = set(self.pool_gate) - {"min_win", "seed_min_win", "workers", "ic_episodes", "weighting"}
            if unknown:
                raise ValueError(f"pool_gate: unknown keys {sorted(unknown)}")
            if not self.league:
                raise ValueError("pool_gate needs league mode")
            if self.team is not None:
                raise ValueError("pool_gate is for 1v1 runs (no team)")
            wt = self.pool_gate.get("weighting")
            if wt is not None:
                if set(wt) - {"base", "floor"} or not 0.0 <= wt.get("base", 0.5) < 1.0 or wt.get("floor", 0.02) <= 0.0:
                    raise ValueError("pool_gate.weighting: keys base (0 <= base < 1) and floor (> 0)")
            for key in ("min_win", "seed_min_win"):
                if key in self.pool_gate or key == "min_win":
                    if not 0.0 <= float(self.pool_gate.get(key, -1)) <= 1.0:
                        raise ValueError(f"pool_gate.{key} must be in [0, 1]")
        if self.pfsp is not None:
            team_pfsp = self.team is not None
            unknown = set(self.pfsp) - set(TEAM_PFSP_KEYS if team_pfsp else PFSP_KEYS)
            if unknown:
                raise ValueError(f"pfsp: unknown keys {sorted(unknown)}")
            if not self.league or self.pool_gate is not None:
                raise ValueError("pfsp needs league mode and no pool_gate")
            p = {**PFSP_DEFAULTS, **(TEAM_PFSP_DEFAULTS if team_pfsp else {}), **self.pfsp}
            if team_pfsp:
                if not p["strength_anchors"] or not p["base_policy"]:
                    raise ValueError("team pfsp: strength_anchors and base_policy are needed")
                for path in list(p["strength_anchors"]) + [p["base_policy"]]:
                    if not Path(path).exists():
                        raise FileNotFoundError(f"team pfsp: '{path}' does not exist")
                if min(p["strength_episodes"], p["episodes"]) < 1 or not p["scenarios"] or not p["strength_scenarios"]:
                    raise ValueError("team pfsp: strength_episodes, episodes >= 1 and scenario lists not empty")
            if not (0.0 <= p["mix_bot"] <= 1.0 and 0.0 <= p["bot_base"] < 1.0 and 0.0 <= p["prior"] <= 1.0
                    and 0.0 < p["smoothing"] <= 1.0 and 0.0 < p["max_share"] <= 1.0):
                raise ValueError("pfsp: mix_bot, prior in [0, 1], bot_base in [0, 1), smoothing, max_share in (0, 1]")
            if min(p["bot_floor"], p["floor"], p["power"]) <= 0.0 or min(p["bot_episodes"], p["episodes"]) < 1:
                raise ValueError("pfsp: bot_floor, floor, power > 0 and bot_episodes, episodes >= 1")
            if p["anchor_min_share"] is not None and not 0.0 < float(p["anchor_min_share"]) < 1.0:
                raise ValueError("pfsp: anchor_min_share must be in (0, 1) or None")
        if self.switching is not None:
            unknown = set(self.switching) - {"prob", "bot_s", "other_s"}
            if unknown:
                raise ValueError(f"switching: unknown keys {sorted(unknown)}")
            if not self.league or self.noise is not None or self.team is not None:
                raise ValueError("switching needs league mode, no noise and no team")
            if not 0.0 < float(self.switching.get("prob", -1.0)) <= 1.0:
                raise ValueError("switching.prob must be in (0, 1]")
            for key in ("bot_s", "other_s"):
                lo_hi = self.switching.get(key, (5.0, 20.0) if key == "bot_s" else (30.0, 80.0))
                if len(lo_hi) != 2 or not 0.0 < lo_hi[0] <= lo_hi[1]:
                    raise ValueError(f"switching.{key} must be [lo, hi] seconds with 0 < lo <= hi")
        if self.rollback is not None:
            unknown = set(self.rollback) - set(ROLLBACK_DEFAULTS)
            if unknown:
                raise ValueError(f"rollback: unknown keys {sorted(unknown)}")
            if self.pfsp is None:
                raise ValueError("rollback needs the pfsp league (its members are restored with the pool)")
            r = {**ROLLBACK_DEFAULTS, **self.rollback}
            from tasks.dogfight_sf_scratch.rollback_policy import RollbackParams  # the rules validate themselves
            RollbackParams(threshold=r["threshold"], consecutive=r["consecutive"], max_rollbacks=r["max_rollbacks"],
                           deltas=r["deltas"], top_k=r["top_k"])
            if r["max_total_steps"] < self.total_timesteps or r["eval_episodes"] < 1 or r["log_std_cap"] >= 0:
                raise ValueError("rollback: max_total_steps >= total_timesteps, eval_episodes >= 1, log_std_cap < 0")
            if not isinstance(r["holdouts"], dict) or any(not isinstance(k, str) or ":" in k or not isinstance(v, str)
                                                          for k, v in r["holdouts"].items()):
                raise ValueError("rollback.holdouts must map labels (without ':') to policy paths")
            if r["defensive_weight"] <= 0:
                raise ValueError("rollback.defensive_weight must be > 0")
        if self.team is not None:
            allowed = {"scenarios", "red_anchor_paths", "red_mix", "team_kill_share", "team_death_share",
                       "team_win_bonus", "episode_time_s", "retarget_s", "target_mix",
                       "time_penalty_ratio", "ic_mix", "ic_noise", "energy_advantage",  # the last four: Exp 25
                       "zero_team_inputs",  # warm start: see team_zeroes_inputs
                       "red_team_anchor_paths", "red_single_anchor_paths", "red_history",  # Exp 28 red teams
                       "shared_damage", "offtarget_wez", "danger_others", "proximity_others",  # Exp 28 rules / rewards
                       "outnumbered_time_free", "outnumbered_kill_slope", "outnumbered_kill_max",  # Exp 29 rewards
                       "outnumbering_loss_scale", "reward_breakdown", "switch_prob", "switch_bot_s", "switch_other_s",
                       "pool_history"}  # Exp 29: switching and the earlier stages copied into the pool
            unknown = set(self.team) - allowed
            if unknown:
                raise ValueError(f"team: unknown keys {sorted(unknown)}")
            if "zero_team_inputs" in self.team and not isinstance(self.team["zero_team_inputs"], bool):
                raise ValueError("team.zero_team_inputs must be true or false")
            if not isinstance(self.team.get("shared_damage", False), bool):
                raise ValueError("team.shared_damage must be true or false")
            for key in ("offtarget_wez", "danger_others", "proximity_others"):
                if not 0.0 <= self.team.get(key, 0.0) <= 1.0:
                    raise ValueError(f"team.{key} must be in 0..1")
            if not self.team.get("scenarios"):
                raise ValueError("team.scenarios must name at least one scenario")
            for key in ("outnumbered_time_free", "outnumbering_loss_scale", "reward_breakdown"):
                if not isinstance(self.team.get(key, False), bool):
                    raise ValueError(f"team.{key} must be true or false")
            if self.team.get("pool_history") and (self.pfsp is None or self.team.get("red_history")):
                raise ValueError("team.pool_history needs the pfsp league and no red_history")
            if not self.league or self.engagement_rules != "v2":
                raise ValueError("team needs league and engagement_rules v2")
            for key in ("red_anchor_paths", "red_team_anchor_paths", "red_single_anchor_paths"):
                for path in self.team.get(key, []):
                    if not Path(path).exists():
                        raise FileNotFoundError(f"team.{key} '{path}' does not exist")
            # red_history is checked by the env: the earlier stages' pools only exist where the curriculum is trained
        if self.team_rollback is not None:
            unknown = set(self.team_rollback) - set(TEAM_ROLLBACK_DEFAULTS)
            if unknown:
                raise ValueError(f"team_rollback: unknown keys {sorted(unknown)}")
            if self.team is None or self.pfsp is None:
                raise ValueError("team_rollback needs team and the pfsp league")
            r = {**TEAM_ROLLBACK_DEFAULTS, **self.team_rollback}
            if r["slices"] < 1 or r["max_rollbacks"] < 1 or len(r["deltas"]) < r["max_rollbacks"] or r["top_k"] < 1 \
                    or r["max_v1_drop"] < 0 or r["team_drop"] < 0 or r["log_std_cap"] >= 0:
                raise ValueError("team_rollback: slices, max_rollbacks, top_k >= 1, deltas per rollback, max_v1_drop, team_drop >= 0, "
                                 "log_std_cap < 0")
            if not isinstance(r["t0_zero"], bool) or not isinstance(r["forced_every_slice"], bool):
                raise ValueError("team_rollback: t0_zero and forced_every_slice must be true or false")
            if r["noise_preset"] is None:
                if r["noisy_drop"] is not None or r["clean_drop"] is not None:
                    raise ValueError("team_rollback: noisy_drop / clean_drop need noise_preset")
            elif noise_presets().get(r["noise_preset"]) is None:
                raise ValueError(f"team_rollback.noise_preset '{r['noise_preset']}' is not a noise level of noise_presets()")
            if any(r[k] is not None and r[k] < 0 for k in ("noisy_drop", "clean_drop")):
                raise ValueError("team_rollback: noisy_drop and clean_drop >= 0")
            if not r["t0_policy"] or not isinstance(r["c1"], dict) or not isinstance(r["c2"], dict):
                raise ValueError("team_rollback: t0_policy, c1 and c2 are needed")
            if set(r["c1"]) - {"reds", "scenarios", "episodes", "outnumbering_loss"} or not r["c1"].get("reds") \
                    or not r["c1"].get("scenarios"):
                raise ValueError("team_rollback.c1: keys reds ({label: path[:team]}), scenarios, episodes, outnumbering_loss")
            if set(r["c2"]) - {"eval_config", "start", "holdouts", "episodes", "defensive_weight"} \
                    or not r["c2"].get("start") or not r["c2"].get("eval_config"):
                raise ValueError("team_rollback.c2: keys eval_config, start, holdouts, episodes, defensive_weight")
            paths = [r["t0_policy"], r["c2"]["start"], *r["c2"].get("holdouts", {}).values(),
                     *(v.split(":")[0] for v in r["c1"]["reds"].values() if not v.startswith("bots="))]
            for path in paths:
                if not Path(path).exists():
                    raise FileNotFoundError(f"team_rollback: '{path}' does not exist")
        if self.anchor_kl is not None:
            if set(self.anchor_kl) != set(ANCHOR_KL_KEYS) or not float(self.anchor_kl["coeff"]) > 0.0:
                raise ValueError(f"anchor_kl: keys {ANCHOR_KL_KEYS}, coeff > 0")
            if not Path(self.anchor_kl["policy"]).exists():
                raise FileNotFoundError(f"anchor_kl.policy '{self.anchor_kl['policy']}' does not exist")
        if self.reset_log_std is not None:
            if not self.init_from_checkpoint:
                raise ValueError(
                    "reset_log_std requires init_from_checkpoint (it re-inflates a "
                    "loaded policy's std; a cold start already initialises std=1.0)"
                )
            if self.reset_log_std <= 0:
                raise ValueError("reset_log_std must be > 0 (it is a standard deviation)")


def team_zeroes_inputs(team: dict) -> bool:
    """Whether a team run zeroes the first-layer weights of the extra enemy / friend inputs of its warm start (the
    learner and the league seed). True only for a 1v1-trained init_from_checkpoint, which never saw these inputs;
    False for a team-trained one, whose learnt weights would be wiped. The weights do not tell the two apart (those of
    a 1v1 policy are at their random init, not zero), so there is no default."""
    if "zero_team_inputs" not in team:
        raise ValueError("team.zero_team_inputs is missing: true if init_from_checkpoint is a 1v1 policy, "
                         "false if it is team-trained")
    return team["zero_team_inputs"]


def load_experiment_config(name_or_path: str, eval_only: bool = False) -> DogfightExperimentConfig:
    """Resolve an experiment name (looked up in tasks/dogfight_sf_scratch/configs/<name>.yaml)
    or an explicit path to a YAML file, and return the parsed config.

    eval_only: the caller only needs the env settings (reward weights, gates, lags), not a
    runnable training config -- drop the warm-start / league fields so a stage config can be
    used for evaluation before its predecessor stage has produced its final_policy.pt. The
    noise block goes too: it needs league mode, and evaluation sets noise explicitly
    (noise_override), never from the training ramp."""
    path = Path(name_or_path)
    if not path.exists():
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No experiment config found for '{name_or_path}' ({path})")

    raw = yaml.safe_load(path.read_text())
    raw["activation_fn"] = ACTIVATIONS[raw["activation_fn"]]
    if eval_only:
        for key in ("init_from_checkpoint", "league", "symmetric_wez", "reset_log_std", "league_extra_seeds", "team",
                    "noise", "pool_gate", "pfsp", "switching", "rollback", "team_rollback", "anchor_kl"):
            raw.pop(key, None)
    return DogfightExperimentConfig(**raw)


def config_to_dict(cfg: DogfightExperimentConfig) -> dict:
    """JSON-safe representation for persistence (activation_fn as its yaml string,
    not the resolved class)."""
    inv_activations = {v: k for k, v in ACTIVATIONS.items()}
    d = dict(cfg.__dict__)
    d["activation_fn"] = inv_activations[cfg.activation_fn]
    return d
