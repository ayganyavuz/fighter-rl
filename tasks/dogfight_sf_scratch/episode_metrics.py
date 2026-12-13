"""Episode summary -> flat {metric_name: float}, shared by both trainers.

DogfightMetricsCallback (SB3) record_mean()s every entry; the Sample Factory env
wrapper reports the same dict as info["episode_extra_stats"]. Keeping the outcome
classification here means both stacks log identical metric names and semantics.
Dependency-free on purpose (importable from the numpy<2 Sample Factory venv).
"""

REWARD_KEYS = (
    "survival_reward", "g_limit_penalty", "action_penalty", "offensive_reward",
    "delta_energy_reward", "distance_reward", "wez_reward", "crash_penalty",
    "out_of_bounds_penalty", "victory_reward", "defeat_penalty", "opponent_crash",
    "danger_penalty", "collision_penalty", "proximity_penalty", "roll_penalty",
    "low_altitude_penalty", "time_penalty", "energy_trend_penalty", "recovery_reward", "truncation_penalty",
    "danger_worst", "danger_others", "proximity_enemy", "proximity_friend",  # Exp 29 team telemetry (team reward_breakdown)
)

METRIC_KEYS = (
    "avg_distance_ft", "avg_energy", "avg_tracking_time",
    "time_jsbsim_ms", "time_reward_ms", "time_obs_ms",
)


def flatten_episode_summary(summary):
    """Flatten one SelfPlayDogfightEnv episode_summary into named scalar metrics."""
    out = {}
    for key in METRIC_KEYS:
        out[f"metrics/{key}"] = float(summary[key])
    rw = summary["reward_sums"]
    for key in REWARD_KEYS:
        out[f"rewards/{key}"] = float(rw.get(key, 0.0))

    # Episode outcome, classified from the summed reward components the
    # same way eval_winrate.py does. These are STOCHASTIC training-policy
    # rates averaged over the logging interval -- they trend with, but
    # read lower than, the deterministic eval_winrate numbers that decide
    # experiment gates. Per-opponent splits only exist in dummy mode
    # (info["opponent_behavior"]).
    victory = rw.get("victory_reward", 0.0) > 0
    if rw.get("mutual_kill", 0.0) > 0:
        # Both sides completed their kill in the same step: a tie (opponent lock off, Exp 24.3)
        outcome = "mutual_kill"
    elif victory:
        outcome = "victory"
    elif rw.get("crash_penalty", 0.0) < 0:
        outcome = "crash"
    elif rw.get("out_of_bounds_penalty", 0.0) < 0:
        outcome = "out_of_bounds"
    elif rw.get("collision_penalty", 0.0) < 0:
        # Both aircraft down. Before 2026-10-22 this fell through to "truncation", so the timeout rate of
        # earlier runs includes their collisions (rewards/collision_penalty / -100 x weight gives that share).
        outcome = "collision"
    elif rw.get("opponent_crash", 0.0) > 0:
        # League only: the frozen opponent flew into the ground. Not
        # the learner's win and not its crash -- its own bucket so the
        # learner's true crash rate stays honest.
        outcome = "opponent_crash"
    elif rw.get("defeat_penalty", 0.0) < 0:
        # symmetric_wez league only: the frozen opponent held WEZ on
        # the learner long enough to score a kill -- the learner lost.
        outcome = "defeated"
    else:
        outcome = "truncation"
    out["winrate/overall"] = float(victory)
    for oc in ("crash", "out_of_bounds", "collision", "truncation", "opponent_crash", "defeated", "mutual_kill"):
        out[f"outcome/{oc}"] = float(outcome == oc)
    behavior = summary.get("opponent_behavior")
    if behavior:
        out[f"winrate/{behavior}"] = float(victory)
        for oc in ("crash", "out_of_bounds", "collision", "truncation"):
            out[f"outcome/{behavior}_{oc}"] = float(outcome == oc)

    # Per-scenario split by starting geometry (ic_mode="mixed" resolves
    # to one of these per episode -- see _get_initial_conditions).
    # Always present (unlike `behavior`, which is dummy-opponent only),
    # so this is the one that actually tracks DEFENSIVE/NEUTRAL/OFFENSIVE
    # progress during Stage 4 self-play training.
    ic_mode = summary.get("ic_mode")
    if ic_mode:
        out[f"winrate/ic_{ic_mode}"] = float(victory)
        for oc in ("crash", "out_of_bounds", "collision", "truncation", "opponent_crash", "defeated", "mutual_kill"):
            out[f"outcome/ic_{ic_mode}_{oc}"] = float(outcome == oc)

    # League runs: win / outcome rates by who the episode started against (bot or pool snapshot), and, when switching is
    # configured (Exp 24.4), switching vs single-opponent episodes plus the number of changes of opponent.
    start = summary.get("start_opponent")
    if start:
        out[f"winrate/start_{start}"] = float(victory)
        for oc in ("crash", "collision", "truncation", "opponent_crash", "defeated"):
            out[f"outcome/start_{start}_{oc}"] = float(outcome == oc)
    switching = summary.get("switching")
    if switching is not None:
        tag = "switch_on" if switching else "switch_off"
        out[f"winrate/{tag}"] = float(victory)
        for oc in ("crash", "collision", "truncation", "opponent_crash", "defeated"):
            out[f"outcome/{tag}_{oc}"] = float(outcome == oc)
        if switching:
            out["metrics/opp_switches"] = float(summary.get("opp_switches", 0.0))

    # Stage 5 noise runs only (the env adds these keys when a noise plan exists):
    # win / outcome rates per episode mode (clean / learner_noisy / both_noisy /
    # scripted_noisy / scripted_clean) and per opponent pool group x mode, plus the
    # noise levels the episode actually ran with.
    noise_mode = summary.get("noise_mode")
    if noise_mode:
        out[f"winrate/noise_{noise_mode}"] = float(victory)
        for oc in ("crash", "collision", "truncation", "opponent_crash", "defeated"):
            out[f"outcome/noise_{noise_mode}_{oc}"] = float(outcome == oc)
        group = summary.get("opp_group")
        if group:
            out[f"winrate/opp_{group}_{noise_mode}"] = float(victory)
        for key in ("progress", "eps", "beta", "delay", "ctrl_bias", "ctrl_noise",
                    "wind_kts", "severity"):
            value = summary.get(f"noise_{key}")
            if value is not None:
                out[f"noise/{key}"] = float(value)
    return out
