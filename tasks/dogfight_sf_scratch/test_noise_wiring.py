"""Stage 5 wiring (noise_wiring.py + the Exp 23 configs) without Sample Factory. Plain asserts:

    python -m tasks.dogfight_sf_scratch.test_noise_wiring
"""
import os
import shutil
import tempfile
from collections import Counter

import numpy as np

from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.noise_wiring import progress_path, seed_legacy_opponents, write_progress

T = "tasks/dogfight_sf_scratch/eval_pool/targets"


def _pool(tmp):
    pool = os.path.join(tmp, "run", "opponent_pool")
    os.makedirs(pool)
    shutil.copy(f"{T}/e21_s14.pt", os.path.join(pool, "snap_000000000000.pt"))
    seed_legacy_opponents(pool, [f"{T}/e22_100M.pt", f"{T}/e19_s14.pt"])
    return pool


def test_legacy_seeds_and_progress_file():
    with tempfile.TemporaryDirectory() as tmp:
        pool = _pool(tmp)
        assert sorted(os.listdir(pool)) == ["snap_000000000000.pt", "snap_legacy_e19_s14.pt", "snap_legacy_e22_100M.pt"]
        assert progress_path(pool) == os.path.join(tmp, "run", "noise_progress.txt")
        write_progress(progress_path(pool), 12_345_678)
        assert open(progress_path(pool)).read() == "12345678"


def test_exp23_configs():
    a, b = load_experiment_config("exp23_stage5_e22"), load_experiment_config("exp23_stage5_e21")
    for c in (a, b):
        assert c.noise["ramp_steps"] == 50_000_000 and c.noise["sensor_eps_max"] == 0.1 and c.reset_log_std is None
        assert c.ent_coef == 0.003 and c.total_timesteps == 100_000_000 and c.league and c.team is None
    pool = lambda c: {os.path.basename(p) for p in c.league_extra_seeds} | {os.path.basename(c.init_from_checkpoint)}
    assert pool(a) == pool(b) == {"e22_100M.pt", "e21_s14.pt", "e22_150M.pt", "e19_s14.pt"}  # the same four legacy opponents


def _env(cfg, pool):
    from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv

    return SelfPlayDogfightEnv(
        render_mode="none", info_mode="episode", reward_weights=cfg.reward_weights, league_pool_dir=pool, symmetric_wez=True,
        ic_mode=cfg.ic_mode, temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version, use_rudder=cfg.use_rudder,
        tracking_steps_to_win=cfg.tracking_steps_to_win, engagement_rules=cfg.engagement_rules, opp_lock_deg=cfg.opp_lock_deg,
        proximity_all_aspects=cfg.proximity_all_aspects, collision_risk=cfg.collision_risk,
        noise_cfg=cfg.noise, noise_progress_path=progress_path(pool),
    )


def test_env_draws_plans_from_the_ramp_position_and_runs_noisy_episodes():
    cfg = load_experiment_config("exp23_stage5_e22")
    with tempfile.TemporaryDirectory() as tmp:
        pool = _pool(tmp)
        env = _env(cfg, pool)
        # ramp position 0: every plan is clean in levels (eps / beta / delay all 0)
        write_progress(progress_path(pool), 0)
        np.random.seed(0)
        for _ in range(6):
            env.reset()
            an = env._noise_plan.agent("agent_1")
            assert an.sensor_eps == 0 and an.sensor_beta == 0 and an.delay == 0
        # after the ramp: noisy plans, both noisy modes, opponents of the legacy group
        write_progress(progress_path(pool), 80_000_000)
        np.random.seed(1)
        modes, noisy_opp_steps = Counter(), 0
        for k in range(40):
            env.reset()
            modes[env._noise_plan.mode] += 1
            assert env._noise_plan.opp_group in ("legacy", "scripted")
            if env._noise_plan.mode == "both_noisy" and not env._is_mixed_league_scripted:
                for _ in range(15):  # the opponent's sensors are noisy too: the policy opponent runs through StateSensorModel
                    env.step({"agent_1": np.zeros(4, dtype=np.float32)})
                    assert env._sensor_models["agent_2"].active
                noisy_opp_steps += 1
        assert modes["clean"] > 0 and modes["learner_noisy"] > 0 and modes["both_noisy"] > 0, modes
        assert noisy_opp_steps > 0
        env.close()


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)}/{len(tests)} passed")
