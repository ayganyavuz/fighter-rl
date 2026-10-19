"""Exp 23 evaluation protocol: the noise grid, paired starts, the opponent lock off with its same-step tie, the
snapshot (180 s) record of a 300 s episode. Plain asserts:

    python -m tasks.dogfight_sf_scratch.test_eval_protocol
"""
import numpy as np

from tasks.dogfight_sf_scratch.eval_han import episode_seed, make_env, run_cell
from tasks.dogfight_sf_scratch.eval_matchups import classify
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.noise_config import noise_presets

CONFIG = "exp21_stage1_4_stage4"
TARGET = "tasks/dogfight_sf_scratch/eval_pool/targets/e22_100M.pt"


def test_eval_noise_presets():
    p = noise_presets()
    for name, k in (("eval_half", 0.5), ("eval_train", 1.0), ("eval_x2", 2.0)):
        a = p[name]["agent_1"]
        assert a["sensor_eps"] == a["sensor_beta"] == 0.1 * k
        assert a["ctrl_bias"] == a["ctrl_noise"] == 0.05 * k
        assert p[name]["wind_sigma_kts"] == 10.0 * k
    assert [p[n]["agent_1"]["delay"] for n in ("eval_half", "eval_train", "eval_x2")] == [1, 2, 4]
    assert [p[n]["severity"] for n in ("eval_half", "eval_train", "eval_x2")] == [2, 4, 6]  # 6: the top of the scale
    assert all("agent_2" not in p[n] for n in ("eval_half", "eval_train", "eval_x2"))  # the opponent has no sensors


def _starts(env):
    f1, f2 = env.fdms["agent_1"], env.fdms["agent_2"]
    keys = ("position/lat-gc-deg", "position/long-gc-deg", "position/h-sl-ft", "attitude/psi-deg")
    return [round(f[k], 6) for f in (f1, f2) for k in keys]


def test_starts_are_paired_across_noise_levels():
    """The noise plan is drawn before the start conditions, so its wind draw must not touch the global RNG."""
    cfg = load_experiment_config(CONFIG, eval_only=True)
    for variant in ("han_111",):
        for ic in ("random", "neutral"):
            ref = None
            for level in (None, "eval_half", "eval_train", "eval_x2"):
                override = None if level is None else dict(noise_presets()[level])
                env = make_env(cfg, variant, "v2", 50.0, noise_override=override, opp_lock_deg=0.0, episode_time_s=300.0)
                env.ic_mode = ic
                seen = []
                for ep in range(3):
                    seed = episode_seed(1234, ep)
                    np.random.seed(seed)
                    if override is not None:
                        override["seed"] = seed
                    env.reset()
                    seen.append(_starts(env))
                env.close()
                ref = seen if ref is None else ref
                assert seen == ref, (ic, level)


def _forced_mutual_step(lock_deg):
    """One step with both hold counters at the threshold (our zone test forced by the counters, the bot's by a patched
    geometry cache): returns the classified outcome and the step's termination."""
    cfg = load_experiment_config(CONFIG, eval_only=True)
    env = make_env(cfg, "han_111", "v2", 50.0, opp_lock_deg=lock_deg)
    env.ic_mode = "neutral"
    np.random.seed(5)
    env.reset()
    need = env.tracking_steps_to_win
    env.tracking_time["agent_1"] = need + 1  # the shaping step decays it by one when we are not in the zone
    env._opp_tracking_time = need - 1  # +1 when the bot's zone test passes
    env.WEZ_MIN_FT, env.WEZ_MAX_FT = 0.0, 1e12
    env._fill_opponent_geometry = lambda: None
    env._step_cache["agent_2"] = {"ata_n_rad": 0.0, "opp_ata_n_rad": np.radians(5.0), "ata_rad": 0.0, "aa_rad": 0.0,
                                  "dist_ft": 1000.0}
    _, _, terms, _, infos = env.step({"agent_1": np.zeros(env.action_dim, dtype=np.float32)})
    rc = infos["agent_1"]["reward_components"]
    out = classify(rc, None), terms["agent_1"], rc.get("victory_reward", 0.0), rc.get("defeat_penalty", 0.0)
    env.close()
    return out


def test_same_step_mutual_hold_is_a_tie_only_with_the_lock_off():
    # lock off: both completed their hold in this step -> a tie, not our victory
    outcome, term, vic, defeat = _forced_mutual_step(0.0)
    assert outcome == "mutual_kill" and term and vic == 0.0 and defeat == 0.0, (outcome, term, vic, defeat)
    # training lock (45 deg): the branch is closed and our victory stands, exactly as before
    outcome, term, vic, defeat = _forced_mutual_step(45.0)
    assert outcome == "victory" and term and vic > 0.0 and defeat == 0.0, (outcome, term, vic, defeat)


def test_snapshot_record_equals_a_shorter_episode():
    """A 300 s episode's outcome at 180 s must be what a 180 s episode ends with (same seed, same policy)."""
    # E22@100 vs the weakest tree on our random starts: episodes 7 and 9 of this seed run past 180 s and are won later
    base = {"config": CONFIG, "target": "E22", "target_path": TARGET, "variant": "han_000", "ic": "random",
            "episodes": 10, "seed_base": 20261017, "rules": "v2", "collision_radius_ft": 50.0, "opp_lock_deg": 0.0}
    short = run_cell(dict(base, episode_time_s=180.0))["eps"]
    long = run_cell(dict(base, episode_time_s=300.0, snapshot_s=180.0))["eps"]
    assert any(e[1] > 2701 for e in long), "no episode ran past 180 s: the test would not exercise the snapshot"
    assert any(e[0] != e[10] for e in long), "no episode changed after 180 s"
    assert [e[0] for e in short] == [e[10] for e in long], ([e[0] for e in short], [e[10] for e in long])
    assert [e[3] for e in short] == [e[11] for e in long]  # our WEZ time at 180 s
    assert [e[4] for e in short] == [e[12] for e in long]  # the bot's
    assert all(len(e) == 13 for e in long) and all(len(e) == 10 for e in short)  # fields only with snapshot_s


def test_play_cell_noise_pairing_and_snapshot():
    """eval_matchups' cell (in-process: its pool uses fork, which Windows lacks): the opts reach the env, the snapshot
    counts add up, and clean cells without opts keep their old shape."""
    from tasks.dogfight_sf_scratch.eval_matchups import play_cell

    base = (CONFIG, TARGET, "bot:aggressive", "neutral", 3, 7)
    plain = play_cell(base)
    assert "noise" not in plain and "counts_at_snapshot" not in plain and sum(plain["counts"].values()) == 3
    opts = {"noise": "eval_train", "paired": True, "seed": 11, "opp_lock_deg": 0.0, "collision_radius_ft": 50.0,
            "episode_time_s": 300.0, "snapshot_s": 180.0}
    noisy = play_cell(base + (opts,))
    assert noisy["noise"] == "eval_train" and sum(noisy["counts"].values()) == 3
    assert sum(noisy["counts_at_snapshot"].values()) == 3
    clean = play_cell(base + (dict(opts, noise="clean"),))
    assert "noise" in clean and clean["noise"] == "clean"
    again = play_cell(base + (opts,))  # paired seeds: the same cell twice is the same result
    assert again["counts"] == noisy["counts"] and again["counts_at_snapshot"] == noisy["counts_at_snapshot"]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)}/{len(tests)} passed")
