"""Watch two policies fight in Rerun: blue = agent_1 (--blue), red = agent_2 (--red).

    PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m tasks.dogfight_sf_scratch.watch \
        --blue a.pt --red b.pt [--ic mixed] [--episodes 5] [--speed 2.0] [--deterministic]

Each side is a v2 .pt (final_policy.pt / snapshot) or an old pre-v2 checkpoint (.zip / .pt with
112 / 140 / 168 inputs, see legacy.py); the env builds every agent's own observation. Both agents are
stepped like the evaluation harness does (two-agent mode: same actuator lag for both, both actions
known), actions are stochastic unless --deterministic. The Rerun scene is the one of
tasks/dogfight/test.py (blue = its agent_0, red = agent_1). Needs rerun in the venv (the `rerun`
binary must be on PATH for the viewer to spawn). --no-viewer plays without Rerun.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.eval_matchups import classify
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.observation import LEGACY_DIMS
from tasks.dogfight_sf_scratch.policy_net import load_policy

REPO_ROOT = Path(__file__).resolve().parents[2]
BLUE, RED = [100, 150, 255], [255, 50, 50]
MAX_STEPS = 3000
LAT_TO_M = 111320.0
OUTCOME_TEXT = {
    "victory": "BLUE kazandi (WEZ)", "defeat": "RED kazandi (WEZ)", "crash": "BLUE yere carpti",
    "opp_crash": "RED yere carpti", "mutual_crash": "ikisi de carpti", "collision": "carpisma",
    "out_of_bounds": "BLUE sinir disi", "truncation": "sure doldu",
}


def aircraft_quat(roll, pitch, yaw):
    """JSBSim (NED) Euler angles in degrees -> Rerun (ENU) quaternion, as tasks/dogfight/test.py."""
    base = R.from_euler("x", 90, degrees=True)
    flight = R.from_euler("xyz", [roll, -pitch, 90 - yaw], degrees=True)
    return (flight * base).as_quat()


def read_pose(fdm):
    return {
        "lat": fdm["position/lat-geod-deg"], "lon": fdm["position/long-gc-deg"],
        "alt_m": fdm["position/h-sl-meters"], "roll": fdm["attitude/phi-deg"],
        "pitch": fdm["attitude/pitch-rad"] * 180.0 / np.pi, "yaw": fdm["attitude/psi-deg"],
        "kts": fdm["velocities/vc-kts"],
    }


def act_str(a):
    """test.py's [elevator, aileron, throttle] text."""
    return f"[{a[1]:+.2f}, {a[0]:+.2f}, {a[2]:+.2f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blue", required=True, help="agent_1's policy: a v2 .pt or an old pre-v2 checkpoint")
    ap.add_argument("--red", required=True, help="agent_2's policy: a v2 .pt or an old pre-v2 checkpoint")
    ap.add_argument("--config", default="stage1_4_stage4", help="config for the env settings (reward weights, obs, rudder)")
    ap.add_argument("--ic", default="mixed", choices=["random", "neutral", "offensive", "defensive", "mixed"])
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--speed", type=float, default=2.0,
                    help="playback speed; the default 2.0 is test.py's pacing (sleep 4/120 per step), "
                    "1.0 = real time (15 steps/s), 0 = as fast as possible")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true", help="both sides play deterministic actions")
    ap.add_argument("--no-viewer", action="store_true", help="no Rerun, just play and print outcomes")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config, eval_only=True)
    policies = {"agent_1": load_policy(args.blue), "agent_2": load_policy(args.red)}
    legacy = {a: p.arch["obs_dim"] for a, p in policies.items() if p.arch["obs_dim"] in LEGACY_DIMS}
    env = SelfPlayDogfightEnv(
        render_mode="none", reward_weights=cfg.reward_weights,
        offensive_gate_outer_ft=cfg.offensive_gate_outer_ft, offensive_gate_span_ft=cfg.offensive_gate_span_ft,
        ic_mode=args.ic, temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version,
        use_rudder=cfg.use_rudder, tracking_steps_to_win=cfg.tracking_steps_to_win, engagement_rules=cfg.engagement_rules, legacy_obs=legacy or None,
    )

    def act(agent, obs):
        a = np.asarray(policies[agent].predict(obs, deterministic=args.deterministic)[0], dtype=np.float32)
        a = np.clip(a, -1, 1)
        # a pre-rudder policy leaves the rudder centred
        return np.concatenate([a, np.zeros(env.action_dim - len(a), dtype=np.float32)]) if len(a) < env.action_dim else a

    # Rerun scene: line for line the one of tasks/dogfight/test.py (same app id, entity paths, model
    # logging, per-step Transform3D + full trail re-logged each step, telemetry every 5 steps, no
    # custom timeline / view coordinates). blue = test.py's agent_0, red = agent_1.
    rr = None
    if not args.no_viewer:
        import rerun as rr

        rr.init("F16_Dogfight_Arena", spawn=True)
        rr.log("radar/agent_0/model", rr.Asset3D(path=str(REPO_ROOT / "static/f16.glb")))
        rr.log("radar/agent_1/model", rr.Asset3D(path=str(REPO_ROOT / "static/f16.glb")))

    tally = {}
    clock = 0
    for ep in range(args.episodes):
        np.random.seed(args.seed + ep)
        obs, _ = env.reset()
        origin, trails, last_a, last_b, step = None, {"agent_0": [], "agent_1": []}, None, None, 0
        while step < MAX_STEPS:
            actions = {"agent_1": act("agent_1", obs["agent_1"]), "agent_2": act("agent_2", obs["agent_2"])}
            obs, rewards, terms, truncs, infos = env.step(actions)
            step += 1
            clock += 1
            if infos.get("agent_1", {}).get("reward_components"):
                last_a = infos["agent_1"]
            if infos.get("agent_2", {}).get("reward_components"):
                last_b = infos["agent_2"]
            if rr is not None:
                poses = {"agent_0": read_pose(env.fdms["agent_1"]), "agent_1": read_pose(env.fdms["agent_2"])}
                if origin is None:
                    origin = (poses["agent_0"]["lat"], poses["agent_0"]["lon"])
                lon_to_m = LAT_TO_M * np.cos(np.radians(origin[0]))
                xyz = {}
                for name, color in (("agent_0", BLUE), ("agent_1", RED)):
                    p_ = poses[name]
                    xyz[name] = [(p_["lon"] - origin[1]) * lon_to_m, (p_["lat"] - origin[0]) * LAT_TO_M, p_["alt_m"]]
                    rr.log(
                        f"radar/{name}/model",
                        rr.Transform3D(
                            translation=xyz[name],
                            rotation=rr.Quaternion(xyzw=aircraft_quat(p_["roll"], p_["pitch"], p_["yaw"])),
                            scale=1.0,
                        ),
                    )
                    trails[name].append(xyz[name])
                    if len(trails[name]) > 2:
                        rr.log(f"radar/{name}/rota", rr.LineStrips3D([trails[name]], colors=[color]))
                if clock % 5 == 0:  # telemetry, same as test.py
                    mesafe_m = float(np.linalg.norm(np.array(xyz["agent_0"]) - np.array(xyz["agent_1"])))
                    odul_0 = float(rewards.get("agent_1", 0.0))
                    log_metni = (
                        f"Adim: {clock:04d} | Mesafe: {mesafe_m:05.0f}m | "
                        f"A0 (A-E-T): {poses['agent_0']['kts']:03.0f}kts, {xyz['agent_0'][2]:05.0f}m, Act: {act_str(actions['agent_1'])} | "
                        f"A1 (A-E-T): {poses['agent_1']['kts']:03.0f}kts, {xyz['agent_1'][2]:05.0f}m, Act: {act_str(actions['agent_2'])} | "
                        f"Odul: {odul_0:+05.2f}"
                    )
                    print(log_metni)
                    rr.log("telemetri/metin", rr.TextLog(log_metni, level=rr.TextLogLevel.INFO))
                    rr.log("telemetri/dogfight/aradaki_mesafe_m", rr.Scalars(mesafe_m))
                    rr.log("telemetri/dogfight/irtifa_A0", rr.Scalars(xyz["agent_0"][2]))
                    rr.log("telemetri/dogfight/irtifa_A1", rr.Scalars(xyz["agent_1"][2]))
                    rr.log("telemetri/dogfight/odul_A0", rr.Scalars(odul_0))
            if args.speed > 0:
                time.sleep(1.0 / 15.0 / args.speed)  # speed 2.0 (default) = test.py's sleep(4/120)
            if any(terms.values()) or any(truncs.values()) or "agent_1" not in obs or "agent_2" not in obs:
                break
        rc_b = last_b.get("reward_components") if last_b else None
        outcome = classify(last_a["reward_components"], rc_b) if last_a else "truncation"
        tally[outcome] = tally.get(outcome, 0) + 1
        print(f"episode {ep + 1}/{args.episodes} ({args.ic}): {OUTCOME_TEXT.get(outcome, outcome)} after {step} steps")
    print("blue (agent_1) vs red (agent_2):", tally)


if __name__ == "__main__":
    main()
