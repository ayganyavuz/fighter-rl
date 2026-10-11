"""Watch two v2 policies fight in Rerun: blue = agent_1 (--blue), red = agent_2 (--red).

    PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m tasks.dogfight_sf_scratch.watch \
        --blue a.pt --red b.pt [--ic mixed] [--episodes 5] [--speed 1.0] [--deterministic]

Both are DogfightPolicyNet .pt files (final_policy.pt / snapshots) that take the observation
layout of --config (default stage1_4_stage4: v2, rudder). The red side is the env's frozen
league opponent (stochastic actions, like in league training); blue is stochastic unless
--deterministic. Symmetric WEZ: either side can win. Needs rerun in the venv (the `rerun`
binary must be on PATH for the viewer to spawn). --no-viewer runs the episodes without Rerun.
"""

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.eval_matchups import classify
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blue", required=True, help="agent_1's policy (.pt)")
    ap.add_argument("--red", required=True, help="agent_2's policy: a v2 .pt, or an old pre-v2 checkpoint (.zip / .pt, see legacy.py)")
    ap.add_argument("--config", default="stage1_4_stage4", help="config for the env settings (reward weights, obs, rudder)")
    ap.add_argument("--ic", default="mixed", choices=["random", "neutral", "offensive", "defensive", "mixed"])
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--speed", type=float, default=1.0, help="1.0 = real time (15 steps/s); 0 = as fast as possible")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true", help="blue plays deterministic actions")
    ap.add_argument("--no-viewer", action="store_true", help="no Rerun, just play and print outcomes")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config, eval_only=True)
    blue = load_policy(args.blue)
    pool = tempfile.mkdtemp(prefix="watch_pool_")
    # the env samples its league opponent from this dir (an old .zip checkpoint works too)
    shutil.copy(args.red, f"{pool}/snap_000000000000{Path(args.red).suffix}")
    env = SelfPlayDogfightEnv(
        render_mode="none", reward_weights=cfg.reward_weights,
        offensive_gate_outer_ft=cfg.offensive_gate_outer_ft, offensive_gate_span_ft=cfg.offensive_gate_span_ft,
        league_pool_dir=pool, symmetric_wez=True, scripted_prob=0.0, ic_mode=args.ic,
        temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version, use_rudder=cfg.use_rudder,
    )

    rr = None
    if not args.no_viewer:
        import rerun as rr

        rr.init("F16_v2_matchup", spawn=True)
        rr.log("radar", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        for name in ("blue", "red"):
            rr.log(f"radar/{name}/model", rr.Asset3D(path=str(REPO_ROOT / "static/f16.glb")), static=True)

    tally = {}
    clock = 0
    try:
        for ep in range(args.episodes):
            np.random.seed(args.seed + ep)
            obs, _ = env.reset()
            obs, origin, trails, last, step = obs["agent_1"], None, {"blue": [], "red": []}, None, 0
            while step < MAX_STEPS:
                action = blue.predict(obs, deterministic=args.deterministic)[0]
                out, _, terms, truncs, infos = env.step({"agent_1": np.clip(action, -1, 1).astype(np.float32)})
                step += 1
                clock += 1
                if infos.get("agent_1", {}).get("reward_components"):
                    last = infos["agent_1"]
                if rr is not None:
                    poses = {"blue": read_pose(env.fdms["agent_1"]), "red": read_pose(env.fdms["agent_2"])}
                    if origin is None:
                        origin = (poses["blue"]["lat"], poses["blue"]["lon"])
                    lon_to_m = LAT_TO_M * np.cos(np.radians(origin[0]))
                    rr.set_time("sim_time", duration=clock / 15.0)  # simulation seconds (15 steps/s): replay runs in real time
                    xyz = {}
                    for name, p in poses.items():
                        xyz[name] = [(p["lon"] - origin[1]) * lon_to_m, (p["lat"] - origin[0]) * LAT_TO_M, p["alt_m"]]
                        rr.log(f"radar/{name}/model", rr.Transform3D(
                            translation=xyz[name], rotation=rr.Quaternion(xyzw=aircraft_quat(p["roll"], p["pitch"], p["yaw"]))))
                        trails[name].append(xyz[name])
                        if len(trails[name]) > 2:
                            rr.log(f"radar/{name}/trail", rr.LineStrips3D([trails[name]], colors=[BLUE if name == "blue" else RED]))
                    dist = float(np.linalg.norm(np.array(xyz["blue"]) - np.array(xyz["red"])))
                    rr.log("telemetry/distance_m", rr.Scalars(dist))
                    rr.log("telemetry/alt_blue_m", rr.Scalars(poses["blue"]["alt_m"]))
                    rr.log("telemetry/alt_red_m", rr.Scalars(poses["red"]["alt_m"]))
                    rr.log("telemetry/kts_blue", rr.Scalars(poses["blue"]["kts"]))
                    rr.log("telemetry/kts_red", rr.Scalars(poses["red"]["kts"]))
                if args.speed > 0:
                    time.sleep(1.0 / 15.0 / args.speed)
                if "agent_1" not in out or any(terms.values()) or any(truncs.values()):
                    break
                obs = out["agent_1"]
            outcome = classify(last["reward_components"]) if last else "truncation"
            tally[outcome] = tally.get(outcome, 0) + 1
            print(f"episode {ep + 1}/{args.episodes} ({args.ic}): {OUTCOME_TEXT.get(outcome, outcome)} after {step} steps")
    finally:
        shutil.rmtree(pool, ignore_errors=True)
    print("blue (agent_1) vs red (agent_2):", tally)


if __name__ == "__main__":
    main()
