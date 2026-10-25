"""Watch a waypoint-following policy (train_follow.py) in Rerun, on follow_env's random plans.

    PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m trajs.watch_follow trajs/train_dir/<run>/final_policy.pt \
        [--config trajs/configs/follow_v1.yaml] [--episodes 3] [--speed 2] [--seed 0] [--stochastic] [--no-viewer]

Blue = the policy, red = the straight dummy. The current plan is drawn coloured by reps.load_ratio, the next 3
waypoints the policy sees as orange points, the reference point (where the plan wants us now) white, the last few
plans in grey. Per episode: outcome, follow reward per step, tracking error to the reference, cross-track error,
mean KCAS and speed / plan speed (the training metrics).
"""

import argparse
import time

import numpy as np

from tasks.dogfight_sf_scratch.aml_bot import read_fdm
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.policy_net import load_policy
from tasks.dogfight_sf_scratch.watch import BLUE, GLB_TO_M, LAT_TO_M, RED, REPO_ROOT, aircraft_quat, read_pose
from trajs.follow_env import AGENT, FollowSFEnv, env_kwargs_from_config
from trajs.gallery import color_runs, enu
from trajs.spline_gen import rel_ned

HISTORY = 6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", help="a DogfightPolicyNet .pt (final_policy.pt or a snapshot)")
    ap.add_argument("--config", default="trajs/configs/follow_v1.yaml")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed (1 = real time, 0 = as fast as possible)")
    ap.add_argument("--model-scale", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stochastic", action="store_true", help="sample actions (default: the mean)")
    ap.add_argument("--no-viewer", action="store_true")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    policy = load_policy(args.policy)
    rr = None
    if not args.no_viewer:
        import rerun as rr

        rr.init("trajs_follow", spawn=True)
        for name in ("mavi", "kirmizi"):
            rr.log(f"radar/{name}/model", rr.Asset3D(path=str(REPO_ROOT / "static/f16.glb")), static=True)
        rr.log("bilgi", rr.TextDocument(f"MAVI: {args.policy}\nKIRMIZI: straight dummy"), static=True)

    clock = 0
    for ep in range(args.episodes):
        env = FollowSFEnv(env_kwargs_from_config(cfg), seed=args.seed + ep, action_bound_penalty=0.0)
        obs, _ = env.reset()
        origin, trails, history, plan_id, info = None, {"mavi": [], "kirmizi": []}, [], None, {}
        while True:
            action = policy.predict(obs, deterministic=not args.stochastic)[0]
            obs, reward, term, trunc, info = env.step(action)
            clock += 1
            if rr is not None:
                rr.set_time("adim", sequence=clock)
                poses = {"mavi": read_pose(env._env.fdms[AGENT]), "kirmizi": read_pose(env._env.fdms["agent_2"])}
                if origin is None:
                    origin = (poses["mavi"]["lat"], poses["mavi"]["lon"])
                lon_to_m = LAT_TO_M * np.cos(np.radians(origin[0]))
                xyz = {}
                for name, color in (("mavi", BLUE), ("kirmizi", RED)):
                    p_ = poses[name]
                    xyz[name] = np.array([(p_["lon"] - origin[1]) * lon_to_m, (p_["lat"] - origin[0]) * LAT_TO_M, p_["alt_m"]])
                    rr.log(f"radar/{name}/model", rr.Transform3D(
                        translation=xyz[name], rotation=rr.Quaternion(xyzw=aircraft_quat(p_["roll"], p_["pitch"], p_["yaw"])),
                        scale=GLB_TO_M * args.model_scale))
                    trails[name].append(xyz[name])
                    if len(trails[name]) > 2:
                        rr.log(f"radar/{name}/rota", rr.LineStrips3D([trails[name]], colors=[color]))
                plan = env.course.plan
                me = read_fdm(env._env.fdms[AGENT])
                xyz0 = xyz["mavi"] - enu(rel_ned(plan["origin"], me))[0]
                if plan_id is not id(plan):
                    plan_id = id(plan)
                    strips, colors = color_runs(plan["raw"], plan["ratio"])
                    rr.log("radar/plan/yol", rr.LineStrips3D([xyz0 + s for s in strips], colors=colors,
                                                             radii=rr.Radius.ui_points(2.5), labels=[plan["rep"]] * len(strips)))
                    history = (history + [xyz0 + enu(plan["raw"])])[-HISTORY:]
                    rr.log("radar/plan/gecmis", rr.LineStrips3D(history, colors=[[150, 150, 150, 90]],
                                                                radii=rr.Radius.ui_points(0.7)))
                t_plan = env._plan_time()
                wp = env.course.waypoint_indices(t_plan)
                rr.log("radar/plan/waypoint", rr.Points3D(xyz0 + enu(plan["pts"][wp]), colors=[[255, 160, 0]],
                                                          radii=rr.Radius.ui_points(6.0)))
                ref, _ = env.course.reference(t_plan)
                rr.log("radar/plan/referans", rr.Points3D(xyz0 + enu(ref), colors=[[255, 255, 255]],
                                                          radii=rr.Radius.ui_points(8.0), labels=["referans"]))
                d = float(np.linalg.norm(ref - rel_ned(plan["origin"], me)))
                rr.log("telemetri/takip_hatasi_ft", rr.Scalars(d))
                rr.log("telemetri/kcas", rr.Scalars(float(me["kcas"])))
                # the reference's speed as KCAS at our altitude (scaled by our KCAS / TAS)
                rr.log("telemetri/referans_hizi_kcas", rr.Scalars(float(me["kcas"]) * env.course.ref_speed(t_plan)
                                                                  / max(float(np.linalg.norm(me["v"])), 1e-6)))
                rr.log("telemetri/odul", rr.Scalars(reward))
                rr.log("telemetri/nz", rr.Scalars(float(env._env.fdms[AGENT]["accelerations/Nz"])))
                if args.speed > 0:
                    time.sleep(1.0 / 15.0 / args.speed)
            if term or trunc:
                break
        s = info.get("episode_extra_stats", {})
        outcome = next((k.split("/")[1] for k in ("outcome/crash", "outcome/out_of_bounds", "outcome/truncation")
                        if s.get(k)), "?")
        print(f"episode {ep + 1}/{args.episodes}: {outcome}, odul/adim {s.get('metrics/follow_reward_per_step', 0):.3f}, "
              f"takip hatasi ort {s.get('metrics/track_error_mean_ft', 0):.0f} ft, max {s.get('metrics/track_error_max_ft', 0):.0f} ft, "
              f"enine sapma ort {s.get('metrics/cross_track_mean_ft', 0):.0f} ft, KCAS ort {s.get('metrics/kcas_mean', 0):.0f}, "
              f"hiz/referans hizi {s.get('metrics/speed_over_ref_speed', s.get('metrics/speed_over_plan_speed', 0)):.2f}")


if __name__ == "__main__":
    main()
