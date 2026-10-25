"""A rule-based aircraft flying the trajectories in JSBSim, watched in Rerun: blue = SplineFollower, red = a bot.

    PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m trajs.fly --rep hermite_own --rule rear_quarter \
        [--red straight] [--ic offensive] [--episodes 3] [--replan-s 1.0] [--no-shoot] [--save run.rrd]
    PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m trajs.fly --rep dubins --rule random --speed 1

--rule random: no goal and no shot, the follower just flies: whenever it nears the end of its path it draws
a new random one from where it is (uniform parameters, redrawn until flyable, inside RANDOM_ALT_FT and
within RANDOM_MAX_RANGE_FT of the opponent).

Every --replan-s the follower takes the rule's goal state (rules.py) in the current geometry, fits --rep to it
(warm-started from the previous plan's parameters) and follows the path: the aim point is a carrot
--lookahead-s ahead along the path from its closest point, flown with AMLB's flight layer (maneuver plane rho
toward the carrot at the intercept circle's load factor, PI loop on Nz, AMLB's dive recovery and throttle).
Unless --no-shoot, it points its nose at the opponent once it is within 30 deg of the velocity and 6000 ft
(the shot, as the pursuit bots). Red is any of the env's dummy-opponent bots (straight, weaving, ..., aml_b,
pure_pursuit, lead_pursuit). The scene is watch.py's plus the current plan (coloured by reps.load_ratio),
the carrot, the goal state and the last few plans. Per episode: outcome, mean cross-track error.
"""

import argparse
import time

import numpy as np

from tasks.dogfight_sf_scratch.aml_bot import AMLB, G, plane_axes, read_fdm
from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.eval_matchups import classify
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.watch import BLUE, GLB_TO_M, LAT_TO_M, OUTCOME_TEXT, RED, REPO_ROOT, aircraft_quat, read_pose
from trajs.gallery import color_runs, enu
from trajs.reps import REPS, Scene, load_ratio, resample
from trajs.rules import RULES, fit

MAX_STEPS = 2700  # 180 s at 15 Hz
SHOOT_DEG, SHOOT_FT = 30.0, 6000.0
HISTORY = 8
RANDOM_ALT_FT = (6000.0, 35000.0)  # a random plan must stay inside this altitude band
RANDOM_MAX_RANGE_FT = 60000.0      # and end this close to the opponent (the env ends the episode at 150,000 ft)


class SplineFollower(AMLB):
    """`step(own_fdm, opp_fdm)` -> normalised FBW commands, as AMLB; the decision layer flies the plan."""

    def __init__(self, rep, rule, replan_s=1.0, lookahead_s=1.5, shoot=True, floor_ft=0.0, dt=1.0 / 15.0, seed=0):
        self.rep = REPS[rep]
        self.random = rule == "random"
        self.rule = None if self.random else RULES[rule]
        self.replan_steps = max(int(round(replan_s / dt)), 1)
        self.lookahead_s, self.shoot = float(lookahead_s), bool(shoot) and not self.random
        self.np_rng = np.random.default_rng(seed)
        super().__init__(decision_steps=1, floor_ft=floor_ft, dt=dt)

    def reset(self):
        super().reset()
        self.plan, self.x_prev, self.idx, self.new_plan = None, None, 0, False
        self.track_err = []

    def _random_plan(self, scene, me):
        """Uniform parameters, redrawn until the path is flyable, stays inside RANDOM_ALT_FT and ends within
        RANDOM_MAX_RANGE_FT of the opponent; the flyable one with the best margin if 200 draws find none."""
        best = None
        for _ in range(200):
            x = self.np_rng.uniform(-1.0, 1.0, self.rep.dim)
            path = self.rep.build(x, scene)
            alt = me["alt"] - path.pts[:, 2]
            margin = min(alt.min() - RANDOM_ALT_FT[0], RANDOM_ALT_FT[1] - alt.max(),
                         RANDOM_MAX_RANGE_FT - float(np.linalg.norm(path.pts[-1] - scene.opp_p)))
            if load_ratio(path, scene).max() > 1.0:
                continue
            if margin >= 0.0:
                return x, path
            if best is None or margin > best[0]:
                best = (margin, x, path)
        return best[1], best[2]

    def _replan(self, me, opp):
        scene = Scene(v=me["v"], opp_p=self._rel(me, opp), opp_v=opp["v"], alt_ft=me["alt"], mach=me["mach"])
        if self.random:
            x, path = self._random_plan(scene, me)
            gp, gd = path.pts[-1], path.pts[-1] - path.pts[-2]
            gd = gd / max(np.linalg.norm(gd), 1e-9)
        else:
            gp, gd = self.rule(scene)
            x, _ = fit(self.rep, scene, gp, gd, x0=self.x_prev, restarts=0 if self.x_prev is not None else 3, maxfev=300)
            path = self.rep.build(x, scene)
        self.x_prev = x
        self.plan = dict(origin={"lat": me["lat"], "lon": me["lon"], "alt": me["alt"]}, pts=resample(path.pts),
                         raw=path.pts, ratio=load_ratio(path, scene), goal_p=gp, goal_d=gd)
        self.idx, self.new_plan = 0, True

    def _decide(self, me, opp, lodmx, lodst):
        speed = float(np.linalg.norm(me["v"]))
        if self.plan is None:
            self._replan(me, opp)
        elif self.random:
            # a new random path once the carrot would run off this one's end
            ds = np.linalg.norm(self.plan["pts"][1] - self.plan["pts"][0])
            if self.idx + self.lookahead_s * speed / max(ds, 1e-6) >= len(self.plan["pts"]) - 1:
                self._replan(me, opp)
        elif self.k % self.replan_steps == 0:
            self._replan(me, opp)
        rel = self._rel(me, opp)
        rng = float(np.linalg.norm(rel))
        lam = np.degrees(np.arccos(np.clip(np.dot(me["v"], rel) / max(speed * rng, 1e-6), -1.0, 1.0)))
        if self.shoot and lam <= SHOOT_DEG and rng <= SHOOT_FT:
            self._set(7, pointing=True)
            return
        self.pointing = False

        # carrot: lookahead along the plan from the closest point (searched forward only)
        pts = self.plan["pts"]
        pos = self._rel(self.plan["origin"], me)
        d = np.linalg.norm(pts[self.idx:] - pos, axis=1)
        self.idx += int(np.argmin(d))
        self.track_err.append(float(d.min()))
        ds = np.linalg.norm(pts[1] - pts[0])
        ahead = self.idx + int(np.ceil(self.lookahead_s * speed / max(ds, 1e-6)))
        aim = (pts[ahead] - pos) if ahead < len(pts) else rel  # past the plan's end: pure pursuit until replan
        self.carrot = pts[min(ahead, len(pts) - 1)]

        vn, up, right = plane_axes(me["v"])
        rho = float(np.arctan2(np.dot(aim, right), np.dot(aim, up)))
        u = np.cos(rho) * up + np.sin(rho) * right
        zmt = float(np.dot(aim, u))
        glev = 1.0
        if zmt > 1e-3:  # the intercept circle through the carrot, tangent to our velocity
            radius = float(np.dot(aim, aim)) / (2.0 * zmt)
            glev = min(1.0, self._load_for(vn, u, speed ** 2 / radius / G) / lodmx)
        self._set(4, rho=rho, glev=glev)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rep", default="hermite_own", choices=list(REPS))
    ap.add_argument("--rule", default="rear_quarter", choices=list(RULES) + ["random"],
                    help="the goal rule, or random: a new random flyable path whenever the last one ends")
    ap.add_argument("--red", default="straight", help="the env's dummy-opponent bot")
    ap.add_argument("--config", default="exp24_3_stage1_4_stage4", help="config for the env settings (rules, collision)")
    ap.add_argument("--ic", default="offensive", choices=["random", "neutral", "offensive", "defensive", "mixed"])
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--replan-s", type=float, default=1.0)
    ap.add_argument("--lookahead-s", type=float, default=1.5)
    ap.add_argument("--no-shoot", action="store_true", help="never point the nose at the opponent, only fly the plan")
    ap.add_argument("--model-scale", type=float, default=5.0)
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed (1 = real time, 0 = as fast as possible)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--save", help="write the recording to this .rrd instead of spawning the viewer")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config, eval_only=True)
    env = SelfPlayDogfightEnv(
        render_mode="none", reward_weights=cfg.reward_weights, dummy_opponent=True, opponent_behavior=args.red,
        symmetric_wez=True, offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
        offensive_gate_span_ft=cfg.offensive_gate_span_ft, ic_mode=args.ic, temporal_stack_lags=cfg.temporal_stack_lags,
        obs_version=cfg.obs_version, use_rudder=cfg.use_rudder, tracking_steps_to_win=cfg.tracking_steps_to_win,
        engagement_rules=cfg.engagement_rules, opp_lock_deg=cfg.opp_lock_deg,
        proximity_all_aspects=cfg.proximity_all_aspects, collision_risk=cfg.collision_risk,
        collision_radius_ft=cfg.eval_radius_ft(), proximity_inner_ft=cfg.proximity_inner_ft,
        proximity_outer_ft=cfg.proximity_outer_ft, cpa_full_ft=cfg.cpa_full_ft, cpa_zero_ft=cfg.cpa_zero_ft,
        bot_wez=cfg.bot_wez, kill_rule=cfg.kill_rule, kill_area_ref_m2=cfg.kill_area_ref_m2,
    )
    bot = SplineFollower(args.rep, args.rule, args.replan_s, args.lookahead_s, shoot=not args.no_shoot,
                         floor_ft=env.crash_alt_ft, seed=args.seed)

    rr = None
    if not args.no_viewer:
        import rerun as rr

        rr.init("trajs_fly")
        if args.save:
            rr.save(args.save)
        else:
            rr.spawn()
        for name in ("mavi", "kirmizi"):
            rr.log(f"radar/{name}/model", rr.Asset3D(path=str(REPO_ROOT / "static/f16.glb")), static=True)
        rr.log("bilgi", rr.TextDocument(f"MAVI: SplineFollower rep={args.rep} rule={args.rule}\nKIRMIZI: {args.red}"),
               static=True)

    tally = {}
    clock = 0
    for ep in range(args.episodes):
        np.random.seed(args.seed + ep)
        obs, _ = env.reset()
        bot.reset()
        origin, trails, history, last_a, last_b, step = None, {"mavi": [], "kirmizi": []}, [], None, None, 0
        while step < MAX_STEPS:
            cmd = bot.step(env.fdms["agent_1"], env.fdms["agent_2"])
            action = np.array([cmd["aileron"], cmd["elevator"], 2.0 * cmd["throttle"] - 1.0, cmd["rudder"]], dtype=np.float32)
            obs, rewards, terms, truncs, infos = env.step({"agent_1": action[:env.action_dim]})
            step += 1
            clock += 1
            if infos.get("agent_1", {}).get("reward_components"):
                last_a = infos["agent_1"]
            if infos.get("agent_2", {}).get("reward_components"):
                last_b = infos["agent_2"]
            if rr is not None:
                rr.set_time("adim", sequence=clock)
                poses = {"mavi": read_pose(env.fdms["agent_1"]), "kirmizi": read_pose(env.fdms["agent_2"])}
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
                plan = bot.plan
                if bot.new_plan:
                    # the plan's origin is where we were at plan time; our scene position now minus our offset since then
                    plan["xyz0"] = xyz["mavi"] - enu(bot._rel(plan["origin"], read_fdm(env.fdms["agent_1"])))[0]
                    strips, colors = color_runs(plan["raw"], plan["ratio"])
                    rr.log("radar/plan/yol", rr.LineStrips3D([plan["xyz0"] + s for s in strips], colors=colors,
                                                             radii=rr.Radius.ui_points(2.5)))
                    rr.log("radar/plan/hedef", rr.Arrows3D(
                        origins=plan["xyz0"] + enu(plan["goal_p"]), vectors=enu(plan["goal_d"] * 1500.0),
                        colors=[[255, 255, 255]], labels=[args.rule], radii=rr.Radius.ui_points(2.0)))
                    history = (history + [plan["xyz0"] + enu(plan["raw"])])[-HISTORY:]
                    rr.log("radar/plan/gecmis", rr.LineStrips3D(history, colors=[[150, 150, 150, 90]],
                                                                radii=rr.Radius.ui_points(0.7)))
                    bot.new_plan = False
                if not bot.pointing and "xyz0" in plan and hasattr(bot, "carrot"):
                    rr.log("radar/plan/havuc", rr.Points3D([plan["xyz0"] + enu(bot.carrot)[0]], colors=[[255, 160, 0]],
                                                           radii=rr.Radius.ui_points(6.0)))
                rr.log("telemetri/yol_hatasi_ft", rr.Scalars(bot.track_err[-1] if bot.track_err else 0.0))
                rr.log("telemetri/mesafe_m", rr.Scalars(float(np.linalg.norm(xyz["mavi"] - xyz["kirmizi"]))))
                rr.log("telemetri/nz", rr.Scalars(float(env.fdms["agent_1"]["accelerations/Nz"])))
                if args.speed > 0 and not args.save:
                    time.sleep(1.0 / 15.0 / args.speed)
            if any(terms.values()) or any(truncs.values()) or "agent_1" not in obs:
                break
        rc_b = last_b.get("reward_components") if last_b else None
        outcome = classify(last_a["reward_components"], rc_b) if last_a else "truncation"
        tally[outcome] = tally.get(outcome, 0) + 1
        err = np.array(bot.track_err) if bot.track_err else np.zeros(1)
        print(f"episode {ep + 1}/{args.episodes} ({args.ic}): {OUTCOME_TEXT.get(outcome, outcome)} after {step} steps, "
              f"yol hatasi ort {err.mean():.0f} ft, p90 {np.percentile(err, 90):.0f} ft")
    print(f"{args.rep} / {args.rule} vs {args.red}:", tally)


if __name__ == "__main__":
    main()
