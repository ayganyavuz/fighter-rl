"""Watch a trained dogfight commander in Rerun, with purple Dubins trajectories for Navigation blues.

    PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m tasks.dogfight_sf_scratch.commander.watch_commander \
        --commander tasks/dogfight_sf_scratch/commander/train_dir/exp27_detr_nav/watch_ckpts/commander_180k.pt \
        --config exp27_detr_nav --scenario 3v3 --episodes 3

Runs in `.venv` (Rerun viewer venv, no sample_factory import). Local red fallback: if a red path from the config
(e.g. e25_t3_final.pt on UHEM) is missing locally, it is skipped automatically.
"""

import argparse
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from tasks.dogfight_sf_scratch.commander.config import load_commander_config
from tasks.dogfight_sf_scratch.commander.env import MAX_SIDE, CommanderEnv
from tasks.dogfight_sf_scratch.commander.formation import FormationReward
from tasks.dogfight_sf_scratch.commander.model import load_commander
from tasks.dogfight_sf_scratch.observation import nose_ned
from tasks.dogfight_sf_scratch.team_env_wrapper import team_outcome
from tasks.dogfight_sf_scratch.watch import GLB_TO_M, LAT_TO_M, aircraft_quat, cone_strips, read_pose

REPO_ROOT = Path(__file__).resolve().parents[3]
BLUE = [100, 150, 255]
RED = [255, 50, 50]
PURPLE = [180, 60, 255]
FT_TO_M = 0.3048

FLIGHTS = ("v", "wall", "echelon")


def flight_slots(size, layout):
    """Yield depth and lateral offset in feet, keeping the first aircraft at the front."""
    for i in range(size):
        if layout == "echelon":
            yield 2500 * i, 3500 * (i - (size - 1) / 2)
        else:
            rank = (i + 1) // 2
            side = (-1 if i % 2 else 1) * rank + (0.5 if size % 2 == 0 else 0)
            if layout == "v":
                yield 3000 * int(abs(side)), 3500 * side
            else:
                yield 0, 4000 * side


def formation_start(env, layout, distance_ft, split_teams):
    """Viewer-only head-on pass with one or two flights per side."""
    from tasks.dogfight_sf_scratch.team_dogfight import FT_PER_DEG

    env._active_ic_kind, env._active_ic_mode = "formation", layout
    ics = {}
    # Keep even the widest groups outside the 10,000 ft formation link threshold.
    half_gap = max(12000, 6000 + 2000 * ((max(len(env.blue), len(env.red)) - 1) // 2))
    for team, direction in ((env.blue, 1), (env.red, -1)):
        split = (len(team) + 1) // 2
        flights = ((-1, team[:split]), (1, team[split:])) if split_teams else ((1, team),)
        for flank, group in flights:
            if not group:
                continue
            slots = list(flight_slots(len(group), layout))
            for name, (depth, offset) in zip(group, slots):
                north = -direction * (distance_ft / 2 + depth)
                east = flank * (half_gap + offset) if split_teams else offset - slots[0][1]
                ics[name] = dict(lat=37.619 + north / FT_PER_DEG,
                                 long=-122.3749 + east / (FT_PER_DEG * np.cos(np.radians(37.619))),
                                 alt=15000, vc=400, yaw=0 if direction == 1 else 180, pitch=0, roll=0)
    if env._max_nearest_enemy(ics) > env.out_of_bounds_ft - env.START_ENEMY_MARGIN_FT:
        raise ValueError("Formation exceeds the initial engagement boundary; reduce --start-ft")
    return ics


class StrictViewerFormation(FormationReward):
    """Track stricter links independently of the environment's training reward."""
    JOIN_LIMITS = (6000, 1000, 15, 60)
    HOLD_LIMITS = (7500, 1500, 25, 90)


def formation_lines(formation, positions):
    """Show direct links inside scored components while the window is active."""
    lines, colors = [], []
    if formation is None or not formation.open:
        return lines, colors
    palette = [(50, 240, 199, 135), (255, 204, 75, 135), (245, 145, 238, 135)]
    for k, group in enumerate(sorted(formation.groups)):
        for i, j in combinations(group, 2):
            a, b = formation.own[i], formation.own[j]
            if formation.links[i, j] and a in positions and b in positions:
                lines.append([positions[a], positions[b]])
                colors.append(palette[k % len(palette)])
    return lines, colors


def _dubins_xyz(plan, origin, lon_to_m):
    """Convert NavDubinsFollower plan (NED ft from plan['origin']) to Rerun ENU meters."""
    o = plan["origin"]
    lat_deg, lon_deg = np.degrees(o["lat"]), np.degrees(o["lon"])
    o_xyz = np.array([(lon_deg - origin[1]) * lon_to_m, (lat_deg - origin[0]) * LAT_TO_M, o["alt"] * FT_TO_M])
    pts = plan["pts"]
    enu_m = np.column_stack([pts[:, 1], pts[:, 0], -pts[:, 2]]) * FT_TO_M
    return o_xyz + enu_m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commander", required=True, help="path to exported commander_*.pt")
    ap.add_argument("--config", default="exp27_detr_nav", help="commander config name or path")
    ap.add_argument("--scenario", default="3v3", help="NvM, e.g. 3v3, 4v4, 6v6 (default: 3v3)")
    ap.add_argument("--two-flights", choices=[*FLIGHTS, "cycle"],
                    help="Split each team evenly, with any extra aircraft in the first group")
    ap.add_argument("--start-ft", type=float, help="Nearest enemy distance in feet; alone cycles V, wall, echelon with one flight per side")
    ap.add_argument("--red", default=None, help="force red team name (e.g. T4, E22_100M)")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--deterministic", action="store_true", help="deterministic commander actions (default: stochastic)")
    ap.add_argument("--no-nav", action="store_true", help="ablation: mask out Navigation choice")
    ap.add_argument("--model-scale", type=float, default=3.0)
    ap.add_argument("--trail-s", type=float, default=8.0)
    ap.add_argument("--labels", action="store_true", help="Show aircraft names, targets, tracking counters and NAV speeds")
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--training-rules", action="store_true", help="Use the training collision radius")
    ap.add_argument("--training-links", action="store_true", help="Display training links and Q instead of strict viewer thresholds")
    ap.add_argument("--save", default=None, help="save recording to .rrd instead of spawning viewer")
    args = ap.parse_args()

    ccfg = load_commander_config(args.config)
    # Keep only red teams whose checkpoint exists locally (e.g. T3 may live only on UHEM)
    avail_reds = [r for r in ccfg.reds if r["kind"] == "bots" or os.path.exists(r["path"])]
    if not avail_reds:
        raise SystemExit("No red checkpoints from config exist locally.")
    ccfg.reds = avail_reds
    ccfg.red_weights = None

    nb, nr = (int(x) for x in args.scenario.lower().split("v"))
    if not (1 <= nb <= MAX_SIDE and 1 <= nr <= MAX_SIDE):
        ap.error(f"Each side must have 1 to {MAX_SIDE} aircraft")
    if args.start_ft is not None and not 1500 <= args.start_ft <= 140000:
        ap.error("--start-ft must be between 1500 and 140000 ft")
    cenv = CommanderEnv(ccfg, seed=args.seed, eval_rules=not args.training_rules)
    cenv.force_sizes = (nb, nr)
    if args.red:
        cenv.force_red = args.red
    net = load_commander(args.commander)

    import rerun as rr

    # Directly invoking the venv Python does not activate its viewer on PATH.
    bin_dir = Path(sys.executable).parent
    if args.save is None and (bin_dir / ("rerun.exe" if os.name == "nt" else "rerun")).is_file():
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    rr.init("F16_Dogfight_Commander", spawn=args.save is None)
    if args.save:
        rr.save(args.save)
    rr.log("bilgi", rr.TextDocument(
        f"commander: {args.commander}\nconfig: {args.config}\nscenario: {nb}v{nr}\n"
        f"deterministic: {args.deterministic} | allow_nav: {not args.no_nav}"
    ), static=True)

    model_path = next((p for p in (REPO_ROOT / "static/f16_gearup_light.glb", REPO_ROOT / "static/f16_gearup.glb", REPO_ROOT / "static/f16_light.glb",
         REPO_ROOT / "static/f16.glb") if p.exists()))  # gear up and light when present
    trail_steps = int(args.trail_s * 15) if args.trail_s > 0 else None
    clock = 0

    for ep in range(args.episodes):
        if args.two_flights or args.start_ft is not None:
            layout = FLIGHTS[ep % len(FLIGHTS)] if args.two_flights in (None, "cycle") else args.two_flights
            team_env = cenv._team_env(nb, nr)
            gap = args.start_ft or 40000 / FT_TO_M
            team_env._get_initial_conditions = lambda: formation_start(team_env, layout, gap, bool(args.two_flights))
        obs, _ = cenv.reset(seed=args.seed + ep)
        if args.start_ft is not None:
            # Correct the flat-earth placement using JSBSim's measured ECEF separation.
            gap *= args.start_ft / cenv._start_dist
            obs, _ = cenv.reset(seed=args.seed + ep)
        env = cenv.env
        display_formation = cenv.formation
        if display_formation is not None and not args.training_links:
            display_formation = StrictViewerFormation(env, weight=0.0)
        header = (f"bolum {ep + 1}: {nb}v{nr} | seed {args.seed + ep} | "
                  f"baslangic {env._active_ic_kind}/{env._active_ic_mode} | "
                  f"en yakin rakip {cenv._start_dist:.0f} ft | kirmizi {cenv.red['name']}")
        header += f" | red commander: {cenv._red_cmd_kind}"
        print(header)
        rr.log("telemetri/olaylar", rr.TextLog(header))
        rr.log("radar", rr.Clear(recursive=True))
        for n in env.sim_agents:
            rr.log(f"radar/{n}/model", rr.Asset3D(path=str(model_path)))

        trails, origin, alive_before, step, done = {}, None, set(env._alive), 0, False
        t_start = time.time()
        # Render each physics frame while CommanderEnv handles both teams and history.
        physics_step = env.step
        positions = {}
        links_visible = False

        def draw_links():
            nonlocal links_visible
            lines, colors = formation_lines(display_formation, positions)
            if lines:
                rr.log("radar/formasyon", rr.LineStrips3D(
                    lines, colors=colors, radii=rr.Radius.ui_points(2.0)))
            elif links_visible:
                rr.log("radar/formasyon", rr.Clear(recursive=False))
            links_visible = bool(lines)

        def render_step(acts):
            nonlocal step, clock, origin, alive_before
            result = physics_step(acts)
            step += 1
            clock += 1

            for n in sorted(alive_before - env._alive):
                msg = f"{step:04d} {n} dustu ({env.team[n]})"
                print("   ", msg)
                rr.log("telemetri/olaylar", rr.TextLog(msg, level=rr.TextLogLevel.WARN))
                for part in ("model", "koni", "etiket", "dubins"):
                    rr.log(f"radar/{n}/{part}", rr.Clear(recursive=False))
            alive_before = set(env._alive)
            positions.clear()

            for n in env.sim_agents:
                if n not in env._alive:
                    continue
                f = env.fdms[n]
                p = read_pose(f)
                if origin is None:
                    origin = (p["lat"], p["lon"])
                lon_to_m = LAT_TO_M * np.cos(np.radians(origin[0]))
                xyz = [(p["lon"] - origin[1]) * lon_to_m, (p["lat"] - origin[0]) * LAT_TO_M, p["alt_m"]]
                positions[n] = xyz
                is_nav = ccfg.nav_enabled and env.team[n] == "blue" and cenv._navigating.get(n, False)
                color = PURPLE if is_nav else (BLUE if env.team[n] == "blue" else RED)
                rr.log(f"radar/{n}/model", rr.Transform3D(
                    translation=xyz,
                    rotation=rr.Quaternion(xyzw=aircraft_quat(p["roll"], p["pitch"], p["yaw"])),
                    scale=GLB_TO_M * args.model_scale,
                ))
                trails.setdefault(n, []).append(xyz)
                if trail_steps:
                    del trails[n][:-trail_steps]
                if len(trails[n]) > 2:
                    rr.log(f"radar/{n}/rota", rr.LineStrips3D([trails[n]], colors=[color]))
                if is_nav and step == 1 and cenv._nav_followers[n].plan is not None:
                    pts_xyz = _dubins_xyz(cenv._nav_followers[n].plan, origin, lon_to_m)
                    rr.log(f"radar/{n}/dubins", rr.LineStrips3D(
                        [pts_xyz], colors=[PURPLE], radii=rr.Radius.ui_points(2.5)
                    ))
                if args.labels:
                    if is_nav:
                        text = f"{n} [NAV V={cenv._nav_followers[n].v_plan:.0f}]"
                    else:
                        tgt = env._targets.get(n)
                        kill = env._kill_ctr.get((n, tgt), 0) if tgt else 0
                        text = f"{n} -> {tgt}  kill {kill:.1f}/{env.tracking_steps_to_win}"
                    rr.log(f"radar/{n}/etiket", rr.Points3D(
                        [[xyz[0], xyz[1], xyz[2] + 70.0]], colors=[color], radii=[1.5], labels=[text]
                    ))
                nose = nose_ned(f["attitude/phi-rad"], f["attitude/pitch-rad"], f["attitude/psi-rad"])
                rr.log(f"radar/{n}/koni", rr.LineStrips3D(
                    cone_strips(xyz, [nose[1], nose[0], -nose[2]], env.WEZ_MIN_FT, env.WEZ_MAX_FT, env.KILL_CONE_DEG),
                    colors=[color],
                ))
            draw_links()
            st = env.team_stats
            nav_cnt = sum(1 for b in env.blue if b in env._alive and cenv._navigating.get(b, False))
            rr.log("telemetri/metin", rr.TextLog(
                f"Adim {clock:05d} ({env._sim_time():.0f} s) | {nb}v{nr} | mavi kill {st['blue_kills']} "
                f"kayip {st['blue_lost']} (nav {nav_cnt}) | kirmizi kill {st['red_kills']} kayip {st['red_lost']} "
                f"| dost carpisma {st.get('blue_friendly_collisions', 0)}/{st.get('red_friendly_collisions', 0)}"
            ))
            if args.speed > 0 and args.save is None:
                time.sleep(max(0.0, t_start + step / 15.0 / args.speed - time.time()))
            return result

        env.step = render_step
        try:
            while not done and env.agents:
                action = net.act(obs, deterministic=args.deterministic, allow_nav=not args.no_nav)
                obs, _, done, truncated, _ = cenv.step(action)
                done = done or truncated
                # FormationReward updates after the last physics frame of each decision.
                if display_formation is not None and not args.training_links and not done:
                    display_formation.step()
                draw_links()
                if display_formation is not None and (display_formation.open or display_formation.window_s == env._sim_time()):
                    members = " | ".join(", ".join(display_formation.own[i] for i in g) for g in sorted(display_formation.groups))
                    metric = "Q_train" if args.training_links else "Q_strict"
                    status = f"{members or 'grup yok'} | {metric}={display_formation.q:.3f}" if display_formation.open else "degerlendirme bitti"
                    msg = f"{env._sim_time():.0f}s | {status}"
                    rr.log("telemetri/formasyon", rr.TextLog(msg))
                    print("Formasyon:", msg)
                # Log fresh purple Dubins paths on this decision tick
                if origin is not None and ccfg.nav_enabled:
                    lon_to_m = LAT_TO_M * np.cos(np.radians(origin[0]))
                    for b in env.blue:
                        if b in env._alive and cenv._navigating.get(b, False) and cenv._nav_followers[b].plan is not None:
                            pts_xyz = _dubins_xyz(cenv._nav_followers[b].plan, origin, lon_to_m)
                            rr.log(f"radar/{b}/dubins", rr.LineStrips3D(
                                [pts_xyz], colors=[PURPLE], radii=rr.Radius.ui_points(2.5)
                            ))
                        else:
                            rr.log(f"radar/{b}/dubins", rr.Clear(recursive=False))

        finally:
            env.step = physics_step

        outcome = team_outcome(env.team_stats, nb, nr)
        print(f"  -> {outcome} after {env._sim_time():.0f} s, {env.team_stats}")


if __name__ == "__main__":
    main()
