"""Watch a 2v2 in Rerun: two blue aircraft fly --blue, two red aircraft fly --red.

    PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m tasks.dogfight_sf_scratch.watch_2v2 \
        --blue a.pt --red b.pt [--config exp21_stage1_4_stage4] [--ic neutral] [--episodes 5]

Viewer only; it does not train or score anything. The policies were trained 1v1, so each aircraft
sees only its own target in the observation (the extra-enemy and friend slots stay empty, as in
training): this is two 1v1 fights in the same sky, the aircraft only interact through targeting,
kills and collisions. Each aircraft targets the nearest living enemy (with hysteresis so it does not
flip between two similar ranges). Kill rule of the config (engagement_rules v2: 500-3000 ft, nose
within 3 deg, target's nose at least opp_lock_deg away, tracking_steps_to_win consecutive steps; v1:
<3000 ft, 15 deg), counted for the shooter's current target. A killed aircraft, two aircraft closer
than 200 ft (collision) and an aircraft below 1000 ft (crash) leave the fight. The episode ends when a
team is gone or after 180 s. JSBSim set up and stepped as base_env.py (60 Hz x 4 substeps, actuator
lag alpha 0.25). Only v2 / v3 policies (no legacy checkpoints).
"""

import argparse
import time
from pathlib import Path

import jsbsim
import numpy as np

from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.observation import ObservationBuilder, geometry, nose_ned, read_state, relative_ned
from tasks.dogfight_sf_scratch.policy_net import load_policy
from tasks.dogfight_sf_scratch.watch import LAT_TO_M, aircraft_quat, cone_strips, read_pose

jsbsim.FGJSBBase().debug_lvl = 0
REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_HZ, SUBSTEPS, ALPHA = 60, 4, 0.25
MAX_STEPS = 2700  # 180 s at 15 Hz, as the env's truncation
COLLISION_FT, FLOOR_FT = 200.0, 1000.0
SWITCH_RATIO = 0.8  # switch target only if another enemy is 20% closer
COLORS = {"mavi1": [100, 150, 255], "mavi2": [60, 220, 255], "kirmizi1": [255, 50, 50], "kirmizi2": [255, 150, 60]}
TEAM = {"mavi1": "mavi", "mavi2": "mavi", "kirmizi1": "kirmizi", "kirmizi2": "kirmizi"}


def make_fdm(ic):
    fdm = jsbsim.FGFDMExec(None)
    fdm.load_model("f16")
    fdm.set_dt(1.0 / SIM_HZ)
    fdm["ic/lat-geod-deg"], fdm["ic/long-gc-deg"] = ic["lat"], ic["long"]
    fdm["ic/h-sl-ft"], fdm["ic/vc-kts"] = ic["alt"], ic["vc"]
    fdm["ic/theta-deg"], fdm["ic/phi-deg"], fdm["ic/psi-true-deg"] = 0.0, 0.0, ic["yaw"]
    fdm["propulsion/engine[0]/set-running"] = 1
    fdm.run_ic()
    fdm["fcs/gear-cmd-norm"] = 0.0
    for i in range(3):
        fdm[f"gear/unit[{i}]/pos-norm"] = 0.0
    return fdm


def initial_conditions(mode, rng, sep_ft=14600.0):
    """Blue pair south heading north, red pair north heading south, the teams sep_ft apart and the
    wingmen ~6000 ft apart (neutral); or random positions / headings in a ~12 nm box (random)."""
    lat0, lon0 = 37.6190, -122.3749
    alt = rng.uniform(12000.0, 18000.0)
    out = {}
    if mode == "neutral":
        ft_per_deg = LAT_TO_M / 0.3048
        lat_off, lon_off = sep_ft / 2.0 / ft_per_deg, 3000.0 / (ft_per_deg * np.cos(np.radians(lat0)))
        for name, lat, yaw, side in (("mavi1", lat0 - lat_off, 0.0, -1), ("mavi2", lat0 - lat_off, 0.0, 1),
                                     ("kirmizi1", lat0 + lat_off, 180.0, -1), ("kirmizi2", lat0 + lat_off, 180.0, 1)):
            out[name] = {"lat": lat, "long": lon0 + side * lon_off, "alt": alt * rng.uniform(0.9, 1.1),
                         "vc": rng.uniform(350.0, 450.0), "yaw": yaw + rng.uniform(-10.0, 10.0)}
    else:
        for name in COLORS:
            out[name] = {"lat": lat0 + rng.uniform(-0.1, 0.1), "long": lon0 + rng.uniform(-0.1, 0.1),
                         "alt": alt * rng.uniform(0.8, 1.2), "vc": rng.uniform(350.0, 450.0), "yaw": rng.uniform(0.0, 360.0)}
    return out


def kill_step_ok(own, tgt, rules, cfg, opp_lock):
    nose = rules == "v2"
    g = geometry(own, tgt, nose=nose)
    ata, tgt_ata = np.degrees(g["ata"]), 180.0 - np.degrees(g["aa"])
    if rules == "v2":
        return 500.0 <= g["dist"] < 3000.0 and ata < 3.0 and tgt_ata >= opp_lock
    return g["dist"] < 3000.0 and ata < 15.0 and tgt_ata >= 15.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blue", required=True, help="policy of both blue aircraft (v2 / v3 .pt)")
    ap.add_argument("--red", required=True, help="policy of both red aircraft (v2 / v3 .pt)")
    ap.add_argument("--config", default="exp21_stage1_4_stage4", help="config for the observation and the kill rule")
    ap.add_argument("--ic", default="neutral", choices=["neutral", "random"])
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--sep-ft", type=float, default=14600.0, help="neutral start: distance between the two teams (ft)")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS,
                    help="episode cap in steps (15 per s; default 2700 = 180 s); 0 = no cap, the episode ends only when a team is gone")
    ap.add_argument("--speed", type=float, default=2.0, help="2.0 = test.py pacing, 1.0 = real time, 0 = as fast as possible")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--no-viewer", action="store_true")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config, eval_only=True)
    rules = cfg.engagement_rules
    opp_lock = cfg.opp_lock_deg if cfg.opp_lock_deg is not None else 10.0
    steps_to_win = cfg.tracking_steps_to_win
    pols = {"mavi": load_policy(args.blue), "kirmizi": load_policy(args.red)}
    pname = {"mavi": Path(args.blue).stem, "kirmizi": Path(args.red).stem}

    rr = None
    if not args.no_viewer:
        import rerun as rr

        rr.init("F16_Dogfight_2v2", spawn=True)
        rr.log("bilgi", rr.TextDocument(f"MAVI: {args.blue}\nKIRMIZI: {args.red}\nconfig: {args.config}"), static=True)

    rng = np.random.default_rng(args.seed)
    tally = {}
    clock = 0
    for ep in range(args.episodes):
        ics = initial_conditions(args.ic, rng, args.sep_ft)
        ac = {}
        for name, ic in ics.items():
            ac[name] = {"fdm": make_fdm(ic), "alive": True, "act": [0.0, 0.0, -1.0, 0.0], "kill": 0, "target": None,
                        "builder": ObservationBuilder(cfg.temporal_stack_lags, dt=SUBSTEPS / SIM_HZ, version=cfg.obs_version),
                        "trail": []}
        origin, events, step = None, [], 0
        if rr is not None:
            for name in ac:
                rr.log(f"radar/{name}/model", rr.Asset3D(path=str(REPO_ROOT / "static/f16.glb")))
                rr.log(f"radar/{name}/rota", rr.Clear(recursive=False))
        while args.max_steps <= 0 or step < args.max_steps:
            states = {n: read_state(a["fdm"]) for n, a in ac.items() if a["alive"]}
            # targets: nearest living enemy, with hysteresis
            for n, a in ac.items():
                if not a["alive"]:
                    continue
                enemies = [m for m in states if TEAM[m] != TEAM[n]]
                if not enemies:
                    a["target"] = None
                    continue
                d = {m: np.linalg.norm(relative_ned(states[n], states[m])) for m in enemies}
                best = min(d, key=d.get)
                if a["target"] not in d or d[best] < SWITCH_RATIO * d[a["target"]]:
                    if a["target"] != best:
                        a["builder"].reset()  # a new target: no lag history / rates of the old one
                    a["target"] = best
            if any(TEAM[n] == "mavi" for n in states) is False or any(TEAM[n] == "kirmizi" for n in states) is False:
                break
            # actions, actuator lag, integration
            for n, a in ac.items():
                if not a["alive"]:
                    continue
                obs = a["builder"].build(states[n], states[a["target"]])
                act = np.clip(np.asarray(pols[TEAM[n]].predict(obs, deterministic=args.deterministic)[0], dtype=np.float32), -1, 1)
                act = np.concatenate([act, np.zeros(4 - len(act), dtype=np.float32)]) if len(act) < 4 else act
                for i in range(4):
                    a["act"][i] = ALPHA * float(act[i]) + (1.0 - ALPHA) * a["act"][i]
                f = a["fdm"]
                f["fcs/aileron-cmd-norm"], f["fcs/elevator-cmd-norm"] = a["act"][0], a["act"][1]
                f["fcs/throttle-cmd-norm[0]"] = (a["act"][2] + 1.0) / 2.0
                f["fcs/rudder-cmd-norm"] = a["act"][3]
            for _ in range(SUBSTEPS):
                for a in ac.values():
                    if a["alive"]:
                        a["fdm"].run()
            step += 1
            clock += 1
            states = {n: read_state(a["fdm"]) for n, a in ac.items() if a["alive"]}
            # kills (on the current target), collisions, crashes
            dead = set()
            for n, a in ac.items():
                if not a["alive"] or a["target"] not in states:
                    continue
                ok = kill_step_ok(states[n], states[a["target"]], rules, cfg, opp_lock)
                a["kill"] = a["kill"] + 1 if ok else max(0, a["kill"] - 1)
                if a["kill"] >= steps_to_win:
                    dead.add(a["target"])
                    events.append(f"{step:04d} {n} vurdu {a['target']}")
                    a["kill"] = 0
            names = list(states)
            for i, n in enumerate(names):
                for m in names[i + 1:]:
                    if np.linalg.norm(relative_ned(states[n], states[m])) < COLLISION_FT:
                        dead |= {n, m}
                        events.append(f"{step:04d} carpisma {n} - {m}")
                if states[n]["alt"] < FLOOR_FT:
                    dead.add(n)
                    events.append(f"{step:04d} {n} yere carpti")
            for n in dead:
                ac[n]["alive"] = False
                if rr is not None:
                    for part in ("model", "koni", "etiket"):
                        rr.log(f"radar/{n}/{part}", rr.Clear(recursive=False))
                    rr.log("telemetri/olaylar", rr.TextLog(events[-1] if events else n, level=rr.TextLogLevel.WARN))
            if rr is not None:
                for n, a in ac.items():
                    if not a["alive"]:
                        continue
                    p = read_pose(a["fdm"])
                    if origin is None:
                        origin = (p["lat"], p["lon"])
                    lon_to_m = LAT_TO_M * np.cos(np.radians(origin[0]))
                    xyz = [(p["lon"] - origin[1]) * lon_to_m, (p["lat"] - origin[0]) * LAT_TO_M, p["alt_m"]]
                    rr.log(f"radar/{n}/model", rr.Transform3D(translation=xyz, rotation=rr.Quaternion(
                        xyzw=aircraft_quat(p["roll"], p["pitch"], p["yaw"])), scale=1.0))
                    a["trail"].append(xyz)
                    if len(a["trail"]) > 2:
                        rr.log(f"radar/{n}/rota", rr.LineStrips3D([a["trail"]], colors=[COLORS[n]]))
                    rr.log(f"radar/{n}/etiket", rr.Points3D([[xyz[0], xyz[1], xyz[2] + 70.0]], colors=[COLORS[n]], radii=[1.5],
                           labels=[f"{n} ({pname[TEAM[n]]}) -> {a['target']}  kill {a['kill']}/{steps_to_win}"]))
                    st = states[n]
                    nose = nose_ned(st["phi"], st["theta"], st["psi"])
                    rr.log(f"radar/{n}/koni", rr.LineStrips3D(
                        cone_strips(xyz, [nose[1], nose[0], -nose[2]], 500.0 if rules == "v2" else 0.0, 3000.0, 3.0 if rules == "v2" else 15.0),
                        colors=[COLORS[n]]))
                alive = " ".join(f"{n}:{'+' if a['alive'] else 'x'}" for n, a in ac.items())
                rr.log("telemetri/metin", rr.TextLog(f"Adim {clock:05d} | {alive} | "
                       + " | ".join(f"{n}->{a['target']} kill {a['kill']}" for n, a in ac.items() if a["alive"])))
            if args.speed > 0:
                time.sleep(1.0 / 15.0 / args.speed)
        blue = sum(a["alive"] for n, a in ac.items() if TEAM[n] == "mavi")
        red = sum(a["alive"] for n, a in ac.items() if TEAM[n] == "kirmizi")
        result = "MAVI kazandi" if red == 0 and blue > 0 else ("KIRMIZI kazandi" if blue == 0 and red > 0 else
                 ("ikisi de yok oldu" if blue == 0 and red == 0 else "sure doldu"))
        tally[result] = tally.get(result, 0) + 1
        print(f"episode {ep + 1}/{args.episodes} ({args.ic}): {result} after {step} steps (mavi {blue}, kirmizi {red} kaldi)")
        for e in events:
            print("   ", e)
    print("2v2:", tally)


if __name__ == "__main__":
    main()
