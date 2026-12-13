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

from tasks.dogfight.han_bot import is_han
from tasks.dogfight_sf_scratch.aml_bot import bot_mode_name, is_aml
from tasks.dogfight_sf_scratch.pursuit_bot import PURSUIT_BEHAVIORS
from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.eval_matchups import classify
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.observation import LEGACY_DIMS, geometry, nose_ned, read_state, relative_ned
from tasks.dogfight_sf_scratch.policy_net import load_policy
from tasks.dogfight_sf_scratch.presented_area import presented_area_m2

REPO_ROOT = Path(__file__).resolve().parents[2]
BLUE, RED = [100, 150, 255], [255, 50, 50]
MAX_STEPS = 3000
LAT_TO_M = 111320.0
GLB_TO_M = 0.1  # static/f16.glb is in units of 0.1 m (151 units = the F-16's 15.1 m); the scene is in metres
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


def kill_rule(env):
    """(min_ft, max_ft, cone_deg, lock_deg, steps) of the env's engagement rules."""
    if env.engagement_rules == "v2":
        return env.WEZ_MIN_FT, env.WEZ_MAX_FT, env.KILL_CONE_DEG, env.opp_lock_deg, env.tracking_steps_to_win
    return 0.0, 3000.0, 15.0, 15.0, env.tracking_steps_to_win


def update_kill(counter, env, own, other, rule):
    """The env's kill counter for one aircraft (+1 while its nose holds the other inside the cone, in range,
    and the other is not holding it inside the lock angle; -1 otherwise), recomputed here from the states.
    kill_rule "area": the increment is the other's presented area fraction along the line of sight."""
    lo, hi, cone, lock, _ = rule
    g = geometry(own, other, nose=env.engagement_rules == "v2")
    ata, opp_ata = np.degrees(g["ata"]), 180.0 - np.degrees(g["aa"])
    ok = lo <= g["dist"] < hi and ata < cone and opp_ata >= lock
    inc = 1.0
    if ok and getattr(env, "kill_rule", "steps") == "area":
        inc = presented_area_m2(other["phi"], other["theta"], other["psi"], relative_ned(own, other)) / env.kill_area_ref_m2
    return (counter + inc if ok else max(0, counter - 1)), ok


def cone_strips(apex, axis, min_ft, max_ft, cone_deg, n=24):
    """Rings at min / max range and edge lines of the kill cone, in the Rerun scene (metres, ENU)."""
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    u = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    ft, apex = 0.3048, np.asarray(apex, dtype=float)
    ts = np.linspace(0.0, 2.0 * np.pi, n + 1)

    def ring(d_ft):
        d = d_ft * ft
        return [apex + axis * d + (u * np.cos(t) + v * np.sin(t)) * d * np.tan(np.radians(cone_deg)) for t in ts]

    r0, r1 = ring(min_ft), ring(max_ft)
    return [r0, r1] + [[r0[k], r1[k]] for k in range(0, n, n // 8)]


def act_str(a):
    """test.py's [elevator, aileron, throttle] text."""
    return f"[{a[1]:+.2f}, {a[0]:+.2f}, {a[2]:+.2f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blue", required=True, help="agent_1's policy: a v2 .pt or an old pre-v2 checkpoint")
    ap.add_argument("--red", required=True, help="agent_2's policy: a v2 .pt or an old pre-v2 checkpoint, or a Han et al. "
                    "decision-tree bot han_<SP><ES><YY> (e.g. han_111, see HAN_BASELINE.md), or aml_b (AML_BASELINE.md), or pure_pursuit / lead_pursuit "
                    "(pursuit_bot.py); bots kill with our rule")
    ap.add_argument("--config", default="stage1_4_stage4", help="config for the env settings (reward weights, obs, rudder)")
    ap.add_argument("--ic", default="mixed", choices=["random", "neutral", "offensive", "defensive", "mixed", "han"])
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--model-scale", type=float, default=1.0,
                    help="F-16 model size in the scene, x true size (default 1 = real 15 m; e.g. 5 to see it from far)")
    ap.add_argument("--speed", type=float, default=2.0,
                    help="playback speed; the default 2.0 is test.py's pacing (sleep 4/120 per step), "
                    "1.0 = real time (15 steps/s), 0 = as fast as possible")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true", help="both sides play deterministic actions")
    ap.add_argument("--no-viewer", action="store_true", help="no Rerun, just play and print outcomes")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config, eval_only=True)
    han = is_han(args.red) or is_aml(args.red) or args.red in PURSUIT_BEHAVIORS  # a rule-based bot the env flies (dummy opponent), as in eval_han.py
    policies = {"agent_1": load_policy(args.blue)}
    if not han:
        policies["agent_2"] = load_policy(args.red)
    legacy = {a: p.arch["obs_dim"] for a, p in policies.items() if p.arch["obs_dim"] in LEGACY_DIMS}
    env = SelfPlayDogfightEnv(
        render_mode="none", reward_weights=cfg.reward_weights,
        dummy_opponent=han, opponent_behavior=args.red if han else "straight", symmetric_wez=han,
        offensive_gate_outer_ft=cfg.offensive_gate_outer_ft, offensive_gate_span_ft=cfg.offensive_gate_span_ft,
        ic_mode=args.ic, temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version,
        use_rudder=cfg.use_rudder, tracking_steps_to_win=cfg.tracking_steps_to_win, engagement_rules=cfg.engagement_rules, opp_lock_deg=cfg.opp_lock_deg, proximity_all_aspects=cfg.proximity_all_aspects, collision_risk=cfg.collision_risk, legacy_obs=legacy or None,
        collision_radius_ft=cfg.eval_radius_ft(), proximity_inner_ft=cfg.proximity_inner_ft,
        proximity_outer_ft=cfg.proximity_outer_ft, cpa_full_ft=cfg.cpa_full_ft, cpa_zero_ft=cfg.cpa_zero_ft,
        bot_wez=cfg.bot_wez, kill_rule=cfg.kill_rule, kill_area_ref_m2=cfg.kill_area_ref_m2,
    )

    def act(agent, obs):
        a = np.asarray(policies[agent].predict(obs, deterministic=args.deterministic)[0], dtype=np.float32)
        a = np.clip(a, -1, 1)
        # a pre-rudder policy leaves the rudder centred
        return np.concatenate([a, np.zeros(env.action_dim - len(a), dtype=np.float32)]) if len(a) < env.action_dim else a

    # Rerun scene: line for line the one of tasks/dogfight/test.py (same app id, entity paths, model
    # logging, per-step Transform3D + full trail re-logged each step, telemetry every step (test.py: every 5th), no
    # custom timeline / view coordinates). blue = test.py's agent_0, red = agent_1.
    names = {"agent_1": Path(args.blue).stem, "agent_2": Path(args.red).stem}
    rule = kill_rule(env)
    rr = None
    if not args.no_viewer:
        import rerun as rr

        rr.init("F16_Dogfight_Arena", spawn=True)
        model = next(p for p in (REPO_ROOT / "static/f16_gearup.glb", REPO_ROOT / "static/f16.glb") if p.exists())  # gear up when present
        rr.log("radar/agent_0/model", rr.Asset3D(path=str(model)))
        rr.log("radar/agent_1/model", rr.Asset3D(path=str(model)))
        rr.log("bilgi", rr.TextDocument(f"MAVI (A0): {args.blue}\nKIRMIZI (A1): {args.red}\nconfig: {args.config}"), static=True)

    tally = {}
    clock = 0
    for ep in range(args.episodes):
        np.random.seed(args.seed + ep)
        obs, _ = env.reset()
        origin, trails, last_a, last_b, step = None, {"agent_0": [], "agent_1": []}, None, None, 0
        kill = {"agent_1": 0, "agent_2": 0}
        ret = {"agent_1": 0.0, "agent_2": 0.0}  # episode return of the env's reward (the config's weights)
        while step < MAX_STEPS:
            actions = {"agent_1": act("agent_1", obs["agent_1"])}
            if not han:
                actions["agent_2"] = act("agent_2", obs["agent_2"])
            obs, rewards, terms, truncs, infos = env.step(actions)
            step += 1
            clock += 1
            if infos.get("agent_1", {}).get("reward_components"):
                last_a = infos["agent_1"]
            if infos.get("agent_2", {}).get("reward_components"):
                last_b = infos["agent_2"]
            rew = {a: float(rewards.get(a, 0.0)) for a in ("agent_1", "agent_2")}
            for a in ret:
                ret[a] += rew[a]
            if han:  # the bot's surface commands as its action, and its current maneuver in the label
                f2 = env.fdms["agent_2"]
                actions["agent_2"] = [f2["fcs/aileron-cmd-norm"], f2["fcs/elevator-cmd-norm"], f2["fcs/throttle-cmd-norm[0]"]]
                names["agent_2"] = f"{args.red} ({bot_mode_name(env)})"
            st = {a: read_state(env.fdms[a]) for a in ("agent_1", "agent_2")}
            lock_on = {}
            kill["agent_1"], lock_on["agent_1"] = update_kill(kill["agent_1"], env, st["agent_1"], st["agent_2"], rule)
            kill["agent_2"], lock_on["agent_2"] = update_kill(kill["agent_2"], env, st["agent_2"], st["agent_1"], rule)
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
                            scale=GLB_TO_M * args.model_scale,
                        ),
                    )
                    trails[name].append(xyz[name])
                    if len(trails[name]) > 2:
                        rr.log(f"radar/{name}/rota", rr.LineStrips3D([trails[name]], colors=[color]))
                    # label over the aircraft: checkpoint name + kill progress, in the team colour
                    agent = "agent_1" if name == "agent_0" else "agent_2"
                    rr.log(
                        f"radar/{name}/etiket",
                        rr.Points3D([[xyz[name][0], xyz[name][1], xyz[name][2] + 70.0]],
                                    labels=[f"{names[agent]}  kill {kill[agent]}/{rule[4]}  r {rew[agent]:+.1f}  toplam {ret[agent]:+.0f}"], colors=[color], radii=[1.5]),
                    )
                    # kill cone from the nose (brighter while it holds the other aircraft in it)
                    nose = nose_ned(st[agent]["phi"], st[agent]["theta"], st[agent]["psi"])
                    cone_color = [255, 255, 80] if lock_on[agent] else color
                    rr.log(
                        f"radar/{name}/koni",
                        rr.LineStrips3D(cone_strips(xyz[name], [nose[1], nose[0], -nose[2]], rule[0], rule[1], rule[2]),
                                        colors=[cone_color]),
                    )
                if True:  # telemetry every step (test.py logs every 5th)
                    mesafe_m = float(np.linalg.norm(np.array(xyz["agent_0"]) - np.array(xyz["agent_1"])))
                    odul_0 = rew["agent_1"]
                    log_metni = (
                        f"Adim: {clock:04d} | Mesafe: {mesafe_m:05.0f}m | "
                        f"A0 {names['agent_1']} kill {kill['agent_1']}/{rule[4]} (A-E-T): {poses['agent_0']['kts']:03.0f}kts, {xyz['agent_0'][2]:05.0f}m, Act: {act_str(actions['agent_1'])} | "
                        f"A1 {names['agent_2']} kill {kill['agent_2']}/{rule[4]} (A-E-T): {poses['agent_1']['kts']:03.0f}kts, {xyz['agent_1'][2]:05.0f}m, Act: {act_str(actions['agent_2'])} | "
                        f"Odul A0: {rew['agent_1']:+06.2f} (toplam {ret['agent_1']:+.0f}) | A1: {rew['agent_2']:+06.2f} (toplam {ret['agent_2']:+.0f})"
                    )
                    print(log_metni)
                    rr.log("telemetri/metin", rr.TextLog(log_metni, level=rr.TextLogLevel.INFO))
                    rr.log("telemetri/dogfight/aradaki_mesafe_m", rr.Scalars(mesafe_m))
                    rr.log("telemetri/dogfight/irtifa_A0", rr.Scalars(xyz["agent_0"][2]))
                    rr.log("telemetri/dogfight/irtifa_A1", rr.Scalars(xyz["agent_1"][2]))
                    rr.log("telemetri/dogfight/odul_A0", rr.Scalars(odul_0))
                    rr.log("telemetri/dogfight/odul_A1", rr.Scalars(rew["agent_2"]))
                    rr.log("telemetri/dogfight/toplam_odul_A0", rr.Scalars(ret["agent_1"]))
                    rr.log("telemetri/dogfight/toplam_odul_A1", rr.Scalars(ret["agent_2"]))
                    rr.log("telemetri/dogfight/kill_A0", rr.Scalars(float(kill["agent_1"])))
                    rr.log("telemetri/dogfight/kill_A1", rr.Scalars(float(kill["agent_2"])))
            if args.speed > 0:
                time.sleep(1.0 / 15.0 / args.speed)  # speed 2.0 (default) = test.py's sleep(4/120)
            if any(terms.values()) or any(truncs.values()) or "agent_1" not in obs or (not han and "agent_2" not in obs):
                break
        rc_b = last_b.get("reward_components") if last_b else None
        outcome = classify(last_a["reward_components"], rc_b) if last_a else "truncation"
        tally[outcome] = tally.get(outcome, 0) + 1
        print(f"episode {ep + 1}/{args.episodes} ({args.ic}): {OUTCOME_TEXT.get(outcome, outcome)} after {step} steps")
    print("blue (agent_1) vs red (agent_2):", tally)


if __name__ == "__main__":
    main()
