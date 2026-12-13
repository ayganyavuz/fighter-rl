"""Watch Exp 22 training episodes in Rerun: TeamDogfightEnv itself, set up as in training from a team config.

    PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m tasks.dogfight_sf_scratch.watch_team \
        [--config exp22_team] [--blue POLICY] [--pool DIR] [--scenario 2v2] [--red-kind bots] [--episodes 5]

The scenario (team sizes), the team start, the red team (league snapshot / anchor checkpoint / scripted
bots, red_mix), target assignment, rewards and the end of the episode are the env's, exactly as in
training. The blue aircraft fly --blue (default: the config's init_from_checkpoint, the policy training
starts from), stochastic like the training samples unless --deterministic. The league pool is --pool (a
training run's opponent_pool/), default a pool holding only the warm-start policy (training at step 0).
Label per aircraft: name, policy / bot behavior, designated target, kill counter on it, and for blues the
episode reward so far.
"""

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config, team_zeroes_inputs
from tasks.dogfight_sf_scratch.observation import nose_ned
from tasks.dogfight_sf_scratch.policy_net import load_policy
from tasks.dogfight_sf_scratch.observation import DEFAULT_LAGS
from tasks.dogfight_sf_scratch.team_dogfight import TeamDogfightEnv, team_start_policy
from tasks.dogfight_sf_scratch.team_env_wrapper import MAX_SIDE, parse_scenarios, team_outcome
from tasks.dogfight_sf_scratch.watch import GLB_TO_M, LAT_TO_M, aircraft_quat, cone_strips, read_pose

REPO_ROOT = Path(__file__).resolve().parents[2]
BLUE, RED = [100, 150, 255], [255, 50, 50]


def env_kwargs(cfg):
    """The env settings of train.env_kwargs_from_config (not imported: train.py needs sample_factory, which the
    Rerun venv does not have)."""
    return dict(reward_weights=cfg.reward_weights, offensive_gate_outer_ft=cfg.offensive_gate_outer_ft,
                offensive_gate_span_ft=cfg.offensive_gate_span_ft, opponent_behavior=cfg.opponent_behavior,
                symmetric_wez=cfg.symmetric_wez, ic_mode=cfg.ic_mode, temporal_stack_lags=cfg.temporal_stack_lags,
                obs_version=cfg.obs_version, use_rudder=cfg.use_rudder, tracking_steps_to_win=cfg.tracking_steps_to_win,
                engagement_rules=cfg.engagement_rules, opp_lock_deg=cfg.opp_lock_deg,
                proximity_all_aspects=cfg.proximity_all_aspects, collision_risk=cfg.collision_risk,
                # Exp 24.x / 25 settings (defaults = Exp 22); collisions at the evaluation radius
                collision_radius_ft=cfg.eval_radius_ft(), proximity_inner_ft=cfg.proximity_inner_ft,
                proximity_outer_ft=cfg.proximity_outer_ft, cpa_full_ft=cfg.cpa_full_ft, cpa_zero_ft=cfg.cpa_zero_ft,
                bot_wez=cfg.bot_wez, scripted_behaviors=cfg.scripted_behaviors, scripted_weights=cfg.scripted_weights,
                kill_rule=cfg.kill_rule, kill_area_ref_m2=cfg.kill_area_ref_m2)


def warm_start_policy(init_path, lags, zero):
    """The warm-start policy as train.py starts it (zero = team.zero_team_inputs)."""
    policy = load_policy(init_path)
    return team_start_policy(policy, lags) if zero else policy


def warm_start_pool(init_path, lags, zero):
    """A league pool as at training step 0: the warm-start policy as snap_000000000000."""
    pool = tempfile.mkdtemp(prefix="watch_team_pool_")
    warm_start_policy(init_path, lags, zero).save_pt(os.path.join(pool, "snap_000000000000.pt"))
    return pool


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="exp22_team")
    ap.add_argument("--blue", default=None, help="blue policy (default: the config's init_from_checkpoint)")
    ap.add_argument("--pool", default=None, help="league pool dir (default: only the warm-start policy)")
    ap.add_argument("--scenario", default=None, help="force a scenario, e.g. 3v2 (default: the config's mix)")
    ap.add_argument("--red-kind", default=None, choices=TeamDogfightEnv.RED_KINDS, help="force the red team kind")
    ap.add_argument("--ic-mode", default=None, choices=("random", "neutral", "offensive", "defensive", "mixed"),
                    help="the formation layout (neutral = the teams 10000-40000 ft apart, head-on)")
    ap.add_argument("--team-sep-ft", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                    help="head-on (neutral) formation start: distance between the team centres, e.g. 100000 120000 "
                    "(default 10000-40000; the nearest enemy beyond 150000 ft is out of bounds)")
    ap.add_argument("--wing-ft", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                    help="formation starts: spacing between wingmen at 3 a side, x sqrt(team size / 3) (default 1500-6000)")
    ap.add_argument("--formation", default=None, choices=("simple", "tactical"),
                    help="formation starts: tactical = flights of 2-4 in combat formations (wall, box, wedge, ...)")
    ap.add_argument("--flight-gap-ft", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                    help="tactical starts: distance between flight centres (default 30000-60000)")
    ap.add_argument("--oob-ft", type=float, default=None,
                    help="out of bounds when the nearest enemy is farther (default 150000, as in training)")
    ap.add_argument("--ic-kind", default=None, choices=TeamDogfightEnv.IC_KINDS, help="force the start kind (Exp 25)")
    ap.add_argument("--red-anchor", default=None, help="one checkpoint flying the whole red team (team inputs zeroed, "
                    "as the training anchors); implies --red-kind anchors")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--model-scale", type=float, default=1.0,
                    help="F-16 model size in the scene, x true size (default 1 = real 15 m; e.g. 5 to see it from far)")
    ap.add_argument("--model", default=None, help="aircraft model (default the first present of static/f16_gearup_light.glb, "
                    "f16_gearup.glb, f16_light.glb, f16.glb; make the light one with tasks.dogfight_sf_scratch.light_glb)")
    ap.add_argument("--trail-s", type=float, default=8.0, help="length of the trails in seconds (0 = whole episode)")
    ap.add_argument("--speed", type=float, default=2.0, help="2.0 = test.py pacing, 1.0 = real time, 0 = as fast as possible")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--no-viewer", action="store_true")
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    if cfg.team is None:
        raise SystemExit(f"{args.config} is not a team config")
    team_cfg = dict(cfg.team)
    zero = team_zeroes_inputs(team_cfg)
    del team_cfg["zero_team_inputs"]
    team_cfg.pop("red_history", None)  # the viewer flies its own pool, the earlier stages' pools may not be here
    team_cfg.pop("pool_history", None)
    scenarios, weights = parse_scenarios(team_cfg.pop("scenarios"), MAX_SIDE, MAX_SIDE)
    if args.scenario:
        scenarios, weights = parse_scenarios({args.scenario: 1.0}, MAX_SIDE, MAX_SIDE)
    if args.red_kind:
        team_cfg["red_mix"] = {args.red_kind: 1.0}
    if args.red_anchor:
        team_cfg["red_mix"], team_cfg["red_anchor_paths"] = {"anchors": 1.0}, [args.red_anchor]
        team_cfg["red_team_anchor_paths"], team_cfg["red_single_anchor_paths"] = [], []
    team_cfg["red_deterministic"] = args.deterministic
    if args.ic_kind:
        team_cfg["ic_mix"] = {args.ic_kind: 1.0}
    lags = cfg.temporal_stack_lags or DEFAULT_LAGS
    blue_path = args.blue or cfg.init_from_checkpoint
    # the warm-start policy as training starts it; a team-trained --blue as it is
    blue = load_policy(blue_path) if args.blue else warm_start_policy(blue_path, lags, zero)
    pool = args.pool or warm_start_pool(cfg.init_from_checkpoint, lags, zero)
    kw = env_kwargs(cfg)
    if args.ic_mode:
        kw["ic_mode"] = args.ic_mode
    envs = {s: TeamDogfightEnv(n_blue=s[0], n_red=s[1], red_pool_dir=pool, info_mode="episode", **team_cfg, **kw)
            for s in scenarios}
    for e in envs.values():
        if args.team_sep_ft:
            e.neutral_sep_ft = tuple(args.team_sep_ft)
        if args.wing_ft:
            e.formation_wing_ft = tuple(args.wing_ft)
        if args.formation:
            e.formation_style = args.formation
        if args.flight_gap_ft:
            e.flight_gap_ft = tuple(args.flight_gap_ft)
        if args.oob_ft:
            e.out_of_bounds_ft = args.oob_ft

    rr = None
    if not args.no_viewer:
        import rerun as rr

        rr.init("F16_Dogfight_Team", spawn=True)
        rr.log("bilgi", rr.TextDocument(f"config: {args.config}\nMAVI: {blue_path}\nlig havuzu: {pool}"), static=True)

    model = Path(args.model) if args.model else next(
        (p for p in (REPO_ROOT / "static/f16_gearup_light.glb", REPO_ROOT / "static/f16_gearup.glb", REPO_ROOT / "static/f16_light.glb",
         REPO_ROOT / "static/f16.glb") if p.exists()))  # gear up and light when present
    trail_steps = int(args.trail_s * 15) if args.trail_s > 0 else None
    np.random.seed(args.seed)
    tally, clock = {}, 0
    for ep in range(args.episodes):
        scenario = scenarios[np.random.choice(len(scenarios), p=weights)]
        env = envs[scenario]
        obs, _ = env.reset()
        if env._red_kind == "bots":
            red_label = {r: f"bot {b}" for r, (b, _) in env._red_bots.items()}
        else:
            red_label = {r: f"{env._red_kind}: {Path(env._red_policy_path).stem}" for r in env.red}
        label = {**{b: Path(blue_path).stem for b in env.blue}, **red_label}
        if env.flights:  # tactical formation starts: the flight of every aircraft
            label = {a: f"{v} | kol {env.flights[a]}" if a in env.flights else v for a, v in label.items()}
            print("   kollar:", sorted(set(env.flights.values())))
        header = (f"bolum {ep + 1}: {scenario[0]}v{scenario[1]} | baslangic {env._active_ic_mode} | "
                  f"kirmizi {env._red_kind} ({next(iter(red_label.values()))})")
        print(header)
        totals, trails, origin, alive_before, step = {b: 0.0 for b in env.blue}, {}, None, set(env._alive), 0
        if rr is not None:
            rr.log("telemetri/olaylar", rr.TextLog(header))
            # every aircraft of the previous episode goes, not only this scenario's names (a 3v2 leaves
            # agent_4 / agent_5 behind in a following 2v1, and agent_3 changes team between scenarios)
            rr.log("radar", rr.Clear(recursive=True))
            for n in env.sim_agents:
                rr.log(f"radar/{n}/model", rr.Asset3D(path=str(model)))
        t_start = time.time()
        while env.agents:
            actions = {a: blue.predict(obs[a], deterministic=args.deterministic)[0] for a in env.agents}
            obs, rewards, _, _, _ = env.step(actions)
            step += 1
            clock += 1
            for b, r in rewards.items():
                totals[b] += r
            for n in sorted(alive_before - env._alive):
                msg = f"{step:04d} {n} dustu ({label[n]})"
                print("   ", msg)
                if rr is not None:
                    rr.log("telemetri/olaylar", rr.TextLog(msg, level=rr.TextLogLevel.WARN))
                    for part in ("model", "koni", "etiket"):
                        rr.log(f"radar/{n}/{part}", rr.Clear(recursive=False))
            alive_before = set(env._alive)
            if rr is not None:
                for n in env.sim_agents:
                    if n not in env._alive:
                        continue
                    f = env.fdms[n]
                    p = read_pose(f)
                    if origin is None:
                        origin = (p["lat"], p["lon"])
                    lon_to_m = LAT_TO_M * np.cos(np.radians(origin[0]))
                    xyz = [(p["lon"] - origin[1]) * lon_to_m, (p["lat"] - origin[0]) * LAT_TO_M, p["alt_m"]]
                    color = BLUE if env.team[n] == "blue" else RED
                    rr.log(f"radar/{n}/model", rr.Transform3D(translation=xyz, rotation=rr.Quaternion(
                        xyzw=aircraft_quat(p["roll"], p["pitch"], p["yaw"])), scale=GLB_TO_M * args.model_scale))
                    trails.setdefault(n, []).append(xyz)
                    if trail_steps:  # only the last trail_s seconds: re-logging the whole trail every step grows as steps^2
                        del trails[n][:-trail_steps]
                    if len(trails[n]) > 2:
                        rr.log(f"radar/{n}/rota", rr.LineStrips3D([trails[n]], colors=[color]))
                    tgt = env._targets.get(n)
                    kill = env._kill_ctr.get((n, tgt), 0) if tgt else 0
                    text = f"{n} ({label[n]}) -> {tgt}  kill {kill}/{env.tracking_steps_to_win}"
                    if n in totals:
                        text += f"  toplam {totals[n]:.0f}"
                    rr.log(f"radar/{n}/etiket", rr.Points3D([[xyz[0], xyz[1], xyz[2] + 70.0]], colors=[color], radii=[1.5],
                           labels=[text]))
                    nose = nose_ned(f["attitude/phi-rad"], f["attitude/pitch-rad"], f["attitude/psi-rad"])
                    rr.log(f"radar/{n}/koni", rr.LineStrips3D(
                        cone_strips(xyz, [nose[1], nose[0], -nose[2]], env.WEZ_MIN_FT, env.WEZ_MAX_FT, env.KILL_CONE_DEG),
                        colors=[color]))
                st = env.team_stats
                rr.log("telemetri/metin", rr.TextLog(
                    f"Adim {clock:05d} ({env._sim_time():.0f} s) | {scenario[0]}v{scenario[1]} | mavi kill {st['blue_kills']} "
                    f"kayip {st['blue_lost']} | kirmizi kill {st['red_kills']} kayip {st['red_lost']} | dost carpisma "
                    f"{st['friendly_collisions']} | " + " ".join(f"{b}:{totals[b]:.0f}" for b in env.blue)))
            if args.speed > 0:  # pace on the wall clock: a large scene's step itself takes 20-50 ms
                time.sleep(max(0.0, t_start + step / 15.0 / args.speed - time.time()))
        outcome = team_outcome(env.team_stats, *scenario)
        tally[outcome] = tally.get(outcome, 0) + 1
        print(f"  -> {outcome} after {env._sim_time():.0f} s, {env.team_stats}, blue rewards "
              f"{ {b: round(v) for b, v in totals.items()} }")
    print(tally)


if __name__ == "__main__":
    main()
