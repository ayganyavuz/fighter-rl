import argparse
import time
from pathlib import Path
import supersuit as ss
from stable_baselines3 import PPO
import numpy as np
import rerun as rr
from tasks.dogfight.dogfight import SelfPlayDogfightEnv
from tasks.dogfight.han_bot import HAN_VARIANTS, is_han
from tasks.dogfight.noise_config import noise_presets
from tasks.run_metadata import read_run_metadata
from scipy.spatial.transform import Rotation as R
import torch
import zipfile
import io

# PyTorch + SB3 bug fix for Windows (miniz error on ZipExtFile)
_original_torch_load = torch.load
def _patched_torch_load(f, *args, **kwargs):
    if isinstance(f, zipfile.ZipExtFile):
        f = io.BytesIO(f.read())
    return _original_torch_load(f, *args, **kwargs)
torch.load = _patched_torch_load

REPO_ROOT = Path(__file__).resolve().parents[2]

FT_TO_M = 0.3048
GLB_TO_M = 0.1  # static/f16.glb is in units of 0.1 m (151 units = the F-16's 15.1 m); the scene is in metres
BLUE = [100, 150, 255]
RED = [255, 50, 50]
# Health = the env's own leaky WEZ hold counter, counted down: a victory fires
# once the counter exceeds WEZ_HOLD_STEPS, i.e. at WEZ_HOLD_STEPS + 1.
HP_MAX = SelfPlayDogfightEnv.WEZ_HOLD_STEPS + 1


def wez_cone_strips(apex, axis, length_m, half_angle_deg, segments=32, spokes=8):
    """Wireframe cone (base ring + apex spokes) along `axis`, in scene metres."""
    axis = axis / np.linalg.norm(axis)
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    radius = length_m * np.tan(np.radians(half_angle_deg))
    angles = np.linspace(0.0, 2.0 * np.pi, segments + 1)
    ring = apex + axis * length_m + radius * (np.outer(np.cos(angles), u) + np.outer(np.sin(angles), w))
    return [ring] + [[apex, ring[k]] for k in range(0, segments, segments // spokes)]


def in_cone(apex, axis, target, length_m, half_angle_deg):
    los = target - apex
    dist = np.linalg.norm(los)
    if dist == 0.0 or dist >= length_m:
        return False
    cos_angle = np.dot(axis, los) / (np.linalg.norm(axis) * dist)
    return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))) < half_angle_deg


HP_LABEL_OFFSET_M = 200.0


def log_hp_label(name, label, position, hp, color):
    """Health bar as a screen-space text label floating above the aircraft."""
    bar = "#" * hp + "-" * (HP_MAX - hp)
    text = f"{label} [{bar}] {hp}/{HP_MAX}" + (" VURULDU" if hp == 0 else "")
    anchor = np.asarray(position, dtype=float) + [0.0, 0.0, HP_LABEL_OFFSET_M]
    rr.log(f"radar/{name}/hp", rr.Points3D([anchor], radii=-2.0, colors=color, labels=text, show_labels=True))


def latest_checkpoint():
    """Highest-step checkpoint from the most recent run subdirectory."""
    checkpoint_base = REPO_ROOT / "tasks/dogfight/models_checkpoints"
    run_dirs = sorted(checkpoint_base.glob("2*"), reverse=True)
    for run_dir in run_dirs:
        ckpts = list(run_dir.glob("ppo_dogfight_*_steps.zip"))
        if ckpts:
            return str(max(ckpts, key=lambda p: int(p.stem.split("_")[-2])))
    return None


def _agent_format(checkpoint_path):
    """Read use_temporal_stack/temporal_stack_lags from the checkpoint's own
    run config.json, so mismatched-format checkpoints (e.g. Exp 12.2's plain
    112-dim vs Exp 12.3.2's 140-dim additive stack) can be told apart."""
    # Exp 12.3's two runs predate the temporal_stack_lags config field --
    # use_temporal_stack=true but no recorded lags. They used the old 4-frame
    # replace scheme (100,2,1,0), not today's class default (100,3,2,1,0,
    # Exp 12.3.2's additive scheme), so fall back to the historical value.
    LEGACY_LAGS_FALLBACK = (100, 2, 1, 0)
    try:
        cfg = read_run_metadata(str(Path(checkpoint_path).parent))
        use_temporal = bool(cfg.get("use_temporal_stack", False))
        lags = cfg.get("temporal_stack_lags") or (LEGACY_LAGS_FALLBACK if use_temporal else None)
        return use_temporal, lags
    except Exception:
        return False, None


def test_dogfight(
    dummy=True, opponent="straight", checkpoint_a=None, checkpoint_b=None,
    noise="clean", noise_both=False,
    show_wez=False, show_hp=False, stochastic=False, ic=None,
):
    print("Egitilmis Dogfight modeli test ediliyor...")
    # Deterministic by default, matching eval_advanced/eval_winrate; sampling adds
    # the policy's action std on top of its mean, which reads as jitter.
    deterministic = not stochastic

    checkpoint_a = checkpoint_a or latest_checkpoint()
    # Stage 5 noise preset (noise_config.noise_presets). Sensor/control/delay noise
    # targets agent_1 (checkpoint_a, blue); noise_both mirrors it onto agent_2 (red)
    # in RL-vs-RL mode. Wind and turbulence hit both aircraft either way.
    noise_override = noise_presets()[noise]
    if noise_override is not None and noise_both and not dummy and "agent_1" in noise_override:
        noise_override = {**noise_override, "agent_2": dict(noise_override["agent_1"])}
    print(f"Gurultu preset: {noise}" + (" (iki ucak)" if noise_both and not dummy else ""))
    model = None
    model_b = None
    try:
        model = PPO.load(checkpoint_a)
        print(f"Model basariyla yuklendi (agent_0): {checkpoint_a}")
        if not dummy and checkpoint_b:
            model_b = PPO.load(checkpoint_b)
            print(f"Model basariyla yuklendi (agent_1): {checkpoint_b}")
    except Exception as e:
        print(f"Model bulunamadi ({e}), uclaklar rastgele hareket edecek (Dummy Test).")
        model = None

    # Exp 12.3/12.3.2 checkpoints compose their own observation stack
    # (use_temporal_stack) instead of the plain SuperSuit frame_stack_v1 path
    # below. Detect this per-checkpoint so old (Exp <=12.2) and new
    # (temporal-stack) models can be pitted against each other correctly.
    use_temporal_a, lags_a = _agent_format(checkpoint_a) if model else (False, None)
    if model_b is not None:
        use_temporal_b, lags_b = _agent_format(checkpoint_b)
    else:
        # Mirror match (checkpoint_b omitted) or dummy opponent: agent_2 is
        # driven by the same model/format as agent_1, not an independent one.
        use_temporal_b, lags_b = use_temporal_a, lags_a
    temporal_mode = not dummy and (use_temporal_a or use_temporal_b)

    if temporal_mode:
        # One or both sides need the composed stack; SuperSuit's uniform
        # frame_stack_v1 can't produce it, so drive the raw env directly.
        if use_temporal_a and use_temporal_b and tuple(lags_a) != tuple(lags_b):
            raise ValueError(
                f"checkpoint_a and checkpoint_b use different temporal_stack_lags "
                f"({lags_a} vs {lags_b}) -- not supported, pick a shared format."
            )
        lags = tuple(lags_a) if use_temporal_a else tuple(lags_b)
        if not use_temporal_a and tuple(lags[-4:]) != (3, 2, 1, 0):
            raise ValueError(
                f"checkpoint_a is a plain (Exp <=12.2) 112-dim model, but the other "
                f"side's temporal_stack_lags {lags} doesn't end in (3,2,1,0), so its "
                f"last 112 dims aren't the standard [t-3,t-2,t-1,t] block checkpoint_a "
                f"expects -- can't slice a compatible observation for it."
            )
        if not use_temporal_b and checkpoint_b and tuple(lags[-4:]) != (3, 2, 1, 0):
            raise ValueError(
                f"checkpoint_b is a plain (Exp <=12.2) 112-dim model, but the other "
                f"side's temporal_stack_lags {lags} doesn't end in (3,2,1,0), so its "
                f"last 112 dims aren't the standard [t-3,t-2,t-1,t] block checkpoint_b "
                f"expects -- can't slice a compatible observation for it."
            )
        env = SelfPlayDogfightEnv(
            render_mode="debug", dummy_opponent=False,
            stack_size=1, use_temporal_stack=True, temporal_stack_lags=lags,
            noise_override=noise_override,
        )
    else:
        # 1. Ortami baslat. Dummy modunda agent_1 tek RL ajani, agent_2 scripted rakip;
        # bu yuzden ortam egitimle ayni kurulumda calistirilmali. `opponent` sadece dummy
        # modda etkili ("straight" = egitim setup'i, "weaving"/"defensive" = eval-time
        # genelleme problari -- bkz. SelfPlayDogfightEnv._drive_scripted_opponent).
        # Dummy modunda tek RL ajani var; temporal-stack checkpoint'i ise ortam
        # gozlemi kendisi compose ediyor (egitimdeki gibi frame_stack=1).
        dummy_temporal = dummy and use_temporal_a
        # han_<SP><ES><YY> (han_bot.py): eval-only decision-tree opponent. It scores kills like a league
        # opponent (symmetric_wez) and, unless --ic is given, starts from the paper's initial conditions.
        han_opp = dummy and is_han(opponent)
        base_env = SelfPlayDogfightEnv(
            render_mode="debug", dummy_opponent=dummy, opponent_behavior=opponent,
            noise_override=noise_override,
            ic_mode=ic or ("han" if han_opp else "random"), symmetric_wez=han_opp,
            **(
                dict(stack_size=1, use_temporal_stack=True, temporal_stack_lags=tuple(lags_a))
                if dummy_temporal else {}
            ),
        )
        env = ss.black_death_v3(base_env)
        env = ss.frame_stack_v1(env, stack_size=1 if dummy_temporal else 4)
        env = ss.pettingzoo_env_to_vec_env_v1(env)
        env = ss.concat_vec_envs_v1(
            env, num_vec_envs=1, num_cpus=1, base_class="stable_baselines3"
        )

    # 2. Rerun baslatma
    rr.init("F16_Dogfight_Arena", spawn=True)
    wez_len_m = SelfPlayDogfightEnv.WEZ_RANGE_FT * FT_TO_M
    wez_deg = SelfPlayDogfightEnv.WEZ_HALF_ANGLE_DEG
    # Each side's kill progress on the other (env tracking_time), carried over
    # when a step's info lacks it (e.g. a black_death'd agent).
    blue_counter, red_counter = 0, 0
    blue_hp, red_hp = HP_MAX, HP_MAX
    last_pos = {}

    def get_aircraft_quat(roll, pitch, yaw):
        """JSBSim (NED) Euler acilarindan Rerun (ENU) Quaternion'a temiz donusum."""
        base_rot = R.from_euler("x", 90, degrees=True)
        flight_rot = R.from_euler("xyz", [roll, -pitch, 90 - yaw], degrees=True)
        return (flight_rot * base_rot).as_quat()

    rr.log("radar/agent_0/model", rr.Asset3D(path=str(REPO_ROOT / "static/f16.glb")))
    rr.log("radar/agent_1/model", rr.Asset3D(path=str(REPO_ROOT / "static/f16.glb")))

    def temporal_reset():
        obs_dict, _infos = env.reset()
        return obs_dict["agent_1"], obs_dict["agent_2"]

    if temporal_mode:
        obs_a, obs_b = temporal_reset()
    else:
        obs = env.reset()

    ep_start, r_prev = 0, 0.0
    trajectories = {"agent_0": [], "agent_1": []}
    origin_lat = None
    origin_lon = None

    print("Simulasyon basladi! Izlemek icin Rerun motoruna gecin...")

    for step in range(10000):
        if temporal_mode:
            # -112: (not a hardcoded [28:140]) so this stays correct for any
            # richer-format width (140, 168, ...) as long as its lags end in
            # (3,2,1,0) -- already enforced above -- since the trailing 112
            # columns are always exactly [t-3,t-2,t-1,t] regardless of how
            # many longer-lag frames precede them.
            obs_a_in = obs_a if use_temporal_a else obs_a[-112:]
            obs_b_in = obs_b if use_temporal_b else obs_b[-112:]
            action_a, _ = model.predict(obs_a_in, deterministic=deterministic)
            action_b, _ = (model_b if model_b is not None else model).predict(obs_b_in, deterministic=deterministic)
            action = np.stack([action_a, action_b], axis=0)
            obs_dict, rewards_dict, terms_dict, truncs_dict, infos_dict = env.step(
                {"agent_1": action_a, "agent_2": action_b}
            )
            done = any(terms_dict.values()) or any(truncs_dict.values()) or not env.agents
            rewards = [rewards_dict.get("agent_1", 0.0), rewards_dict.get("agent_2", 0.0)]
            infos = [infos_dict.get("agent_1", {}), infos_dict.get("agent_2", {})]
            dones = [done, done]
            if "agent_1" in obs_dict:
                obs_a = obs_dict["agent_1"]
            if "agent_2" in obs_dict:
                obs_b = obs_dict["agent_2"]
        elif model_b is not None:
            action_a, _ = model.predict(obs[0:1], deterministic=deterministic)
            action_b, _ = model_b.predict(obs[1:2], deterministic=deterministic)
            action = np.concatenate([action_a, action_b], axis=0)
            obs, rewards, dones, infos = env.step(action)
        elif model:
            action, _states = model.predict(obs, deterministic=deterministic)
            obs, rewards, dones, infos = env.step(action)
        else:
            action = np.array([env.action_space.sample() for _ in range(env.num_envs)])
            obs, rewards, dones, infos = env.step(action)

        # Episode outcome for the console (and the HP bar in dummy mode). The terminal step's info is
        # overwritten by SuperSuit's reset info, so it is read from the terminal reward (+-100 outcomes with the
        # default weights) and the last logged positions: reward >= +50 our kill; <= -50 ground / collision / the
        # opponent's kill (in dummy mode the scripted opponent's kill otherwise never shows up anywhere).
        end_outcome = None
        r_now = float(np.asarray(rewards).reshape(-1)[0])
        if any(dones):
            # black_death reports done one step after the outcome reward: take the larger of the last two.
            r_end = r_now if abs(r_now) >= abs(r_prev) else r_prev
            p_blue, p_red = last_pos.get("agent_0"), last_pos.get("agent_1")
            ep_len = step - ep_start
            if r_end >= 50.0:
                end_outcome = "victory (bizim kill)"
            elif r_end <= -50.0:
                if p_blue is not None and p_blue[2] < 400.0:
                    end_outcome = "crash (biz yere carptik)"
                elif p_blue is not None and p_red is not None and np.linalg.norm(np.array(p_blue) - np.array(p_red)) < 100.0:
                    end_outcome = "collision (carpisma)"
                else:
                    end_outcome = "defeat (rakip vurdu)"
            elif ep_len >= 2690:
                end_outcome = "timeout (180 sn)"
            else:
                end_outcome = "rakip yere carpti / diger"
            ep_start = step + 1
        r_prev = 0.0 if any(dones) else r_now

        if show_hp:
            blue_info = infos[0] if len(infos) > 0 else {}
            red_info = infos[1] if (not dummy and len(infos) > 1) else {}
            blue_counter = blue_info.get("tracking_time", blue_counter)
            red_counter = red_info.get("tracking_time", red_counter)
            if any(dones):
                # Depending on the wrapper path a kill surfaces either as tracking_time
                # reaching HP_MAX (black_death reports done one step later) or only in
                # the terminal reward_components, SuperSuit having merged the reset
                # info (tracking_time=0) over the terminal one on the done step.
                if blue_info.get("reward_components", {}).get("victory_reward", 0.0) > 0:
                    blue_counter = HP_MAX
                elif red_info.get("reward_components", {}).get("victory_reward", 0.0) > 0:
                    red_counter = HP_MAX
                elif dummy and end_outcome and end_outcome.startswith("defeat"):
                    red_counter = HP_MAX  # dummy mode has no red info: the scripted opponent's kill = our defeat
            kill = "Mavi" if blue_counter >= HP_MAX else ("Kirmizi" if red_counter >= HP_MAX else None)
            blue_hp, red_hp = max(0, HP_MAX - red_counter), max(0, HP_MAX - blue_counter)
            if kill:
                # The kill step may end the episode before positions are logged
                # below, so show the zeroed bar at the aircraft's last position.
                for name, label, hp, color in (("agent_0", "MAVI", blue_hp, BLUE), ("agent_1", "KIRMIZI", red_hp, RED)):
                    if name in last_pos:
                        log_hp_label(name, label, last_pos[name], hp, color)
                print(f"{kill} WEZ kill! Adim: {step}")
                time.sleep(1.0)
            if any(dones):
                blue_counter, red_counter = 0, 0

        if any(dones):
            print(f"bitti! Adim: {step} | Sonuc: {end_outcome} | Ortam sifirlaniyor...")
            trajectories["agent_0"].clear()
            trajectories["agent_1"].clear()
            if temporal_mode:
                obs_a, obs_b = temporal_reset()
            else:
                obs = env.reset()
            origin_lat = None
            last_pos.clear()
            continue

        # Dummy modunda RL ajani agent_0 -> infos[0]; scripted rakip agent_1 ->
        # infos[0]["opponent_debug"]. Self-play modunda iki ajan da kendi info'sundan gelir.
        if dummy:
            info_0 = infos[0]
            info_1 = infos[0]["opponent_debug"]
        else:
            info_0, info_1 = infos[0], infos[1]

        if origin_lat is None:
            origin_lat = info_0["lat"]
            origin_lon = info_0["lon"]

        lat_to_m = 111320.0
        lon_to_m = 111320.0 * np.cos(np.radians(origin_lat))

        if "lon" in info_0:
            x_0 = (info_0["lon"] - origin_lon) * lon_to_m
            y_0 = (info_0["lat"] - origin_lat) * lat_to_m
            z_0 = info_0["alt_m"]
            rot_0 = get_aircraft_quat(
                info_0["roll_deg"], info_0["pitch_deg"], info_0["yaw_deg"]
            )
            rr.log(
                "radar/agent_0/model",
                rr.Transform3D(
                    translation=[x_0, y_0, z_0],
                    rotation=rr.Quaternion(xyzw=rot_0),
                    scale=GLB_TO_M,
                ),
            )
            trajectories["agent_0"].append([x_0, y_0, z_0])
            last_pos["agent_0"] = [x_0, y_0, z_0]
            if show_hp:
                log_hp_label("agent_0", "MAVI", last_pos["agent_0"], blue_hp, BLUE)
            if len(trajectories["agent_0"]) > 2:
                rr.log(
                    "radar/agent_0/rota",
                    rr.LineStrips3D([trajectories["agent_0"]], colors=[100, 150, 255]),
                )

        if "lon" in info_1:
            x_1 = (info_1["lon"] - origin_lon) * lon_to_m
            y_1 = (info_1["lat"] - origin_lat) * lat_to_m
            z_1 = info_1["alt_m"]
            rot_1 = get_aircraft_quat(
                info_1["roll_deg"], info_1["pitch_deg"], info_1["yaw_deg"]
            )
            rr.log(
                "radar/agent_1/model",
                rr.Transform3D(
                    translation=[x_1, y_1, z_1],
                    rotation=rr.Quaternion(xyzw=rot_1),
                    scale=GLB_TO_M,
                ),
            )
            trajectories["agent_1"].append([x_1, y_1, z_1])
            last_pos["agent_1"] = [x_1, y_1, z_1]
            if show_hp:
                log_hp_label("agent_1", "KIRMIZI", last_pos["agent_1"], red_hp, RED)
            if len(trajectories["agent_1"]) > 2:
                rr.log(
                    "radar/agent_1/rota",
                    rr.LineStrips3D([trajectories["agent_1"]], colors=[255, 50, 50]),
                )

        if show_wez and "lon" in info_0 and "lon" in info_1:
            # Cone axis is the velocity vector (NED -> scene ENU), matching how the
            # env measures ATA, not the nose. Brightens while the other is inside.
            p0, p1 = np.array([x_0, y_0, z_0]), np.array([x_1, y_1, z_1])
            for name, info, apex, target, color in (
                ("agent_0", info_0, p0, p1, BLUE),
                ("agent_1", info_1, p1, p0, RED),
            ):
                axis = np.array([info["v_east_fps"], info["v_north_fps"], -info["v_down_fps"]])
                if np.linalg.norm(axis) == 0.0:
                    continue
                hot = in_cone(apex, axis, target, wez_len_m, wez_deg)
                rr.log(
                    f"radar/{name}/wez",
                    rr.LineStrips3D(
                        wez_cone_strips(apex, axis, wez_len_m, wez_deg),
                        colors=color + [255 if hot else 90],
                        radii=-2.5 if hot else -1.0,
                    ),
                )

        # 4. Telemetri (her 5 adimda bir)
        if step % 5 == 0 and "lon" in info_0 and "lon" in info_1:
            mesafe_m = np.sqrt((x_0 - x_1) ** 2 + (y_0 - y_1) ** 2 + (z_0 - z_1) ** 2)
            odul_0 = float(rewards[0])
            a0 = action[0]
            a0_str = f"[{a0[1]:+.2f}, {a0[0]:+.2f}, {a0[2]:+.2f}]"
            # Dummy modunda agent_1 RL aksiyonu yok (scripted) -> aksiyon yerine "AP" yaz.
            a1_str = (
                "AP (scripted)"
                if dummy
                else (
                    f"[{action[1][1]:+.2f}, {action[1][0]:+.2f}, {action[1][2]:+.2f}]"
                )
            )
            log_metni = (
                f"Adim: {step:04d} | Mesafe: {mesafe_m:05.0f}m | "
                f"A0 (A-E-T): {info_0['airspeed_kts']:03.0f}kts, {z_0:05.0f}m, Act: {a0_str} | "
                f"A1 (A-E-T): {info_1['airspeed_kts']:03.0f}kts, {z_1:05.0f}m, Act: {a1_str} | Odul: {odul_0:+05.2f}"
            )
            print(log_metni)
            rr.log("telemetri/metin", rr.TextLog(log_metni, level=rr.TextLogLevel.INFO))
            rr.log("telemetri/dogfight/aradaki_mesafe_m", rr.Scalars(mesafe_m))
            rr.log("telemetri/dogfight/irtifa_A0", rr.Scalars(z_0))
            rr.log("telemetri/dogfight/irtifa_A1", rr.Scalars(z_1))
            rr.log("telemetri/dogfight/odul_A0", rr.Scalars(odul_0))

        time.sleep(4.0 / 120.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Scripted opponent instead of a second RL agent (matches Exp 4+ training setup).",
    )
    parser.add_argument(
        "--opponent",
        choices=list(SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS) + ["mixed"] + list(HAN_VARIANTS),
        default="straight",
        help="Scripted opponent behavior in --dummy mode: one of "
        f"{', '.join(SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS)}, or 'mixed' "
        "(uniform sample per episode) -- see SelfPlayDogfightEnv._drive_scripted_opponent.",
    )
    parser.add_argument(
        "--ic",
        choices=["random", "neutral", "offensive", "defensive", "mixed", "han"],
        default=None,
        help="Initial conditions in --dummy mode (default: random, or the paper's 'han' set for a han_* opponent).",
    )
    parser.add_argument(
        "--checkpoint-a",
        default=None,
        help="agent_0's checkpoint prefix (.zip optional). Defaults to the latest checkpoint of the most recent run.",
    )
    parser.add_argument(
        "--checkpoint-b",
        default=None,
        help="agent_1's checkpoint, for self-play (--dummy not set) with two different models. "
        "Omit for a mirror match (checkpoint_a controls both sides).",
    )
    parser.add_argument(
        "--noise",
        choices=list(noise_presets()),
        default="clean",
        help="Stage 5 noise preset (noise_config.noise_presets), e.g. all_train = training maximum. "
        "Sensor/control/delay noise applies to agent_0 (checkpoint_a); wind/turbulence to both.",
    )
    parser.add_argument(
        "--noise-both",
        action="store_true",
        help="Also give agent_1 (checkpoint_b) the same sensor/control/delay noise (RL vs RL only).",
    )
    parser.add_argument(
        "--wez",
        action="store_true",
        help="Draw each aircraft's gun WEZ cone (SelfPlayDogfightEnv.WEZ_* geometry), "
        "along its velocity vector like the env's ATA.",
    )
    parser.add_argument(
        "--hp",
        action="store_true",
        help="Health bar label above each aircraft in the 3D view, driven by the env's own leaky WEZ hold "
        "counter: -1 per step held in the other's WEZ (face-shot rule included), +1 otherwise.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions from the policy distribution instead of taking its mean "
        "(the default, as in eval_advanced/eval_winrate).",
    )
    args = parser.parse_args()
    test_dogfight(
        dummy=args.dummy,
        opponent=args.opponent,
        checkpoint_a=args.checkpoint_a,
        checkpoint_b=args.checkpoint_b,
        noise=args.noise,
        noise_both=args.noise_both,
        show_wez=args.wez,
        show_hp=args.hp,
        stochastic=args.stochastic,
        ic=args.ic,
    )
