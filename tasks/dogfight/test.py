import argparse
import time
from pathlib import Path
import supersuit as ss
from stable_baselines3 import PPO
import numpy as np
import rerun as rr
from tasks.dogfight.dogfight import SelfPlayDogfightEnv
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


def latest_checkpoint():
    """Highest-step checkpoint from the most recent run subdirectory."""
    checkpoint_base = REPO_ROOT / "tasks/dogfight/models_checkpoints"
    run_dirs = sorted(checkpoint_base.glob("2*"), reverse=True)
    for run_dir in run_dirs:
        ckpts = list(run_dir.glob("ppo_dogfight_*_steps.zip"))
        if ckpts:
            return str(max(ckpts, key=lambda p: int(p.stem.split("_")[-2])))
    return None


def test_dogfight(
    dummy=True, opponent="straight", checkpoint_a=None, checkpoint_b=None
):
    print("Egitilmis Dogfight modeli test ediliyor...")

    # 1. Ortami baslat. Dummy modunda agent_1 tek RL ajani, agent_2 scripted rakip;
    # bu yuzden ortam egitimle ayni kurulumda calistirilmali. `opponent` sadece dummy
    # modda etkili ("straight" = egitim setup'i, "weaving"/"defensive" = eval-time
    # genelleme problari -- bkz. SelfPlayDogfightEnv._drive_scripted_opponent).
    base_env = SelfPlayDogfightEnv(
        render_mode="debug", dummy_opponent=dummy, opponent_behavior=opponent
    )
    env = ss.black_death_v3(base_env)
    env = ss.frame_stack_v1(env, stack_size=4)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(
        env, num_vec_envs=1, num_cpus=1, base_class="stable_baselines3"
    )

    # Self-play (dummy=False): --checkpoint-b lets agent_0/agent_1 use two different
    # models, predicted separately (obs[0:1] / obs[1:2]). Without it, one model
    # (checkpoint_a, or the latest) is batch-predicted over both slots -- a mirror
    # match against itself, same as before.
    checkpoint_a = checkpoint_a or latest_checkpoint()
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

    # 2. Rerun baslatma
    rr.init("F16_Dogfight_Arena", spawn=True)

    def get_aircraft_quat(roll, pitch, yaw):
        """JSBSim (NED) Euler acilarindan Rerun (ENU) Quaternion'a temiz donusum."""
        base_rot = R.from_euler("x", 90, degrees=True)
        flight_rot = R.from_euler("xyz", [roll, -pitch, 90 - yaw], degrees=True)
        return (flight_rot * base_rot).as_quat()

    rr.log("radar/agent_0/model", rr.Asset3D(path=str(REPO_ROOT / "static/f16.glb")))
    rr.log("radar/agent_1/model", rr.Asset3D(path=str(REPO_ROOT / "static/f16.glb")))

    obs = env.reset()

    trajectories = {"agent_0": [], "agent_1": []}
    origin_lat = None
    origin_lon = None

    print("Simulasyon basladi! Izlemek icin Rerun motoruna gecin...")

    for step in range(10000):
        if model_b is not None:
            action_a, _ = model.predict(obs[0:1], deterministic=False)
            action_b, _ = model_b.predict(obs[1:2], deterministic=False)
            action = np.concatenate([action_a, action_b], axis=0)
        elif model:
            action, _states = model.predict(obs, deterministic=False)
        else:
            action = np.array([env.action_space.sample() for _ in range(env.num_envs)])

        obs, rewards, dones, infos = env.step(action)

        if any(dones):
            print(f"bitti! Adim: {step} | Ortam sifirlaniyor...")
            trajectories["agent_0"].clear()
            trajectories["agent_1"].clear()
            obs = env.reset()
            origin_lat = None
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
                    scale=1.0,
                ),
            )
            trajectories["agent_0"].append([x_0, y_0, z_0])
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
                    scale=1.0,
                ),
            )
            trajectories["agent_1"].append([x_1, y_1, z_1])
            if len(trajectories["agent_1"]) > 2:
                rr.log(
                    "radar/agent_1/rota",
                    rr.LineStrips3D([trajectories["agent_1"]], colors=[255, 50, 50]),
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
        choices=list(SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS) + ["mixed"],
        default="straight",
        help="Scripted opponent behavior in --dummy mode: one of "
        f"{', '.join(SelfPlayDogfightEnv.SCRIPTED_BEHAVIORS)}, or 'mixed' "
        "(uniform sample per episode) -- see SelfPlayDogfightEnv._drive_scripted_opponent.",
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
    args = parser.parse_args()
    test_dogfight(
        dummy=args.dummy,
        opponent=args.opponent,
        checkpoint_a=args.checkpoint_a,
        checkpoint_b=args.checkpoint_b,
    )
