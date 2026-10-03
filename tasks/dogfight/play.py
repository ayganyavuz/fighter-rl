"""Insan vs checkpoint: agent_1 egitilmis model, agent_2 klavyeden (pygame) ucuyor.

Kullanim (repo kokunden):
    python -m tasks.dogfight.play [--checkpoint PATH] [--speed 0.5] [--ic neutral]

Kontroller (pygame penceresi odakta olmali):
    W / S        elevator (W = burun asagi, S = cek / burun yukari)
    A / D        aileron  (sola / saga yatis)
    Yukari/Asagi throttle
    Space        duraklat      R  episode'u sifirla      Esc  cikis

Gorsellestirme test.py ile ayni Rerun sahnesi; kamera insan ucagina (agent_2) kilitli.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pygame
import rerun as rr
import rerun.blueprint as rrb
from scipy.spatial.transform import Rotation as R
from stable_baselines3 import PPO

from tasks.dogfight.dogfight import SelfPlayDogfightEnv
# test.py import edilince Windows torch.load yamasi da uygulanmis olur.
from tasks.dogfight.test import _agent_format, latest_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[2]

OBS_DIM = 28
PLAIN_STACK_SIZE = 4  # test.py'deki frame_stack_v1(stack_size=4) ile ayni

# Klavye rampalari (birim / saniye). Tusa basili tuttukca komut bu hizla artar,
# birakinca STICK_RECENTER hizinda merkeze doner. Throttle merkeze donmez.
STICK_RATE = 2.0
STICK_RECENTER = 3.0
THROTTLE_RATE = 0.8
INITIAL_THROTTLE = 0.5  # aksiyon uzayinda; (0.5 + 1) / 2 = %75 throttle


class HumanControls:
    """Insan girdisini [aileron, elevator, throttle] aksiyonuna cevirir.

    Ileride joystick eklemek icin: update() icinde pygame.joystick eksenlerini
    okuyup self.aileron / self.elevator / self.throttle'a dogrudan yazmak yeterli.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.aileron = 0.0
        self.elevator = 0.0
        self.throttle = INITIAL_THROTTLE

    @staticmethod
    def _ramp(value, direction, dt):
        if direction != 0:
            return float(np.clip(value + direction * STICK_RATE * dt, -1.0, 1.0))
        step = STICK_RECENTER * dt
        return 0.0 if abs(value) <= step else value - np.sign(value) * step

    def update(self, dt):
        keys = pygame.key.get_pressed()
        roll_dir = int(keys[pygame.K_d]) - int(keys[pygame.K_a])
        # JSBSim: pozitif elevator-cmd = burun asagi, negatif = cek.
        pitch_dir = int(keys[pygame.K_w]) - int(keys[pygame.K_s])
        thr_dir = int(keys[pygame.K_UP]) - int(keys[pygame.K_DOWN])

        self.aileron = self._ramp(self.aileron, roll_dir, dt)
        self.elevator = self._ramp(self.elevator, pitch_dir, dt)
        self.throttle = float(np.clip(self.throttle + thr_dir * THROTTLE_RATE * dt, -1.0, 1.0))
        return np.array([self.aileron, self.elevator, self.throttle], dtype=np.float32)


class ModelPilot:
    """Checkpoint'i, egitildigi gozlem formatiyla (plain frame stack / temporal) besler."""

    def __init__(self, checkpoint):
        # Sadece inference: egitim boyutlu rollout buffer (n_steps x n_envs) ayirma.
        self.model = PPO.load(checkpoint, custom_objects={"n_steps": 1})
        self.use_temporal, self.lags = _agent_format(checkpoint)
        self.stack = None

    def make_env(self, ic_mode):
        kwargs = dict(render_mode="debug", dummy_opponent=False, ic_mode=ic_mode)
        if self.use_temporal:
            kwargs.update(stack_size=1, use_temporal_stack=True,
                          temporal_stack_lags=tuple(self.lags))
        return SelfPlayDogfightEnv(**kwargs)

    def reset(self, obs):
        if not self.use_temporal:
            # SuperSuit frame_stack_v1 gibi: sifirlarla baslat, en yeni kare sonda.
            self.stack = np.zeros(OBS_DIM * PLAIN_STACK_SIZE, dtype=np.float32)
            self._push(obs)

    def _push(self, obs):
        self.stack[:-OBS_DIM] = self.stack[OBS_DIM:]
        self.stack[-OBS_DIM:] = obs

    def observe(self, obs):
        if not self.use_temporal:
            self._push(obs)

    def act(self, obs):
        obs_in = obs if self.use_temporal else self.stack
        action, _ = self.model.predict(obs_in, deterministic=False)
        return action


def aircraft_quat(roll, pitch, yaw):
    """JSBSim (NED) Euler acilarindan Rerun (ENU) quaternion'a (test.py ile ayni)."""
    base_rot = R.from_euler("x", 90, degrees=True)
    flight_rot = R.from_euler("xyz", [roll, -pitch, 90 - yaw], degrees=True)
    return (flight_rot * base_rot).as_quat()


def episode_result(env):
    """Biten episode'u env.reward_components'tan okunabilir bir sonuca cevirir."""
    rc = env.reward_components
    if rc["agent_2"].get("victory_reward", 0.0) > 0:
        return "KAZANDIN! (WEZ'de tuttun)"
    if rc["agent_1"].get("victory_reward", 0.0) > 0:
        return "KAYBETTIN (model seni WEZ'de tuttu)"
    if rc["agent_2"].get("crash_penalty", 0.0) < 0:
        return "KAYBETTIN (yere cok yaklastin / dustun)"
    if rc["agent_1"].get("crash_penalty", 0.0) < 0:
        return "KAZANDIN (model dustu)"
    if rc["agent_1"].get("collision_penalty", 0.0) < 0 or rc["agent_2"].get("collision_penalty", 0.0) < 0:
        return "CARPISMA"
    if rc["agent_1"].get("out_of_bounds_penalty", 0.0) < 0:
        return "SAHA DISI"
    return "SURE DOLDU (berabere)"


def draw_hud(screen, font, controls, telemetry, status):
    screen.fill((18, 20, 26))
    w = screen.get_width()

    # Stick kutusu: x = aileron, y = elevator (asagi = cek)
    box = pygame.Rect(20, 20, 160, 160)
    pygame.draw.rect(screen, (70, 75, 90), box, 1)
    pygame.draw.line(screen, (50, 55, 65), box.midtop, box.midbottom)
    pygame.draw.line(screen, (50, 55, 65), box.midleft, box.midright)
    sx = box.centerx + controls.aileron * box.width / 2
    sy = box.centery + controls.elevator * box.height / 2
    pygame.draw.circle(screen, (255, 110, 110), (int(sx), int(sy)), 7)

    # Throttle cubugu
    bar = pygame.Rect(200, 20, 24, 160)
    pygame.draw.rect(screen, (70, 75, 90), bar, 1)
    fill = (controls.throttle + 1.0) / 2.0
    pygame.draw.rect(screen, (110, 200, 120),
                     (bar.x + 2, bar.bottom - 2 - fill * (bar.height - 4), bar.width - 4, fill * (bar.height - 4)))

    lines = [f"Throttle: %{fill * 100:3.0f}"] + telemetry
    for i, line in enumerate(lines):
        screen.blit(font.render(line, True, (220, 222, 230)), (245, 20 + i * 22))

    if status:
        txt = font.render(status, True, (255, 210, 90))
        screen.blit(txt, ((w - txt.get_width()) // 2, 200))
    help_txt = "W/S pitch  A/D roll  Up/Down throttle  Space pause  R reset  Esc quit"
    screen.blit(font.render(help_txt, True, (120, 125, 140)), (20, 240))
    pygame.display.flip()


def play(checkpoint=None, speed=1.0, ic_mode="random"):
    checkpoint = checkpoint or latest_checkpoint()
    if checkpoint is None:
        raise SystemExit("Checkpoint bulunamadi, --checkpoint ile ver.")
    pilot = ModelPilot(checkpoint)
    print(f"Rakip model (agent_1): {checkpoint}  | temporal_stack={pilot.use_temporal}")
    env = pilot.make_env(ic_mode)
    controls = HumanControls()

    # Bir RL adimi = substeps / sim_rate_hz saniye simulasyon (60 Hz x 4 = ~67 ms).
    step_dt = env.substeps / env.sim_rate_hz
    wall_dt = step_dt / speed

    rr.init("F16_Dogfight_Human", spawn=True)
    rr.send_blueprint(rrb.Horizontal(
        rrb.Spatial3DView(
            origin="radar", name="Arena",
            eye_controls=rrb.EyeControls3D(tracking_entity="radar/agent_1/model"),
        ),
        rrb.Vertical(
            rrb.TimeSeriesView(origin="telemetri/dogfight", name="Telemetri"),
            rrb.TextLogView(origin="telemetri/metin", name="Log"),
        ),
        column_shares=[3, 1],
    ))
    rr.log("radar/agent_0/model", rr.Asset3D(path=str(REPO_ROOT / "static/f16.glb")))
    rr.log("radar/agent_1/model", rr.Asset3D(path=str(REPO_ROOT / "static/f16.glb")))

    pygame.init()
    screen = pygame.display.set_mode((640, 270))
    pygame.display.set_caption("F16 Dogfight - Insan (agent_2, kirmizi)")
    font = pygame.font.SysFont("consolas", 16)

    def new_episode():
        obs, infos = env.reset()
        pilot.reset(obs["agent_1"])
        controls.reset()
        return obs, infos, {"agent_1": [], "agent_2": []}, None

    obs, infos, trails, origin = new_episode()
    step = 0
    paused = False
    status = "Basla!"
    telemetry = []
    last_t = time.perf_counter()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                    status = "DURAKLATILDI" if paused else ""
                elif event.key == pygame.K_r:
                    obs, infos, trails, origin = new_episode()
                    step, status = 0, "Sifirlandi"

        now = time.perf_counter()
        frame_dt = min(now - last_t, 0.25)
        last_t = now
        human_action = controls.update(frame_dt * speed)

        if not paused:
            model_action = pilot.act(obs["agent_1"])
            obs, rewards, terms, truncs, infos = env.step(
                {"agent_1": model_action, "agent_2": human_action}
            )
            step += 1
            if "agent_1" in obs:
                pilot.observe(obs["agent_1"])
            if step > 1 and status in ("Basla!", "Sifirlandi"):
                status = ""

            if any(terms.values()) or any(truncs.values()) or len(env.agents) < 2:
                result = episode_result(env)
                print(f"Episode bitti ({step} adim, {step * step_dt:.0f} s): {result}")
                rr.log("telemetri/metin", rr.TextLog(result, level=rr.TextLogLevel.WARN))
                draw_hud(screen, font, controls, telemetry, result + "  -  R: yeni episode")
                # Sonucu gorebilmek icin R / Esc bekle.
                waiting = True
                while waiting and running:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                            running = False
                        elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                            waiting = False
                    time.sleep(0.02)
                obs, infos, trails, origin = new_episode()
                step, status = 0, "Basla!"
                last_t = time.perf_counter()
                continue

            info_m, info_h = infos["agent_1"], infos["agent_2"]
            if origin is None:
                origin = (info_m["lat"], info_m["lon"])
            lat_to_m = 111320.0
            lon_to_m = 111320.0 * np.cos(np.radians(origin[0]))

            positions = {}
            # Rerun entity isimleri test.py ile ayni: agent_0 = model (mavi), agent_1 = insan (kirmizi)
            for agent, entity, color in (("agent_1", "agent_0", [100, 150, 255]),
                                         ("agent_2", "agent_1", [255, 50, 50])):
                info = infos[agent]
                pos = [(info["lon"] - origin[1]) * lon_to_m,
                       (info["lat"] - origin[0]) * lat_to_m,
                       info["alt_m"]]
                positions[agent] = np.array(pos)
                rr.log(f"radar/{entity}/model", rr.Transform3D(
                    translation=pos,
                    rotation=rr.Quaternion(xyzw=aircraft_quat(info["roll_deg"], info["pitch_deg"], info["yaw_deg"])),
                ))
                trails[agent].append(pos)
                if len(trails[agent]) > 2:
                    rr.log(f"radar/{entity}/rota", rr.LineStrips3D([trails[agent]], colors=[color]))

            dist_m = float(np.linalg.norm(positions["agent_1"] - positions["agent_2"]))
            telemetry = [
                f"Hiz:     {info_h['airspeed_kts']:4.0f} kts",
                f"Irtifa:  {info_h['alt_m']:5.0f} m",
                f"Roll/Pitch: {info_h['roll_deg']:+4.0f} / {info_h['pitch_deg']:+4.0f}",
                f"Mesafe:  {dist_m:5.0f} m",
                f"Model WEZ: {env.tracking_time['agent_1']:2d}/15",
                f"Senin WEZ: {env.tracking_time['agent_2']:2d}/15",
                f"Sure:    {step * step_dt:5.1f} s",
            ]
            if step % 5 == 0:
                rr.log("telemetri/dogfight/aradaki_mesafe_m", rr.Scalars(dist_m))
                rr.log("telemetri/dogfight/irtifa_model", rr.Scalars(info_m["alt_m"]))
                rr.log("telemetri/dogfight/irtifa_insan", rr.Scalars(info_h["alt_m"]))

        draw_hud(screen, font, controls, telemetry, status)

        # Gercek zamanli pacing (--speed < 1 yavaslatir)
        sleep = wall_dt - (time.perf_counter() - now)
        if sleep > 0:
            time.sleep(sleep)

    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Klavyeyle egitilmis checkpoint'e karsi it dalasi.")
    parser.add_argument("--checkpoint", default=None,
                        help="Rakip modelin .zip yolu. Varsayilan: en son run'in en son checkpoint'i.")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Simulasyon hizi (1.0 = gercek zaman, 0.5 = yarim hiz).")
    parser.add_argument("--ic", default="random",
                        choices=["random", "neutral", "offensive", "defensive", "mixed"],
                        help="Baslangic kosulu modu (SelfPlayDogfightEnv.ic_mode).")
    args = parser.parse_args()
    play(checkpoint=args.checkpoint, speed=args.speed, ic_mode=args.ic)
