"""Fly against our policies yourself: mouse aim (War Thunder style), third-person 3D view, all in one pygame window.

    PATH=$PWD/.venv/bin:$PATH .venv/bin/python -m tasks.dogfight_sf_scratch.play \
        [--red tasks/dogfight_sf_scratch/eval_pool/targets/e22_100M.pt | han_111] [--ic neutral] [--speed 1.0]

You are agent_1 (blue), the opponent is agent_2 (red): a policy .pt (or an old checkpoint, or a Han et al.
bot han_<SP><ES><YY>) in the same env and rules as training (--config, default the Exp 21 / 22 one: v2
kill rule, 500-3000 ft, 3 deg nose cone, 5 steps, no kill while the other's nose is within 45 deg of you).

Mouse aim: the mouse moves an aim point in the world (the camera looks along it, the circle in the middle);
an instructor autopilot rolls and pulls the aircraft so its nose (the cross) follows the aim.

    mouse              aim                     wheel / W S     throttle
    right button held  padlock: look at enemy  A D             roll trim (adds to the autopilot)
    C                  aim back to the nose    Q E             rudder
    V                  chase / cockpit view    Space           pause
    R                  new episode             Esc             quit
    O                  watch the last episode in Rerun (also offered on the result screen)

Every episode is saved as play_records/<time>_<outcome>.npz; `--replay FILE` opens one in Rerun later.
Collisions use --collision-ft (default 50 ft) on the closest approach within each step; training uses
200 ft at the step end.

The window grabs the mouse while it has the focus.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tasks.dogfight.han_bot import is_han
from tasks.dogfight_sf_scratch.aml_bot import is_aml
from tasks.dogfight_sf_scratch.dogfight import SelfPlayDogfightEnv
from tasks.dogfight_sf_scratch.eval_matchups import classify
from tasks.dogfight_sf_scratch.experiment_config import load_experiment_config
from tasks.dogfight_sf_scratch.observation import LEGACY_DIMS, R_FT, nose_ned, read_state, relative_ned
from tasks.dogfight_sf_scratch.policy_net import load_policy
from tasks.dogfight_sf_scratch.watch import (BLUE, GLB_TO_M, LAT_TO_M, OUTCOME_TEXT, RED, REPO_ROOT, aircraft_quat, cone_strips,
                                             kill_rule, read_pose, update_kill)

DT = 1.0 / 15.0  # one env step
W, H = 1280, 800
HFOV_DEG = 80.0
MOUSE_DEG_PER_PX = 0.12
CAM_BACK_FT, CAM_UP_FT = 110.0, 22.0  # chase camera: behind the aircraft along the aim, and above
TRAIL_S = 8.0
BLUE_C, RED_C = (90, 150, 255), (255, 80, 80)
AB_THROTTLE = 0.5  # JSBSim F-16: throttle-pos = 2 x command, above 1.0 is afterburner

# instructor autopilot gains (JSBSim F-16 FBW: aileron = roll-rate command, elevator = g command, negative = pull)
PULL_FULL_DEG = 6.0  # pitch error (aim above the nose, in the body x-z plane) for a full pull
PUSH_MAX = 0.35  # the autopilot never pushes harder (negative g)
ROLL_FULL_DEG = 25.0  # roll error for full aileron (was 40: a faster roll-in)
PULL_ROLL_FULL_DEG, PULL_ROLL_ZERO_DEG = 45.0, 135.0  # roll and pull: full pull while the aim is within 45 deg of
# the lift plane, none from 135 deg (was a linear fade 0 -> 90 deg, i.e. roll first, then pull)
AIM_LIFT = 0.05  # virtual lift of the aim (~3 deg): near the nose the roll target leans to wings level

def body_from_ned(phi, theta, psi):
    """Rotation matrix NED -> body (x nose, y right wing, z down)."""
    cf, sf, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    return np.array([
        [ct * cp, ct * sp, -st],
        [sf * st * cp - cf * sp, sf * st * sp + cf * cp, sf * ct],
        [cf * st * cp + sf * sp, cf * st * sp - sf * cp, cf * ct],
    ])


def aim_vector(az, el):
    """Unit NED vector of an aim azimuth (heading) / elevation, radians."""
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)])


def instructor(fdm, aim_ned):
    """(aileron, elevator) that turn the nose towards aim_ned: roll the aim into the lift plane (above the canopy),
    then pull. A virtual point AIM_LIFT above the aim keeps the wings near level once the aim is close to the
    nose, so small corrections are small banks plus pull instead of rolling to a 90 deg bank."""
    b = body_from_ned(fdm["attitude/phi-rad"], fdm["attitude/pitch-rad"], fdm["attitude/psi-rad"]) @ aim_ned
    off = np.degrees(np.arccos(np.clip(b[0], -1.0, 1.0)))
    roll_err = np.degrees(np.arctan2(b[1], -b[2] + AIM_LIFT))  # angle of the aim around the nose, from the canopy
    pitch_err = np.degrees(np.arctan2(-b[2], b[0]))  # > 0: aim above the nose (canopy side)
    aileron = np.clip(roll_err / ROLL_FULL_DEG, -1.0, 1.0)
    # roll and pull: keep pulling while rolling the aim into the lift plane, only stop when it is far off it
    in_plane = np.clip(1.0 - (abs(roll_err) - PULL_ROLL_FULL_DEG) / (PULL_ROLL_ZERO_DEG - PULL_ROLL_FULL_DEG), 0.0, 1.0)
    elevator = np.clip(-max(pitch_err, 0.0) / PULL_FULL_DEG * in_plane + max(-pitch_err, 0.0) / PULL_FULL_DEG, -1.0, PUSH_MAX)
    return float(aileron), float(elevator), off


def make_env(cfg, red, ic, collision_radius_ft=None, lock_deg=None):
    han = is_han(red) or is_aml(red)  # a rule-based bot the env flies
    legacy = None
    policy = None
    if not han:
        policy = load_policy(red)
        if policy.arch["obs_dim"] in LEGACY_DIMS:
            legacy = {"agent_2": policy.arch["obs_dim"]}
    env = SelfPlayDogfightEnv(
        render_mode="none", reward_weights=cfg.reward_weights,
        dummy_opponent=han, opponent_behavior=red if han else "straight", symmetric_wez=han,
        offensive_gate_outer_ft=cfg.offensive_gate_outer_ft, offensive_gate_span_ft=cfg.offensive_gate_span_ft,
        ic_mode=ic, temporal_stack_lags=cfg.temporal_stack_lags, obs_version=cfg.obs_version,
        use_rudder=cfg.use_rudder, tracking_steps_to_win=cfg.tracking_steps_to_win,
        engagement_rules=cfg.engagement_rules, opp_lock_deg=cfg.opp_lock_deg if lock_deg is None else lock_deg,
        proximity_all_aspects=cfg.proximity_all_aspects, collision_risk=cfg.collision_risk, legacy_obs=legacy,
        collision_radius_ft=collision_radius_ft, kill_rule=cfg.kill_rule, kill_area_ref_m2=cfg.kill_area_ref_m2,
    )
    return env, policy


def abs_ned(st, lat0):
    """Position in a flat-earth NED frame (ft) shared by both aircraft, for the trails and the grid."""
    return np.array([st["lat"] * R_FT, st["lon"] * R_FT * np.cos(lat0), -st["alt"]])


class View:
    """The window: input, the OpenGL scene (render_gl.py; chase or cockpit camera along the aim) and the HUD
    drawn with pygame on a transparent layer, with the same camera, so its markers sit on the 3D objects."""

    def __init__(self):
        import pygame

        self.pg = pygame
        pygame.init()
        pygame.display.set_mode((W, H), pygame.OPENGL | pygame.DOUBLEBUF, vsync=1)
        pygame.display.set_caption("F-16 dogfight - mouse aim (Esc: quit)")
        from tasks.dogfight_sf_scratch.render_gl import GLScene

        self.scene = GLScene(W, H, HFOV_DEG)
        self.screen = pygame.Surface((W, H), pygame.SRCALPHA)  # the HUD layer, drawn over the 3D scene
        self.font = pygame.font.SysFont("monospace", 18, bold=True)
        self.big = pygame.font.SysFont("monospace", 40, bold=True)
        self.focal = (W / 2) / np.tan(np.radians(HFOV_DEG / 2))
        self.chase = True
        self.grab(True)

    def grab(self, on):
        self.pg.event.set_grab(on)
        self.pg.mouse.set_visible(not on)
        self.pg.mouse.get_rel()

    # ------------------------------------------------------------------ camera
    def set_camera(self, az, el):
        f = aim_vector(az, el)
        r = np.array([-np.sin(az), np.cos(az), 0.0])
        d = np.cross(f, r)
        self.cam = (f, r, d)
        # the camera position relative to our aircraft (NED, ft)
        self.cam_pos = -f * CAM_BACK_FT - d * CAM_UP_FT if self.chase else np.zeros(3)

    def to_cam(self, p):
        """Points (..., 3) relative to our aircraft -> camera axes (x forward, y right, z down)."""
        f, r, d = self.cam
        v = np.asarray(p, dtype=float) - self.cam_pos
        return np.stack([v @ f, v @ r, v @ d], axis=-1)

    def screen_xy(self, c):
        return W / 2 + self.focal * c[..., 1] / c[..., 0], H / 2 + self.focal * c[..., 2] / c[..., 0]

    def project_dir(self, v):
        """A direction (from the camera, at infinity) -> screen point or None."""
        f, r, d = self.cam
        x, y, z = v @ f, v @ r, v @ d
        if x <= 1e-3:
            return None
        return W / 2 + self.focal * y / x, H / 2 + self.focal * z / x

    def project(self, p):
        c = self.to_cam(p)
        if c[0] <= 1.0:
            return None
        x, y = self.screen_xy(c)
        return float(x), float(y)

    def text(self, s, pos, color=(230, 255, 230), font=None, center=False):
        img = (font or self.font).render(s, True, color)
        rect = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
        self.screen.blit(img, rect)

    def draw(self, az, el, own, other, rel_ft, trails, own_abs, s):
        pg, scr = self.pg, self.screen
        self.set_camera(az, el)
        sc = self.scene
        sc.set_camera(*self.cam, self.cam_pos)
        sc.begin()
        sc.ground(own_abs[:2], -own_abs[2])
        for name, color in (("agent_2", RED_C), ("agent_1", BLUE_C)):
            if len(trails[name]) > 1:
                sc.line(np.asarray(trails[name]) - own_abs, color)
        dist = float(np.linalg.norm(rel_ft))
        # the enemy enlarged far away, to read its attitude
        sc.aircraft(rel_ft, body_from_ned(other["phi"], other["theta"], other["psi"]).T, RED_C, scale=max(1.0, dist / 2500.0))
        if self.chase:
            sc.aircraft(np.zeros(3), body_from_ned(own["phi"], own["theta"], own["psi"]).T, BLUE_C)
        scr.fill((0, 0, 0, 0))
        green = (90, 255, 120)
        # pitch ladder (directions, like a HUD) and compass
        for ladder in range(-80, 90, 10):
            if ladder == 0:
                continue
            pts = [p for p in (self.project_dir(aim_vector(az + np.radians(k), np.radians(ladder)))
                               for k in np.linspace(-8, 8, 5)) if p is not None]
            if len(pts) > 1:
                pg.draw.lines(scr, (150, 200, 160), False, pts, 1)
                self.text(f"{ladder:+d}", (pts[-1][0] + 6, pts[-1][1] - 10), (150, 200, 160))
        hdg = np.degrees(az) % 360
        for k in range(-40, 41, 10):
            h = int(round((hdg + k) / 10.0)) * 10
            p = self.project_dir(aim_vector(np.radians(h), el))
            if p is not None and 0 < p[0] < W:
                self.text(f"{h % 360:03d}", (p[0], 18), (220, 230, 220), center=True)
        # aim circle (screen centre)
        pg.draw.circle(scr, (255, 255, 255), (W // 2, H // 2), 9, 2)
        # nose cross where the nose points at kill range, and the kill cone ring there
        nose = nose_ned(own["phi"], own["theta"], own["psi"])
        p = self.project(nose * 2000.0)
        if p is not None:
            pg.draw.line(scr, green, (p[0] - 14, p[1]), (p[0] + 14, p[1]), 3)
            pg.draw.line(scr, green, (p[0], p[1] - 14), (p[0], p[1] + 14), 3)
            ring = self.focal * np.tan(np.radians(s["cone_deg"]))
            pg.draw.circle(scr, (255, 255, 80) if s["kill_on"] else green, (int(p[0]), int(p[1])), max(int(ring), 4), 2)
        # enemy box, or an arrow at the edge
        q = self.project(rel_ft)
        if q is not None and 0 <= q[0] <= W and 0 <= q[1] <= H:
            half = int(np.clip(80000.0 / max(dist, 1.0), 16, 60))
            pg.draw.rect(scr, RED_C, (q[0] - half, q[1] - half, 2 * half, 2 * half), 2)
            self.text(f"{dist:,.0f} ft  {s['closure']:+.0f} ft/s", (q[0] + half + 6, q[1] - 10), RED_C)
        else:
            c = self.to_cam(rel_ft)
            ang = np.arctan2(c[2], c[1]) if c[0] > 0 or abs(c[1]) + abs(c[2]) > 1 else np.pi / 2
            ctr = np.array([W / 2, H / 2]) + np.array([np.cos(ang), np.sin(ang)]) * (min(W, H) / 2 - 50)
            tip = ctr + np.array([np.cos(ang), np.sin(ang)]) * 28
            pg.draw.line(scr, RED_C, ctr, tip, 5)
            pg.draw.circle(scr, RED_C, tip.astype(int), 7)
            self.text(f"{dist:,.0f} ft", (ctr[0] - 40, ctr[1] + 12), RED_C)
        # data blocks
        left = [f"SPD {own['vc_kts']:5.0f} kt", f"M   {own['mach']:5.2f}", f"ALT {own['alt']:7,.0f} ft",
                f"G   {own['nz']:5.1f}", f"{s['ap']}"]
        for i, line in enumerate(left):
            self.text(line, (20, 60 + 24 * i))
        right = [f"KILL  {s['kill_us']}/{s['steps']}", f"ENEMY {s['kill_them']}/{s['steps']}", f"T {s['t']:5.1f} s",
                 f"vs {s['red_name']}", f"score {s['score']}", "V: " + ("chase" if self.chase else "cockpit")]
        for i, line in enumerate(right):
            self.text(line, (W - 290, 60 + 24 * i))
        warn = []
        if s["blocked"]:
            warn.append(("ENEMY NOSE ON YOU - your kill is blocked", (255, 200, 60)))
        if s["them_on"]:
            warn.append(("ENEMY GUNS - break!", (255, 70, 70)))
        if s["cpa"] > 0.2:
            warn.append(("COLLISION", (255, 70, 70)))
        if own["alt"] < 4000:
            warn.append(("PULL UP", (255, 70, 70)))
        if s["kill_on"]:
            warn.append(("IN KILL CONE", (255, 255, 80)))
        for i, (line, color) in enumerate(warn):
            self.text(line, (W / 2, H - 110 + 26 * i), color, center=True)
        if s.get("banner"):
            self.text(s["banner"], (W / 2, H / 2 - 140), (255, 255, 255), self.big, center=True)
        if s.get("hint"):
            self.text(s["hint"], (W / 2, H / 2 - 90), (255, 255, 255), center=True)
        if s.get("paused"):
            self.text("PAUSED (Space)", (W / 2, H / 2 + 140), (255, 255, 255), self.big, center=True)
        self.throttle_gauge(s["thr"], own)
        sc.overlay(scr)
        pg.display.flip()

    def throttle_gauge(self, thr, own):
        """Vertical bar bottom left: the commanded throttle, and the engine's thrust."""
        pg, scr = self.pg, self.screen
        x, y, w, h = 30, H - 290, 34, 230
        pg.draw.rect(scr, (0, 0, 0, 120), (x - 8, y - 34, w + 110, h + 60))
        pg.draw.rect(scr, (200, 220, 200), (x, y, w, h), 2)
        fill = int(h * thr)
        color = (255, 150, 60) if thr > AB_THROTTLE else (90, 255, 120)
        pg.draw.rect(scr, color, (x + 3, y + h - fill, w - 6, max(fill - 3, 0)))
        ab = y + h - int(h * AB_THROTTLE)
        pg.draw.line(scr, (255, 150, 60), (x - 4, ab), (x + w + 4, ab), 2)
        self.text("AB", (x + w + 8, ab - 10), (255, 150, 60))
        self.text(f"THR {thr * 100:3.0f}%", (x - 4, y - 28))
        self.text(f"{own['thrust'] / 1000:4.1f}k lbf", (x + w + 8, y + h - 20), (200, 220, 200))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--red", default="tasks/dogfight_sf_scratch/eval_pool/targets/e22_100M.pt",
                    help="opponent: a policy .pt / old checkpoint, a Han bot han_<SP><ES><YY>, or aml_b (AML IF => THEN)")
    ap.add_argument("--config", default="exp21_stage1_4_stage4")
    ap.add_argument("--ic", default="neutral", choices=["random", "neutral", "offensive", "defensive", "mixed", "han"])
    ap.add_argument("--model-scale", type=float, default=1.0,
                    help="F-16 model size in the scene, x true size (default 1 = real 15 m; e.g. 5 to see it from far; --replay)")
    ap.add_argument("--speed", type=float, default=1.0, help="1.0 = real time, 0.5 = half speed")
    ap.add_argument("--stochastic", action="store_true", help="the opponent samples its actions (default: deterministic)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--collision-ft", type=float, default=50.0,
                    help="collision radius on the closest approach within a step (training uses 200 ft at the step end)")
    ap.add_argument("--lock-deg", type=float, default=None,
                    help="no kill while the other's nose is within this angle of you (default: the config's, 45); 0 = off")
    ap.add_argument("--replay", default=None, help="watch a recorded episode (play_records/*.npz) in Rerun and exit")
    args = ap.parse_args()
    if args.replay:
        replay_rerun(args.replay, spawn=True, model_scale=args.model_scale)
        return

    cfg = load_experiment_config(args.config, eval_only=True)
    env, policy = make_env(cfg, args.red, args.ic, args.collision_ft, args.lock_deg)
    last_record, replay_proc = None, None
    red_name = args.red if (is_han(args.red) or is_aml(args.red)) else Path(args.red).stem
    rule = kill_rule(env)
    view = View()
    pg = view.pg
    global REPLAY_KEYS
    REPLAY_KEYS = (pg.K_o, pg.K_0, pg.K_KP0)
    toast = None
    if args.seed is not None:
        np.random.seed(args.seed)

    score = {"win": 0, "loss": 0, "draw": 0}
    n_trail = int(TRAIL_S / DT)
    running = True
    while running:
        obs, _ = env.reset()
        f1 = env.fdms["agent_1"]
        az, el = f1["attitude/psi-rad"], f1["attitude/pitch-rad"]
        thr = 0.8
        kill = {"agent_1": 0, "agent_2": 0}
        frames = []
        own, other = read_state(env.fdms["agent_1"]), read_state(env.fdms["agent_2"])
        lat0 = own["lat"]
        prev_own, prev_other = own, other
        trails = {"agent_1": [], "agent_2": []}
        step, last_a, last_b = 0, None, None
        paused, done, prev_dist = False, False, None
        acc, t_last = 0.0, time.perf_counter()
        while running and not done:
            # ---- input (every frame)
            padlock = False
            for ev in pg.event.get():
                if ev.type == pg.QUIT:
                    running = False
                elif ev.type == pg.KEYDOWN:
                    if ev.key == pg.K_ESCAPE:
                        running = False
                    elif ev.key == pg.K_SPACE:
                        paused = not paused
                    elif ev.key == pg.K_r:
                        done = True
                    elif ev.key == pg.K_v:
                        view.chase = not view.chase
                    elif ev.key in REPLAY_KEYS and last_record is not None:
                        replay_proc = open_replay(last_record, replay_proc)
                        toast = (time.perf_counter(), f"opening replay in Rerun: {last_record.name}")
                    elif ev.key == pg.K_c:
                        az, el = f1["attitude/psi-rad"], f1["attitude/pitch-rad"]
                elif ev.type == pg.MOUSEWHEEL:
                    thr = float(np.clip(thr + 0.05 * ev.y, 0.0, 1.0))
            keys = pg.key.get_pressed()
            thr = float(np.clip(thr + 0.01 * (keys[pg.K_w] - keys[pg.K_s]), 0.0, 1.0))
            roll_key = float(keys[pg.K_d] - keys[pg.K_a])
            rud_key = float(keys[pg.K_e] - keys[pg.K_q])
            dx, dy = pg.mouse.get_rel()
            rel = relative_ned(own, other)
            if pg.mouse.get_pressed()[2]:  # padlock
                padlock = True
                u = rel / max(np.linalg.norm(rel), 1.0)
                az, el = np.arctan2(u[1], u[0]), -np.arcsin(np.clip(u[2], -1, 1))
            elif not paused:
                az += np.radians(dx * MOUSE_DEG_PER_PX)
                el = float(np.clip(el - np.radians(dy * MOUSE_DEG_PER_PX), np.radians(-85), np.radians(85)))

            # ---- physics at 15 Hz (real time x speed)
            now = time.perf_counter()
            acc += 0.0 if paused else (now - t_last) * args.speed
            t_last = now
            while acc >= DT and not done:
                acc -= DT
                prev_own, prev_other = own, other
                ail, elev, _ = instructor(env.fdms["agent_1"], aim_vector(az, el))
                ail = float(np.clip(ail + roll_key, -1, 1))
                actions = {"agent_1": np.array([ail, elev, thr * 2 - 1, rud_key], dtype=np.float32)[:env.action_dim]}
                if policy is not None:
                    a2 = np.asarray(policy.predict(obs["agent_2"], deterministic=not args.stochastic)[0], dtype=np.float32)
                    a2 = np.clip(a2, -1, 1)
                    if len(a2) < env.action_dim:
                        a2 = np.concatenate([a2, np.zeros(env.action_dim - len(a2), dtype=np.float32)])
                    actions["agent_2"] = a2
                obs, _, terms, truncs, infos = env.step(actions)
                step += 1
                if infos.get("agent_1", {}).get("reward_components"):
                    last_a = infos["agent_1"]
                if infos.get("agent_2", {}).get("reward_components"):
                    last_b = infos["agent_2"]
                own, other = read_state(env.fdms["agent_1"]), read_state(env.fdms["agent_2"])
                kill["agent_1"], _ = update_kill(kill["agent_1"], env, own, other, rule)
                kill["agent_2"], _ = update_kill(kill["agent_2"], env, other, own, rule)
                frames.append(record_frame(env, kill, actions["agent_1"], az, el))
                for name, st in (("agent_1", own), ("agent_2", other)):
                    trails[name].append(abs_ned(st, lat0))
                    del trails[name][:-n_trail]
                done = any(terms.values()) or any(truncs.values()) or "agent_1" not in obs or (
                    policy is not None and "agent_2" not in obs)

            # ---- frame: drawn between the last two physics steps (interpolated), so motion is smooth at any frame rate
            blend = 0.0 if paused else min(acc / DT, 1.0)
            r_own, r_other = lerp_state(prev_own, own, blend), lerp_state(prev_other, other, blend)
            rel = relative_ned(r_own, r_other)
            dist = float(np.linalg.norm(rel))
            v_rel = np.asarray(r_other["v_ned"]) - np.asarray(r_own["v_ned"])
            closure = -float(np.dot(rel, v_rel)) / max(dist, 1.0)
            hud = hud_state(env, r_own, r_other, rel, rule, kill, step, red_name, score, thr, closure, az, el, padlock)
            hud["paused"] = paused
            if toast is not None and time.perf_counter() - toast[0] < 3.0:
                hud["hint"] = toast[1]
            r_abs = abs_ned(r_own, lat0)
            shown = {name: trails[name] + [abs_ned(st, lat0)] for name, st in (("agent_1", r_own), ("agent_2", r_other))}
            view.draw(az, el, r_own, r_other, rel, shown, r_abs, hud)
            pg.time.wait(1)

        if not running and step < 15:
            break
        if last_a is not None and step > 0:
            rc_b = last_b.get("reward_components") if last_b else None
            ended = any(terms.values()) or any(truncs.values())
            outcome = classify(last_a["reward_components"], rc_b) if ended else "aborted"
            if ended:
                key = {"victory": "win", "opp_crash": "win", "defeat": "loss", "crash": "loss"}.get(outcome, "draw")
                score[key] += 1
            banner = OUTCOME_TEXT.get(outcome, outcome).replace("BLUE", "YOU").replace("RED", "ENEMY")
            last_record = save_record(frames, {"red": red_name, "outcome": outcome, "banner": banner, "ic": args.ic,
                                               "collision_ft": args.collision_ft, "rule": list(rule)})
            print(f"{banner} after {step * DT:.0f} s  ({score})  replay: {last_record}", flush=True)
            if not running:
                break
            hud = hud_state(env, own, other, relative_ned(own, other), rule, kill, step, red_name, score, thr, 0.0, az, el, False)
            hud.update(banner=banner, kill_on=False, them_on=False, blocked=False, cpa=0.0,
                       hint="O / 0: watch this episode in Rerun     any other key: next")
            t_end = time.perf_counter()
            while running and time.perf_counter() - t_end < 6.0:  # result banner, then a new episode
                go = False
                for ev in pg.event.get():
                    if ev.type == pg.QUIT or (ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE):
                        running = False
                    elif ev.type == pg.KEYDOWN and ev.key in REPLAY_KEYS:
                        replay_proc = open_replay(last_record, replay_proc)
                        hud["hint"] = f"opening replay in Rerun: {last_record.name}   (any key: next)"
                        t_end = time.perf_counter()
                    elif ev.type == pg.KEYDOWN:
                        go = True
                if go:
                    break
                view.draw(az, el, own, other, relative_ned(own, other), trails, abs_ned(own, lat0), hud)
                pg.time.wait(30)
    view.grab(False)
    pg.quit()
    print("final score:", score)


ANGLE_KEYS = ("phi", "psi")  # wrap at +-pi when interpolating


def lerp_state(a, b, t):
    """read_state snapshot between two physics steps (t in [0, 1]); angles take the short way round."""
    out = {}
    for k, vb in b.items():
        va = a[k]
        if k in ANGLE_KEYS:
            out[k] = va + ((vb - va + np.pi) % (2 * np.pi) - np.pi) * t
        elif isinstance(vb, np.ndarray) or isinstance(vb, (int, float)):
            out[k] = va + (vb - va) * t
        else:
            out[k] = vb
    return out


RECORD_DIR = Path(__file__).resolve().parent / "play_records"
REPLAY_KEYS = None  # set once pygame is up: O, 0 and keypad 0
POSE_FIELDS = ("lat", "lon", "alt_m", "roll", "pitch", "yaw", "kts")


def record_frame(env, kill, action, az, el):
    """One step of the episode for the replay: both poses, kill counters, our controls and aim."""
    pa, pb = read_pose(env.fdms["agent_1"]), read_pose(env.fdms["agent_2"])
    return ([pa[k] for k in POSE_FIELDS], [pb[k] for k in POSE_FIELDS], [kill["agent_1"], kill["agent_2"]],
            [float(x) for x in action] + [0.0] * (4 - len(action)), [az, el],
            env.fdms["agent_1"]["accelerations/Nz"], env.fdms["agent_2"]["accelerations/Nz"])


def save_record(frames, meta):
    """The episode as a small .npz in play_records/ (watch it with --replay or the O key)."""
    if not frames:
        return None
    RECORD_DIR.mkdir(exist_ok=True)
    path = RECORD_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{meta['outcome']}.npz"
    cols = list(zip(*frames))
    np.savez_compressed(path, a=np.array(cols[0]), b=np.array(cols[1]), kill=np.array(cols[2]), act=np.array(cols[3]),
                        aim=np.array(cols[4]), nz_a=np.array(cols[5]), nz_b=np.array(cols[6]), meta=json.dumps(meta))
    return path


def open_replay(path, proc):
    """Open a recorded episode in Rerun from a separate process, so the game keeps its frame rate."""
    if proc is not None and proc.poll() is None:
        return proc
    log = open(RECORD_DIR / "replay.log", "a")
    return subprocess.Popen([sys.executable, "-m", "tasks.dogfight_sf_scratch.play", "--replay", str(path)],
                            cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)


def replay_rerun(path, spawn=True, model_scale=1.0):
    """Log a recorded episode to Rerun on a step / sim_time timeline: models, trails, kill cones, labels,
    telemetry (distance, altitude, speed, g, kill counters, our stick and throttle)."""
    import rerun as rr

    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    lo, hi, cone = meta["rule"][0], meta["rule"][1], meta["rule"][2]
    rec = rr.RecordingStream("F16_Dogfight_Replay", recording_id=Path(path).stem)
    if spawn:
        rec.spawn()
    rec.log("bilgi", rr.TextDocument(f"{Path(path).name}\nYOU (blue) vs {meta['red']} (red)\n{meta['banner']}\n"
                                     f"start {meta['ic']}, collision {meta['collision_ft']:.0f} ft"), static=True)
    for name in ("agent_0", "agent_1"):
        rec.log(f"radar/{name}/model", rr.Asset3D(path=str(next(p for p in (REPO_ROOT / "static/f16_gearup.glb", REPO_ROOT / "static/f16.glb") if p.exists()))), static=True)
    origin = d["a"][0, 0], d["a"][0, 1]
    lon_to_m = LAT_TO_M * np.cos(np.radians(origin[0]))
    trails = {"agent_0": [], "agent_1": []}
    for i in range(len(d["a"])):
        rec.set_time("step", sequence=i + 1)
        rec.set_time("sim_time", duration=(i + 1) * DT)
        xyz = {}
        for name, key, color, label, k in (("agent_0", "a", BLUE, "YOU", 0), ("agent_1", "b", RED, meta["red"], 1)):
            lat, lon, alt_m, roll, pitch, yaw, kts = d[key][i]
            xyz[name] = [(lon - origin[1]) * lon_to_m, (lat - origin[0]) * LAT_TO_M, alt_m]
            rec.log(f"radar/{name}/model", rr.Transform3D(translation=xyz[name], rotation=rr.Quaternion(
                xyzw=aircraft_quat(roll, pitch, yaw)), scale=GLB_TO_M * model_scale))
            trails[name].append(xyz[name])
            if i % 3 == 0 and len(trails[name]) > 2:
                rec.log(f"radar/{name}/rota", rr.LineStrips3D([trails[name][-600:]], colors=[color]))
            nose = nose_ned(np.radians(roll), np.radians(pitch), np.radians(yaw))
            rec.log(f"radar/{name}/koni", rr.LineStrips3D(cone_strips(xyz[name], [nose[1], nose[0], -nose[2]], lo, hi, cone),
                                                          colors=[color]))
            rec.log(f"radar/{name}/etiket", rr.Points3D([[xyz[name][0], xyz[name][1], xyz[name][2] + 70.0]], colors=[color],
                                                        radii=[1.5], labels=[f"{label}  kill {int(d['kill'][i, k])}/{meta['rule'][4]}  {kts:.0f} kt"]))
            rec.log(f"telemetri/irtifa_m/{label}", rr.Scalars(alt_m))
            rec.log(f"telemetri/hiz_kt/{label}", rr.Scalars(kts))
            rec.log(f"telemetri/kill/{label}", rr.Scalars(float(d["kill"][i, k])))
        rec.log("telemetri/mesafe_ft", rr.Scalars(float(np.linalg.norm(np.subtract(xyz["agent_0"], xyz["agent_1"]))) / 0.3048))
        rec.log("telemetri/g/YOU", rr.Scalars(float(d["nz_a"][i])))
        rec.log(f"telemetri/g/{meta['red']}", rr.Scalars(float(d["nz_b"][i])))
        for j, ch in enumerate(("aileron", "elevator", "throttle", "rudder")):
            rec.log(f"telemetri/kumanda/{ch}", rr.Scalars(float(d["act"][i, j])))
    rec.log("olaylar", rr.TextLog(meta["banner"]))
    rec.flush()


def hud_state(env, own, other, rel, rule, kill, step, red_name, score, thr, closure, az, el, padlock):
    dist = float(np.linalg.norm(rel))
    v_rel = np.asarray(other["v_ned"]) - np.asarray(own["v_ned"])
    their_ata = np.degrees(np.arccos(np.clip(
        -np.dot(nose_ned(other["phi"], other["theta"], other["psi"]), rel) / max(dist, 1.0), -1, 1)))
    off = np.degrees(np.arccos(np.clip(np.dot(nose_ned(own["phi"], own["theta"], own["psi"]), aim_vector(az, el)), -1, 1)))
    return {
        "cone_deg": rule[2], "kill_on": update_kill(0, env, own, other, rule)[1],
        "them_on": update_kill(0, env, other, own, rule)[1], "blocked": their_ata < rule[3] and dist < 2 * rule[1],
        "cpa": env.cpa_severity(rel, v_rel, env.cpa_full_ft, env.cpa_zero_ft), "closure": closure, "thr": thr,
        "ap": "PADLOCK" if padlock else f"AIM {off:4.0f} deg off", "kill_us": kill["agent_1"],
        "kill_them": kill["agent_2"], "steps": rule[4], "t": step * DT, "red_name": red_name,
        "score": f"W{score['win']} L{score['loss']} D{score['draw']}",
    }


if __name__ == "__main__":
    main()
