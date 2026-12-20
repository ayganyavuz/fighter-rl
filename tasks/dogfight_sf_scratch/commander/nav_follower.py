"""Dubins + V_plan navigation follower for the Exp 27 commander (Navigation task = 10).

Wraps AMLB's flight layer (`tasks.dogfight_sf_scratch.aml_bot.AMLB`, same carrot-following law as `trajs/fly.py`'s
`SplineFollower`, with `shoot=False` and ground-floor dive recovery) and replaces AMLB's throttle rule with a simple
proportional autothrottle tracking `V_plan` in [500, 1200] ft/s TAS.
"""

import numpy as np

from tasks.dogfight_sf_scratch.aml_bot import AMLB, G, plane_axes, read_fdm
from trajs.reps import AZ, DUB_EL, R_RANGE, Dubins, Scene, lin, resample

DEFAULT_SPEED_FPS = (500.0, 1200.0)
DEFAULT_ALT_BAND_FT = (6000.0, 35000.0)
DEFAULT_DPSI_DEG = 120.0
THROTTLE_KP = 0.01  # (throttle unit) per (ft/s) speed error; 50 ft/s error -> +0.5 throttle


class NavDubinsFollower(AMLB):
    """Flies a commander-supplied Dubins trajectory + target TAS `V_plan` without needing an opponent."""

    def __init__(self, lookahead_s=1.5, floor_ft=1000.0, dt=1.0 / 15.0,
                 speed_fps=DEFAULT_SPEED_FPS, alt_band_ft=DEFAULT_ALT_BAND_FT, dpsi_deg=DEFAULT_DPSI_DEG, stacked=False):
        self.range_ft = (1000., 15000.) if stacked else R_RANGE
        self.lookahead_s = float(lookahead_s)
        self.speed_fps = (float(speed_fps[0]), float(speed_fps[1]))
        self.alt_band_ft = (float(alt_band_ft[0]), float(alt_band_ft[1]))
        self.dpsi_deg = float(dpsi_deg)
        super().__init__(decision_steps=1, floor_ft=floor_ft, dt=dt)

    def reset(self):
        super().reset()
        self.plan = None
        self.idx = 0
        self.v_plan = 850.0

    def set_command(self, own_fdm, params):
        """Build a fresh Dubins path from the aircraft's current state given params in [-1, 1]^5:
        [range, az, el, dpsi, V_plan]."""
        x = np.clip(np.asarray(params, dtype=float), -1.0, 1.0)
        self.command = x
        me = read_fdm(own_fdm)
        speed = max(float(np.linalg.norm(me["v"])), 1.0)
        v_plan = float(lin(x[4], *self.speed_fps))
        self.v_plan = v_plan
        build_speed = max(speed, v_plan)
        mach = max(me["mach"] * build_speed / speed, 0.2)
        v_dir = me["v"] / speed
        scene = Scene(v=v_dir * build_speed, opp_p=v_dir * 10000.0, opp_v=v_dir * build_speed,
                      alt_ft=me["alt"], mach=mach)

        rng = float(lin(x[0], *self.range_ft))
        az = float(np.radians(lin(x[1], *AZ)))
        el = float(np.radians(lin(x[2], *DUB_EL)))
        dpsi = float(np.radians(lin(x[3], -self.dpsi_deg, self.dpsi_deg)))
        psi0 = float(np.arctan2(scene.v[1], scene.v[0]))
        psi_g = psi0 + az
        goal_ne = rng * np.cos(el) * np.array([np.cos(psi_g), np.sin(psi_g)])
        raw_goal_alt = me["alt"] + rng * np.sin(el)
        goal_alt = float(np.clip(raw_goal_alt, self.alt_band_ft[0], self.alt_band_ft[1]))
        goal_down = me["alt"] - goal_alt

        try:
            pts = Dubins._path(scene, goal_ne, goal_down, psi0, psi0 + dpsi)
            if not np.isfinite(pts).all() or len(pts) < 2:
                raise ValueError("non-finite Dubins path")
        except ValueError:
            # Degenerate numerical draw: fly straight toward the clipped goal altitude
            t = np.linspace(0.0, 1.0, 50)
            pts = np.stack([t * v_dir[0] * rng, t * v_dir[1] * rng, t * goal_down], axis=1)

        self.plan = {
            "origin": {"lat": me["lat"], "lon": me["lon"], "alt": me["alt"]},
            "pts": resample(pts),
        }
        self.idx = 0

    def _decide(self, me, opp, lodmx, lodst):
        self.pointing = False
        speed = max(float(np.linalg.norm(me["v"])), 1.0)
        if self.plan is None:
            self._set(4, rho=0.0, glev=0.0)
            return
        pts = self.plan["pts"]
        pos = self._rel(self.plan["origin"], me)
        d = np.linalg.norm(pts[self.idx:] - pos, axis=1)
        self.idx += int(np.argmin(d))
        ds = float(np.linalg.norm(pts[1] - pts[0]))
        ahead = self.idx + int(np.ceil(self.lookahead_s * speed / max(ds, 1e-6)))
        if ahead < len(pts):
            aim = pts[ahead] - pos
        else:
            # Past the end of the path: continue along the final tangent
            tang = pts[-1] - pts[-2]
            aim = tang / max(float(np.linalg.norm(tang)), 1e-6) * (self.lookahead_s * speed)
        vn, up, right = plane_axes(me["v"])
        rho = float(np.arctan2(np.dot(aim, right), np.dot(aim, up)))
        u = np.cos(rho) * up + np.sin(rho) * right
        zmt = float(np.dot(aim, u))
        glev = 1.0
        if zmt > 1e-3:
            radius = float(np.dot(aim, aim)) / (2.0 * zmt)
            glev = min(1.0, self._load_for(vn, u, speed ** 2 / radius / G) / max(lodmx, 1e-3))
        self._set(4, rho=rho, glev=glev)

    def _throttle(self, me, opp):
        speed = float(np.linalg.norm(me["v"]))
        return float(np.clip(0.5 + THROTTLE_KP * (self.v_plan - speed), 0.0, 1.0))

    def step_nav(self, own_fdm):
        """Return a 4-dim [-1, 1] action [aileron, elevator, throttle, rudder] for TeamDogfightEnv."""
        cmd = self.step(own_fdm, own_fdm)
        return np.array([cmd["aileron"], cmd["elevator"], 2.0 * cmd["throttle"] - 1.0, cmd["rudder"]],
                        dtype=np.float32)
