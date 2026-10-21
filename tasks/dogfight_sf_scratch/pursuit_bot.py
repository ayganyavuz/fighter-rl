"""Pure pursuit and lead pursuit opponents (Exp 24): AMLB's flight layer (aml_bot.py) without its decision tree.

Both bots always attack. Every `decision_steps` (default 1: every step) they pick an aim point, turn in the
maneuver plane through it at AMLB's airspeed-oriented load factor (the intercept-circle load in the forward
sector if lower, max g from the measured F-16 tables), point the nose straight at the opponent once it is within
30 deg of the velocity (AMLB's pointing algorithm, the shot), and keep AMLB's dive recovery and throttle law.

  pure_pursuit   aim point = the opponent's current position.
  lead_pursuit   beyond switch_ft: aim point = the opponent's position LEAD_S ahead along its velocity,
                 LEAD_S = min(range / 3000 ft/s, 1.5 s) (a gun time of flight; the cap from 4500 ft on), no pointing;
                 inside switch_ft: pure pursuit, so it can hold its nose on the opponent for the kill (the kill cone is
                 measured to the current position, a held lead angle would never score).

TUNED holds the settings the env flies (make_pursuit_bot). lead_pursuit's were tuned for the most bot wins under the
Exp 24 rules (5 deg lock, 50 ft collision) in a sweep against E22@100M (216 + 64 settings x 40 paired episodes, then
the top settings x 200 episodes against E22@100M, E21 and E22@200M): switch to pure pursuit inside 10,000 ft, point
the nose within 45 deg, max load factor, intercept-circle cap kept, AMLB throttle. Bot wins 37.5 / 23.0 / 43.0 % against
the three (the class defaults: 19.5 / 16.5 / 23.5 %). pure_pursuit keeps the class defaults.

They are training opponents (SelfPlayDogfightEnv.PURSUIT_BEHAVIORS, opt-in per config via scripted_behaviors) and
score kills like any bot with bot_wez.
"""

import numpy as np

from tasks.dogfight_sf_scratch.aml_bot import AMLB, CORNER_KCAS, G, plane_axes

PURSUIT_BEHAVIORS = ("pure_pursuit", "lead_pursuit")
LEAD_SWITCH_FT = 5000.0
LEAD_GUN_FPS, LEAD_MAX_S = 3000.0, 1.5
POINTING_DEG = 30.0


def lead_time_s(rng_ft, gun_fps=LEAD_GUN_FPS, max_s=LEAD_MAX_S):
    return min(rng_ft / gun_fps, max_s)


TUNED = {
    "pure_pursuit": {},
    "lead_pursuit": dict(switch_ft=10000.0, lead_max_s=1.5, pointing_deg=45.0, g_frac=1.0, intercept=True,
                         full_throttle=False),
}


def make_pursuit_bot(behavior, floor_ft):
    return PursuitBot(lead=behavior == "lead_pursuit", floor_ft=floor_ft, **TUNED[behavior])


class PursuitBot(AMLB):
    """`step(own_fdm, opp_fdm)` -> normalised FBW commands, as AMLB. lead: lead_pursuit, else pure_pursuit.

    Tuning knobs (defaults = the module constants and AMLB's laws):
      switch_ft      lead pursuit only beyond this range, pure pursuit inside
      lead_gun_fps / lead_max_s   lead time min(range / lead_gun_fps, lead_max_s)
      pointing_deg   nose-pointing (the shot) once the opponent is this close to our velocity, in the pure phase
      g_frac         None = AMLB's airspeed-oriented load factor; a number = that fraction of the max load factor
      intercept      also cap the load at the intercept circle's (AMLB, in the forward sector)
      full_throttle  full throttle except in dive recovery (AMLB's law idles inside 3000 ft and on overshoots)
    """

    def __init__(self, lead=False, decision_steps=1, floor_ft=0.0, dt=1.0 / 15.0, switch_ft=LEAD_SWITCH_FT,
                 lead_gun_fps=LEAD_GUN_FPS, lead_max_s=LEAD_MAX_S, pointing_deg=POINTING_DEG, g_frac=None,
                 intercept=True, full_throttle=False):
        self.lead = bool(lead)
        self.switch_ft, self.lead_gun_fps, self.lead_max_s = float(switch_ft), float(lead_gun_fps), float(lead_max_s)
        self.pointing_deg = float(pointing_deg)
        self.g_frac = None if g_frac is None else float(g_frac)
        self.intercept, self.full_throttle = bool(intercept), bool(full_throttle)
        super().__init__(decision_steps=decision_steps, floor_ft=floor_ft, dt=dt)

    def aim_point(self, me, opp):
        """NED vector (ft) from us to the aim point, and whether it is a lead point."""
        rel = self._rel(me, opp)
        rng = float(np.linalg.norm(rel))
        if self.lead and rng > self.switch_ft:
            return rel + lead_time_s(rng, self.lead_gun_fps, self.lead_max_s) * opp["v"], True
        return rel, False

    def _decide(self, me, opp, lodmx, lodst):
        aim, leading = self.aim_point(me, opp)
        speed = float(np.linalg.norm(me["v"]))
        rel = self._rel(me, opp)
        lam = np.degrees(np.arccos(np.clip(np.dot(me["v"], rel) / max(speed * np.linalg.norm(rel), 1e-6), -1.0, 1.0)))
        if not leading and lam <= self.pointing_deg:
            self._set(7, pointing=True)
            return
        self.pointing = False
        vn, up, right = plane_axes(me["v"])
        rho = float(np.arctan2(np.dot(aim, right), np.dot(aim, up)))
        if self.g_frac is not None:
            glvpos = self.g_frac
        else:
            glvpos = (lodst + lodmx) / (2.0 * lodmx) if speed > 400.0 else lodst / lodmx
            if me["kcas"] > 1.2 * CORNER_KCAS:
                glvpos = (lodst + lodmx) / (2.0 * lodmx)
        glev = glvpos
        lam_aim = np.degrees(np.arccos(np.clip(np.dot(me["v"], aim) / max(speed * np.linalg.norm(aim), 1e-6), -1.0, 1.0)))
        if self.intercept and lam_aim < 60.0:
            # intercept circle through the aim point, tangent to our velocity (AMLB): no more g than it needs
            u = np.cos(rho) * up + np.sin(rho) * right
            zmt = float(np.dot(aim, u))
            if zmt > 1e-3:
                radius = float(np.dot(aim, aim)) / (2.0 * zmt)
                glev = min(glvpos, self._load_for(vn, u, speed ** 2 / radius / G) / lodmx)
        self._set(3 if leading else 4, rho=rho, glev=glev)

    def _throttle(self, me, opp):
        if self.full_throttle and self.mode not in (1, 2):
            return 1.0
        return super()._throttle(me, opp)
