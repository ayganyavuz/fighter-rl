"""Wind and turbulence for Stage 5 (see STAGE5_DESIGN.md sections 5-6).

Both are applied to every FDM *before* `run_ic()`:
  * wind through the IC properties `ic/vw-mag-fps` / `ic/vw-dir-deg` (the wind
    vector is (mag*cos(dir), mag*sin(dir)) north/east). The IC speed is interpreted
    as ground speed, so the initial airspeed shifts by the wind's component along
    the heading (<= ~20 kts at the 95th percentile, well inside the IC spread).
    Setting `atmosphere/wind-*` before `run_ic()` is silently ignored by JSBSim,
    and after `run_ic()` it makes the airspeed jump.
  * MIL-F-8785C turbulence through `atmosphere/turb-type = 3` and the severity
    index. Each FDM gets its own random seed: JSBSim's default seed is identical for
    every FDM (two aircraft / every new episode would otherwise see exactly the same
    turbulence realisation).
"""
import numpy as np

# windspeed_at_20ft_AGL-fps per severity. W20 only matters below ~2000 ft AGL (low
# altitude model, sigma ~ 0.078 * W20 at 1000 ft, blended up to the severity table
# between 1000 and 2000 ft; above 2000 ft it has no effect). Chosen so the
# low-altitude sigma meets the severity-table sigma at 2000 ft (measured: ~1.4, 2.8,
# 4.9, 6.8 ft/s for severity 1-4); 5 and 6 (stress levels, evaluation only) are
# extrapolations.
W20_FPS = {0: 0.0, 1: 18.0, 2: 36.0, 3: 63.0, 4: 88.0, 5: 150.0, 6: 230.0}
TURB_TYPE_MILSPEC = 3


def apply_wind_ic(fdm, wind_north_fps, wind_east_fps):
    mag = float(np.hypot(wind_north_fps, wind_east_fps))
    direction = float(np.degrees(np.arctan2(wind_east_fps, wind_north_fps)) % 360.0)
    fdm["ic/vw-mag-fps"] = mag
    fdm["ic/vw-dir-deg"] = direction


def apply_turbulence(fdm, severity, seed):
    if severity <= 0:
        return
    if severity not in W20_FPS:
        raise ValueError(f"unsupported turbulence severity {severity}")
    fdm["atmosphere/turb-type"] = TURB_TYPE_MILSPEC
    fdm["atmosphere/turbulence/milspec/severity"] = float(severity)
    fdm["atmosphere/turbulence/milspec/windspeed_at_20ft_AGL-fps"] = W20_FPS[severity]
    fdm["atmosphere/turb-gain"] = 1.0
    fdm["atmosphere/turb-rate"] = 10.0
    fdm["atmosphere/randomseed"] = int(seed)


def configure_fdm_disturbances(fdm, plan):
    """Apply an EpisodePlan's wind and turbulence to one FDM (call before run_ic)."""
    wn, we = plan.wind_ned_fps
    if wn or we:
        apply_wind_ic(fdm, wn, we)
    if plan.severity > 0:
        apply_turbulence(fdm, plan.severity, np.random.randint(1, 2**31 - 1))
