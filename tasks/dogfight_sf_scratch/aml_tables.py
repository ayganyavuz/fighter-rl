"""Load-factor tables of the JSBSim F-16 for the AML opponent (aml_bot.py), measured in JSBSim.

AML (Burgin et al., NASA CR-3985 / CR-4160) selects its g level from two aircraft tables, the maximum load
factor LODMX and the sustained load factor LODST, both as functions of altitude and Mach. The reports carry
them for their F-4 / F-15; this script measures them for the JSBSim F-16 our env flies:

- LODST: full afterburner, wings-level pulls commanded to n = 1, 1.5, ... LODMX by a PI loop on Nz; the
  specific excess power P_s = hdot + V * Vdot / g is averaged over 1 s after 1 s of settling, against the
  load factor actually achieved (the loop does not hold every command: alpha limit, high-q overshoot). The
  sustained load factor is the achieved n where P_s crosses zero, i.e. where thrust balances drag.
- LODMX: full aft stick for 2 s, the peak Nz, capped at 9 g (the F-16 limit; JSBSim overshoots it at high
  dynamic pressure); at low speed the alpha limiter keeps it lower.

    .venv/bin/python -m tasks.dogfight_sf_scratch.aml_tables      # writes aml_f16_tables.json next to this file
"""

import json
from pathlib import Path

import jsbsim
import numpy as np

OUT = Path(__file__).resolve().parent / "aml_f16_tables.json"
ALTS_FT = [1000, 5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000]
MACHS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
G = 32.174
HZ = 60
N_LIMIT = 9.0  # F-16 structural limit (and our g_limit_penalty); JSBSim overshoots it at high dynamic pressure


def _fdm(alt, mach):
    f = jsbsim.FGFDMExec(None)
    f.set_debug_level(0)
    f.load_model("f16")
    f.set_dt(1.0 / HZ)
    f["ic/h-sl-ft"] = alt
    f["ic/mach"] = mach
    f["ic/theta-deg"] = 0.0
    f["ic/phi-deg"] = 0.0
    f["ic/psi-true-deg"] = 0.0
    f["propulsion/engine[0]/set-running"] = 1
    f["fcs/throttle-cmd-norm[0]"] = 1.0
    f.run_ic()
    f["fcs/gear-cmd-norm"] = 0.0
    for k in range(3):
        f[f"gear/unit[{k}]/pos-norm"] = 0.0
    return f


def excess_power(alt, mach, n, settle_s=1.0, measure_s=1.0):
    """(P_s ft/s, achieved load factor) of a wings-level pull commanded to load factor n, full afterburner. The
    achieved n is reported because the loop cannot always hold the command (alpha limit, high-q overshoot)."""
    f = _fdm(alt, mach)
    integ, ps, nz = 0.0, [], []
    for i in range(int((settle_s + measure_s) * HZ)):
        err = n - f["accelerations/Nz"]
        integ = np.clip(integ + err / HZ, -5.0, 5.0)
        f["fcs/elevator-cmd-norm"] = float(np.clip(-(0.25 * err + 0.6 * integ), -1.0, 1.0))
        f["fcs/aileron-cmd-norm"] = float(np.clip(-2.0 * f["attitude/phi-rad"], -1.0, 1.0))
        f["fcs/throttle-cmd-norm[0]"] = 1.0
        v0 = f["velocities/vt-fps"]
        f.run()
        if i >= settle_s * HZ:
            vdot = (f["velocities/vt-fps"] - v0) * HZ
            ps.append(f["velocities/h-dot-fps"] + f["velocities/vt-fps"] * vdot / G)
            nz.append(f["accelerations/Nz"])
    return float(np.mean(ps)), float(np.mean(nz))


def max_load(alt, mach):
    f = _fdm(alt, mach)
    peak = 0.0
    for _ in range(2 * HZ):
        f["fcs/elevator-cmd-norm"] = -1.0
        f["fcs/throttle-cmd-norm[0]"] = 1.0
        f.run()
        peak = max(peak, f["accelerations/Nz"])
    return float(min(peak, N_LIMIT))


def sustained_load(alt, mach, nmax):
    """Largest achieved load factor with P_s >= 0, from a sweep of commanded n (linear interpolation of the P_s zero
    crossing between neighbouring points)."""
    pts = sorted(excess_power(alt, mach, n)[::-1] for n in np.arange(1.0, nmax + 0.01, 0.5))  # (n achieved, P_s)
    best = 1.0
    for (n0, p0), (n1, p1) in zip(pts, pts[1:]):
        if p0 >= 0.0:
            best = max(best, n0)
        if p0 >= 0.0 > p1 and n1 > n0:
            best = max(best, n0 + (n1 - n0) * p0 / (p0 - p1))
    if pts and pts[-1][1] >= 0.0:
        best = max(best, pts[-1][0])
    return float(min(best, nmax))


def main():
    lodmx = [[round(max_load(a, m), 2) for m in MACHS] for a in ALTS_FT]
    lodst = [[round(sustained_load(a, m, lodmx[i][j]), 2) for j, m in enumerate(MACHS)] for i, a in enumerate(ALTS_FT)]
    OUT.write_text(json.dumps({"alt_ft": ALTS_FT, "mach": MACHS, "lodmx": lodmx, "lodst": lodst,
                               "source": "measured in JSBSim f16 by aml_tables.py (full afterburner)"}, indent=1))
    for name, tab in (("LODMX", lodmx), ("LODST", lodst)):
        print(name, "rows alt", ALTS_FT, "cols Mach", MACHS)
        for a, row in zip(ALTS_FT, tab):
            print(f"{a:6d}", " ".join(f"{x:5.2f}" for x in row))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
