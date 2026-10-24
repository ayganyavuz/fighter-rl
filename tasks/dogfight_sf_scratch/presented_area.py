"""Presented area of the F-16 seen from any direction (kill_rule "area", Exp 24.3).

The area an aircraft shows along a line of sight is the area of its silhouette: the union of the model's triangles
projected onto the plane normal to that line. Measured once from static/f16.glb (gear-down meshes left out) on a
5 deg grid of body-axis directions and stored in f16_presented_area.npz next to this file (static/* is not in git):
nose / tail on 5.0 m^2, side 25.4 m^2, top / bottom 50.7 m^2. The environment reads the table with bilinear
interpolation (presented_area_m2); a box model A_x|u_x| + A_y|u_y| + A_z|u_z| overestimates it by up to 60%.

Regenerate the table (needs Pillow):

    .venv/bin/python -m tasks.dogfight_sf_scratch.presented_area static/f16.glb
"""

import json
import os
import struct
import sys

import numpy as np

TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "f16_presented_area.npz")
GLB_TO_M = 0.1  # static/f16.glb is in units of 0.1 m (as watch.GLB_TO_M)
STEP_DEG = 5
PX_PER_M = 25.0
_TABLE = None


def body_from_ned(phi, theta, psi):
    """Rotation matrix NED -> body (x nose, y right wing, z down)."""
    cf, sf, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    return np.array([
        [ct * cp, ct * sp, -st],
        [sf * st * cp - cf * sp, sf * st * sp + cf * cp, sf * ct],
        [cf * st * cp + sf * sp, cf * st * sp - sf * cp, cf * ct],
    ])


def _table():
    global _TABLE
    if _TABLE is None:
        z = np.load(TABLE_PATH)
        _TABLE = (z["A"].astype(float), float(z["step_deg"]))
    return _TABLE


def max_area_m2():
    return float(_table()[0].max())


def planform_area_m2():
    """Area seen from straight above (the kill_rule "area" reference: a planform target dies in tracking_steps_to_win
    steps; a few views slightly off the vertical show up to ~0.5% more)."""
    return presented_area_body([0.0, 0.0, 1.0])


def presented_area_body(u):
    """Area (m^2) seen along the body-axis direction u (any length; u and -u see the same silhouette)."""
    A, step = _table()
    u = np.asarray(u, dtype=float)
    n = np.linalg.norm(u)
    if n <= 0.0:
        return float(A.max())
    ux, uy, uz = u / n
    el = np.degrees(np.arcsin(np.clip(-uz, -1.0, 1.0))) + 90.0  # 0 = seen from below ... 180 = from above
    az = np.degrees(np.arctan2(abs(uy), ux))  # 0 = nose on, 180 = tail on (left / right symmetric)
    i, j = min(el / step, A.shape[0] - 1.000001), min(az / step, A.shape[1] - 1.000001)
    i0, j0 = int(i), int(j)
    fi, fj = i - i0, j - j0
    return float((A[i0, j0] * (1 - fj) + A[i0, j0 + 1] * fj) * (1 - fi)
                 + (A[i0 + 1, j0] * (1 - fj) + A[i0 + 1, j0 + 1] * fj) * fi)


def presented_area_m2(phi, theta, psi, los_ned):
    """Area (m^2) an aircraft with attitude (phi, theta, psi) shows to a viewer along the NED line los_ned."""
    return presented_area_body(body_from_ned(phi, theta, psi) @ np.asarray(los_ned, dtype=float))


# ----------------------------------------------------------------------------- table generation (offline only)

_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
SKIP_MESHES = ("landingOn",)  # gear down (F-16-landingOn_6, F-16-landingOnLight_7)


def load_glb_triangles(path):
    """Triangles (N, 3, 3) in metres and body axes (x nose, y right wing, z down) of a glTF binary."""
    b = open(path, "rb").read()
    jl = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + jl])
    off = 20 + jl
    blob = b[off + 8:off + 8 + struct.unpack("<I", b[off:off + 4])[0]]

    def accessor(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        dt, nc = _CT[a["componentType"]], _NC[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        size, stride = np.dtype(dt).itemsize * nc, bv.get("byteStride", 0)
        if stride and stride != size:
            raw = np.frombuffer(blob, np.uint8, count=stride * a["count"], offset=start).reshape(a["count"], stride)
            return raw[:, :size].copy().view(dt).reshape(a["count"], nc)
        return np.frombuffer(blob, dt, count=a["count"] * nc, offset=start).reshape(a["count"], nc)

    def local(n):
        if "matrix" in n:
            return np.array(n["matrix"], float).reshape(4, 4).T
        m = np.eye(4)
        if "scale" in n:
            m = np.diag(list(n["scale"]) + [1.0]) @ m
        if "rotation" in n:
            x, y, z, w = n["rotation"]
            r = np.eye(4)
            r[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
            m = r @ m
        if "translation" in n:
            t = np.eye(4)
            t[:3, 3] = n["translation"]
            m = t @ m
        return m

    tris = []

    def walk(i, parent, parent_name):
        n = j["nodes"][i]
        m = parent @ local(n)
        if "mesh" in n and not any(s in parent_name for s in SKIP_MESHES):
            for p in j["meshes"][n["mesh"]]["primitives"]:
                if p.get("mode", 4) != 4:
                    continue
                v = accessor(p["attributes"]["POSITION"]).astype(float)
                v = (np.c_[v, np.ones(len(v))] @ m.T)[:, :3]
                idx = accessor(p["indices"]).reshape(-1) if "indices" in p else np.arange(len(v))
                tris.append(v[idx.reshape(-1, 3)])
        for c in n.get("children", []):
            walk(c, m, n.get("name", ""))

    for r in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4), "")
    T = np.concatenate(tris) * GLB_TO_M
    # model axes: X nose, Y up, Z right wing (canopy / HUD at +X, +Y) -> body x = X, y = Z, z = -Y
    return np.stack([T[..., 0], T[..., 2], -T[..., 1]], -1)


def silhouette_area(T, u, px_per_m=PX_PER_M):
    """Area (m^2) of the union of the triangles T projected along the unit direction u (rasterised)."""
    from PIL import Image, ImageDraw

    a = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    P = np.stack([T @ e1, T @ e2], -1)
    lo, hi = P.reshape(-1, 2).min(0), P.reshape(-1, 2).max(0)
    w, h = (np.ceil((hi - lo) * px_per_m) + 4).astype(int)
    img = Image.new("1", (int(w), int(h)), 0)
    draw = ImageDraw.Draw(img)
    for t in (P - lo) * px_per_m + 2:
        draw.polygon([tuple(t[0]), tuple(t[1]), tuple(t[2])], fill=1)
    return float(np.asarray(img).sum()) / px_per_m ** 2


def _area_at(args):
    T, el, az = args
    e, a = np.radians(el), np.radians(az)
    return silhouette_area(T, np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), -np.sin(e)]))


def build_table(glb_path, out_path=TABLE_PATH, procs=None):
    """A[i, j]: area seen from elevation EL[i] = -90 + 5 i (below -> above) and azimuth AZ[j] = 5 j (nose -> tail)."""
    import multiprocessing as mp

    T = load_glb_triangles(glb_path)
    EL, AZ = np.arange(-90, 91, STEP_DEG), np.arange(0, 181, STEP_DEG)
    with mp.Pool(procs) as pool:
        A = np.array(pool.map(_area_at, [(T, e, a) for e in EL for a in AZ])).reshape(len(EL), len(AZ))
    np.savez(out_path, A=A.astype(np.float32), step_deg=STEP_DEG)
    return A


if __name__ == "__main__":
    A = build_table(sys.argv[1] if len(sys.argv) > 1 else "static/f16.glb")
    mid = A.shape[0] // 2
    print(f"nose {A[mid, 0]:.2f}  tail {A[mid, -1]:.2f}  side {A[mid, A.shape[1] // 2]:.2f}  "
          f"top {A[-1, 0]:.2f}  bottom {A[0, 0]:.2f} m^2 -> {TABLE_PATH}")
