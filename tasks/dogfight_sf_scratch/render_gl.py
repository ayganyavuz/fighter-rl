"""OpenGL (moderngl) scene for play.py: the textured F-16 of static/f16.glb, a ground grid, trails and a 2D overlay.

Frames: the scene is drawn in NED feet relative to our own aircraft (x north, y east, z down). The F-16 glb
(Sketchfab export, units of 0.1 m, nose +X, top +Y) is converted once to body axes in feet (x nose, y right
wing, z down) and centred on its bounding box, so a model matrix is the aircraft's attitude plus position.
"""

import io
import json
import struct
from pathlib import Path

import numpy as np

GLB = Path(__file__).resolve().parents[2] / "static" / "f16.glb"
GLB_UNIT_FT = 0.1 / 0.3048  # one model unit = 0.1 m
SKIP_MESHES = {6, 7}  # landing gear down + its light (we fly gear up: mesh 5 holds the closed doors)
SUN_NED = np.array([-0.35, 0.45, -0.82]) / np.linalg.norm([-0.35, 0.45, -0.82])  # towards the sun

_CT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def load_glb(path=GLB):
    """-> list of parts {"pos", "nrm", "uv" (N,k float32, body axes ft), "idx" (M,3), "material"} and the images."""
    blob = path.read_bytes()
    jlen = struct.unpack("<I", blob[12:16])[0]
    gl = json.loads(blob[20:20 + jlen])
    binc = blob[20 + jlen + 8:]

    def accessor(i):
        a = gl["accessors"][i]
        bv = gl["bufferViews"][a["bufferView"]]
        dt, n = np.dtype(_CT[a["componentType"]]), _NC[a["type"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", dt.itemsize * n)
        if stride == dt.itemsize * n:
            return np.frombuffer(binc, dt, a["count"] * n, off).reshape(a["count"], n)
        rows = np.frombuffer(binc, np.uint8, stride * a["count"], off).reshape(a["count"], stride)
        return rows[:, :dt.itemsize * n].copy().view(dt).reshape(a["count"], n)

    def matrix(node):
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T if "matrix" in node else np.eye(4)

    # glTF (x nose, y up, z right wing) -> body (x nose, y right, z down), in feet
    to_body = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    parts = []

    def walk(i, parent):
        node = gl["nodes"][i]
        t = parent @ matrix(node)
        if "mesh" in node and node["mesh"] not in SKIP_MESHES:
            rot = t[:3, :3]
            for prim in gl["meshes"][node["mesh"]]["primitives"]:
                at = prim["attributes"]
                pos = accessor(at["POSITION"]).astype(float) @ rot.T + t[:3, 3]
                nrm = accessor(at["NORMAL"]).astype(float) @ rot.T
                uv = accessor(at["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in at else np.zeros((len(pos), 2), np.float32)
                idx = accessor(prim["indices"]).astype(np.uint32).reshape(-1, 3)
                parts.append({"pos": pos @ to_body.T * GLB_UNIT_FT, "nrm": nrm @ to_body.T, "uv": uv, "idx": idx,
                              "material": gl["materials"][prim.get("material", 0)]})
        for c in node.get("children", []):
            walk(c, t)

    walk(gl["scenes"][gl.get("scene", 0)]["nodes"][0], np.eye(4))
    allpos = np.concatenate([p["pos"] for p in parts])
    centre = (allpos.min(0) + allpos.max(0)) / 2.0
    for p in parts:
        p["pos"] = (p["pos"] - centre).astype(np.float32)
        p["nrm"] = (p["nrm"] / np.maximum(np.linalg.norm(p["nrm"], axis=1, keepdims=True), 1e-9)).astype(np.float32)
    images = []
    for im in gl.get("images", []):
        bv = gl["bufferViews"][im["bufferView"]]
        images.append(binc[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]])
    textures = [gl["textures"][k]["source"] for k in range(len(gl.get("textures", [])))]
    return parts, images, textures


MODEL_VS = """
#version 330
uniform mat4 mvp; uniform mat4 model;
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv;
out vec3 v_nrm; out vec2 v_uv;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); v_nrm = mat3(model) * in_nrm; v_uv = in_uv; }
"""
MODEL_FS = """
#version 330
uniform sampler2D tex; uniform bool use_tex; uniform vec4 base; uniform vec3 tint; uniform float tint_amt;
uniform vec3 sun;
in vec3 v_nrm; in vec2 v_uv; out vec4 f;
void main() {
    vec4 c = use_tex ? texture(tex, v_uv) : base;
    vec3 n = normalize(v_nrm);
    float light = 0.45 + 0.65 * abs(dot(n, sun));  // double sided
    vec3 rgb = mix(c.rgb, tint, tint_amt) * light;
    f = vec4(rgb, use_tex ? 1.0 : base.a);
}
"""
GROUND_VS = """
#version 330
uniform mat4 vp; uniform vec3 ground; // (north, east) of our aircraft in the world, our altitude (ft)
in vec2 in_xy; out vec2 v_world; out vec2 v_rel;
void main() {
    vec3 p = vec3(in_xy, ground.z);
    v_world = in_xy + ground.xy; v_rel = in_xy;
    gl_Position = vp * vec4(p, 1.0);
}
"""
GROUND_FS = """
#version 330
uniform vec3 sky; uniform float alt; in vec2 v_world; in vec2 v_rel; out vec4 f;
float grid(vec2 w, float s) { vec2 g = abs(fract(w / s - 0.5) - 0.5) / fwidth(w / s); return 1.0 - min(min(g.x, g.y), 1.0); }
void main() {
    vec3 c = vec3(0.30, 0.36, 0.24);
    c = mix(c, vec3(0.42, 0.48, 0.34), grid(v_world, 5000.0) * 0.9);
    c = mix(c, vec3(0.34, 0.40, 0.28), grid(v_world, 1000.0) * 0.5);
    float fog = clamp(length(vec3(v_rel, alt)) / 250000.0, 0.0, 1.0);
    f = vec4(mix(c, sky, fog * fog), 1.0);
}
"""
LINE_VS = """
#version 330
uniform mat4 vp; in vec3 in_pos; void main() { gl_Position = vp * vec4(in_pos, 1.0); }
"""
LINE_FS = """
#version 330
uniform vec4 color; out vec4 f; void main() { f = color; }
"""
OVERLAY_VS = """
#version 330
in vec2 in_xy; out vec2 v_uv;
void main() { v_uv = vec2((in_xy.x + 1.0) / 2.0, (1.0 - in_xy.y) / 2.0); gl_Position = vec4(in_xy, 0.0, 1.0); }
"""
OVERLAY_FS = """
#version 330
uniform sampler2D tex; in vec2 v_uv; out vec4 f; void main() { f = texture(tex, v_uv); }
"""
SKY_RGB = (0.47, 0.62, 0.80)


class GLScene:
    def __init__(self, width, height, hfov_deg, near=3.0, far=2.0e6):
        import moderngl
        import pygame

        self.pg, self.mgl = pygame, moderngl
        self.w, self.h = width, height
        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        fx = np.tan(np.radians(hfov_deg / 2))
        fy = fx * height / width
        self.proj = np.array([[1 / fx, 0, 0, 0], [0, 1 / fy, 0, 0],
                              [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)], [0, 0, -1, 0]])
        # aircraft
        self.model_prog = self.ctx.program(vertex_shader=MODEL_VS, fragment_shader=MODEL_FS)
        parts, images, tex_src = load_glb()
        self.textures = []
        for data in images:
            surf = pygame.image.load(io.BytesIO(data))
            tex = self.ctx.texture(surf.get_size(), 4, pygame.image.tobytes(surf, "RGBA"))
            tex.build_mipmaps()
            tex.filter = moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR
            self.textures.append(tex)
        self.parts = []
        for p in sorted(parts, key=lambda q: q["material"].get("alphaMode") == "BLEND"):  # opaque first
            vbo = self.ctx.buffer(np.hstack([p["pos"], p["nrm"], p["uv"]]).astype("f4").tobytes())
            ibo = self.ctx.buffer(p["idx"].astype("u4").tobytes())
            vao = self.ctx.vertex_array(self.model_prog, [(vbo, "3f 3f 2f", "in_pos", "in_nrm", "in_uv")], ibo)
            pbr = p["material"].get("pbrMetallicRoughness", {})
            tex = pbr.get("baseColorTexture", {}).get("index")
            self.parts.append((vao, None if tex is None else self.textures[tex_src[tex]],
                               tuple(pbr.get("baseColorFactor", [0.7, 0.7, 0.7, 1.0]))))
        # ground: tiles around us (one huge quad is dropped by the GPU's clipper), out to ~120 nm
        self.ground_prog = self.ctx.program(vertex_shader=GROUND_VS, fragment_shader=GROUND_FS)
        edges = np.linspace(-7.5e5, 7.5e5, 31)
        tiles = []
        for x0, x1 in zip(edges[:-1], edges[1:]):
            for y0, y1 in zip(edges[:-1], edges[1:]):
                tiles += [[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]]
        self.ground_vao = self.ctx.vertex_array(self.ground_prog, [(self.ctx.buffer(np.array(tiles, "f4").tobytes()), "2f", "in_xy")])
        # trails
        self.line_prog = self.ctx.program(vertex_shader=LINE_VS, fragment_shader=LINE_FS)
        self.line_vbo = self.ctx.buffer(reserve=4 * 3 * 4096, dynamic=True)
        self.line_vao = self.ctx.vertex_array(self.line_prog, [(self.line_vbo, "3f", "in_pos")])
        # 2D overlay (the pygame HUD surface)
        self.ov_prog = self.ctx.program(vertex_shader=OVERLAY_VS, fragment_shader=OVERLAY_FS)
        sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], dtype="f4")
        self.ov_vao = self.ctx.vertex_array(self.ov_prog, [(self.ctx.buffer(sq.tobytes()), "2f", "in_xy")])
        self.ov_tex = self.ctx.texture((width, height), 4)

    def set_camera(self, f, r, d, cam_pos):
        """Camera axes (NED: forward, right, down) and position relative to our aircraft."""
        view = np.eye(4)
        view[0, :3], view[1, :3], view[2, :3] = r, -d, -f
        view[:3, 3] = -view[:3, :3] @ cam_pos
        self.vp = self.proj @ view

    def begin(self):
        self.ctx.screen.use()
        self.ctx.clear(*SKY_RGB, 1.0)

    def ground(self, own_ne, own_alt):
        self.ground_prog["vp"].write(self.vp.T.astype("f4").tobytes())
        self.ground_prog["ground"].value = (float(own_ne[0]), float(own_ne[1]), float(own_alt))
        self.ground_prog["sky"].value = SKY_RGB
        self.ground_prog["alt"].value = float(own_alt)
        self.ground_vao.render()

    def aircraft(self, pos, c_nb, tint, tint_amt=0.35, scale=1.0):
        model = np.eye(4)
        model[:3, :3] = c_nb * scale
        model[:3, 3] = pos
        self.model_prog["mvp"].write((self.vp @ model).T.astype("f4").tobytes())
        self.model_prog["model"].write(model.T.astype("f4").tobytes())
        self.model_prog["sun"].value = tuple(SUN_NED)
        self.model_prog["tint"].value = tuple(c / 255.0 for c in tint)
        self.model_prog["tint_amt"].value = tint_amt
        for vao, tex, base in self.parts:
            self.model_prog["use_tex"].value = tex is not None
            self.model_prog["base"].value = base
            if tex is not None:
                tex.use(0)
                self.model_prog["tex"].value = 0
            vao.render()

    def line(self, pts, color, alpha=0.9):
        pts = np.asarray(pts, dtype="f4")[-4096:]
        if len(pts) < 2:
            return
        self.line_vbo.write(pts.tobytes())
        self.line_prog["vp"].write(self.vp.T.astype("f4").tobytes())
        self.line_prog["color"].value = (color[0] / 255, color[1] / 255, color[2] / 255, alpha)
        self.line_vao.render(self.mgl.LINE_STRIP, vertices=len(pts))

    def overlay(self, surface):
        self.ov_tex.write(self.pg.image.tobytes(surface, "RGBA"))
        self.ctx.disable(self.mgl.DEPTH_TEST)
        self.ov_tex.use(0)
        self.ov_prog["tex"].value = 0
        self.ov_vao.render()
        self.ctx.enable(self.mgl.DEPTH_TEST)
