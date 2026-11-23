"""A light copy of a glTF binary for the Rerun viewers: every embedded texture downscaled (default to 1024 px on the
long side), geometry and materials untouched. static/f16.glb carries three 4096 px textures (24 MB); the light copy
is a few MB, which matters when a team scene logs the model once per aircraft.

    .venv/bin/python -m tasks.dogfight_sf_scratch.light_glb static/f16.glb static/f16_light.glb [--max-px 1024]
"""

import argparse
import io
import json
import struct

from PIL import Image


def downscale_glb(src, dst, max_px=1024):
    b = open(src, "rb").read()
    magic, version, _ = struct.unpack("<4sII", b[:12])
    json_len, json_type = struct.unpack("<I4s", b[12:20])
    if magic != b"glTF" or json_type != b"JSON":
        raise ValueError(f"{src} is not a glTF binary")
    j = json.loads(b[20:20 + json_len])
    off = 20 + json_len
    bin_len = struct.unpack("<I", b[off:off + 4])[0]
    blob = b[off + 8:off + 8 + bin_len]

    image_views = {im["bufferView"]: im for im in j.get("images", []) if "bufferView" in im}
    out, views = bytearray(), j["bufferViews"]
    for i, bv in enumerate(views):
        start = bv.get("byteOffset", 0)
        data = blob[start:start + bv["byteLength"]]
        if i in image_views:
            img = Image.open(io.BytesIO(data))
            scale = max_px / max(img.size)
            if scale < 1.0:
                img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
            buf = io.BytesIO()
            if image_views[i].get("mimeType") == "image/jpeg":
                img.convert("RGB").save(buf, "JPEG", quality=90)
            else:
                img.save(buf, "PNG", optimize=True)
            data = buf.getvalue()
        out += b"\0" * ((4 - len(out) % 4) % 4)  # 4-byte aligned views
        bv["byteOffset"], bv["byteLength"] = len(out), len(data)
        out += data
    out += b"\0" * ((4 - len(out) % 4) % 4)
    j["buffers"][0]["byteLength"] = len(out)
    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(out)
    with open(dst, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", version, total))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(out), b"BIN\0") + bytes(out))
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--max-px", type=int, default=1024)
    a = ap.parse_args()
    print(f"{a.dst}: {downscale_glb(a.src, a.dst, a.max_px) / 1e6:.1f} MB")
