"""A realistic built-in dishwasher, as an option instead of the simple box one.

Choose it with scene.use_dishwasher("real") before building a scene (or --dishwasher real
in the scripts). It is Dishwasher067 from RoboCasa's Lightwheel fixtures (Apache-2.0):

* The racks are the model's own, at full size, with every wire and tine a solid capsule
  (assets/rack_067.json, made by scripts/fit_rack.py), so plates really stand between
  tines and fingers can go between wires. RoboCasa itself gives this rack a solid floor
  and flat walls. In the upper rack the tine rows are folded down (left out)
  to make room for bowls and cups, and the cup shelves are folded away.
* The shell and door are the model's drawing, squeezed to 0.86 m high to fit under the
  counter. What the robot can bump into there is plain boxes in the same places.
* The model has no cutlery basket, so a narrow 1 x 4 one stands in the tine-free strip
  on the left of the lower rack.

The drawing (about 4 MB) is downloaded the first time and kept in ~/.cache/home-robotics.
Without a network the dishwasher is drawn with boxes; the physics is the same.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO = "https://huggingface.co/datasets/IIFAN/robocasa365-lightwheel-fixtures"
REVISION = "0cf51d45ab07fce13c4733ee1fe20bb01399768c"
ZIP = "fixtures_lightwheel.zip"
FOLDER = "fixtures/dishwashers/Dishwasher067"
RACK_JSON = Path(__file__).parent / "assets" / "rack_067.json"
VISUALS = {"body": "visuals/Body001.obj", "door": "visuals/door.obj", "button": "visuals/button_power.obj"}
TEXTURE = "visuals/T_BC001.png"

RACK_DENSITY = 7850  # steel wire

# Drawing (mesh frame: y toward the back, z up, front of the body at y = -0.26) to scene
HEIGHT_SCALE, WIDTH_SCALE = 0.82, 0.64 / 0.643
TOP_Z, MESH_TOP_Z, SHIFT_Y = 0.86, 0.4845, 0.26
HINGE_MESH = (-0.3045, -0.412)  # y, z
HINGE = (HINGE_MESH[0] + SHIFT_Y, TOP_Z - (MESH_TOP_Z - HINGE_MESH[1]) * HEIGHT_SCALE)
DOOR_FRONT_Y = HINGE[0] - (MESH_TOP_Z - HINGE_MESH[1]) * HEIGHT_SCALE  # far edge of the open door
DOOR_TOP = HINGE[1] + (HINGE_MESH[0] * -1 - 0.223)  # inner face of the open door
TUB_FLOOR = 0.15


def _open(req, tries: int = 4):
    """urlopen, waiting a little and retrying when the server says it is busy."""
    for k in range(tries):
        try:
            return urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or k == tries - 1:
                raise
            time.sleep(3 * 2**k)


class _HttpFile(io.RawIOBase):
    """Read-only seekable view of a URL, so zipfile fetches only the files we want."""

    def __init__(self, url):
        self.pos = 0
        with _open(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])
            self.url = r.geturl()  # past the redirect, so later reads don't ask Hugging Face again

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with _open(req) as r:
            if r.status != 206:
                raise OSError("server ignored the range request")
            data = r.read()
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


SHA256 = {
    "visuals/Body001.obj": "1430b292b2379b3a9072a9e174d1f9b5e9906275210a17b92e7c9b1c3f252288",
    "visuals/door.obj": "9e0a097f7346151140616f5edaec49fb4d6421d9a085e54e8d7420a72d37e19f",
    "visuals/button_power.obj": "dcf6edfc941fb79220e7cf1f920ba4930bb446d44b36c31a11bf1d48d07d6d37",
    "visuals/T_BC001.png": "d035e4578c6bc046ea52040008861cf5b44e694c24f64e4268d4465ea4b56612",
    "visuals/rack0.obj": "7a3ecbb6400c045947a7ac96b20caa6aff8503a3d2520ab120084891a20af6e6",
}


def cache_dir() -> Path:
    root = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(root) / "home-robotics" / "dishwasher067"


def fetch(names) -> dict[str, str]:
    """Local paths of the named model files, downloading the missing ones."""
    out = {n: cache_dir() / Path(n).name for n in names}
    missing = [n for n, p in out.items() if not p.exists()]
    if missing:
        cache_dir().mkdir(parents=True, exist_ok=True)
        url = f"{REPO}/resolve/{REVISION}/{ZIP}"
        with zipfile.ZipFile(io.BufferedReader(_HttpFile(url), 1 << 18)) as z:
            for n in missing:
                data = z.read(f"{FOLDER}/{n}")
                if hashlib.sha256(data).hexdigest() != SHA256[n]:
                    raise OSError(f"{n} is not the file this was written for")
                tmp = out[n].with_suffix(f".{os.getpid()}.part")
                tmp.write_bytes(data)
                tmp.replace(out[n])  # several simulations may start at once
    return {n: str(p) for n, p in out.items()}


_files: dict | None = None


def visual_files() -> dict[str, str]:
    """Paths of the drawing's files, or {} (with one warning) if they can't be had."""
    global _files
    if _files is None:
        try:
            _files = fetch([*VISUALS.values(), TEXTURE])
        except (OSError, zipfile.BadZipFile, KeyError) as e:
            print(f"dishwasher drawing not available ({e}); drawing it with boxes", file=sys.stderr)
            _files = {}
    return _files


def assets_xml(working: bool = False) -> str:
    f = dict(visual_files())
    if not f:
        return ""
    if working:
        from .working_dishwasher import door_mesh_without_pan

        f[VISUALS["door"]] = door_mesh_without_pan(f[VISUALS["door"]])
    sc = f'scale="{WIDTH_SCALE:.5f} 1 {HEIGHT_SCALE}" inertia="shell"'
    return "".join(f'<mesh name="dw_{k}_mesh" file="{f[v]}" {sc}/>' for k, v in VISUALS.items()) + (
        f'<texture name="dw_tex" type="2d" file="{f[TEXTURE]}"/>'
        '<material name="dw_mat" texture="dw_tex" specular="0.4" shininess="0.3"/>')


def shell_xml(box, door: bool = True) -> str:
    """Tub, toe kick and open door (unless it is made elsewhere, to move). `box` is scene._box."""
    drawn = bool(visual_files())
    steel, dark = "0.75 0.76 0.78 1", "0.2 0.2 0.22 1"

    def b(name, lo, hi, rgba):
        g = box(name, lo, hi, rgba=rgba)
        return g.replace("/>", ' group="3"/>') if drawn else g

    y1 = 0.60
    kick = HINGE[1] - 0.06
    g = [
        b("dw_left", [-0.32, 0.0, kick], [-0.284, y1, 0.86], steel),
        b("dw_right", [0.284, 0.0, kick], [0.32, y1, 0.86], steel),
        b("dw_back", [-0.284, 0.555, kick], [0.284, y1, 0.86], steel),
        b("dw_floor", [-0.284, 0.0, kick], [0.284, 0.555, TUB_FLOOR], steel),
        b("dw_top", [-0.284, 0.0, 0.82], [0.284, y1, 0.86], steel),
        box("dw_kick", [-0.32, 0.05, 0.0], [0.32, y1, kick], rgba=dark),
    ]
    if door:
        g.append(b("dw_door", [-0.32, DOOR_FRONT_Y, HINGE[1]], [0.32, 0.0, DOOR_TOP], dark))
    if drawn:
        top = TOP_Z - MESH_TOP_Z * HEIGHT_SCALE
        g.append(f'<geom class="ghost" type="mesh" mesh="dw_body_mesh" material="dw_mat" pos="0 {SHIFT_Y} {top:.4f}"/>')
        # door turned a quarter about its hinge: mesh z -> -y, mesh y -> z
        py = HINGE[0] + HINGE_MESH[1] * HEIGHT_SCALE
        pz = HINGE[1] - HINGE_MESH[0]
        for k in ("door", "button") if door else ():
            g.append(f'<geom class="ghost" type="mesh" mesh="dw_{k}_mesh" material="dw_mat" '
                     f'pos="0 {py:.4f} {pz:.4f}" quat="0.7071068 0.7071068 0 0"/>')
    return "".join(g)


def rack_xml(name: str, rgba: str) -> str:
    """Wires and tines of one rack in the rack frame, and a grip bar at the front rim."""
    data = json.loads(RACK_JSON.read_text())
    tines = data["tines"] if name == "lower_rack" else []  # folded down, see above
    g = []
    for o in data["wires"] + tines:
        for a, b in zip(o["pts"][:-1], o["pts"][1:]):
            g.append(f'<geom class="fixture" type="capsule" fromto="{a[0]} {a[1]} {a[2]} {b[0]} {b[1]} {b[2]}" '
                     f'size="{o["r"]}" density="{RACK_DENSITY}" rgba="{rgba}"/>')
    g.append(f'<geom name="{name}_handle" class="fixture" type="box" pos="0 -0.243 0.131" size="0.08 0.005 0.008" '
             f'density="1200" rgba="0.35 0.36 0.4 1"/>')
    return "".join(g)
