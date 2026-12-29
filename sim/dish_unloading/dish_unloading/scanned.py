"""Realistic dishes: 3D scans of real tableware (and modelled glasses) in place of the
simple shapes in items.py. Off by default, so earlier results stay comparable.

    python -m dish_unloading.scanned            # download and prepare them all (~60 MB)
    python -m dish_unloading.scanned --list

    from dish_unloading import scanned
    scanned.use("mug_white_yellow", "glass_tapered")   # mugs and glasses now use these
    ...build a scene as usual...
    scanned.reset()                                    # back to the simple shapes

Item types keep their names ("mug", "glass", "fork"), so grasp rules, success checks and
anything that looks up a type work unchanged; ITEM_TYPES[type].dims become the scan's.
One look per type at a time. Item frames follow items.py: origin at the middle of the base
(plates and cutlery: middle of the item), opening along +z, mug handle and cutlery head
along +x.

Each body gets a drawn mesh (geom group 2, no contact) and convex collision pieces (group
3, hidden by default). The pieces are made here and not taken from the sources, whose own
pieces make cup walls about twice as thick as they are.

Sources, downloaded at run time into ~/.cache/home-robotics/dishes (or $DISHES_DIR):
  * Google Scanned Objects, as packaged by github.com/kevinzakka/mujoco_scanned_objects
    (CC BY 4.0, Google Research)
  * YCB object set, ycbbenchmarks.com, Google 16k scans (CC BY 4.0)
  * NVIDIA PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF (CC BY 4.0). Modelled by
    hand, not scanned: scanners can't capture clear glass.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import items
from .items import ITEM_TYPES, ItemSpec

GSO = "https://raw.githubusercontent.com/kevinzakka/mujoco_scanned_objects/main/models/{}/"
YCB = "https://ycb-benchmarks.s3.amazonaws.com/data/google/{}_google_16k.tgz"
NVIDIA = ("https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF/"
          "resolve/main/objects_lightwheel/glass_cup.zip")
VERSION = 1  # of the prepared files; raise it when prepare() changes


@dataclass(frozen=True)
class Source:
    type: str
    where: str  # "gso", "ycb" or "nvidia"
    id: str


DISHES = {
    "dinner_plate_ruby_ring": Source("dinner_plate", "gso", "Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring"),
    "dinner_plate_red": Source("dinner_plate", "ycb", "029_plate"),
    "side_plate_turquoise": Source("side_plate", "gso", "Room_Essentials_Salad_Plate_Turquoise"),
    "bowl_patterned": Source("bowl", "gso", "Now_Designs_Bowl_Akita_Black"),
    "bowl_turquoise": Source("bowl", "gso", "Room_Essentials_Bowl_Turquiose"),
    "bowl_white": Source("bowl", "gso", "Threshold_Bead_Cereal_Bowl_White"),
    "mug_white_yellow": Source("mug", "gso", "Room_Essentials_Mug_White_Yellow"),
    "mug_white": Source("mug", "gso", "Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White"),
    "mug_tall_red": Source("mug", "gso", "ACE_Coffee_Mug_Kristen_16_oz_cup"),
    "mug_enamel_red": Source("mug", "ycb", "025_mug"),
    "glass_tapered": Source("glass", "nvidia", "GlassCup012"),
    "glass_faceted": Source("glass", "nvidia", "GlassCup022"),
    "glass_tall": Source("glass", "nvidia", "GlassCup023"),
    "glass_wide": Source("glass", "nvidia", "GlassCup009"),
    "fork_red": Source("fork", "ycb", "030_fork"),
    "spoon_red": Source("spoon", "ycb", "031_spoon"),
    "table_knife_red": Source("table_knife", "ycb", "032_knife"),
}
SECTORS = 20  # collision pieces around a round item
_SIMPLE = dict(ITEM_TYPES)


def folder() -> Path:
    return Path(os.environ.get("DISHES_DIR", "~/.cache/home-robotics/dishes")).expanduser()


# --------------------------------------------------------------------------- using them
def use(*names: str) -> None:
    """Draw and collide each named dish's type as that dish. Downloads it if needed."""
    for n in names:
        meta = prepare(n)
        t = meta["type"]
        ITEM_TYPES[t] = replace(_SIMPLE[t], dims=tuple(meta["dims"]))
        items.MESHES[t] = meta


def reset() -> None:
    items.MESHES.clear()
    ITEM_TYPES.update(_SIMPLE)


# --------------------------------------------------------------------------- preparing them
def prepare(name: str) -> dict:
    """Download and convert one dish; returns its metadata (also in meta.json)."""
    out = folder() / name
    f = out / "meta.json"
    if f.exists():
        meta = json.loads(f.read_text())
        if meta["version"] == VERSION:
            return meta | dict(folder=str(out))
    src = DISHES[name]
    obj, png = _download(src)
    v, vn, faces, rest = _read_obj(obj)
    R, t = _frame(v, src)
    v = (v - t) @ R
    tmp = out.with_name(name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    _write_obj(tmp / "visual.obj", v, vn @ R, rest)
    if png is not None:
        (tmp / "texture.png").write_bytes(png)
    pts = _surface(v, faces)
    kind = _SIMPLE[src.type].kind
    pieces, dims = {"plate": _plate, "hollow": _hollow, "cutlery": _cutlery}[kind](pts, src.type)
    vols = [_write_hull(tmp / f"col_{i}.obj", p) for i, p in enumerate(pieces)]
    meta = dict(version=VERSION, name=name, type=src.type, source=src.where, id=src.id,
                dims=[round(float(x), 5) for x in dims], texture=png is not None,
                share=[round(x / sum(vols), 6) for x in vols])
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return meta | dict(folder=str(out))


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def _download(src: Source) -> tuple[str, bytes | None]:
    if src.where == "gso":
        base = GSO.format(src.id)
        return _get(base + "model.obj").decode(), _get(base + "texture.png")
    if src.where == "ycb":
        with tarfile.open(fileobj=io.BytesIO(_get(YCB.format(src.id)))) as tar:
            def read(n):
                return tar.extractfile(next(m for m in tar.getmembers() if m.name.endswith(n))).read()
            return read("/textured.obj").decode(), read("/texture_map.png")
    cache = folder() / "glass_cup.zip"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        part = cache.with_suffix(".part")
        part.write_bytes(_get(NVIDIA))
        part.rename(cache)
    with zipfile.ZipFile(cache) as z:  # the texture is a flat colour; glass is drawn see-through instead
        n = next(n for n in z.namelist() if f"/{src.id}/visual/" in n and n.endswith(".obj"))
        return z.read(n).decode(), None


def _read_obj(text: str):
    v, vn, faces, rest = [], [], [], []
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            v.append([float(x) for x in p[1:4]])
        elif p[0] == "vn":
            vn.append([float(x) for x in p[1:4]])
        elif p[0] in ("vt", "f"):
            rest.append(line.strip())
            if p[0] == "f":
                k = [int(x.split("/")[0]) - 1 for x in p[1:]]
                faces += [[k[0], k[i], k[i + 1]] for i in range(1, len(k) - 1)]
    return np.array(v), np.array(vn).reshape(-1, 3), np.array(faces), rest


def _write_obj(path: Path, v, vn, rest):
    lines = ["v %.6f %.6f %.6f" % tuple(x) for x in v] + ["vn %.4f %.4f %.4f" % tuple(x) for x in vn]
    path.write_text("\n".join(lines + rest) + "\n")


def _surface(v, faces, n=120_000):
    """Points spread evenly over the surface (vertices alone leave gaps on flat faces)."""
    rng = np.random.default_rng(0)
    a, b, c = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    i = rng.choice(len(faces), n, p=area / area.sum())
    r = rng.random((n, 2))
    r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
    return np.vstack([v, a[i] + r[:, :1] * (b[i] - a[i]) + r[:, 1:] * (c[i] - a[i])])


def _frame(v, src: Source):
    """(R, t) so that (v - t) @ R is in the item frame. Every source has z up."""
    kind = _SIMPLE[src.type].kind
    lo, hi = v.min(0), v.max(0)
    if kind == "cutlery":  # long axis -> x; these three were scanned with the head toward -x
        xy = v[:, :2] - v[:, :2].mean(0)
        ax = np.linalg.eigh(xy.T @ xy)[1][:, -1]
        ax = ax * -np.sign(ax[0])
        R = np.array([[ax[0], -ax[1], 0], [ax[1], ax[0], 0], [0, 0, 1.0]])
        w = v @ R
        return R, R @ ((w.min(0) + w.max(0)) / 2)
    # round items: centre of the circle through the foot, which a handle doesn't shift
    low = v[(v[:, 2] < lo[2] + 0.12 * (hi[2] - lo[2]))] if kind == "hollow" else v
    c = _circle_centre(low[:, :2])
    R = np.eye(3)
    if _SIMPLE[src.type].handle:
        d = v[:, :2] - c
        far = d[np.argsort(-np.linalg.norm(d, axis=1))[: max(20, len(d) // 200)]].mean(0)
        a = far / np.linalg.norm(far)
        R = np.array([[a[0], -a[1], 0], [a[1], a[0], 0], [0, 0, 1.0]])
    return R, np.array([*c, lo[2] if kind == "hollow" else (lo[2] + hi[2]) / 2])


def _circle_centre(p):
    """Centre of the outline of a 2D point set, from its width in many directions."""
    a = np.linspace(0, np.pi, 90, endpoint=False)
    u = np.c_[np.cos(a), np.sin(a)]
    s = p @ u.T
    mid = (s.max(0) + s.min(0)) / 2
    return np.linalg.lstsq(u, mid, rcond=None)[0]


def _polar(p):
    return np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0]) % (2 * np.pi)


def _sector_sets(p, th, n=SECTORS):
    k = (th / (2 * np.pi / n)).astype(int) % n
    return [p[k == i] for i in range(n)]


def _plate(p, t):
    r, th = _polar(p)
    R = np.median([r[abs(th - a) < 0.05].max() for a in np.linspace(0.1, 6.1, 40)])
    edges = np.array([0.0, 0.45, 0.62, 0.75, 0.88, 1.2]) * R
    out = [p[r <= edges[1]]]
    for lo, hi in zip(edges[1:-1], edges[2:]):
        m = (r >= lo) & (r <= hi)
        out += _sector_sets(p[m], th[m])
    return out, (R, np.ptp(p[:, 2]))


def _hollow(p, t):
    r, th = _polar(p)
    h = p[:, 2].max()
    # inside floor: highest surface near the axis
    floor = np.percentile(p[r < 0.010, 2], 95)
    zs = np.linspace(floor, h, 6)
    side = np.cos(th) < 0.7  # away from a handle at +x

    def outer(z):  # typical outside radius at this height, a handle left out
        m = side & (abs(p[:, 2] - z) < 0.03 * h)
        return np.median([r[m][abs(th[m] - a) < 0.12].max(initial=0) for a in np.linspace(1.2, 5.0, 20)])

    grid = np.linspace(0.02 * h, 0.98 * h, 25)
    ro = np.interp(p[:, 2], grid, [outer(z) for z in grid])
    handle = ITEM_TYPES[t].handle & (np.cos(th) > 0.7) & (r > ro + 0.0015)
    out = [p[(p[:, 2] <= floor + 1e-4) & ~handle]]
    for lo, hi in zip(zs[:-1], zs[1:]):
        m = (p[:, 2] >= lo) & (p[:, 2] <= hi) & ~handle
        out += _sector_sets(p[m], th[m])
    if handle.any():
        q = p[handle]
        e = np.linspace(q[:, 2].min(), q[:, 2].max(), 9)
        out += [q[(q[:, 2] >= lo) & (q[:, 2] <= hi)] for lo, hi in zip(e[:-1], e[1:])]
    wall = []
    m = side & (abs(p[:, 2] - 0.6 * h) < 0.02 * h)
    for a in np.linspace(1.2, 5.0, 20):
        q = r[m][abs(th[m] - a) < 0.1]
        if len(q):
            wall.append(np.ptp(q))
    return out, (outer(0.04 * h), outer(0.97 * h), h, float(np.median(wall)))


def _cutlery(p, t):
    L = np.ptp(p[:, 0])
    e = np.linspace(p[:, 0].min(), p[:, 0].max(), 17)
    out = [p[(p[:, 0] >= a) & (p[:, 0] <= b)] for a, b in zip(e[:-1], e[1:])]
    head_len = _SIMPLE[t].dims[3] / _SIMPLE[t].dims[0] * L
    hd = p[:, 0] > p[:, 0].max() - head_len
    hw = np.ptp(p[p[:, 0] < p[:, 0].min() + 0.35 * L][:, 1])
    return out, (L, hw, np.ptp(p[hd][:, 1]), head_len)


def _write_hull(path: Path, p) -> float:
    from scipy.spatial import ConvexHull

    if len(p) < 8:
        raise ValueError(f"too few points for {path.name}")
    h = ConvexHull(p, qhull_options="QJ")
    # at most ~60 corners per piece: more slows contact down and changes nothing
    if len(h.vertices) > 60:
        rng = np.random.default_rng(0)
        u = rng.normal(size=(60, 3))
        q = p[np.unique((p @ u.T).argmax(0))]
        h, p = ConvexHull(q, qhull_options="QJ"), q
    idx = {k: i + 1 for i, k in enumerate(h.vertices)}
    c = p[h.vertices].mean(0)
    lines = ["v %.6f %.6f %.6f" % tuple(p[k]) for k in h.vertices]
    for s in h.simplices:
        a, b, d = p[s]
        s = s if np.cross(b - a, d - a) @ (a - c) > 0 else s[::-1]
        lines.append("f " + " ".join(str(idx[k]) for k in s))
    path.write_text("\n".join(lines) + "\n")
    return h.volume


def surface_points(name_or_type: str, n: int = 3500, seed: int = 0) -> np.ndarray:
    """Points on the drawn surface of a dish, in its item frame (what a perfect camera all
    round it would see)."""
    meta = items.MESHES.get(name_or_type) or prepare(name_or_type)
    v, _, faces, _ = _read_obj((Path(meta["folder"]) / "visual.obj").read_text())
    p = _surface(v, faces, 4 * n)[len(v):]
    return p[np.random.default_rng(seed).choice(len(p), n, replace=False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    for n, s in DISHES.items():
        if args.list:
            print(f"{n:24} {s.type:13} {s.where:7} {s.id}")
        else:
            m = prepare(n)
            print(f"{n:24} {len(m['share']):3} pieces, dims {m['dims']}", flush=True)


if __name__ == "__main__":
    main()
