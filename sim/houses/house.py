"""A whole furnished house in MuJoCo with one of our robots in it, the things its chores need, and junk on the floor.

    h = make_house(5, "tall_onepost", seed=0, junk=12)
    h.m, h.d          # everything but the robot is fixed in place: this is for driving and looking, not for handling things
    h.things          # [Placed]: what was put where, FOR SCORING ONLY
    h.truth           # Truth: where the base really can and can't go, FOR SCORING ONLY

The houses are MolmoSpaces' procthor-10k-val (see fetch.py). Inner doors stand open, the front door is shut.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parents[1] / "robot" / "aharobot")) if p not in sys.path]
import catalogue as cat  # noqa: E402
import variants  # noqa: E402
from fetch import ROOT  # noqa: E402

CELL = 0.05
TOP = 1.95  # m: what hangs higher is no obstacle
SCENES = ROOT / "scenes/procthor-10k-val"


@dataclass
class Placed:
    name: str
    kind: str  # "item" (a chore needs it), "house" (came with the house) or "junk"
    pos: np.ndarray  # middle of its box
    half: np.ndarray  # half its box, along the house's axes
    yaw: float  # its front looks this way (items only)
    room: str
    body: str


@dataclass
class Truth:
    x0: float
    y0: float
    height: np.ndarray  # [iy, ix] top of what stands there, 0 = bare floor, inf = wall or outside
    rooms: list = field(default_factory=list)  # (name, polygon)

    def cell(self, p):
        return np.floor((np.asarray(p)[..., :2] - [self.x0, self.y0]) / CELL).astype(int)

    def room_of(self, x, y):
        import matplotlib.path as mp

        for name, poly in self.rooms:
            if mp.Path(poly).contains_point((x, y)):
                return name
        return "?"


# ------------------------------------------------------------------------------ objects
def _geom(body, kind, size, pos, rgba, name=None, quat=None):
    g = body.add_geom()
    g.type, g.size[: len(size)], g.pos, g.rgba = getattr(mujoco.mjtGeom, "mjGEOM_" + kind), size, pos, rgba
    if quat is not None:
        g.quat = quat
    return g


def _made(what, body):
    """Front towards local -y, standing on z = 0."""
    box = lambda s, p, c, **k: _geom(body, "BOX", s, p, c, **k)  # noqa: E731
    if what == "folding_table":  # a common plastic one, 122 x 61 x 74 cm
        box([0.61, 0.305, 0.02], [0, 0, 0.72], [0.93, 0.93, 0.91, 1])
        for x in (-0.48, 0.48):
            for y in (-0.24, 0.24):
                _geom(body, "CYLINDER", [0.014, 0.35], [x, y, 0.35], [0.45, 0.45, 0.48, 1])
            box([0.012, 0.24, 0.012], [x, 0, 0.12], [0.45, 0.45, 0.48, 1])
    elif what == "knife_block":  # leaning back, handles towards the front
        w, a = [0.55, 0.36, 0.2, 1], math.radians(-25)
        q = [math.cos(-a / 2), math.sin(-a / 2), 0, 0]
        box([0.055, 0.075, 0.012], [0, 0, 0.012], w)
        box([0.055, 0.05, 0.10], [0, 0.0, 0.115], w, quat=q)
        up = np.array([0, -math.sin(-a), math.cos(-a)])
        side = np.array([0, math.cos(-a), math.sin(-a)])
        for i, x in enumerate((-0.036, -0.012, 0.012, 0.036)):
            for j, y in enumerate((-0.025, 0.02)):
                h = 0.05 - 0.012 * j
                p = np.array([x, 0, 0.115]) + side * y + up * (0.10 + h)
                box([0.008, 0.012, h], p, [0.08, 0.08, 0.09, 1], quat=q)
                box([0.0085, 0.0125, 0.004], p - up * (h - 0.006), [0.8, 0.8, 0.82, 1], quat=q)
    elif what == "litter_box":  # the covered box of sim/household/litter_box.py, with a solid hood
        X, Y = 0.24, 0.19
        grey, hood = [0.35, 0.37, 0.42, 1], [0.86, 0.85, 0.82, 1]
        box([X, Y, 0.004], [0, 0, 0.004], grey)
        box([X - 0.01, Y - 0.01, 0.03], [0, 0, 0.035], [0.72, 0.68, 0.6, 1])
        for z, h, c, gap in ((0.0, 0.12, grey, None), (0.12, 0.26, hood, 0.2)):
            zc = z + h / 2
            box([0.004, Y, h / 2], [-X, 0, zc], c), box([0.004, Y, h / 2], [X, 0, zc], c), box([X, 0.004, h / 2], [0, Y, zc], c)
            if gap is None:
                box([X, 0.004, h / 2], [0, -Y, zc], c)
            else:
                for s in (-1, 1):
                    box([(X - 0.11) / 2, 0.004, h / 2], [s * (X + 0.11) / 2, -Y, zc], c)
                box([0.11, 0.004, (h - gap) / 2], [0, -Y, z + gap + (h - gap) / 2], c)
        box([X, Y, 0.004], [0, 0, 0.38], hood)
        box([0.07, 0.012, 0.008], [0, 0, 0.41], grey)
        for s in (-1, 1):
            box([0.008, 0.012, 0.015], [s * 0.065, 0, 0.395], grey)
    elif what == "cat_bowls":
        box([0.24, 0.15, 0.002], [0, 0, 0.002], [0.35, 0.45, 0.4, 1])
        for s, c in ((-1, [0.25, 0.5, 0.75, 1]), (1, [0.45, 0.3, 0.2, 1])):
            for k in range(16):
                a = 2 * math.pi * k / 16
                _geom(body, "BOX", [0.0025, 0.0155, 0.024], [s * 0.1 + 0.073 * math.cos(a), 0.073 * math.sin(a), 0.028], [0.78, 0.8, 0.83, 1],
                      quat=[math.cos(a / 2), 0, 0, math.sin(a / 2)])
            _geom(body, "CYLINDER", [0.072, 0.012], [s * 0.1, 0, 0.016], c)
    else:
        raise ValueError(what)


def _path(t: cat.Thing) -> Path:
    if len(t.src) == 32:
        return ROOT / "objects/objaverse" / t.src / f"{t.src}.xml"
    p = (ROOT / "objects/thor" / t.src).resolve()
    return p / f"{p.name}.xml"


def _absolute(spec, folder: Path):
    for a in (*spec.meshes, *spec.textures):
        if a.file and not os.path.isabs(a.file):
            a.file = str((folder / a.file).resolve())
    spec.meshdir = spec.texturedir = ""


@lru_cache
def _raw(t: cat.Thing):
    """(mesh files with their textures, all vertices) of a model, upright and at its real size, standing on 0."""
    p = _path(t)
    s = mujoco.MjSpec.from_file(str(p))
    _absolute(s, p.parent)
    m = s.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    U = {"y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]), "z": np.eye(3),
         "x": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.0]])}[t.up]
    parts = []
    for g in range(m.ngeom):
        if m.geom_contype[g] or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        i = int(m.geom_dataid[g])
        va, fa = m.mesh_vertadr[i], m.mesh_faceadr[i]
        v = m.mesh_vert[va: va + m.mesh_vertnum[i]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        ta, tn = m.mesh_texcoordadr[i], m.mesh_texcoordnum[i]
        mat = m.geom_matid[g]
        tex = next((int(x) for x in m.mat_texid[mat] if x >= 0), -1) if mat >= 0 else -1
        parts.append(dict(v=v @ U.T, f=m.mesh_face[fa: fa + m.mesh_facenum[i]].copy(),
                          uv=m.mesh_texcoord[ta: ta + tn].copy() if ta >= 0 else None,
                          ft=m.mesh_facetexcoord[fa: fa + m.mesh_facenum[i]].copy() if ta >= 0 else None,
                          tex=s.textures[tex].file if tex >= 0 else None,
                          rgba=(m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).copy()))
    a = np.vstack([q["v"] for q in parts])
    lo, hi = a.min(0), a.max(0)
    k = (t.size / (hi - lo).max() if t.size else 1.0) * np.array([1, 1, t.squash])
    mid = np.array([*(lo + hi)[:2] / 2, lo[2]])
    for q in parts:
        q["v"] = (q["v"] - mid) * k
    return parts, (hi - lo) * k


def half_of(t: cat.Thing) -> np.ndarray:
    if t.src.startswith("make:"):
        return np.array({"folding_table": (0.61, 0.305, 0.37), "knife_block": (0.055, 0.12, 0.15), "litter_box": (0.244, 0.194, 0.21),
                         "cat_bowls": (0.24, 0.15, 0.026)}[t.src[5:]])
    return _raw(t)[1] / 2


def add_thing(spec, t: cat.Thing, name: str, pos, yaw: float):
    b = spec.worldbody.add_body()
    b.name, b.pos, b.quat = name, pos, [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    if t.src.startswith("make:"):
        _made(t.src[5:], b)
        return
    for i, q in enumerate(_raw(t)[0]):
        key = f"{t.src[-20:]}_{i}".replace("/", "_")
        if not any(x.name == key for x in spec.meshes):
            me = spec.add_mesh()
            me.name, me.uservert, me.userface = key, q["v"].ravel().tolist(), q["f"].ravel().tolist()
            if q["uv"] is not None:
                me.usertexcoord, me.userfacetexcoord = q["uv"].ravel().tolist(), q["ft"].ravel().tolist()
            ma = spec.add_material()
            ma.name, ma.rgba = key, q["rgba"]
            if q["tex"]:
                tx = spec.add_texture()
                tx.name, tx.file, tx.type = key, q["tex"], mujoco.mjtTexture.mjTEXTURE_2D
                ma.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = key
        g = b.add_geom()
        g.type, g.meshname, g.material = mujoco.mjtGeom.mjGEOM_MESH, key, key


# -------------------------------------------------------------------------------- truth
def heights(m, d, lo, hi) -> Truth:
    """Top of whatever stands on each bit of floor, by rays from above and below (robot left out)."""
    import matplotlib.path as mp  # noqa: F401

    x0, y0 = lo[0] - 0.5, lo[1] - 0.5
    nx, ny = int(np.ceil((hi[0] + 0.5 - x0) / CELL)), int(np.ceil((hi[1] + 0.5 - y0) / CELL))
    H = np.zeros((ny, nx))
    robot = m.body("base_link").id if "base_link" in [m.body(b).name for b in range(m.nbody)] else -1
    wall = np.array(["wall_" in m.geom(g).name for g in range(m.ngeom)])
    keep = m.geom_group.copy()
    own = np.array([robot >= 0 and m.body_rootid[b] == robot for b in m.geom_bodyid])
    m.geom_group[own] = 5
    groups = np.array([1, 1, 1, 1, 1, 0], np.uint8)
    hit = np.zeros(1, np.int32)
    off = (-0.35, 0.35)
    for iy in range(ny):
        for ix in range(nx):
            h = 0.0
            for ox in off:
                for oy in off:
                    p = np.array([x0 + (ix + 0.5 + ox) * CELL, y0 + (iy + 0.5 + oy) * CELL, TOP])
                    r = mujoco.mj_ray(m, d, p, np.array([0, 0, -1.0]), groups, 1, -1, hit)
                    if r >= 0:
                        z = TOP - r
                        h = max(h, z if z > 0.004 else 0.0)
                    p[2] = 0.006
                    r = mujoco.mj_ray(m, d, p, np.array([0, 0, 1.0]), groups, 1, -1, hit)
                    if r >= 0 and (wall[hit[0]] and r > 2.3):  # from inside a wall, out at its top
                        h = np.inf
            for z in (0.03, 0.3, 1.0, 1.8):  # thin walls and legs fall between the rays from above
                for v in ((1.0, 0, 0), (0, 1.0, 0)):
                    v = np.array(v)
                    p = np.array([x0 + (ix + 0.5) * CELL, y0 + (iy + 0.5) * CELL, z]) - v * CELL / 2
                    r = mujoco.mj_ray(m, d, p, v, groups, 1, -1, hit)
                    if 0 <= r <= CELL:
                        h = np.inf if wall[hit[0]] else max(h, z)
            H[iy, ix] = h
    m.geom_group[:] = keep
    return Truth(x0, y0, H)


def _rect(c, half, yaw, step=0.04):
    n = np.maximum(np.ceil(2 * np.asarray(half[:2]) / step).astype(int), 1) + 1
    u, v = np.meshgrid(np.linspace(-half[0], half[0], n[0]), np.linspace(-half[1], half[1], n[1]))
    co, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c[0] + co * u - s * v, c[1] + s * u + co * v], -1).reshape(-1, 2)


class _Place:
    def __init__(self, tr: Truth, rng):
        self.t, self.rng = tr, rng
        self.free = tr.height < 0.004
        self.wall = np.isinf(tr.height)

    def all(self, grid, pts):
        c = self.t.cell(pts)
        ok = (c >= 0).all(1) & (c[:, 1] < grid.shape[0]) & (c[:, 0] < grid.shape[1])
        return ok.all() and grid[c[:, 1], c[:, 0]].all()

    def put(self, c, half, yaw):
        k = self.t.cell(_rect(c, half, yaw))
        self.free[k[:, 1], k[:, 0]] = False

    def against_wall(self, half, rooms, front=0.9, near=None):
        """(x, y, yaw, room) with its back to a wall and room to work in front of it; nearest to `near` if given."""
        iy, ix = np.nonzero(self.free)
        best = None
        for k in self.rng.permutation(len(iy))[:6000]:
            x, y = self.t.x0 + (ix[k] + 0.5) * CELL, self.t.y0 + (iy[k] + 0.5) * CELL
            room = self.t.room_of(x, y)
            if not any(room.startswith(r) for r in rooms):
                continue
            score = -np.hypot(x - near[0], y - near[1]) if near is not None else self.rng.random()
            if best and score <= best[0]:
                continue
            for q in range(4):
                yaw = q * math.pi / 2
                f = np.array([math.sin(yaw), -math.cos(yaw)])  # local -y
                b = np.array([x, y]) - f * (half[1] + 0.06)  # just behind its back
                if not self.all(self.wall, _rect(b, (half[0] * 0.9, 0.01), yaw)):
                    continue
                a = np.array([x, y]) + f * front / 2
                if self.all(self.free, _rect((x, y), np.asarray(half[:2]) - [0, 0.03], yaw)) and \
                        self.all(self.free, _rect(a, (half[0], front / 2 + half[1] - 0.06), yaw)):
                    best = (score, x, y, yaw, room)
                    break
        return best and best[1:]

    def anywhere(self, half, yaw, room):
        iy, ix = np.nonzero(self.free)
        for k in self.rng.permutation(len(iy))[:400]:
            x, y = self.t.x0 + (ix[k] + 0.5) * CELL, self.t.y0 + (iy[k] + 0.5) * CELL
            if self.t.room_of(x, y) == room and all(math.hypot(x - a, y - b) > 0.9 for a, b in self.doors) and self.all(self.free, _rect((x, y), np.asarray(half[:2]) + 0.06, yaw)):
                return x, y
        return None


# -------------------------------------------------------------------------------- house
@dataclass
class House:
    n: int
    robot: str
    spec: mujoco.MjSpec
    m: mujoco.MjModel
    d: mujoco.MjData
    things: list
    truth: Truth
    missing: list  # items there was no room for


# What the house may already have that the chores use: its category -> our name for it
ALREADY = {"Dresser": "dresser", "Bed": "bed", "Sink": "sink", "Fridge": "fridge", "Toilet": "toilet", "Sofa": "sofa", "GarbageCan": "trash can",
           "LaundryHamper": "laundry basket"}


def _box_of(m, d, body):
    """Middle and half size of what is drawn of a body and its children."""
    ids = {body}
    for b in range(body + 1, m.nbody):
        if m.body_parentid[b] in ids:
            ids.add(b)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) in ids:
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            R = d.geom_xmat[g].reshape(3, 3)
            p, e = d.geom_xpos[g] + R @ c, np.abs(R) @ h
            lo, hi = np.minimum(lo, p - e), np.maximum(hi, p + e)
    return (lo + hi) / 2, (hi - lo) / 2


def make_house(n: int, robot: str = "tall_onepost", seed: int = 0, junk: int = 12, items: bool = True, in_doors: int = 0) -> House:
    """in_doors: so many more loose things, each in the middle of a doorway."""
    path = SCENES / f"val_{n}.xml"
    spec = mujoco.MjSpec.from_file(str(path.parent / f"val_{n}_ceiling.xml"))
    _absolute(spec, path.parent)
    for j in list(spec.joints):
        spec.delete(j)
    spec.visual.quality.shadowsize = 0
    spec.visual.global_.offwidth = spec.visual.global_.offheight = 2048
    spec.visual.headlight.ambient = [0.45] * 3
    plan = json.loads((SCENES / f"val_{n}.json").read_text())
    meta = json.loads((SCENES / f"val_{n}_metadata.json").read_text())["objects"]
    count, rooms = {}, []
    for r in plan["rooms"]:
        k = count[r["roomType"]] = count.get(r["roomType"], 0) + 1
        rooms.append((r["roomType"] + (str(k) if k > 1 else ""), r["floorPolygon"]))

    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rooms = [(a, _to_world(p)) for a, p in rooms]
    allp = np.vstack([p for _, p in rooms])
    tr = heights(m, d, allp.min(0), allp.max(0))
    tr.rooms = rooms
    inside = np.zeros_like(tr.height, bool)
    gx, gy = np.meshgrid(np.arange(tr.height.shape[1]), np.arange(tr.height.shape[0]))
    import matplotlib.path as mp

    pts = np.stack([tr.x0 + (gx + 0.5) * CELL, tr.y0 + (gy + 0.5) * CELL], -1).reshape(-1, 2)
    for _, p in rooms:
        inside |= mp.Path(p).contains_points(pts, radius=0.08).reshape(inside.shape) | mp.Path(p).contains_points(pts, radius=-0.08).reshape(inside.shape)
    tr.height[~inside] = np.inf

    rng = np.random.default_rng(1000 * n + seed)
    place, things, missing = _Place(tr, rng), [], []
    # nothing loose right in a doorway: this robot couldn't get through, and there would be no more of the house to test
    place.doors = [_box_of(m, d, m.body(name).id)[0][:2] for name, o in meta.items() if "door" in o["category"].lower()]
    for name, o in meta.items():
        if o["category"] in ALREADY and not o["parent"]:
            c, h = _box_of(m, d, m.body(name).id)
            things.append(Placed(ALREADY[o["category"]], "house", c, h, math.nan, tr.room_of(*c[:2]), name))

    def add(t, kind, x, y, z, yaw, room):
        name = f"{kind}_{len(things)}_{t.name.replace(' ', '_').replace(',', '')}"
        h = half_of(t)
        add_thing(spec, t, name, [x, y, z], yaw)
        co, s = abs(math.cos(yaw)), abs(math.sin(yaw))
        things.append(Placed(t.name, kind, np.array([x, y, z + h[2]]), np.array([co * h[0] + s * h[1], s * h[0] + co * h[1], h[2]]), yaw, room, name))

    if items:
        counter = next((name for name, o in meta.items() if o["category"] == "CounterTop"), None)
        cc, ch = _box_of(m, d, m.body(counter).id) if counter else (None, None)
        kitchen = ["Kitchen", "LivingRoom"]
        want = [(cat.DISHWASHERS[int(rng.integers(len(cat.DISHWASHERS)))], kitchen, 0.9, cc), (cat.FOLDING_TABLE, ["Bedroom", "LivingRoom"], 0.9, None),
                (cat.LITTER_BOX, ["Bathroom", "LivingRoom", "Bedroom"], 0.7, None), (cat.CAT_BOWLS, kitchen, 0.5, None),
                (cat.HAMPERS[int(rng.integers(len(cat.HAMPERS)))], ["Bedroom", "Bathroom", "LivingRoom"], 0.5, None)]
        for t, where, front, near in want:
            spot = None
            for r in ([where[0]], where):
                spot = spot or place.against_wall(half_of(t), r, front, near)
            if spot is None:
                missing.append(t.name)
                continue
            x, y, yaw, room = spot
            add(t, "item", x, y, 0, yaw, room)
            place.put((x, y), half_of(t), yaw)
        spot = counter and _on_counter(tr, m, d, cc, ch, half_of(cat.KNIFE_BLOCK), rng)
        if spot:
            add(cat.KNIFE_BLOCK, "item", *spot, tr.room_of(*spot[:2]))
        else:
            missing.append("knife block")
    order = rng.permutation(len(cat.JUNK))
    more = np.random.default_rng([n, seed, 7])  # of its own, so that the rest of the house stays as it is without these
    for k, q in zip(order[junk:][:in_doors], more.permutation(len(place.doors))):
        t, yaw = cat.JUNK[int(k)], float(more.uniform(-math.pi, math.pi))
        add(t, "junk", *place.doors[q], 0, yaw, tr.room_of(*place.doors[q]))
    for k in order[:junk]:
        t, yaw = cat.JUNK[int(k)], float(rng.uniform(-math.pi, math.pi))
        size = [abs(np.prod(np.ptp(p, 0))) for _, p in rooms]
        room = rooms[rng.choice(len(rooms), p=np.array(size) / sum(size))][0]
        spot = place.anywhere(half_of(t), yaw, room)
        if spot:
            add(t, "junk", *spot, 0, yaw, room)
            place.put(spot, half_of(t), yaw)

    spec.worldbody.add_frame().attach_body(variants.make_spec(robot).body("base_link"), "", "")
    m = spec.compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, robot)
    walls = np.isinf(tr.height)
    t2 = heights(m, d, allp.min(0), allp.max(0))
    t2.height[walls], t2.rooms = np.inf, rooms
    return House(n, robot, spec, m, d, things, t2, missing)


def _to_world(poly):
    return np.array([[p["x"], p["z"]] for p in poly])


def _on_counter(tr, m, d, c, h, half, rng):
    """A bare bit of counter top, near its back."""
    lo, hi = tr.cell(c[:2] - h[:2]), tr.cell(c[:2] + h[:2])
    H = tr.height[lo[1]: hi[1] + 1, lo[0]: hi[0] + 1]
    flat = H[(H > 0.7) & (H < 1.1)]
    if not len(flat):
        return None
    v, n = np.unique(np.round(flat, 2), return_counts=True)
    top = v[n.argmax()]
    good = np.abs(H - top) < 0.012
    best = None
    for yaw in (0, math.pi / 2, math.pi, -math.pi / 2):
        f = np.array([math.sin(yaw), -math.cos(yaw)])
        for iy, ix in np.argwhere(good):
            p = np.array([tr.x0 + (ix + lo[0] + 0.5) * CELL, tr.y0 + (iy + lo[1] + 0.5) * CELL])
            k = tr.cell(_rect(p, half, yaw)) - lo
            if (k < 0).any() or (k[:, 1] >= H.shape[0]).any() or (k[:, 0] >= H.shape[1]).any() or not good[k[:, 1], k[:, 0]].all():
                continue
            ahead = [tr.cell(p + f * s) for s in (0.45, 0.6, 0.75)]  # bare floor in front of it
            back = tr.cell(p - f * 0.42)
            if all(0 <= a[1] < tr.height.shape[0] and 0 <= a[0] < tr.height.shape[1] and tr.height[a[1], a[0]] < 0.01 for a in ahead):
                score = rng.random() + 2 * bool(np.isinf(tr.height[min(back[1], tr.height.shape[0] - 1), min(back[0], tr.height.shape[1] - 1)]))
                if best is None or score > best[0]:
                    best = (score, p[0], p[1], top + 0.001, yaw)
    return best and best[1:]


def again(run: dict) -> House:
    """The house of a mapping run (its run.json) as the robot left it."""
    h = make_house(run["house"], run["robot"], run["seed"], run["junk_n"], in_doors=run.get("in_doors", 0))
    for q in run.get("moved", ()):
        if q.get("pos"):
            b = h.m.body(q["thing"]).id
            h.m.body_pos[b], h.m.body_quat[b] = q["pos"], q["quat"]
            for x in h.things:
                if x.body == q["thing"]:
                    x.pos = np.array(q["mid"])
    mujoco.mj_forward(h.m, h.d)
    return h


def top_view(h: House, px=1100) -> np.ndarray:
    """The house from above, without its ceiling."""
    m, tr = h.m, h.truth
    keep = m.geom_group.copy()
    for g in range(m.ngeom):
        if "ceiling" in m.geom(g).name.lower() or "ceiling" in m.body(m.geom_bodyid[g]).name.lower():
            m.geom_group[g] = 5
    ny, nx = tr.height.shape
    k = px / max(nx, ny)
    r = mujoco.Renderer(m, int(ny * k), int(nx * k))
    c, o = mujoco.MjvCamera(), mujoco.MjvOption()
    far = 60.0
    c.lookat, c.distance, c.elevation, c.azimuth = [tr.x0 + nx * CELL / 2, tr.y0 + ny * CELL / 2, 0], far, -90, 90
    old, zfar = m.vis.global_.fovy, m.vis.map.zfar
    m.vis.global_.fovy, m.vis.map.zfar = 2 * math.degrees(math.atan(ny * CELL / 2 / far)), 200 / m.stat.extent
    o.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    r.update_scene(h.d, c, o)
    im = r.render().copy()
    r.close()
    m.geom_group[:], m.vis.global_.fovy, m.vis.map.zfar = keep, old, zfar
    return im


if __name__ == "__main__":
    import imageio

    for a in sys.argv[1:] or ["5"]:
        h = make_house(int(a))
        print(a, "missing:", h.missing)
        for t in h.things:
            print(f"  {t.kind:5} {t.name:20} {t.room:12} {np.round(t.pos, 2)} {np.round(2 * t.half, 2)}")
        imageio.imwrite(f"house_{a}.png", top_view(h))
