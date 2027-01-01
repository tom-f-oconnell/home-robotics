"""Learn where each kind of clothing lives by looking into the drawers with the robot's head
camera, and choose where the next garment goes.

    MUJOCO_GL=egl python sim/clothes_storage/storage_map.py --homes 40 --robots tall,pitch

Without --eyes the simulator gives away which pixels belong to which garment, and its type
("this is a T-shirt"), and where the robot, its camera and the drawer are. All the
rest is worked out from the colour and depth pictures: where the garments lie, whether they
lie flat or stand in a row, which way they face, how high the stacks are, what is free.

    look(world, drawer)            -> Seen garments and a height map of the open drawer
    learn(world)                   -> StorageMap, from all the drawers
    choose_spot(map, seen, type)   -> Spot: where, which way round, and how high, or a reason why not
"""

from __future__ import annotations

import argparse
import sys
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dresser as dr  # noqa: E402
import variants  # noqa: E402

CELL = 0.01  # m, height map
NX, NY = round(dr.IN_W / CELL), round(dr.IN_D / CELL)
LOOK_BASE = (0.0, -0.62, np.pi / 2)  # where the robot stands to look into a drawer
FACES = ("front", "right", "back", "left")


@dataclass
class Seen:
    type: str
    centre: np.ndarray  # drawer frame, x y
    size: tuple  # footprint along x and y
    top: float  # height above the drawer floor
    style: str
    facing: str | None  # flat only
    yaw: float  # turn away from square to the drawer
    pixels: int


@dataclass
class View:
    drawer: int
    seen: list
    height: np.ndarray  # (NX, NY) m above the floor, nan where not visible
    owner: np.ndarray  # (NX, NY) garment type or ""


@dataclass
class Home:
    drawer: int
    lo: np.ndarray  # region, drawer frame
    hi: np.ndarray
    style: str
    facing: str | None
    count: int


@dataclass
class StorageMap:
    homes: dict = field(default_factory=dict)  # type -> Home
    views: dict = field(default_factory=dict)  # drawer -> View
    log: dict | None = None  # with eyes: how far off its finds were, for the results


@dataclass
class Spot:
    drawer: int
    pos: np.ndarray  # middle of the garment's footprint, drawer frame
    z: float  # height of what it will rest on
    style: str
    facing: str | None
    on: str  # "stack", "floor" or "row"


def camera_points(world, camera, h=480, w=640):
    """Colour picture, geom id per pixel (-1 none), and the point seen by every pixel."""
    m, d = world.m, world.d
    r = mujoco.Renderer(m, h, w)
    try:
        r.update_scene(d, camera=camera)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(d, camera=camera)
        z = r.render().copy()
    finally:
        r.close()
    # no edge smoothing for object numbers: some graphics drivers blend neighbouring ones into wrong numbers
    smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0
    r = mujoco.Renderer(m, h, w)
    m.vis.quality.offsamples = smooth
    try:
        r.enable_segmentation_rendering()
        r.update_scene(d, camera=camera)
        seg = r.render().copy()
    finally:
        r.close()
    cam = m.camera(camera).id
    f = (h / 2) / np.tan(np.deg2rad(m.cam_fovy[cam]) / 2)
    v, u = np.mgrid[0:h, 0:w]
    pc = np.stack([(u - w / 2 + 0.5) / f * z, -(v - h / 2 + 0.5) / f * z, -z], -1)
    gid = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
    return rgb, gid, pc @ d.cam_xmat[cam].reshape(3, 3).T + d.cam_xpos[cam]


def aim_head(world, target):
    """Point the head camera at a spot, within what pan and tilt can do."""
    m, d = world.m, world.d
    best = None
    for tilt in np.linspace(-0.9, 0.9, 37):
        d.joint("joint_head_tilt").qpos[0] = tilt
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        v = target - d.cam("head_cam").xpos
        c = -d.cam("head_cam").xmat.reshape(3, 3)[:, 2] @ v / np.linalg.norm(v)
        if best is None or c > best[0]:
            best = (c, tilt)
    d.joint("joint_head_tilt").qpos[0] = best[1]
    d.actuator("head_tilt").ctrl[0] = best[1]
    mujoco.mj_forward(m, d)


def _label(world, gid):
    """Stand-in for a detector: (garment number, type) of a geom, or None."""
    name = world.m.body(world.m.geom_bodyid[gid]).name
    for it in world.home.items:
        if it.name == name:
            return name, it.type
    return None


def _seen(kind, pts, rgb):
    """One garment from its points (drawer frame) and colours."""
    top = np.percentile(pts[:, 2], 95)
    t = pts[:, 2] > top - 0.012  # its upper face
    p, c = pts[t][:, :2], rgb[t].astype(float)
    if len(p) < 40:
        return None
    # the smallest rectangle around the upper face, at up to 20 degrees off square
    best = None
    for a in np.radians(np.arange(-20, 21, 2)):
        q = p @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        lo, hi = np.percentile(q, 1, 0), np.percentile(q, 99, 0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = (area, a, lo, hi, q)
    _, a, lo, hi, q = best
    mid = (lo + hi) / 2
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    size = hi - lo
    style = "filed" if size.min() < 0.10 and top > size.min() * 1.4 and size.max() / size.min() > 1.7 else "flat"
    facing = None
    if style == "flat":
        # the band (collar, waistband) lies along one end, the folded edge is at the other.
        # Compare a strip along each end with the cloth just inside it, piece by piece, so
        # that a shadow across part of the garment doesn't count as a band.
        u = (q - mid) / size  # -0.5..0.5 along each side
        best = (0.0, None)
        # the length away from the folded edge differs from the width along it, so when a whole garment
        # shows, its shape can rule out one of the two directions (k = 0: it faces left or right)
        w, l, _ = dr.TYPES[kind][0]
        miss = [abs(size[0] - x) + abs(size[1] - y) for x, y in ((l, w), (w, l))]
        for k in (0, 1):
            if miss[1 - k] < 0.025 and miss[k] - miss[1 - k] > 0.012:
                continue
            for end in (-1, 1):
                out, piece = 0.5 - end * u[:, k], np.clip(((u[:, 1 - k] + 0.5) * 10).astype(int), 0, 9)
                diff = []
                for i in range(10):
                    e, n = (piece == i) & (out > 0.05) & (out < 0.11), (piece == i) & (out > 0.24) & (out < 0.40)
                    if e.sum() >= 2 and n.sum() >= 2:
                        diff.append(np.median(c[e], 0) - np.median(c[n], 0))
                if len(diff) >= 4:
                    share = np.mean([np.abs(x).max() > 30 for x in diff])
                    if share > best[0]:
                        best = (share, (("right", "left"), ("back", "front"))[k][int(end > 0)])
        if best[0] >= 0.6:
            facing = best[1]
    return Seen(kind, mid @ R.T, tuple(size), float(top), style, facing, float(a), int(len(pts)))


def look(world, drawer, camera="head_cam") -> View:
    o, _ = world.drawer_pose(drawer)
    if camera == "head_cam":
        aim_head(world, o + [0, 0, 0.05])
    rgb, gid, pts = camera_points(world, camera)
    pts = pts - o
    inside = (np.abs(pts[..., 0]) < dr.IN_W / 2) & (np.abs(pts[..., 1]) < dr.IN_D / 2) & (pts[..., 2] > -0.01) & (pts[..., 2] < 0.2)
    # only the drawer itself and what's in it: not the robot's arm or the dresser's edge
    ours = {world.m.body(f"drawer{drawer}").id} | {world.m.body(it.name).id for it in world.home.items}
    body = np.where(gid >= 0, world.m.geom_bodyid[np.maximum(gid, 0)], -1)
    inside &= np.isin(body, list(ours))
    height, owner = np.full((NX, NY), np.nan), np.full((NX, NY), "", dtype=object)
    seen = []
    ij = np.floor((pts[..., :2] + [dr.IN_W / 2, dr.IN_D / 2]) / CELL).astype(int)
    order = np.argsort(pts[inside][:, 2])  # highest last, so it wins
    I, J = ij[inside][order].T
    height[I, J] = np.maximum(pts[inside][order][:, 2], 0)
    by_item = defaultdict(list)
    for g in np.unique(gid[inside]):
        lab = _label(world, g) if g >= 0 else None
        if lab:
            by_item[lab].append(g)
    for (_, kind), gs in by_item.items():
        px = inside & np.isin(gid, gs)
        a, b = ij[px].T
        zz = pts[px][:, 2]
        up = zz > height[a, b] - 0.01
        owner[a[up], b[up]] = kind
        s = _seen(kind, pts[px], rgb[px])
        if s:
            seen.append(s)
    return View(drawer, seen, height, owner)


def arms_aside(world):
    """Swing the arms out of the head camera's way."""
    if not world.robot:
        return
    pose = {2: 1.5, 3: 0.0} if variants.ROBOTS[world.robot].arms == "scara" else {2: 2.0}
    for s, sgn in (("r", -1), ("l", 1)):
        for j, v in pose.items():
            world.d.joint(f"joint_{s}{j}").qpos[0] = sgn * v
            world.d.actuator(f"{s}{j}").ctrl[0] = sgn * v
    mujoco.mj_forward(world.m, world.d)


def learn(world, open_drawer=None, eyes=None) -> StorageMap:
    """Look into every drawer once. `open_drawer(i)`, `None`: slide it open without the robot.
    eyes: a seed for the camera's errors; the robot then goes by its camera alone, without labels (drawer_eyes.py)."""
    out = StorageMap()
    if eyes is not None:
        import drawer_eyes

        out.views, out.log = drawer_eyes.look_round(world, eyes)
    for i in range(len(dr.FLOORS)) if eyes is None else ():
        (open_drawer or world.open_now)(i)
        out.views[i] = look(world, i)
        world.open_now(i, 0.0)
    by_type = defaultdict(list)
    for v in out.views.values():
        for s in v.seen:
            by_type[s.type].append((v.drawer, s))
    for kind, found in by_type.items():
        drawer = Counter(i for i, _ in found).most_common(1)[0][0]
        here = [s for i, s in found if i == drawer]
        # votes weighed by how much of each garment's upper face shows: of the lower ones in
        # a stack only a sliver does, and slivers mislead
        styles, votes = Counter(), Counter()
        for s in here:
            styles[s.style] += s.size[0] * s.size[1]
        style = styles.most_common(1)[0][0]
        for s in here:
            if s.facing and s.style == style:
                votes[s.facing] += s.size[0] * s.size[1]
        lo = np.min([s.centre - np.array(s.size) / 2 for s in here], 0)
        hi = np.max([s.centre + np.array(s.size) / 2 for s in here], 0)
        out.homes[kind] = Home(drawer, lo, hi, style, votes.most_common(1)[0][0] if votes else None, len(here))
    return out


def choose_spot(smap: StorageMap, kind: str, view: View | None = None, clear=0.008, rim=0.02):
    """(Spot, "") for one more garment of this kind, or (None, why not)."""
    if kind not in smap.homes:
        return None, f"no {kind} seen in any drawer"
    h = smap.homes[kind]
    view = view or smap.views[h.drawer]
    if h.style == "flat" and h.facing is None:
        return None, f"couldn't tell which way the {kind} face"
    if h.style == "filed":
        w, l, t = dr.TYPES[kind][1]
        fx, fy = w, t
        need = t + 0.012  # room for the fingers beside it is checked by the robot
        fy = need
    else:
        fx, fy = dr.turned_size(dr.TYPES[kind][0], h.facing)
        t = dr.TYPES[kind][0][2]
        l = t
    limit = dr.WALL_H - rim if h.style == "flat" else dr.WALL_H + 0.01
    nx, ny = int(np.ceil((fx + clear) / CELL)), int(np.ceil((fy + clear) / CELL))
    H = np.where(np.isnan(view.height), np.inf, view.height)
    cx = (h.lo[0] + h.hi[0]) / 2
    best = None
    for i in range(NX - nx + 1):
        x = (i + nx / 2) * CELL - dr.IN_W / 2
        if abs(x - cx) > 0.03:  # stay in this garment's column
            continue
        for j in range(NY - ny + 1):
            y = (j + ny / 2) * CELL - dr.IN_D / 2
            who = view.owner[i:i + nx, j:j + ny]
            if np.any((who != "") & (who != kind)):
                continue
            z = H[i:i + nx, j:j + ny]
            z = z[np.isfinite(z)]
            if len(z) < 0.5 * nx * ny:  # mostly out of sight
                continue
            own = float(np.mean(who == kind))
            base = np.percentile(z, 97)
            if h.style == "filed":
                if base > 0.015:
                    continue
                cost = -y + 2 * abs(x - cx)  # as far back as there is room: next in the row
                on = "row"
            else:
                if base + t > limit or 0.03 < own < 0.75 or (own <= 0.03 and np.max(z) > 0.015):
                    continue  # over the rim, or half on a stack
                on = "stack" if own >= 0.75 else "floor"
                # square on the stack; prefer the lower place, as a person would
                near = [s for s in view.seen if s.type == kind and s.top > base - 0.012]
                off = min((np.abs(s.centre - [x, y]).sum() for s in near), default=0.0) if on == "stack" else max(0.0, dr.IN_D / 2 - y - fy / 2) * 0.3
                cost = base + 2 * off + 1.0 * abs(x - cx)
            if best is None or cost < best[0]:
                best = (cost, x, y, 0.0 if on != "stack" else base, on)
    if best is None:
        return None, f"no room left for {kind} in drawer {h.drawer + 1}"
    return Spot(h.drawer, np.array(best[1:3]), float(best[3]), h.style, h.facing, best[4]), ""


# ------------------------------------------------------------------------------- scoring
def true_overlap(world, spot, kind):
    """Whether the chosen spot really is free, judged from the simulator: (bad, off) where
    off is how far it is sideways from the type's true column."""
    r = next(r for r in world.home.regions if r.type == kind)
    fx, fy = (dr.TYPES[kind][1][0], dr.TYPES[kind][1][2]) if spot.style == "filed" else dr.turned_size(dr.TYPES[kind][0], spot.facing)
    bad = False
    for it in world.home.items:
        q = world.home.regions[it.region]
        if q.drawer != spot.drawer:
            continue
        ix, iy = (it.size[0], it.size[2]) if it.style == "filed" else dr.turned_size(it.size, q.facing)
        gap = np.abs(it.pos[:2] - spot.pos) - (np.array([ix, iy]) + [fx, fy]) / 2
        top = it.pos[2] + (it.size[1] if it.style == "filed" else it.size[2]) / 2
        if gap.max() < -0.01 and top > spot.z + 0.01:
            bad = True
    return bad, abs(spot.pos[0] - sum(r.x) / 2)


def one_home(args):
    seed, robot, *eyes = args
    warnings.filterwarnings("ignore")
    w = dr.World(seed, robot)
    w.reset(base=LOOK_BASE)
    mujoco.mj_step(w.m, w.d, 150)
    w.reset(base=LOOK_BASE)
    arms_aside(w)
    sm = learn(w, eyes=seed if any(eyes) else None)
    n = Counter()
    notes = []
    for r in w.home.regions:
        n["types"] += 1
        h = sm.homes.get(r.type)
        ok = h is not None and h.drawer == r.drawer and r.x[0] - 0.02 < (h.lo[0] + h.hi[0]) / 2 < r.x[1] + 0.02
        n["place"] += ok
        good = ok and h.style == r.style
        n["style"] += good
        if r.style == "flat":
            n["flat"] += 1
            n["facing"] += good and h.facing == r.facing
        if not good or (r.style == "flat" and h.facing != r.facing):
            notes.append(f"{seed} {r} learned {h}")
        s, why = choose_spot(sm, r.type)
        if s is None:
            n["full"] += 1
            notes.append(f"{seed} {r.type} {r.style}: {why}")
        else:
            bad, off = true_overlap(w, s, r.type)
            n["spots"] += 1
            n["spot_ok"] += not bad and off < 0.04
            if bad or off >= 0.04:
                notes.append(f"{seed} bad spot {s} off {off:.3f} overlap {bad} {r}")
    return robot, n, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--homes", type=int, default=20)
    ap.add_argument("--first", type=int, default=0, help="number of the first home (seed)")
    ap.add_argument("--robots", default="tall,tall_stock_gripper,pitch")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--eyes", action="store_true", help="by the camera alone: nothing from the simulator says what or where things are")
    a = ap.parse_args()
    jobs = [(s, r, a.eyes) for r in a.robots.split(",") for s in range(a.first, a.first + a.homes)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one_home, jobs))
    for r in a.robots.split(","):
        t = sum((n for q, n, _ in rows if q == r), Counter())
        print(f"{r:20} right drawer and column {t['place']}/{t['types']}, flat or filed {t['style']}/{t['types']}, "
              f"facing {t['facing']}/{t['flat']}, free spot {t['spot_ok']}/{t['spots']} good, {t['full']} times no room")
        if a.v:
            print("\n".join(x for q, _, ns in rows if q == r for x in ns))


if __name__ == "__main__":
    main()
