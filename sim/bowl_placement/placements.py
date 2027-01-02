"""Where and at what angle to put a bowl in a dishwasher rack, so that it gets clean, drains, stays
put, and above all can be picked up again.

No robot arm here, only its hand (sim/grasp_model/hand_bench.py's way). For each way to set a bowl down:

* let go of it and let it settle (one bowl in the rack, or a row of them with --row);
* spray: how much of its inside is in line of sight of the spray arm below the rack;
* water: how much stays in it, in the bowl and in the hollow of its foot;
* steady: does it stay when the rack is jerked at 0.2 g, in four directions;
* grips: how many rim pinches the open hand reaches without touching rack or counter, and round the foot
  or across the whole bowl. The best few are then tried with real contact: close, lift, shake.

    python sim/bowl_placement/placements.py --rack real_lower --bowl bowl_white --hand stock --out out.jsonl

Racks: simple_upper, simple_lower, real_upper (tines folded down), real_upper_tines (up), real_lower.
Positions are the simulator's.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import mujoco
import numpy as np
from scipy import ndimage

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "sim" / "grasp_model"), str(REPO / "sim" / "dishwasher_loading"),
                str(REPO / "sim" / "dish_unloading"), str(REPO / "robot" / "aharobot")]
import grasping as g  # noqa: E402
import hand_bench as hb  # noqa: E402
import variants  # noqa: E402
from dish_unloading import items, real_dishwasher, scanned, scene  # noqa: E402

X, Y, Z = np.eye(3)
BOWLS = ("simple", "bowl_white", "bowl_patterned", "bowl_turquoise")
RACKS = ("simple_upper", "simple_lower", "real_upper", "real_upper_tines", "real_lower")
HAND_BODIES = ("link_r6", "link_r7r", "link_r7l")


# ------------------------------------------------------------------------------ bowl shape
def use_bowl(name: str) -> None:
    scanned.reset()
    if name != "simple":
        scanned.use(name)


class Shape:
    """The bowl as a turned solid: a mask over (radius, height), 1 mm cells, foot hollow included."""

    def __init__(self, name: str):
        rb, rt, self.h, self.w = items.ITEM_TYPES["bowl"].dims
        nr, nz = 100, int(self.h * 1000) + 3
        if name == "simple":
            r, z = np.meshgrid((np.arange(nr) + 0.5) / 1000, (np.arange(nz) + 0.5) / 1000, indexing="ij")
            wall = rb + (rt - rb) * z / self.h
            self.mask = (z < self.h) & (r < wall + self.w / 2) & ((r > wall - self.w / 2) | (z < 2 * self.w))
        else:
            p = scanned.surface_points(name, 200_000)
            m = np.zeros((nr, nz), bool)
            i = np.c_[np.hypot(p[:, 0], p[:, 1]) * 1000, p[:, 2] * 1000].astype(int)
            n = np.zeros((nr, nz))
            np.add.at(n, tuple(np.clip(i, 0, [nr - 1, nz - 1]).T), 1)
            m = n > 0.02 * (np.arange(nr)[:, None] + 1)  # leaves out stray points
            m = ndimage.binary_closing(np.pad(m, 3), iterations=2)[3:-3, 3:-3]
            both = np.vstack([m[::-1], m])  # mirrored, so that the middle closes
            self.mask = ndimage.binary_fill_holes(both)[nr:]
        col = self.mask[2]
        self.floor = (np.nonzero(col)[0].max() + 1) / 1000 if col.any() else 0.01
        # wall: outer and inner radius at each height above the floor
        self.z = np.arange(self.floor + 0.004, self.h - 0.001, 0.001)
        k = (self.z * 1000).astype(int)
        self.ro = np.array([np.nonzero(self.mask[:, j])[0].max() + 1 for j in k]) / 1000
        self.ri = np.array([np.nonzero(self.mask[:, j])[0].min() if self.mask[:, j].any() else 0 for j in k]) / 1000

    def wall(self, depth: float):
        """Middle of the wall `depth` below the rim: (radius, height, slope dr/dz of the wall there)."""
        z = np.clip(self.h - depth, self.z[0], self.z[-1])
        r = np.interp(z, self.z, (self.ro + self.ri) / 2)
        lo, hi = max(z - 0.012, self.z[0]), min(z + 0.012, self.z[-1])
        s = (np.interp(hi, self.z, self.ro + self.ri) - np.interp(lo, self.z, self.ro + self.ri)) / 2 / (hi - lo)
        return r, z, s

    def water(self, R) -> tuple[float, float]:
        """Millilitres that stay in the bowl and in the hollow of its foot in this attitude (R: bowl to world).
        A cell keeps water if there's no way out of it that never goes up."""
        s = 0.002
        n = 52
        c = (np.arange(-n, n) + 0.5) * s
        P = np.stack(np.meshgrid(c, c, c, indexing="ij"), -1)
        q = P @ R + [0, 0, self.h / 2]
        r, z = np.hypot(q[..., 0], q[..., 1]), q[..., 2]
        i, k = (r * 1000).astype(int), np.floor(z * 1000).astype(int)
        ok = (i < self.mask.shape[0]) & (k >= 0) & (k < self.mask.shape[1])
        solid = np.zeros(r.shape, bool)
        solid[ok] = self.mask[i[ok], k[ok]]
        solid[ok & (z > 0.0) & (z < self.floor) & (r < 0.002)] = True
        air = ~solid
        kept = np.zeros(2)
        out = np.zeros(air.shape[:2], bool)
        out[0, :] = out[-1, :] = out[:, 0] = out[:, -1] = True
        for j in range(2 * n):  # what is joined to the outside by going down or level only
            layer = air[:, :, j]
            if not solid[:, :, j].any():
                out = np.ones_like(out)
                continue
            seed = (out & layer) if j else layer & out
            seed[0, :] = seed[-1, :] = seed[:, 0] = seed[:, -1] = True
            now = ndimage.binary_propagation(seed, mask=layer)
            wet = layer & ~now
            if wet.any():
                inside = z[:, :, j][wet] > self.floor * 0.6
                kept += [inside.sum(), (~inside).sum()]
            out = now
        return tuple(float(v) for v in kept * (s * 100) ** 3)


# --------------------------------------------------------------------------------- the scene
# A printed stand that holds a bowl on edge above the tines, its opening STAND_TILT degrees from straight up, its upper rim free.
# One size for all bowls here.
STAND_TILT = 125
STAND_AT = ()  # (heading, x, y) in the lower rack of where the rim's lowest point rests, one for each stand; set before building a scene
STAND_Z = 0.072  # just above the tines


def stand_frame(heading):
    """Columns: out of the bowl's opening, sideways, up along the rim's plane."""
    n = attitude(STAND_TILT, heading)[:, 2]
    v = g.rot_about(Z, np.radians(heading)) @ Y
    return np.c_[n, v, np.cross(n, v)]


def stand_boxes():
    """[(centre, half sizes, axes or None)] in the stand's frame, metres: the printed stand (robot/cad/handheld/bowl_stand.py) without its feet.
    A V in front of the rim; on each side a cradle under it, a stop behind it and a post in front of the V."""
    out = []
    for s in (1, -1):
        a, b = np.array([0.006, s * 0.020, -0.004]), np.array([0.006, s * 0.092, 0.140])
        u = (b - a) / np.linalg.norm(b - a)
        w = np.cross(u, X) * np.sign(np.cross(u, X)[1]) * s  # outwards
        out.append(((a + b) / 2 + 0.002 * w, (0.0025, 0.0045, np.linalg.norm(b - a) / 2), np.c_[X, np.cross(u, X), u]))
        v = s * 0.043
        out += [((-0.019, v, 0.0045), (0.022, 0.004, 0.005), None),  # cradle
                ((0.0115, v, 0.025), (0.003, 0.004, 0.025), None)]  # post
        t = np.array([-0.011, 0, 0.0215])
        t /= np.linalg.norm(t)
        out.append((np.array([-0.0485, v, 0.020]), (0.0025, 0.004, 0.012), np.c_[np.cross(Y, t), Y, t]))  # stop
    return out + [((0.006, 0, 0.0015), (0.0025, 0.052, 0.008), None)]


def stand_xml():
    txt, box = "", '<geom class="fixture" type="box" pos="{}" quat="{}" size="{}" density="1200" rgba="0.95 0.5 0.1 1"/>'
    nums = lambda v: " ".join(f"{x:.6f}" for x in v)  # noqa: E731
    for h, x, y in STAND_AT:
        F, o, q = stand_frame(h), np.array([x, y, STAND_Z]), np.zeros(4)
        for c, half, A in stand_boxes():
            mujoco.mju_mat2Quat(q, (F @ (np.eye(3) if A is None else A)).ravel())
            txt += box.format(nums(o + F @ c), nums(q), nums(half))
    if STAND_AT:  # the rails that join the stands and sit on the tines
        mujoco.mju_mat2Quat(q := np.zeros(4), np.eye(3).ravel())
        for s in (1, -1):
            x = STAND_AT[0][1] + s * 0.043
            txt += box.format(nums([x, -0.003, 0.0645]), nums(q), nums([0.004, 0.206, 0.0045]))
            txt += box.format(nums([x, -0.018, 0.066]), nums(q), nums([0.004, 0.020, 0.006]))  # where the two halves are screwed together
    return txt


def stand_spot(shape, heading, x, y):
    """Where the middle of this bowl is when it rests there: x, y in the rack."""
    F = stand_frame(heading)
    return (np.array([x, y, STAND_Z]) + F @ [-shape.h / 2, 0, shape.ro[-1]])[:2]


_rack_xml = real_dishwasher.rack_xml
real_dishwasher.rack_xml = lambda name, rgba: _rack_xml(name, rgba) + (stand_xml() if name == "lower_rack" else "")


def setup(rack: str):
    scene.use_dishwasher("real" if rack.startswith("real") else "simple")
    scene.WIRE_RACKS = rack == "simple_upper"
    return "upper" if "upper" in rack else "lower"


def build(rack: str, n: int, hand: str):
    """The kitchen with this rack pulled out, n bowls (parked on the floor far away) and the hand."""
    side = setup(rack)
    lay = scene.Layout(0, {}, {})
    lay.items = [scene.PlacedItem(f"bowl_{k}", "bowl", np.array([-3.0 - 0.3 * k, -3.0, 0.002]), np.array([1.0, 0, 0, 0]), "floor")
                 for k in range(n)]
    xml = scene.build_mjcf(lay, gripper=False)
    if rack == "real_upper_tines":
        up = real_dishwasher.rack_xml("upper_rack", "0.6 0.62 0.68 1")
        xml = xml.replace(up, real_dishwasher.rack_xml("lower_rack", "0.6 0.62 0.68 1").replace("lower_rack", "upper_rack"))
    xml = xml.replace("</worldbody>", '<body name="goal" mocap="true"/><body name="hand"><freejoint/><inertial pos="0 0 0" mass="0.3" '
                      'diaginertia="0.001 0.001 0.001"/></body></worldbody>')
    spec = mujoco.MjSpec.from_string(xml)
    robot = variants.make_spec("stock", gripper=hand)
    wrist = robot.body("link_r6")
    for j in list(wrist.joints):
        robot.delete(j)
    spec.body("hand").add_frame().attach_body(wrist, "", "")
    for b in ("hand", *HAND_BODIES):
        spec.body(b).gravcomp = 1
    e = spec.add_equality()
    e.type, e.objtype = mujoco.mjtEq.mjEQ_WELD, mujoco.mjtObj.mjOBJ_BODY
    e.name1, e.name2 = "goal", "hand"
    e.data[:11] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    e.solref = [0.01, 1]
    m = spec.compile()
    m.opt.noslip_iterations = 10
    d = mujoco.MjData(m)
    j = m.joint(f"{side}_rack_slide")
    d.qpos[j.qposadr[0]] = scene.RACK_OUT_Q
    if side == "lower":
        d.qpos[m.joint("upper_rack_slide").qposadr[0]] = 0.0
    else:
        d.qpos[m.joint("lower_rack_slide").qposadr[0]] = 0.0
    hand_ = hb.Hand(m, d)
    hand_.put(np.array([3.0, -3.0, 1.0]), np.eye(3), 0.03)
    return m, d, hand_, m.body(f"{side}_rack").id


def attitude(tilt: float, heading: float) -> np.ndarray:
    """Bowl to world: its opening `tilt` degrees from straight up (180 = upside down), towards `heading` (degrees, 0 = +x)."""
    t, h = np.radians([tilt, heading])
    return g.rot_about(Z, h) @ g.rot_about(Y, t)


def put(m, d, k, pos, R):
    b = m.body(f"bowl_{k}").id
    a, v = m.jnt_qposadr[m.body_jntadr[b]], m.jnt_dofadr[m.body_jntadr[b]]
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    d.qpos[a:a + 7] = np.r_[pos, q]
    d.qvel[v:v + 6] = 0


def pose(m, d, k):
    b = m.body(f"bowl_{k}").id
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()


def touches(m, d, body, tol=0.0) -> bool:
    c = d.contact
    on = (m.geom_bodyid[c.geom] == body).any(1) & (c.dist < -tol)
    return bool(on.any())


def lower(m, d, k, xy, R, h, top) -> np.ndarray | None:
    """Lower bowl k straight down in attitude R, its middle over xy, until it meets something. Its origin there."""
    b, best = m.body(f"bowl_{k}").id, None
    for z in np.arange(top, 0.0, -0.005):
        p = np.array([*xy, z]) - R @ [0, 0, h / 2]
        put(m, d, k, p, R)
        mujoco.mj_fwdPosition(m, d)
        if touches(m, d, b):
            return best
        best = p
    return best


def run(m, d, seconds):
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)


def tilt_of(R):
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


# -------------------------------------------------------------------------------- the scores
class Spray:
    """Line of sight from jets on the turning arm under the rack to points inside the bowl. Jets aim within 50
    degrees of straight up. The rack's thin wires are left out; other bowls are not."""

    def __init__(self, m, rack, seed=0):
        rng = np.random.default_rng(seed)
        r, a = 0.24 * np.sqrt(rng.random(80)), rng.uniform(0, 2 * np.pi, 80)
        self.src = np.c_[r * np.cos(a), r * np.sin(a), np.full(80, -0.05)]
        self.m, self.rack = m, rack
        self.group = m.geom_group.copy()
        self.group[:] = 0
        self.group[[i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith("bowl_") and m.geom_contype[i]]] = 5
        self.u = rng.random((500, 2))

    def points(self, shape: Shape):
        """Evenly over the inner surface: points (bowl frame) and normals."""
        r = np.r_[0.001, shape.ri]
        z = np.r_[shape.floor, shape.z]
        ds = np.hypot(np.diff(r), np.diff(z))
        area = ds * (r[1:] + r[:-1]) / 2
        i = np.searchsorted(np.cumsum(area) / area.sum(), self.u[:, 0]).clip(0, len(ds) - 1)
        a = 2 * np.pi * self.u[:, 1]
        nr, nz = -np.diff(z)[i] / ds[i], np.diff(r)[i] / ds[i]
        rm, zm = (r[1:] + r[:-1])[i] / 2, (z[1:] + z[:-1])[i] / 2
        return np.c_[rm * np.cos(a), rm * np.sin(a), zm], np.c_[nr * np.cos(a), nr * np.sin(a), nz]

    def score(self, d, k, shape) -> float:
        """Share of the inside that at least 4 of the 80 jets reach."""
        p, n = self.points(shape)
        o, R = pose(self.m, d, k)
        p, n = o + (p + 0.004 * n) @ R.T, n @ R.T
        src = d.xpos[self.rack] + self.src
        keep = self.m.geom_group.copy()
        self.m.geom_group[:] = self.group
        mask = np.array([0, 0, 0, 0, 0, 1], np.uint8)
        seen = np.zeros(len(p))
        gid, dist = np.zeros(len(p), np.int32), np.zeros(len(p))
        for s in src:
            v = p - s
            far = np.linalg.norm(v, axis=1)
            u = v / far[:, None]
            mujoco.mj_multiRay(self.m, d, s, u.ravel(), mask, 1, -1, gid, dist, None, len(p), 10.0)
            seen += ((dist < 0) | (dist > far - 0.002)) & ((u * n).sum(1) < -0.15) & (u[:, 2] > np.cos(np.radians(50)))
        self.m.geom_group[:] = keep
        return float((seen >= 4).mean())


def steady(m, d, k) -> bool:
    """Does it stay when the rack is jerked: 0.2 g sideways for 0.3 s, each way?"""
    start = mujoco.MjData(m)
    mujoco.mj_copyData(start, m, d)
    p0, R0 = pose(m, d, k)
    keep, ok = m.opt.gravity.copy(), True
    for v in (X, -X, Y, -Y):
        mujoco.mj_copyData(d, m, start)
        m.opt.gravity[:] = keep + 0.2 * 9.81 * v
        run(m, d, 0.3)
        m.opt.gravity[:] = keep
        run(m, d, 0.5)
        p, R = pose(m, d, k)
        if np.linalg.norm(p - p0) > 0.02 or R0[:, 2] @ R[:, 2] < np.cos(np.radians(12)):
            ok = False
            break
    mujoco.mj_copyData(d, m, start)
    return ok


def rim_grips(shape: Shape, depth=0.020, lean=tuple(range(-90, 91, 15)), n=36):
    """Pinches of the wall in the bowl's frame: (position, rotation, degrees round the rim, degrees the hand leans along it).
    Lean 0 comes in along the wall from the open side; 90 along the rim."""
    r, z, s = shape.wall(depth)
    out = []
    for a in np.arange(n) * 2 * np.pi / n:
        e, t = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
        up = (Z + s * e) / np.hypot(1, s)  # along the wall towards the rim
        nrm = np.cross(t, up)
        for b in lean:
            c = np.radians(b)
            ap = -np.cos(c) * up + np.sin(c) * t
            out.append((r * e + z * Z, g.tcp_frame(ap, nrm), float(np.degrees(a)), b))
    return out


def foot_grips(p, R, rb):
    """Round the foot of a bowl that is more or less upside down, from above (what unload_onepost.py does)."""
    n = R[:, 2]
    if n[2] > -0.8:
        return []
    return [(p + 0.004 * n + 0.012 * Z, g.tcp_frame(-Z, g.rot_about(Z, a) @ X), np.degrees(a), "foot") for a in np.arange(4) * np.pi / 4]


def across_grips(p, R, shape):
    """Across the whole bowl, for a hand that opens wide enough."""
    out = []
    n = R[:, 2]
    at = p + R @ [0, 0, shape.h - 0.022]
    for a in np.arange(12) * np.pi / 6:
        u = R @ [np.cos(a), np.sin(a), 0]
        for along in (n, g.rot_about(u, 0.6) @ n, g.rot_about(u, -0.6) @ n, g.rot_about(u, 1.2) @ n, g.rot_about(u, -1.2) @ n):
            out.append((at - 0.03 * along * abs(along @ n), g.tcp_frame(along, u), np.degrees(a), "across"))
    return out


def touching(m, d, tol=0.001) -> bool:
    hand = [m.body(n).id for n in HAND_BODIES]
    on = np.isin(m.geom_bodyid[d.contact.geom], hand)
    return bool(((on.sum(1) == 1) & (d.contact.dist < -tol)).any())


STEEPEST = 0.17  # the hand points at least 10 degrees down: level ones put the arm through the rack's wall


def clear_grips(m, d, hand, k, shape, rim=None, margin=0.0, opens=(0.022,)) -> list:
    """Grips the open hand reaches, straight in along its own axis from 10 cm out, touching nothing, also when it is
    `margin` off to either finger's side. Steepest first. `opens`: how far each finger may be open round a rim (m)."""
    d2 = mujoco.MjData(m)
    mujoco.mj_copyData(d2, m, d)
    h2 = hb.Hand(m, d2)
    p, R = pose(m, d, k)
    rb, rt, h, w = items.ITEM_TYPES["bowl"].dims
    cands = [(p + R @ q, R @ Q, a, b, o) for q, Q, a, b in rim_grips(shape, **(rim or {})) for o in opens]
    cands += [(*c, min(rb + 0.02, hand.max_open)) for c in foot_grips(p, R, rb)]
    if hand.max_open > rt + 0.004:
        cands += [(*c, hand.max_open) for c in across_grips(p, R, shape)]
    out = []
    for q, Q, a, b, o in sorted(cands, key=lambda c: c[1][2, 2]):
        if Q[2, 2] > -STEEPEST:
            break
        for back, off in [(b, s * margin) for b in (0.0, 0.03, 0.06, 0.10) for s in ((0,) if not margin else (1, -1))]:
            h2.put(q - back * Q[:, 2] + off * Q[:, 1], Q, o)
            if touching(m, d2):
                break
        else:
            out.append((q, Q, a, b, o))
    return out


def try_grip(m, d, hand, k, grip, closed=None) -> dict:
    """Close, lift 25 cm straight up, shake. The state of d is spent."""
    q, Q, a, b, o = grip
    name, bid = f"bowl_{k}", m.body(f"bowl_{k}").id
    z0 = d.xpos[bid][2]

    def go(p0, p1, secs):
        n = int(secs / m.opt.timestep)
        for i in range(n):
            s = (i + 1) / n
            hand.goal(p0 + s * s * (3 - 2 * s) * (p1 - p0), Q)
            mujoco.mj_step(m, d)

    pre = q - 0.10 * Q[:, 2]
    hand.put(pre, Q, o)
    d.ctrl[hand.act] = o
    go(pre, q, 0.8)
    d.ctrl[hand.act] = 0.0
    go(q, q, 0.7)
    if closed:
        closed(m, d)
    R0 = pose(m, d, k)[1]
    up = q + 0.25 * Z
    go(q, up, 1.5)
    go(up, up, 0.2)
    ok = g.holding(m, d, "r", name) and d.xpos[bid][2] > z0 + 0.18
    swing = float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ pose(m, d, k)[1]) - 1) / 2, -1, 1))))
    if ok:
        for v in (0.04 * X, 0.04 * Y):
            go(up, up + v, 0.35)
            go(up + v, up, 0.35)
        ok = g.holding(m, d, "r", name) and d.xpos[bid][2] > z0 + 0.18
    return dict(held=bool(ok), swing=round(swing), rim=round(a), lean=b, down=round(float(np.degrees(np.arcsin(-Q[2, 2])))))


# ------------------------------------------------------------------------------------- search
def search(rack, bowl, hand, tilts, headings, xs, ys, trials=3, jitter=None, log=print):
    use_bowl(bowl)
    m, d, hd, rk = build(rack, 1, hand)
    shape, spray = Shape(bowl), Spray(m, rk)
    fresh = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    mujoco.mj_copyData(fresh, m, d)
    seen, rows = [], []
    todo = [(t, h, x, y) for t in tilts for h in (headings if t < 179 else (0,)) for x in xs for y in ys] if jitter is None else jitter
    for t, h, x, y in todo:
        mujoco.mj_copyData(d, m, fresh)
        o = d.xpos[rk].copy()
        R = attitude(t, h)
        p = lower(m, d, 0, o[:2] + [x, y], R, shape.h, o[2] + 0.30)
        if p is None:
            continue
        put(m, d, 0, p, R)
        run(m, d, 1.2)
        p1, R1 = pose(m, d, 0)
        row = dict(rack=rack, bowl=bowl, hand=hand, start=[t, h, round(x, 3), round(y, 3)])
        c = p1 + R1 @ [0, 0, shape.h / 2] - o
        if np.abs(c[:2]).max() > 0.27 or c[2] > 0.2:
            rows.append(row | dict(fell_out=True))
            log(json.dumps(rows[-1]))
            continue
        ax = R1[:, 2]
        if jitter is None and any(np.linalg.norm(c - c2) < 0.012 and ax @ a2 > np.cos(np.radians(8)) for c2, a2 in seen):
            continue
        seen.append((c, ax))
        row |= dict(at=np.r_[c].round(3).tolist(), tilt=round(tilt_of(R1)), heading=round(float(np.degrees(np.arctan2(ax[1], ax[0])))),
                    moved=round(float(np.degrees(np.arccos(np.clip(R[:, 2] @ ax, -1, 1))))))
        in_bowl, in_foot = shape.water(R1)
        row |= dict(water=[round(in_bowl, 1), round(in_foot, 1)], spray=round(spray.score(d, 0, shape), 2), steady=steady(m, d, 0))
        grips = clear_grips(m, d, hd, 0, shape)
        kinds = [q[3] if isinstance(q[3], str) else "rim" for q in grips]
        row["clear"] = {k: kinds.count(k) for k in ("rim", "foot", "across")}
        state = mujoco.MjData(m)
        mujoco.mj_copyData(state, m, d)
        res = []
        for kind in ("rim", "foot", "across"):
            mine = [q for q, k in zip(grips, kinds) if k == kind]
            step = max(1, len(mine) // trials)
            for q in mine[::step][:trials]:
                mujoco.mj_copyData(d, m, state)
                res.append(dict(kind=kind) | try_grip(m, d, hd, 0, q))
        row["tried"] = res
        row["held"] = {k: [sum(r["held"] for r in res if r["kind"] == k), sum(r["kind"] == k for r in res)] for k in ("rim", "foot", "across")}
        rows.append(row)
        log(json.dumps(row))
    return rows


def row(rack, bowl, hand, spots, tilt, heading, seed=0, off=0.0, turn=0.0, log=print):
    """Several bowls one behind the other, then taken out one by one, the one with its open side free first.
    off, turn: each is set down up to this far (m) and this many degrees off."""
    use_bowl(bowl)
    m, d, hd, rk = build(rack, len(spots), hand)
    shape, spray, rng = Shape(bowl), Spray(m, rk), np.random.default_rng(seed)
    mujoco.mj_forward(m, d)
    o, ok_down = d.xpos[rk].copy(), []
    for k, (x, y) in enumerate(spots):
        R = attitude(tilt + rng.uniform(-turn, turn), heading + rng.uniform(-turn, turn))
        p = lower(m, d, k, o[:2] + [x, y] + rng.uniform(-off, off, 2), R, shape.h, o[2] + 0.30)
        if p is None:
            log(json.dumps(dict(rack=rack, bowl=bowl, row=len(spots), fits=False)))
            return
        put(m, d, k, p, R)
        run(m, d, 0.8)
    out = dict(rack=rack, bowl=bowl, hand=hand, seed=seed, tilt=tilt, heading=heading, spots=np.round(spots, 3).tolist())
    ks = range(len(spots))
    out["tilts"] = [round(tilt_of(pose(m, d, k)[1])) for k in ks]
    out["spray"] = [round(spray.score(d, k, shape), 2) for k in ks]
    out["water"] = [round(sum(shape.water(pose(m, d, k)[1])), 1) for k in ks]
    out["steady"] = [steady(m, d, k) for k in ks]
    held = []
    for k in reversed(ks):
        grips = [q for q in clear_grips(m, d, hd, k, shape) if q[3] not in ("foot", "across") or hand != "stock"]
        state = mujoco.MjData(m)
        mujoco.mj_copyData(state, m, d)
        r = dict(held=False, clear=0)
        for q in grips[:3]:
            mujoco.mj_copyData(d, m, state)
            before = [pose(m, d, j) for j in range(k)]
            r = dict(clear=len(grips)) | try_grip(m, d, hd, k, q)
            r["others_mm"] = round(1000 * max([np.linalg.norm(pose(m, d, j)[0] - b[0]) for j, b in enumerate(before)] or [0]))
            if r["held"]:
                break
        ok_down.append(r["held"])
        held.append(r)
        put(m, d, k, np.array([-3.0 - 0.3 * k, -3.0, 0.01]), np.eye(3))  # gone, for the next one
        hd.put(np.array([3.0, -3.0, 1.0]), np.eye(3), 0.03)
        run(m, d, 0.5)
    out |= dict(held=[sum(ok_down), len(ok_down)], grips=held)
    log(json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rack", default="real_lower", choices=RACKS)
    ap.add_argument("--bowl", default="bowl_white", choices=BOWLS)
    ap.add_argument("--hand", default="stock", choices=("stock", "wide_flat_pads"))
    ap.add_argument("--tilts", type=float, nargs="+", default=[180, 160, 145, 130, 115, 105])
    ap.add_argument("--headings", type=float, nargs="+", default=[90, -90, 0, 45, -45])
    ap.add_argument("--xs", type=float, nargs="+", default=[0.058, 0.072])
    ap.add_argument("--ys", type=float, nargs="+", default=np.arange(-0.15, 0.16, 0.03).round(3).tolist())
    ap.add_argument("--careless", type=int, default=0, metavar="N", help="instead of the grid, N random placements")
    ap.add_argument("--row", type=float, nargs="+", metavar="X", help="instead of the grid: bowls at these x (m, rack frame), at the first "
                    "of --ys, --tilts and --headings, taken out again one by one")
    ap.add_argument("--off", type=float, default=0.01, help="with --row: m each bowl is set down off its place")
    ap.add_argument("--turn", type=float, default=8.0, help="with --row: degrees it is set down off")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=3, help="grips of each kind tried with contact")
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    f = open(a.out, "a") if a.out else sys.stdout
    if a.row:
        for s in a.seeds:
            row(a.rack, a.bowl, a.hand, [(x, a.ys[0]) for x in a.row], a.tilts[0], a.headings[0], s, a.off, a.turn,
                log=lambda s: print(s, file=f, flush=True))
        return
    jit = None
    if a.careless:
        rng = np.random.default_rng(a.seed)
        jit = [(180 - 80 * rng.random(), rng.uniform(-180, 180), rng.uniform(-0.05, 0.15), rng.uniform(-0.15, 0.15)) for _ in range(a.careless)]
    search(a.rack, a.bowl, a.hand, a.tilts, a.headings, a.xs, a.ys, a.trials, jit, log=lambda s: print(s, file=f, flush=True))
    print(f"{a.rack} {a.bowl} {a.hand}: {time.time() - t0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
