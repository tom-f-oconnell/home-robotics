"""Gripper against cloth, without the arm: one floating hand folds the edge of a cloth patch.

    python sim/laundry_folding/grasp_bench.py                          # one grab, defaults
    python sim/laundry_folding/grasp_bench.py --yaw 0,90 --lean 0,45 --device cuda:0
    python sim/laundry_folding/grasp_bench.py --robot tall --yaw 90    # that design's fingers

Options that take a list are combined, one run each, into <out>/bench.csv (rows are added).

Why this is a fair test of the grasp: in these simulations the robot is moved
kinematically and the cloth never pushes back on it, so the cloth feels only where the
fingers are and how far they are open. Which arm holds them makes no difference. What an
arm adds is which of these hand poses it can reach, and that is checked separately.

The patch is two loose layers (as a shirt's hem or a sleeve's end), lying flat, with its
near edge along y. The hand comes down over the edge, closes, carries the edge round a fold
line in an arc, opens and leaves. Angles: yaw 0 = fingers open along the edge, 90 = across
it; lean = the hand tipped so that the fingers point in under/over the cloth from outside
the edge (0 = straight down).

Scores, over the 6 cm of edge around the hand and over the whole edge (cm):
  held_lo, held_hi   vertices of the lower and upper layer between the fingers once lifted
  gather             how much of the 6 cm is drawn in while held: 0 = flat, 1 = to a point
  off_mid, off_all   how far the edge ends from where a clean fold would put it (mean)
  off_worst          the same for the worst point of the edge (trailing corners)
  flat               1.5 = the edge lies flat, -1.5 = its last 1.5 cm is doubled back
  deep_*             cloth triangles more than PIERCED inside a finger once closed, half-way
                     over, opened and leaving. Where the last three aren't 0 the finger has cut
                     through the cloth: neither its hold nor its letting go can be believed
  up                 vertices that came up with the open hand
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fold_garment as fg  # noqa: E402
import fold_newton as fn  # noqa: E402
import tangle_check  # noqa: E402
import variants  # noqa: E402

CM, TT = fn.CM, fn.TABLE_TOP
FLIP = np.diag([1.0, -1.0, -1.0])  # hand frame at zero angles: pointing down, opening along y
X_EDGE, LINE, DEPTH = 0.40, 0.05, 0.14  # m: the edge, the fold line inside it, the patch's depth
AXES = [("bench_x", "prismatic", (1, 0, 0)), ("bench_y", "prismatic", (0, 1, 0)), ("bench_z", "prismatic", (0, 0, 1)),
        ("bench_lean", "revolute", (0, 1, 0)), ("bench_yaw", "revolute", (0, 0, 1)), ("bench_hand", "fixed", None)]


def rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) if axis == "z" else np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def add_blade(spec, longer):
    """One fingertip longer than the other (hypothetical, 3D printed): an upright hand can then stand with that finger on the table
    outside an edge while the other rests on the cloth."""
    m = spec.copy().compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    R, p = d.site("r_tcp").xmat.reshape(3, 3), d.site("r_tcp").xpos
    b = m.body("link_r7l").id
    Rb, pb = R.T @ d.xmat[b].reshape(3, 3), R.T @ (d.xpos[b] - p)
    top, tip = -0.005, 0.015 + longer  # along the fingers, from the TCP
    at = np.array([-0.006, -0.0015, (top + tip) / 2])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rb.T.ravel())
    spec.body("link_r7l").add_geom(name="r_blade_l", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.0015, (tip - top) / 2], pos=Rb.T @ (at - pb), quat=q, mass=0.003)


def make_hand(robot: str, pieces: bool = False, pad_backing: float = 0.0, apart: float = 0.0, longer: float = 0.0):
    """A URDF of the right gripper's two fingers on six floating axes, its TCP at the
    origin, and the fingers' vertices in the TCP frame: {finger: (vertices, sign)}. With `pieces`, the
    vertices come as a list with one array per convex collision shape. `pad_backing` (m)
    thickens the 4 mm pads into the finger behind them: cloth pushed through a thin pad comes out
    at its back and stays there. `apart` (m): two such hands side by side, this far apart and moving as
    one; the origin is then midway, and the second one's joints are joint_b7r and joint_b7l. `longer` (m): a 3 mm thick, 2 cm wide
    blade on the left finger's inner face that reaches this much further down, see add_blade."""
    folder = Path(tempfile.mkdtemp(prefix="bench_"))
    robot, _, gripper = robot.partition("+")  # e.g. tall_onepost+clothes_jaws
    spec = variants.make_spec(robot, gripper=gripper or None)
    if pad_backing:
        for f in "rl":
            pad = spec.geom(f"r_pad_{f}")
            if pad is not None:
                pad.size[2] += pad_backing / 2
                pad.pos[2] += (1 if f == "r" else -1) * pad_backing / 2
    if longer:
        add_blade(spec, longer)
    src = ET.parse(variants.write_urdf(robot, folder, spec)).getroot()
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    R, p = d.site("r_tcp").xmat.reshape(3, 3), d.site("r_tcp").xpos
    root = ET.Element("robot", name="bench_hand")

    def link(name):
        el = ET.SubElement(root, "link", name=name)
        i = ET.SubElement(el, "inertial")
        ET.SubElement(i, "mass", value="0.1")
        ET.SubElement(i, "inertia", ixx="1e-4", iyy="1e-4", izz="1e-4", ixy="0", ixz="0", iyz="0")

    def joint(name, kind, parent, child, axis, xyz=(0, 0, 0), rpy=(0, 0, 0)):
        el = ET.SubElement(root, "joint", name=name, type=kind)
        ET.SubElement(el, "origin", xyz=" ".join(map(str, xyz)), rpy=" ".join(map(str, rpy)))
        ET.SubElement(el, "parent", link=parent)
        ET.SubElement(el, "child", link=child)
        if axis is not None:
            ET.SubElement(el, "axis", xyz=" ".join(map(str, axis)))
            ET.SubElement(el, "limit", lower="-10", upper="10", effort="100", velocity="10")

    link("bench")
    at = "bench"
    for name, kind, axis in AXES:
        link(name + "_link")
        joint(name, kind, at, name + "_link", axis, rpy=(np.pi, 0, 0) if kind == "fixed" else (0, 0, 0))
        at = name + "_link"
    verts = {}
    for f in "rl":
        b = m.body(f"link_r7{f}").id
        sides = [np.array([o, 0, 0]) for o in ((apart / 2, -apart / 2) if apart else (0.0,))]  # across the fingers
        Rb, pb = R.T @ d.xmat[b].reshape(3, 3), R.T @ (d.xpos[b] - p)
        rpy = (np.arctan2(Rb[2, 1], Rb[2, 2]), -np.arcsin(np.clip(Rb[2, 0], -1, 1)), np.arctan2(Rb[1, 0], Rb[0, 0]))
        for hand, side in zip("rb", sides):
            el = copy.deepcopy(next(x for x in src.findall("link") if x.get("name") == f"link_r7{f}"))
            el.set("name", f"link_{hand}7{f}")
            root.append(el)
            joint(f"joint_{hand}7{f}", "prismatic", at, f"link_{hand}7{f}", m.jnt_axis[m.joint(f"joint_r7{f}").id], pb + side, rpy)
        pts = []
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            if m.geom_contype[g] == 0:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                i = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[i]:][: m.mesh_vertnum[i]]
            else:  # a pad: box corners
                v = np.array(list(itertools.product((-1, 1), repeat=3))) * m.geom_size[g]
            Rg = d.geom_xmat[g].reshape(3, 3)
            pts += [(v @ Rg.T + d.geom_xpos[g] - p) @ R + side for side in sides]
        axis = Rb @ m.jnt_axis[m.joint(f"joint_r7{f}").id]
        verts[f] = (pts if pieces else np.concatenate(pts), axis if f == "r" else -axis)
    out = folder / "hand.urdf"
    ET.ElementTree(root).write(out)
    return out, verts


def solids(robot: str, longer: float = 0.0):
    """The right gripper's collision shapes: [(finger's axis in the TCP frame, half-spaces in
    the TCP frame with the finger closed)]."""
    from scipy.spatial import ConvexHull

    spec = variants.make_spec(robot)
    if longer:
        add_blade(spec, longer)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    R, p = d.site("r_tcp").xmat.reshape(3, 3), d.site("r_tcp").xpos
    out = []
    for f in "rl":
        b = m.body(f"link_r7{f}").id
        axis = R.T @ d.xmat[b].reshape(3, 3) @ m.jnt_axis[m.joint(f"joint_r7{f}").id]
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            if m.geom_contype[g] == 0:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                i = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[i]:][: m.mesh_vertnum[i]]
            else:
                v = np.array(list(itertools.product((-1, 1), repeat=3))) * m.geom_size[g]
            v = (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - p) @ R
            out.append((axis if f == "r" else -axis, ConvexHull(v).equations))
    return out


# Deeper than this in a finger = through it. stab_check.DEEP (2 mm) can't see it on the wide
# pads: they are 4 mm thick, so nothing is ever more than 2 mm inside. Stock fingers pinching
# normally reach 1.1 mm once the cloth is carried (up to 1.8 for a moment as they close).
PIERCED = 0.0012  # m


def through(shapes, cloth, tri, hand):
    """Cloth triangles more than PIERCED inside a finger. Newton keeps only the
    cloth's points out of the fingers, so a finger can cut through between them, and cloth
    hanging on such a finger looks like a good grip. `hand`: x, y, z, yaw, lean, grip."""
    from stab_check import BARY

    c = (cloth - hand[:3]) @ (rot("y", hand[4]) @ rot("z", hand[3]) @ FLIP)
    t = np.flatnonzero((np.linalg.norm(c, axis=1) < 0.08)[tri].any(1))
    q = np.einsum("bk,tkd->tbd", BARY, c[tri[t]])
    best = np.zeros(len(t))
    for axis, eq in shapes:
        z = q - hand[5] * axis
        best = np.maximum(best, (-(z @ eq[:, :3].T + eq[:, 3]).max(-1)).max(1))
    return int((best > PIERCED).sum())


def patch(width, cell):
    """Two layers of cloth (vertices, triangles, number of vertices per layer, rows)."""
    nx, ny = round(DEPTH / cell), round(width / cell)
    gx, gy = np.meshgrid(np.arange(nx + 1) * cell, np.linspace(-width / 2, width / 2, ny + 1), indexing="ij")
    n = gx.size
    v = [np.c_[X_EDGE + gx.ravel(), gy.ravel(), np.full(n, TT + z)] for z in (0.009, 0.0115)]
    tri = []
    for i, j in itertools.product(range(nx), range(ny)):
        a, b, c, e = (i * (ny + 1) + j, (i + 1) * (ny + 1) + j, (i + 1) * (ny + 1) + j + 1, i * (ny + 1) + j + 1)
        tri += [(a, b, c), (a, c, e)] if (i + j) % 2 else [(a, b, e), (b, c, e)]
    tri = np.array(tri)
    return np.concatenate(v), np.concatenate([tri, tri + n]), n, ny + 1


def bench(robot, device, yaw, lean, inset, opening, closed, release, drop_clear, cell, width, out, wipe=0.0, wipe_clear=0.002,
          grab_height=0.001, lean_drop=None):
    t0 = time.perf_counter()
    urdf, fingers = make_hand(robot)
    fn.au.ROBOT_URDF = urdf
    v, tri, n, row = patch(width, cell)

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(),
                               rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0),
                               density=0.02, scale=1.0, **{**prm, "edge_ke": fg.BEND_KE})

    sim = fn.FoldSim("bench", device, add_cloth=add)
    sim.prismatic |= {"bench_x", "bench_y", "bench_z"}
    a, b = np.radians(yaw), np.radians(-lean)  # -: fingers point toward +x, into the cloth
    b1 = b if lean_drop is None else np.radians(-lean_drop)

    def axes(b):
        return rot("y", b) @ rot("z", a) @ FLIP  # the hand's axes, in the order of AXES

    # A tipped hand opens only a little and backs out along its fingers; opened wide, one finger would dig into the cloth below
    loose = 0.008 if b1 else fg.GRIP_RELEASE

    def below(b):  # how far the lowest part of the fingers is below the TCP
        return -min(((vf + g * ax) @ axes(b).T)[:, 2].min() for g in ((loose,) if b == b1 and b1 else (opening / 2, closed / 2, fg.GRIP_RELEASE))
                    for vf, ax in fingers.values())

    reach = below(b)
    state = dict(p=np.array([X_EDGE + inset, 0.0, TT + reach + 0.06]), g=opening / 2, b=b)
    frames, hands = [], []

    def pose():
        return dict(bench_x=state["p"][0], bench_y=state["p"][1], bench_z=state["p"][2], bench_yaw=a, bench_lean=state["b"],
                    joint_r7r=state["g"], joint_r7l=-state["g"])

    def cloth():
        return sim.state_0.particle_q.numpy() / CM

    def go(seconds, path=None, g=None, lean=None):
        k = max(1, round(seconds * sim.fps))
        g0 = state["g"]
        for i in range(1, k + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * i / k)
            if path:
                state["p"] = path(f)
            if lean:
                state["b"] = lean(f)
            if g is not None:
                state["g"] = g0 + f * (g - g0)
            sim.set_robot_target(pose())
            sim.step()
            frames.append(cloth())
            hands.append([*state["p"], a, state["b"], state["g"]])

    def line(to):
        p0, to = state["p"].copy(), np.asarray(to, float)
        return lambda f: p0 + f * (to - p0)

    edge = np.r_[np.arange(row), n + np.arange(row)]  # both layers' near edge
    y0 = v[edge, 1]
    mid = np.abs(y0) <= 0.03 + 1e-9

    def between():
        rel = (cloth() - state["p"]) @ axes(state["b"])
        return (np.abs(rel[:, 0]) < 0.02) & (np.abs(rel[:, 1]) < state["g"] + 0.012) & (rel[:, 2] > -0.03) & (rel[:, 2] < 0.02)

    sim.set_robot_pose(pose())
    go(0.3)
    grab = np.array([X_EDGE + inset, 0.0, TT + reach + grab_height])
    if lean:
        # Down outside the edge, then in along the table, so that the lower finger goes under the cloth and not onto it. While the
        # fingers close, the hand comes down as the lower one rises, so that it stays on the table
        def low(g):
            return -min(((vf + g * ax) @ axes(b).T)[:, 2].min() for vf, ax in fingers.values())

        at = np.array([X_EDGE + inset, 0.0, TT + low(opening / 2) + grab_height])
        state["p"] = at + [-0.05, 0, 0.05]
        sim.set_robot_pose(pose())
        go(0.5, line(at - [0.05, 0, 0]))
        go(0.8, line(at))
        go(0.6, lambda f: np.array([at[0], 0.0, TT + low(opening / 2 + f * (closed - opening) / 2) + grab_height]), g=closed / 2)
    else:
        go(0.7, line(grab))
        go(0.6, g=closed / 2)
    held0 = between()
    marks = dict(closed=len(frames) - 1)
    # round the fold line, no further from it than the flap is wide
    c = cloth()
    x1 = X_EDGE + 2 * LINE - inset + wipe
    under = np.hypot(c[:, 0] - x1, c[:, 1]) < 0.03
    drop = np.array([x1, 0.0, c[under, 2].max() + below(b1) + drop_clear])
    arc = LINE - inset - 0.005
    s0 = state["p"].copy()

    def over(f):
        return s0 + f * (drop - s0) + [0, 0, arc * np.sin(np.arccos(1 - 2 * f))]

    for k in (0.5, 1.0):
        base = 0.0 if k == 0.5 else 0.5
        go(1.0, lambda f, base=base: over(base + 0.5 * f), lean=lambda f, base=base: b + (base + 0.5 * f) * (b1 - b))
        if k == 0.5:
            held = between()
            marks["carried"] = len(frames) - 1
            e = cloth()[edge]
            gather = 1 - np.mean([np.linalg.norm(e[i + np.flatnonzero(mid[:row])[-1]] - e[i + np.flatnonzero(mid[:row])[0]])
                                  for i in (0, row)]) / np.ptp(y0[mid])
    if wipe:  # down to the cloth, back toward the fold line, up to the letting-go height
        low = drop - [0, 0, drop_clear - wipe_clear]
        go(0.4, line(low))
        go(0.6, line(low - [wipe, 0, 0]))
        go(0.4, line(drop - [wipe, 0, 0]))
        drop = drop - [wipe, 0, 0]
    if release == "in_place":
        go(0.6, g=loose)
    else:  # two_stage: loosen, rise 3 cm, open wide
        go(0.4, g=fg.GRIP_SLACK)
        go(0.4, line(drop + [0, 0, 0.03]))
        go(0.4, g=fg.GRIP_RELEASE)
    marks["opened"] = len(frames) - 1
    out_dir = -axes(b1)[:, 2]  # back along the fingers: straight up if they point down
    go(0.35, line(drop + 0.04 * out_dir))
    marks["leaving"] = len(frames) - 1
    go(0.35, line(drop + 0.08 * out_dir))
    up = int((cloth()[:, 2] > TT + 0.06).sum())
    go(0.4)
    shapes = solids(robot)
    deep = {k: through(shapes, frames[i], tri, hands[i]) for k, i in marks.items()}
    # At the worst of closed, half-way over, opened and left: cloth edges through other cloth, and how far any is stretched
    e = tangle_check.edges_of(tri)
    rest = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    crossed = max(len(tangle_check.crossings(np.asarray(frames[i], float), tri, e)) for i in marks.values())
    longest = max((np.linalg.norm(frames[i][e[:, 0]] - frames[i][e[:, 1]], axis=1) / rest).max() for i in marks.values())
    want = np.c_[np.full(len(edge), X_EDGE + 2 * LINE), y0]
    end = cloth()
    off = np.linalg.norm(end[edge][:, :2] - want, axis=1) * 100
    # Does the edge lie flat or doubled back? How far the edge is beyond the cloth 1.5 cm
    # inside it: 1.5 = flat, -1.5 = folded back under or over itself
    inner = edge + round(0.015 / cell) * row
    flat = (end[edge][:, 0] - end[inner][:, 0])[mid].mean() * 100
    r = dict(robot=robot, yaw=yaw, lean=lean, lean_drop=lean if lean_drop is None else lean_drop, inset_mm=round(inset * 1000, 1), opening_mm=round(opening * 1000),
             closed_mm=round(closed * 1000, 1), release=release, drop_clear_mm=round(drop_clear * 1000, 1),
             cell_mm=round(cell * 1000, 1), width_cm=round(width * 100, 1),
             closed_lo=int(held0[:n].sum()), closed_hi=int(held0[n:].sum()),
             held_lo=int(held[:n].sum()), held_hi=int(held[n:].sum()), gather=round(float(gather), 2),
             off_mid=round(float(off[mid].mean()), 1), off_all=round(float(off.mean()), 1),
             off_worst=round(float(off.max()), 1), flat=round(float(flat), 1), wipe_mm=round(wipe * 1000, 1),
             wipe_clear_mm=round(wipe_clear * 1000, 1), grab_mm=round(grab_height * 1000, 1),
             radius_mm=fn.CLOTH_RADIUS * 10, faces=fn.FACES, crossings=crossed, longest_edge=round(float(longest), 2),
             **{f"deep_{k}": x for k, x in deep.items()}, up=up, wall_s=round(time.perf_counter() - t0))
    out.mkdir(parents=True, exist_ok=True)
    name = f"{robot}_y{yaw:g}_l{lean:g}_i{r['inset_mm']:g}_o{r['opening_mm']}_c{r['closed_mm']:g}_{release}_d{r['drop_clear_mm']:g}_{r['cell_mm']:g}mm" + (f"_w{r['wipe_mm']:g}_{r['wipe_clear_mm']:g}" if wipe else "") + (f"_g{r['grab_mm']:g}" if grab_height != 0.001 else "") + (f"_t{lean_drop:g}" if lean_drop is not None else "")
    np.savez_compressed(out / f"{name}_r{fn.CLOTH_RADIUS * 10:g}{'f' if fn.FACES else ''}_g{r['grab_mm']:g}.npz", cloth=np.array(frames, np.float32)[::3], hand=np.array(hands)[::3],
                        tris=tri, result=json.dumps(r))
    path = out / "bench.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, r.keys())
        if new:
            w.writeheader()
        w.writerow(r)
    print("  ".join(f"{k}={x}" for k, x in r.items()), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def num(t):
        return lambda s: [t(x) for x in s.split(",")]

    ap.add_argument("--robot", type=num(str), default=["stock"], help="whose fingers (robot/aharobot/variants.py)")
    ap.add_argument("--yaw", type=num(float), default=[0.0], help="deg: 0 = opening along the edge, 90 = across")
    ap.add_argument("--lean", type=num(float), default=[0.0], help="deg from straight down, fingers toward the cloth")
    ap.add_argument("--inset", type=num(float), default=[0.012], help="m, grasp point inside the edge")
    ap.add_argument("--opening", type=num(float), default=[2 * fg.GRIP_OPEN], help="m between the fingers coming down")
    ap.add_argument("--closed", type=num(float), default=[2 * fg.GRIP_CLOSED], help="m between the fingers, closed")
    ap.add_argument("--release", type=num(str), default=["in_place"], help="in_place or two_stage")
    ap.add_argument("--drop-clear", type=num(float), default=[fg.DROP_CLEAR], help="m, see fold_garment.py")
    ap.add_argument("--grab-height", type=num(float), default=[0.001], help="m, fingertips above the table when closing")
    ap.add_argument("--wipe", type=float, default=0.0, help="m, lay the edge this far past its place and draw it back")
    ap.add_argument("--lean-drop", type=float, default=None, help="deg, tip the hand to this lean on the way over (default: as --lean);"
                    " below 0 the fingers point back at the fold line, so the edge turns over with the hand")
    ap.add_argument("--cell", type=float, default=0.005, help="m, cloth mesh spacing (LeHome's garments: about 3 mm)")
    ap.add_argument("--width", type=float, default=0.12, help="m, length of the edge")
    ap.add_argument("--depth", type=float, default=DEPTH, help="m, how far the patch goes back from its edge: more = heavier")
    ap.add_argument("--line", type=float, default=LINE, help="m, the fold line's distance from the edge")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=Path("fold_runs/bench"))
    ap.add_argument("--friction", type=num(float), default=None, help="as in fold_garment.py, with commas")
    ap.add_argument("--faces", action="store_true", help="fold_newton.FACES: fingers can't go through the cloth")
    ap.add_argument("--radius", type=float, default=fn.CLOTH_RADIUS, help="cm, fold_newton.CLOTH_RADIUS")
    a = ap.parse_args()
    fn.FACES, fn.CLOTH_RADIUS = a.faces, a.radius
    globals().update(DEPTH=a.depth, LINE=a.line, X_EDGE=min(X_EDGE, 0.75 - a.depth))
    fn.MU = tuple(a.friction) if a.friction else None
    for case in itertools.product(a.robot, a.yaw, a.lean, a.inset, a.opening, a.closed, a.release, a.drop_clear, a.grab_height):
        robot, *rest, height = case
        bench(robot, a.device, *rest, a.cell, a.width, a.out, wipe=a.wipe, wipe_clear=0.006, grab_height=height,
              lean_drop=a.lean_drop)


if __name__ == "__main__":
    main()
