"""Joining a pair of socks with two grippers and nothing else: one gripper goes into the cuff of a sock that stands
with its opening up, and opens to stretch it; the other holds the second sock bunched up, pushes it in and lets go; then the
first one closes a little and slides out, and the cuff closes over what's inside. Newton cloth, floating hands, no arms.

    python sim/clothes_storage/sock_join.py --device cuda:0 --cell 0.005 --out runs/sock_join

At the end one gripper takes hold of the first sock only and lifts: `joined` = the second came along. That only counts if `crossed`
(cloth edges through other cloth) stays near 0; otherwise the socks may hang together because their meshes are tangled.

Sizes: a low-cut ankle sock for a men's size 8 to 12 (estimates): 24 cm long, 17 cm round, the cuff a little tighter.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial import Delaunay

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laundry_folding"))
import fold_newton as fn  # noqa: E402
import grasp_bench as gb  # noqa: E402
import tangle_check  # noqa: E402

CM, TT = fn.CM, fn.TABLE_TOP
MID = np.array([0.52, 0.0])  # where the first sock stands
ROUND = 0.17


def two_hands(robot):
    """grasp_bench's floating hand twice, with joints of their own: bench_* and joint_r7* for one, other_* and joint_l7* for the other."""
    urdf, fingers = gb.make_hand(robot)
    root = ET.parse(urdf).getroot()
    new = []
    for el in list(root):
        el = copy.deepcopy(el)
        for x in el.iter():
            for k in ("name", "link"):
                v = x.get(k)
                if v and x.tag in ("link", "joint", "parent", "child"):
                    if v != "bench":  # the base is shared
                        x.set(k, v.replace("bench_", "other_").replace("link_r7", "link_l7").replace("joint_r7", "joint_l7"))
        if not (el.tag == "link" and el.get("name") == "bench"):
            new.append(el)
    for el in new:
        root.append(el)
    out = Path(urdf).with_name("two.urdf")
    ET.ElementTree(root).write(out)
    return out, fingers


def cup(cell, depth, mouth=1.0, around=ROUND):
    """A sock standing on its bunched foot, as a cup: a tube closed at the bottom, opening up. (vertices, triangles, ring of each)."""
    n = max(12, round(around / cell))
    r = around / 2 / np.pi
    down = max(1, round(depth / cell))
    v, tri = [], []
    for k in range(down + 1):
        a, rad = 2 * np.pi * (np.arange(n) + 0.5 * (k % 2)) / n, r * (mouth if k <= 1 else 1.0)
        v += np.c_[rad * np.cos(a), rad * np.sin(a), np.full(n, depth * (1 - k / down))].tolist()
    for k, i in itertools.product(range(down), range(n)):
        a, b, c, e = k * n + i, k * n + (i + 1) % n, (k + 1) * n + i, (k + 1) * n + (i + 1) % n
        tri += [(a, c, b), (b, c, e)] if k % 2 == 0 else [(a, c, e), (a, e, b)]
    # The bottom has points as far apart as the rest. Rings of n points each, closer and closer together, pushed each other apart as if they
    # were different layers of cloth, and at 5 mm the whole sock glided off the table by that (2027-01-02).
    x, y = np.meshgrid(np.arange(-r, r, cell), np.arange(-r, r, cell * 0.866))
    x = x + (np.arange(len(x)) % 2)[:, None] * cell / 2
    flat = np.c_[x.ravel(), y.ravel()]
    flat = flat[np.hypot(*flat.T) < r - 0.7 * cell]
    last = down * n
    disc = np.vstack([np.array(v)[last:, :2], flat])
    for a, b, c in Delaunay(disc).simplices:
        up = np.cross(np.r_[disc[b] - disc[a], 0], np.r_[disc[c] - disc[a], 0])[2] > 0
        tri.append((last + a, last + (c if up else b), last + (b if up else c)))  # facing down, as the wall faces out
    v += np.c_[flat, np.zeros(len(flat))].tolist()
    return np.array(v), np.array(tri), np.r_[np.repeat(np.arange(down + 1), n), np.full(len(flat), down + 1)]


def bench(robot, device, cell, open_to, depth, squeeze, press, out, stretch, bend, lean, lean2, turn, tilt, lead, stays=False, pinch=0.0, round2=ROUND, pokes=0):
    t0 = time.perf_counter()
    urdf, fingers = two_hands(robot)
    fn.au.ROBOT_URDF = urdf
    v1, t1, ring1 = cup(cell, depth, 0.93)
    v2, t2, _ = cup(cell, 0.07, around=round2)
    c = np.radians(lean2)
    way2 = np.array([-np.sin(c), 0, -np.cos(c)])  # the second hand comes from the other side, closed end of its sock first
    v1 = v1 + [*MID, TT + 0.006]
    low = np.array([*MID, TT + press])
    hold = low - 0.17 * way2
    v2 = (v2 - [0, 0, lead]) @ np.array([[np.cos(c), 0, -np.sin(c)], [0, 1, 0], -way2]) + hold
    v, tri = np.r_[v1, v2], np.r_[t1, t2 + len(v1)]

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(), rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0),
                               vel=wp.vec3(0.0, 0.0, 0.0), density=0.03, scale=1.0, **{**prm, "tri_ke": prm["tri_ke"] * stretch, "tri_ka": prm["tri_ka"] * stretch, "edge_ke": prm["edge_ke"] * bend})

    sim = fn.FoldSim("socks", device, substeps=20, add_cloth=add)
    sim.prismatic |= {f"{h}_{a}" for h in ("bench", "other") for a in "xyz"}
    a = np.radians(lean)
    way = np.array([np.sin(a), 0, -np.cos(a)])  # the first hand comes in at a slant, so that the second has room above the opening
    tip = np.array([*MID, TT + max(0.018, depth - 0.025)])
    st = {"bench": dict(p=tip - 0.09 * way, g=0.004, yaw=0.0, lean=-a), "other": dict(p=hold.copy(), g=0.032, yaw=np.radians(turn), lean=c)}
    frames, hands = [], []

    def pose():
        q = {}
        for h, f in (("bench", "r"), ("other", "l")):
            s = st[h]
            q |= {f"{h}_x": s["p"][0], f"{h}_y": s["p"][1], f"{h}_z": s["p"][2], f"{h}_yaw": s["yaw"], f"{h}_lean": s["lean"], f"joint_{f}7r": s["g"], f"joint_{f}7l": -s["g"]}
        return q

    def cloth():
        return sim.state_0.particle_q.numpy() / CM

    def go(seconds, **to):
        """to: bench=dict(p=..., g=...), other=..."""
        k = max(1, round(seconds * sim.fps))
        was = {h: dict(s) for h, s in st.items()}
        for i in range(1, k + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * i / k)
            for h, goal in to.items():
                for key, val in goal.items():
                    st[h][key] = was[h][key] + f * (np.asarray(val) - was[h][key])
            sim.set_robot_target(pose())
            sim.step()
            if i % 4 == 0 or i == k:
                frames.append(cloth())
                hands.append([*st["bench"]["p"], st["bench"]["g"], *st["other"]["p"], st["other"]["g"]])

    n1 = len(v1)
    edges = tangle_check.edges_of(tri)
    marks = {}

    def mark(name):
        c = cloth()
        a, b = c[:n1], c[n1:]
        rim = a[ring1 == 0]
        marks[name] = dict(rim_cm=[round(100 * float(np.ptp(rim[:, i])), 1) for i in (0, 1)], rim_z=round(100 * float(rim[:, 2].mean() - TT), 1),
                           inside=round(float(inside(a, t1, ring1, b).mean()), 2), other_z=round(100 * float(b[:, 2].mean() - TT), 1),
                           crossed=len(tangle_check.crossings(np.asarray(c, float), tri, edges)), len=len(frames))
        print(" ", name, json.dumps(marks[name]), flush=True)

    sim.set_robot_pose(pose())
    # The second sock is carried until it is held. Only that one: made weightless too, the first sock rose 13 cm off the table on a fine mesh
    carry = np.zeros((len(v), 3), np.float32)
    carry[n1:, 2] = 9.81 * CM * sim.model.particle_mass.numpy()[n1:]
    carry = wp.array(carry, dtype=wp.vec3, device=device)
    held = []
    for s in (sim.state_0, sim.state_1):
        def clear(s=s, was=s.clear_forces):
            was()
            if not held:
                wp.copy(s.particle_f, carry)
        s.clear_forces = clear
    go(0.3, other=dict(g=squeeze / 2))
    go(0.1)
    held.append(True)
    mark("bunched")
    go(0.8, bench=dict(p=tip))
    go(0.8, bench=dict(g=open_to / 2))
    mark("opened")
    if tilt:  # lean the first hand away, its tips staying where they are, then come over the opening and straight down
        go(0.6, bench=dict(lean=-np.radians(tilt)))
        way = np.array([np.sin(np.radians(tilt)), 0, -np.cos(np.radians(tilt))])
        low = low + [0.67 * lead * np.sin(c), 0, 0]  # the sock's end, ahead of the tips, goes in the middle
        go(0.8, other=dict(p=low + [0, 0, depth + 0.01]))
        mark("above")
    go(1.2, other=dict(p=low))
    mark("pushed in")
    if stays:  # the second hand leaves while the cuff is still stretched, so that nothing presses the sock against its fingers
        go(0.4, other=dict(g=squeeze / 2 + (0.006 if turn else 0.014)))
        go(0.8, other=dict(p=low - 0.15 * way2))
        mark("second hand out")
        for k in range(pokes):  # closed, it can push the sock further in without pulling it out again
            go(0.3, other=dict(g=0.003))
            go(0.8, other=dict(p=low))
            go(0.6, other=dict(p=low - 0.15 * way2))
            mark(f"poked {k + 1}")
        go(0.5, bench=dict(g=max(0.008, open_to / 2 - 0.012)))
        go(0.8, bench=dict(p=tip - 0.10 * way))
        go(0.5)
    else:
        go(0.5, bench=dict(g=max(0.008, open_to / 2 - 0.012)))  # slacken the cuff
        go(0.8, bench=dict(p=tip - 0.10 * way))  # the other hand still holds both down
        mark("cuff free")
        if pinch:  # the first hand takes both socks from outside, beside the second one's fingers, which then can't pull theirs out again
            at = np.array([MID[0] - pinch, MID[1], TT + 0.016])
            go(0.6, bench=dict(p=at - 0.09 * way, g=0.036))
            go(0.8, bench=dict(p=at))
            go(0.6, bench=dict(g=0.004))
            mark("held from outside")
        go(0.4, other=dict(g=squeeze / 2 + 0.008))
        go(0.8, other=dict(p=low - 0.15 * way2))
        if pinch:
            mark("second hand out")
            go(0.5, bench=dict(g=0.036))
            go(0.8, bench=dict(p=at - 0.10 * way))
        go(0.5)
    mark("both out")
    # Joined? Take hold of the first sock only, as far from the second as it gets, and lift: the second has to come along
    c = cloth()
    a, b = c[:n1], c[n1:]
    far = a[np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=2).min(1).argmax()]
    at = np.array([*(far[:2] + 0.015 * (a[:, :2].mean(0) - far[:2]) / max(1e-6, np.linalg.norm(a[:, :2].mean(0) - far[:2]))), TT + 0.012])
    go(0.8, bench=dict(p=at + [0, 0, 0.12], g=0.02, lean=0.0))
    go(0.6, bench=dict(p=at))
    go(0.5, bench=dict(g=0.003))
    go(1.2, bench=dict(p=at + [0, 0, 0.18]))
    go(0.5)
    mark("lifted")
    c = cloth()
    up = [round(100 * float(x[:, 2].mean() - TT), 1) for x in (c[:n1], c[n1:])]
    a, b = c[:n1], c[n1:]
    r = dict(robot=robot, cell=cell, open_to=open_to, depth=depth, squeeze=squeeze, press=press, stretch=stretch, bend=bend, lean=lean, lean2=lean2, turn=turn, tilt=tilt, lead=lead, faces=fn.FACES, friction=fn.MU, inside=marks["both out"]["inside"], lifted_cm=up, stays=stays, pinch=pinch, round2=round2, pokes=pokes, press_depth=[press, depth], joined=bool(min(up) > 5), crossed=max(m["crossed"] for m in marks.values()),
             marks=marks, wall_s=round(time.perf_counter() - t0))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{robot}_o{100 * open_to:g}_s{100 * squeeze:g}_p{100 * press:g}_k{stretch:g}_b{bend:g}_l{lean:g}_{lean2:g}_t{turn:g}_{tilt:g}_e{100 * lead:g}_f{fn.MU[0]:g}{'_stays' if stays else ''}{f'_pinch{100 * pinch:g}' if pinch else ''}_d{100 * depth:g}_r{100 * round2:g}_n{pokes}.npz", cloth=np.array(frames, np.float32), hands=np.array(hands), tris=tri, n1=n1, ring1=ring1,
                        result=json.dumps(r, default=float))
    with open(out / "sock_join.jsonl", "a") as fh:
        fh.write(json.dumps(r, default=float) + "\n")
    print("RESULT", json.dumps({k: x for k, x in r.items() if k != "marks"}, default=float), flush=True)
    return r


def inside(a, tri, ring, pts):
    """Which points are in the first sock: winding number of its surface, with the opening closed by a fan, over one half."""
    rim = np.flatnonzero(ring == 0)
    top = len(a)
    v = np.r_[a, a[rim].mean(0)[None]]
    t = np.r_[tri, [(rim[i], rim[(i + 1) % len(rim)], top) for i in range(len(rim))]]
    p = v[t][None] - pts[:, None, None]  # points, triangles, corners, xyz
    l = np.linalg.norm(p, axis=-1)
    num = np.einsum("ptk,ptk->pt", p[:, :, 0], np.cross(p[:, :, 1], p[:, :, 2]))
    den = l.prod(-1) + sum(np.einsum("ptk,ptk->pt", p[:, :, i], p[:, :, j]) * l[:, :, k] for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
    return np.abs(2 * np.arctan2(num, den).sum(1) / (4 * np.pi)) > 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    nums = lambda s: [float(x) for x in s.split(",")]  # noqa: E731
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cell", type=float, default=0.01)
    ap.add_argument("--open", type=nums, default=[0.06], help="m between the fingers that stretch the cuff")
    ap.add_argument("--depth", type=float, default=0.05, help="m from the cuff down to the table")
    ap.add_argument("--squeeze", type=nums, default=[0.006], help="m between the fingers that hold the second sock")
    ap.add_argument("--press", type=nums, default=[0.012], help="m above the table to which it is pushed")
    ap.add_argument("--stretch", type=nums, default=[3.0], help="stiffness of the knit, times 27 N/m; with 0.3 and 10 substeps, as until 2027-01-01, it stretched far too easily")
    ap.add_argument("--bend", type=nums, default=[10.0], help="bending stiffness of the knit, times that of the other clothes here: a thick sock's cuff stands by itself")
    ap.add_argument("--lean", type=nums, default=[0.0], help="degrees from upright of the hand that opens the cuff")
    ap.add_argument("--lean2", type=nums, default=[40.0], help="the same for the hand that brings the second sock, from the other side")
    ap.add_argument("--turn", type=nums, default=[0.0], help="degrees about its own axis of the second hand: 90 = its sock is squeezed flat along the stretched opening")
    ap.add_argument("--tilt", type=nums, default=[30.0], help="degrees the first hand leans away once the cuff is open, 0 = not at all")
    ap.add_argument("--lead", type=nums, default=[0.01], help="m of the second sock's toe ahead of the fingertips")
    ap.add_argument("--stays", action="store_true", help="the first hand keeps the cuff stretched until the second one is out")
    ap.add_argument("--pinch", type=float, default=0.0, help="m from the middle at which the first hand then holds both socks from outside while the second one leaves, 0 = it doesn't")
    ap.add_argument("--round2", type=float, default=ROUND, help="m round the second sock: 0.09 = folded in half lengthwise first (a stand-in: narrower, not thicker)")
    ap.add_argument("--pokes", type=int, default=0, help="with --stays: how often the closed second hand then pushes its sock further in")
    ap.add_argument("--friction", type=nums, default=[0.4, 0.5, 0.61], help="cloth on cloth, table, fingers")
    ap.add_argument("--radius", type=float, default=0.2)
    ap.add_argument("--out", type=Path, default=Path("runs/sock_join"))
    a = ap.parse_args()
    fn.FACES, fn.CLOTH_RADIUS, fn.MU = True, a.radius, tuple(a.friction)
    fn.IGNORE_NEAR = 0.0  # `cup` leaves no points that start too close, and the two socks' layers must not pass through each other
    for o, s, p, k, b, le, l2, tu, ti, ld in itertools.product(a.open, a.squeeze, a.press, a.stretch, a.bend, a.lean, a.lean2, a.turn, a.tilt, a.lead):
        bench(a.robot, a.device, a.cell, o, a.depth, s, p, a.out, k, b, le, l2, tu, ti, ld, a.stays, a.pinch, a.round2, a.pokes)


if __name__ == "__main__":
    main()
