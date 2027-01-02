"""Joining a pair of socks the flat way: the first sock lies on the table, one hand holds the upper layer of its cuff up, and the other slides
the second sock in, toe first, like a letter into an envelope. Newton cloth, floating hands, no arms.

    python sim/clothes_storage/sock_slide.py --device cuda:0 --cell 0.005 --out runs/sock_slide

Starts with the cuff's upper layer already between the first hand's fingers and the second sock's toe between the other's: picking up one layer
isn't part of this. Both socks are cut short (the first 14 cm from its cuff, the second 12 cm from its toe). Results as in sock_join.py: `joined` = held by the first
sock only, the second comes along; that only counts if `crossed` stays near 0.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sock_join import CM, MID, TT, fn, inside, tangle_check, two_hands  # noqa: E402

LONG1, LONG2 = 0.14, 0.12


def sleeve(cell, length, section, turn=0.0):
    """A tube along x, open at x=0 and closed at x=-length. section(s, a): (y, z) at s = 0 (open) to 1 (closed), a = 0 to 1 round it. (vertices, triangles, ring of each)"""
    n = max(12, round(0.16 / cell))
    k = max(3, round(length / cell))
    v = [(-length * i / k, *section(i / k, ((j + 0.5 * (i % 2)) / n + turn) % 1)) for i in range(k + 1) for j in range(n)]
    tri = []
    for i in range(k):
        for j in range(n):
            a, b, c, e = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
            tri += [(a, c, b), (b, c, e)] if i % 2 == 0 else [(a, c, e), (a, e, b)]
    last = k * n
    v.append(tuple(np.mean(v[last:], 0)))
    tri += [(last + j, len(v) - 1, last + (j + 1) % n) for j in range(n)]
    return np.array(v), np.array(tri), np.r_[np.repeat(np.arange(k + 1), n), k + 1]


def polygon(points, a):
    """The point a fraction a of the way round a closed polygon."""
    p = np.array([*points, points[0]], float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.interp(a * d[-1], d, p[:, 0]), np.interp(a * d[-1], d, p[:, 1])


def first(s, a):
    """Cuff: a tent 6 cm wide and 4.5 cm high, 17 cm round. Towards the toe it flattens to 8 cm by 1 cm."""
    f = min(1.0, s * 1.6)
    w, h, top = 0.030 + 0.010 * f, 0.045 * (1 - f) + 0.010 * f, 0.004 + 0.026 * f
    if s > 0.8:
        w *= 1 - 1.5 * (s - 0.8)
    return polygon([(-w, 0), (w, 0), (top, h), (-top, h)], a)


def second(s, a):
    """12 cm round, gathered to 6 cm at the toe, where the fingers hold it."""
    r = (0.12 - 0.06 * min(1.0, s * 1.5)) / 2 / np.pi
    return r * np.cos(2 * np.pi * a), r * np.sin(2 * np.pi * a)


def bench(robot, device, cell, lift, deep, strokes, stretch, bend, out, pull=False, pin=False, press=0.024):
    lead = 0.05 if pin else 0.022  # of the second sock's toe past the middle of the grip; the fingertips reach 1.5 cm past it
    t0 = time.perf_counter()
    urdf, _ = two_hands(robot)
    fn.au.ROBOT_URDF = urdf
    v1, t1, ring1 = sleeve(cell, LONG1, first)
    v2, t2, _ = sleeve(cell, LONG2, second)
    cuff = MID[0] + 0.05
    v1 = v1 + [cuff, MID[1], TT + 0.006]
    hold = np.array([cuff + 0.05, MID[1], TT + 0.026])
    v2 = v2 + [hold[0] - lead + LONG2, hold[1], hold[2]]
    n1 = len(v1)
    v, tri = np.r_[v1, v2], np.r_[t1, t2 + n1]

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(), rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0),
                               vel=wp.vec3(0.0, 0.0, 0.0), density=0.03, scale=1.0, **{**prm, "tri_ke": prm["tri_ke"] * stretch, "tri_ka": prm["tri_ka"] * stretch, "edge_ke": prm["edge_ke"] * bend})

    sim = fn.FoldSim("socks", device, substeps=20, add_cloth=add)
    sim.prismatic |= {f"{h}_{a}" for h in ("bench", "other") for a in "xyz"}
    la, lb = np.radians(40), np.radians(85)  # the first hand leans away over the foot; the other comes in level, so the cuff has to lie at the table's edge
    ridge = np.array([cuff - 0.014, MID[1], TT + 0.006 + 0.040])
    st = {"bench": dict(p=ridge.copy(), g=0.020, yaw=0.0, lean=-la), "other": dict(p=hold.copy(), g=0.022, yaw=0.0, lean=lb)}
    frames, hands, marks = [], [], {}
    edges = tangle_check.edges_of(tri)

    def pose():
        q = {}
        for h, f in (("bench", "r"), ("other", "l")):
            s = st[h]
            q |= {f"{h}_x": s["p"][0], f"{h}_y": s["p"][1], f"{h}_z": s["p"][2], f"{h}_yaw": s["yaw"], f"{h}_lean": s["lean"], f"joint_{f}7r": s["g"], f"joint_{f}7l": -s["g"]}
        return q

    def cloth():
        return sim.state_0.particle_q.numpy() / CM

    def go(seconds, **to):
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

    def mark(name):
        c = cloth()
        a, b = c[:n1], c[n1:]
        rim = a[ring1 == 0]
        marks[name] = dict(rim_cm=[round(100 * float(np.ptp(rim[:, i])), 1) for i in (1, 2)], rim_x=round(100 * float(rim[:, 0].mean() - cuff), 1),
                           inside=round(float(inside(a, t1, ring1, b).mean()), 2), toe_x=round(100 * float(b[:, 0].min() - cuff), 1),
                           crossed=len(tangle_check.crossings(np.asarray(c, float), tri, edges)), len=len(frames), s=round(time.perf_counter() - t0))
        print(" ", name, json.dumps(marks[name]), flush=True)

    sim.set_robot_pose(pose())
    carry = np.zeros((len(v), 3), np.float32)  # held up until the fingers have closed: both the second sock and the first one's cuff
    carry[:, 2] = 9.81 * CM * sim.model.particle_mass.numpy() * np.r_[v1[:, 0] > cuff - 0.05, np.ones(len(v2))]
    carry = wp.array(carry, dtype=wp.vec3, device=device)
    held = []
    for s in (sim.state_0, sim.state_1):
        def clear(s=s, was=s.clear_forces):
            was()
            if not held:
                wp.copy(s.particle_f, carry)
        s.clear_forces = clear
    go(0.3, bench=dict(g=0.002), other=dict(g=0.003))
    held.append(True)
    mark("held")
    up = ridge + [0, 0, lift]
    go(0.4, bench=dict(p=up))
    mark("cuff up")
    at = hold.copy()
    for i in range(strokes):
        at = np.array([cuff - deep, MID[1], hold[2]])
        if pull:  # the cuff is drawn over the second sock, which keeps the first one taut; pushed from behind it crumples up ahead
            up = up + [deep + 0.05, 0, 0]
            at = hold
            go(1.2, bench=dict(p=up))
        else:
            go(1.0, other=dict(p=at))
        mark(f"in {i + 1}")
        if pin:  # the first hand lets go of the cuff and pins the toe from outside, through the first sock, so that it stays when the other leaves
            go(0.2, bench=dict(g=0.014))
            go(0.5, bench=dict(p=up + [-0.02, 0, 0.03]))
            toe = np.array([at[0] - 0.035, MID[1], TT + press])
            go(0.6, bench=dict(p=toe + [0, 0, 0.05], lean=0.0, g=0.005))
            go(0.5, bench=dict(p=toe))
            mark("pinned")
        go(0.3, other=dict(g=0.012))
        go(0.7, other=dict(p=at + [deep + (0.045 if i < strokes - 1 else 0.14), 0, 0]))
        mark(f"out {i + 1}")
        if i < strokes - 1:
            go(0.2, other=dict(g=0.003))
    if pin:  # take the first sock by its far end, away from the second
        inside_end = marks["out 1"]["inside"]
        go(0.4, bench=dict(p=toe + [0, 0, 0.07], g=0.018))
        c = cloth()
        end = c[:n1][c[:n1][:, 0] < c[:n1][:, 0].min() + 0.02].mean(0)
        end = np.array([end[0] + 0.005, end[1], TT + 0.018])
        go(0.5, bench=dict(p=end + [0, 0, 0.07]))
        go(0.4, bench=dict(p=end))
        go(0.3, bench=dict(g=0.003))
        go(0.9, bench=dict(p=end + [0, 0, 0.25]))
    else:
        go(0.4, bench=dict(p=up - [0, 0, lift + 0.01]))
        mark("cuff down")
        c = cloth()
        inside_end = marks["cuff down"]["inside"]
        go(0.9, bench=dict(p=up + [0, 0, 0.18]))  # it still holds the first sock's cuff, and only that
    go(0.5)
    mark("lifted")
    c = cloth()
    z = [round(100 * float(x[:, 2].mean() - TT), 1) for x in (c[:n1], c[n1:])]
    r = dict(way=("pull" if pull else "slide") + ("+pin" if pin else ""), robot=robot, cell=cell, lift=lift, deep=deep, strokes=strokes, stretch=stretch, bend=bend, friction=fn.MU, inside=inside_end, lifted_cm=z,
             joined=bool(min(z) > 5), crossed=max(m["crossed"] for m in marks.values()), marks=marks, wall_s=round(time.perf_counter() - t0))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{'pull' if pull else 'slide'}{'_pin' if pin else ''}_{robot}_c{1000 * cell:g}_u{100 * lift:g}_d{100 * deep:g}_n{strokes}_k{stretch:g}_b{bend:g}_f{fn.MU[0]:g}.npz", cloth=np.array(frames, np.float32),
                        hands=np.array(hands), tris=tri, n1=n1, ring1=ring1, result=json.dumps(r, default=float))
    with open(out / "sock_join.jsonl", "a") as fh:
        fh.write(json.dumps(r, default=float) + "\n")
    print("RESULT", json.dumps({k: x for k, x in r.items() if k != "marks"}, default=float), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cell", type=float, default=0.008)
    ap.add_argument("--lift", type=float, default=0.015, help="m the cuff's upper layer is raised")
    ap.add_argument("--deep", type=float, default=0.07, help="m past the cuff that the second hand goes")
    ap.add_argument("--pull", action="store_true", help="the first hand draws the cuff over the second sock, instead of the other pushing that in")
    ap.add_argument("--pin", action="store_true", help="before the second hand leaves, the first one pins the toe from outside")
    ap.add_argument("--press", type=float, default=0.024, help="m above the table of the pinning grip's middle; the closed fingertips are 1.5 cm lower")
    ap.add_argument("--strokes", type=int, default=1)
    ap.add_argument("--stretch", type=float, default=3.0, help="stiffness of the knit, times 27 N/m (fold_newton.STRETCH); 3 is a guess for a cuff, cotton sheet is 10 or more")
    ap.add_argument("--bend", type=float, default=3.0)
    ap.add_argument("--friction", type=float, nargs=3, default=[0.4, 0.5, 0.61], help="cloth on cloth, table, fingers")
    ap.add_argument("--radius", type=float, default=0.2)
    ap.add_argument("--out", type=Path, default=Path("runs/sock_slide"))
    a = ap.parse_args()
    fn.FACES, fn.CLOTH_RADIUS, fn.MU = True, a.radius, tuple(a.friction)
    fn.IGNORE_NEAR = 0.0  # `cup` leaves no points that start too close, and the two socks' layers must not pass through each other
    bench(a.robot, a.device, a.cell, a.lift, a.deep, a.strokes, a.stretch, a.bend, a.out, a.pull, a.pin, a.press)


if __name__ == "__main__":
    main()
