"""Opening the cuff of a limp sock that lies flat, the step that sock_tube.py skips: one hand pinches up only the top layer near the cuff.

The fingers come down open, press on the sock and close. What they gather should be the top layer alone, because fingers hold cloth better than
cloth holds cloth, while the lower layer stays on the table. Lifting it opens the cuff.

    python sim/clothes_storage/sock_open.py --press 0.004 --friction 0.4,0.5,0.61
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sock_join import CM, MID, TT, fn, tangle_check, two_hands  # noqa: E402
from sock_slide import LONG1, polygon, sleeve  # noqa: E402

TIP = 0.015  # m from the middle of the grip to the fingertips


def flat(s, a, wide=0.085, high=0.007):
    """An ankle sock lying flat: 17 cm round, its two layers 7 mm apart before it settles."""
    w = wide / 2 * (1 if s < 0.8 else 1 - 1.5 * (s - 0.8))
    return polygon([(-w, 0), (w, 0), (w, high), (-w, high)], a)


def mouth(rim):
    """Diameter (m) of the largest ball that fits through the cuff, seen from the front: points of its rim in order, (y, z)."""
    mm = np.round(1000 * (rim - rim.min(0))).astype(np.int32) + 2
    img = np.zeros(mm.max(0)[::-1] + 3, np.uint8)
    cv2.fillPoly(img, [mm], 1)
    return 2 * float(cv2.distanceTransform(img, cv2.DIST_L2, 5).max()) / 1000


def bench(robot, device, cell, wide, press, back, yaw, lift, stretch, bend, enter, out):
    t0 = time.perf_counter()
    fn.au.ROBOT_URDF, _ = two_hands(robot)
    v, tri, ring = sleeve(cell, LONG1, flat)
    top = v[:, 2] > 0.0035
    v = v + [MID[0], MID[1], TT + 0.004]

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(), rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0),
                               vel=wp.vec3(0.0, 0.0, 0.0), density=0.03, scale=1.0, **{**prm, "tri_ke": prm["tri_ke"] * stretch, "tri_ka": prm["tri_ka"] * stretch, "edge_ke": prm["edge_ke"] * bend})

    sim = fn.FoldSim("socks", device, substeps=20, add_cloth=add)
    sim.prismatic |= {f"{h}_{a}" for h in ("bench", "other") for a in "xyz"}
    at = np.array([MID[0] - back, MID[1], TT + TIP + press])
    st = dict(p=at + [0, 0, 0.05], g=wide / 2, p2=np.array([MID[0] + 0.12, MID[1], TT + 0.022]), g2=0.002)
    frames, hands, marks, edges = [], [], {}, tangle_check.edges_of(tri)

    def pose():
        q = dict(other_x=st["p2"][0], other_y=st["p2"][1], other_z=st["p2"][2], other_yaw=0.0, other_lean=np.radians(85), joint_l7r=st["g2"], joint_l7l=-st["g2"])
        return q | dict(bench_x=st["p"][0], bench_y=st["p"][1], bench_z=st["p"][2], bench_yaw=yaw, bench_lean=0.0, joint_r7r=st["g"], joint_r7l=-st["g"])

    def go(seconds, **to):
        k, was = max(1, round(seconds * sim.fps)), dict(st)
        for i in range(1, k + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * i / k)
            for key, val in to.items():
                st[key] = was[key] + f * (np.asarray(val) - was[key])
            sim.set_robot_target(pose())
            sim.step()
            if i % 4 == 0 or i == k:
                frames.append(sim.state_0.particle_q.numpy() / CM)
                hands.append([*st["p"], st["g"], *st["p2"], st["g2"]])

    def mark(name):
        c = sim.state_0.particle_q.numpy() / CM
        z = lambda who: [round(100 * float(f(c[who, 2]) - TT), 1) for f in (np.max, np.mean)]  # noqa: E731
        rim = ring == 0
        marks[name] = dict(top_cm=z(rim & top), bottom_cm=z(rim & ~top), mouth_cm=round(100 * mouth(c[rim, 1:]), 1), cuff_wide=round(100 * float(np.ptp(c[rim, 1])), 1), moved=round(100 * float(c[rim, 0].mean() - MID[0]), 1),
                           crossed=len(tangle_check.crossings(np.asarray(c, float), tri, edges)), len=len(frames), s=round(time.perf_counter() - t0))
        print(" ", name, json.dumps(marks[name]), flush=True)

    sim.set_robot_pose(pose())
    go(0.4)
    mark("at rest")
    go(0.6, p=at)
    mark("pressed")
    go(0.8, g=0.002)
    mark("closed")
    go(0.9, p=at + [0, 0, lift])
    go(0.3)
    mark("lifted")
    end = marks["lifted"]
    if enter:  # the other hand, lying level with its fingers closed, goes into the mouth and opens
        c = sim.state_0.particle_q.numpy()[ring == 0] / CM
        mid = (c.max(0) + c.min(0)) / 2
        st["p2"] = np.array([mid[0] + 0.07, mid[1], max(mid[2], TT + 0.022)])
        go(0.3)
        go(0.9, p2=np.array([mid[0] - enter + TIP, *st["p2"][1:]]))
        mark("entered")
        go(0.7, g2=0.028)
        mark("stretched")
        go(0.4, g=0.022)  # wide: at 0.012 a slippery sock stayed on the fingers and went along
        go(0.5, p=st["p"] + [-0.03, 0, 0.08])
        mark("let go")
    r = dict(robot=robot, cell=cell, wide=wide, press=press, back=back, yaw=round(float(np.degrees(yaw))), stretch=stretch, bend=bend, friction=fn.MU,
             mouth_cm=end["mouth_cm"], bottom_cm=end["bottom_cm"][1], crossed=max(x["crossed"] for x in marks.values()), marks=marks)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{robot}_w{1000 * wide:g}_p{1000 * press:g}_b{1000 * back:g}_y{r['yaw']}_k{stretch:g}_b{bend:g}_f{fn.MU[0]:g}_c{1000 * cell:g}.npz",
                        cloth=np.array(frames, np.float32), hands=np.array(hands), tris=tri, ring1=ring, top=top, result=json.dumps(r, default=float))
    print("RESULT", json.dumps({k: x for k, x in r.items() if k != "marks"}, default=float), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cell", type=float, default=0.008)
    ap.add_argument("--wide", type=float, default=0.04, help="m between the fingers as they come down")
    ap.add_argument("--press", type=float, default=0.004, help="m above the table to which the fingertips go")
    ap.add_argument("--back", type=float, default=0.02, help="m from the cuff towards the toe")
    ap.add_argument("--yaw", type=float, default=0.0, help="degrees; 0 = the fingers close across the sock, 90 = along it")
    ap.add_argument("--lift", type=float, default=0.045)
    ap.add_argument("--stretch", type=float, default=3.0)
    ap.add_argument("--bend", type=float, default=10.0)
    ap.add_argument("--enter", type=float, default=0.0, help="m that the other hand's fingertips then go into the cuff, to stretch it; 0 = not at all")
    ap.add_argument("--friction", type=lambda s: tuple(float(x) for x in s.split(",")), default=(0.4, 0.5, 0.61), help="cloth on cloth, table, fingers")
    ap.add_argument("--out", type=Path, default=Path("runs/sock_open"))
    a = ap.parse_args()
    fn.FACES, fn.CLOTH_RADIUS, fn.MU = True, 0.2, a.friction
    fn.IGNORE_NEAR = 0.0  # the two layers must not pass through each other
    bench(a.robot, a.device, a.cell, a.wide, a.press, a.back, np.radians(a.yaw), a.lift, a.stretch, a.bend, a.enter, a.out)


if __name__ == "__main__":
    main()
