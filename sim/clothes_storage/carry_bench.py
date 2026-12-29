"""Does a folded garment stay folded when one hand picks it up, carries it and lays it down?

    python sim/clothes_storage/carry_bench.py --robot tall,pitch --grip spine,open

Newton cloth and one floating hand (no arm), like sim/laundry_folding/grasp_bench.py, whose
hand it borrows. The garment is one piece of cloth folded in half twice (4 layers). "spine" is
the edge where the last fold is, so all layers turn there; "open" is the opposite edge, with
the loose ends.

Two ways to pick it up (--pick): "front", a level hand pinching the overhang with one finger
under and one over; or from above, one finger outside the edge and one on top, on a garment
that lies wholly on the table. The hand lifts, backs away, lets the garment hang, moves
sideways, then lays it on the table the way a drawer needs it: far edge first, hand coming down in an arc, tilted by --tilt from
straight down so that it would clear a drawer's front.

The robot moves kinematically and the cloth doesn't push back on it, so this can't show
whether the grip force is enough. It shows whether the layers stay together.

  held       cloth vertices of each layer between the fingers while hanging
  slip_cm    how much further from the hand the held edge is after the carry than at the pinch
  open_cm    hanging: largest gap between neighbouring layers at the same spot of the garment
  spread_cm  laid down: mean distance of the cloth from where a perfect copy of the starting
             stack would lie (after the best shift and turn), so 0 = still as folded
  spread_max the same for the worst 5% of the cloth
  cover      area covered on the table / area covered before
  off_cm     how far its middle is from where it was meant to go
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laundry_folding"))
import fold_newton as fn  # noqa: E402
import grasp_bench as gb  # noqa: E402

CM, TT = fn.CM, fn.TABLE_TOP
X_TABLE = fn.TABLE["x"][0]


def folded(width, length, cell, over, grip, gap=0.004):
    """(vertices, triangles, layer of each vertex, (row, column) of each vertex)."""
    nl, nw = round(length / cell), round(width / cell)
    s = np.arange(4 * nl + 1)
    a = np.where(s <= 2 * nl, s, 4 * nl - s)  # after the first fold
    first = (s > 2 * nl).astype(int)
    x = np.where(a <= nl, a, 2 * nl - a)  # after the second; x = nl is the spine
    layer = np.where(a <= nl, first, 3 - first)
    z = layer.astype(float)
    z[a == nl] = 1.5
    z[2 * nl] = 0.5  # the first fold's turn, at the open side
    d = (nl - x if grip == "spine" else x) * cell  # from the edge the hand takes
    # the outer layer goes round the inner one at the spine
    d = d - np.where((a == nl) & (first == 0), gap, 0)
    y = np.linspace(-width / 2, width / 2, nw + 1)
    v = np.stack([np.repeat(X_TABLE - over + d, nw + 1), np.tile(y, len(s)), np.repeat(TT + 0.009 + gap * z, nw + 1)], 1)
    tri = []
    for i, j in itertools.product(range(len(s) - 1), range(nw)):
        p, q, r, t = i * (nw + 1) + j, (i + 1) * (nw + 1) + j, (i + 1) * (nw + 1) + j + 1, i * (nw + 1) + j + 1
        tri += [(p, q, r), (p, r, t)] if (i + j) % 2 else [(p, q, t), (q, r, t)]
    return v, np.array(tri), np.repeat(layer, nw + 1), np.repeat(x if grip == "open" else nl - x, nw + 1)


def rigid_fit(a, b):
    """b moved by the horizontal shift and turn (and height) that bring it closest to a."""
    ca, cb = a.mean(0), b.mean(0)
    H = (b - cb)[:, :2].T @ (a - ca)[:, :2]
    t = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    return (b - cb) @ gb.rot("z", t).T + ca


def bench(robot, pick, grip, closed, tilt, width, length, cell, over, inset, speed, device, out):
    t0 = time.perf_counter()
    if pick != "front":
        over = -0.08  # lying on the table, away from its edge
    urdf, fingers = gb.make_hand(robot)
    fn.au.ROBOT_URDF = urdf
    v, tri, layer, depth = folded(width, length, cell, over, grip)

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(),
                               rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0),
                               density=0.02, scale=1.0, **{**prm, "edge_ke": gb.fg.BEND_KE})

    sim = fn.FoldSim("bench", device, add_cloth=add)
    sim.prismatic |= {"bench_x", "bench_y", "bench_z"}
    st = dict(p=np.array([X_TABLE - over - 0.08, 0, TT + 0.015]), lean=90.0, g=0.03)
    if pick != "front":
        st = dict(p=np.array([X_TABLE - over, 0, TT + 0.10]), lean=float(pick), g=0.03)
    frames, hands = [], []

    def Rh():
        return gb.rot("y", np.radians(-st["lean"])) @ gb.rot("z", np.pi / 2) @ gb.FLIP

    def cloth():
        return sim.state_0.particle_q.numpy() / CM

    def pose():
        return dict(bench_x=st["p"][0], bench_y=st["p"][1], bench_z=st["p"][2], bench_yaw=np.pi / 2,
                    bench_lean=np.radians(-st["lean"]), joint_r7r=st["g"], joint_r7l=-st["g"])

    def go(to=None, seconds=1.0, g=None, lean=None, path=None):
        k = max(1, round(seconds / speed * sim.fps))
        p0, g0, l0 = st["p"].copy(), st["g"], st["lean"]
        for i in range(1, k + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * i / k)
            if to is not None:
                st["p"] = p0 + f * (np.asarray(to) - p0)
            if path:
                st["p"] = path(f)
            if g is not None:
                st["g"] = g0 + f * (g - g0)
            if lean is not None:
                st["lean"] = l0 + f * (lean - l0)
            sim.set_robot_target(pose())
            sim.step()
            frames.append(cloth())
            hands.append([*st["p"], st["lean"], st["g"]])
            if len(frames) % 120 == 0:
                print(f"  {len(frames) / sim.fps:.0f} s simulated, {time.perf_counter() - t0:.0f} s taken", flush=True)

    def in_hand():
        rel = (cloth() - st["p"]) @ Rh()
        return (np.abs(rel[:, 0]) < 0.02) & (np.abs(rel[:, 1]) < st["g"] + 0.012) & (rel[:, 2] > -0.03) & (rel[:, 2] < 0.02)

    edge_mid = (depth == 0) & (np.abs(v[:, 1]) < 0.02)

    def edge_gap():
        return float(np.linalg.norm(cloth()[edge_mid] - st["p"], axis=1).mean())

    sim.set_robot_pose(pose())
    go(seconds=0.5 * speed)
    start = cloth()
    zmid = float(start[edge_mid, 2].mean())
    x_edge = X_TABLE - over
    if pick == "front":
        st_grab = np.array([x_edge + 0.018, 0, zmid])
        go(st_grab - [0.07, 0, 0], 0.4)
        go(st_grab, 0.8)
    else:  # from above: one finger outside the edge, the other on top of the garment
        st["lean"], st["g"] = float(pick), 0.03
        R = Rh()
        low = -min(((vf + q * ax) @ R.T)[:, 2].min() for q in (0.03, closed / 2) for vf, ax in fingers.values())
        st_grab = np.array([x_edge + inset, 0, TT + low + 0.001])
        go(st_grab, 1.0)
    go(seconds=0.7, g=closed / 2)
    gap0, held0 = edge_gap(), in_hand()
    drop0 = float(zmid - start[:, 2].max())
    if not held0.any():  # the overhang sagged out of the fingers' way
        print(f"robot={robot}  pick={pick}  grip={grip}  over_cm={100 * over:g}  not picked up: the edge hangs {-100 * drop0:.1f} cm below the top layer", flush=True)
        return None
    go(st["p"] + [-0.02, 0, 0.12], 1.0)
    if in_hand().sum() < 4:
        print(f"robot={robot}  pick={pick}  grip={grip}  inset={inset:g}  closed={closed:g}: slipped out when lifted", flush=True)
        return None
    go(st["p"] + [-0.10, 0, 0.18], 1.5, lean=tilt)
    go(st["p"] + [0, 0.15, 0], 1.0)
    go(st["p"] + [0, -0.15, 0], 1.0)
    go(seconds=0.4)
    held, gap1 = in_hand(), edge_gap()
    c = cloth()
    # neighbouring layers at the same spot: same column, same distance from the edge
    key = {}
    nw = round(width / cell) + 1
    for i in range(len(v)):
        key[(layer[i], depth[i], i % nw)] = i
    opening = max(np.linalg.norm(c[key[(k, dd, j)]] - c[key[(k + 1, dd, j)]])
                  for (k, dd, j) in key if (k + 1, dd, j) in key)
    low = c[:, 2].min()
    # lay down: the garment is to lie from x0 to x0 + length, held edge nearest
    x0 = X_TABLE + 0.12
    hang = st["p"][2] - low
    hand_end = np.array([x0 + 0.018, 0, TT + 0.045 if tilt < 80 else TT + 0.025])
    go([x0 + length * 0.75, 0, TT + hang + 0.03], 1.5)
    top = st["p"].copy()
    go(None, 2.5, path=lambda f: np.array([hand_end[0] + (top[0] - hand_end[0]) * np.cos(f * np.pi / 2), 0,
                                          hand_end[2] + (top[2] - hand_end[2]) * (1 - np.sin(f * np.pi / 2))]))
    go(seconds=0.5, g=0.03)
    a = np.radians(tilt)
    go(st["p"] - 0.12 * np.array([np.sin(a), 0, -np.cos(a)]), 0.8)
    go(seconds=0.5 * speed)
    c = cloth()
    goal = v.mean(0) + [x0 - (X_TABLE - over), 0, 0]
    d = np.linalg.norm((rigid_fit(c, start) - c)[:, :2], axis=1) * 100
    r = dict(robot=robot, pick=pick, grip=grip, over_cm=round(100 * over, 1), inset_cm=round(100 * inset, 1), sag_cm=round(-100 * drop0, 1), closed_mm=round(closed * 1000, 1), tilt=tilt, size_cm=f"{100 * width:.0f}x{100 * length:.0f}",
             speed=speed, held0="/".join(str(int(held0[layer == k].sum())) for k in range(4)),
             held="/".join(str(int(held[layer == k].sum())) for k in range(4)),
             slip_cm=round((gap1 - gap0) * 100, 1), open_cm=round(opening * 100, 1),
             spread_cm=round(float(d.mean()), 1), spread_max=round(float(np.percentile(d, 95)), 1),
             cover=round(fn.footprint_area(c, tri) / fn.footprint_area(start, tri), 2),
             off_cm=round(float(np.linalg.norm((c.mean(0) - goal)[:2])) * 100, 1),
             on_table=bool(c[:, 2].min() > TT - 0.02), wall_s=round(time.perf_counter() - t0))
    out.mkdir(parents=True, exist_ok=True)
    name = f"{robot}_{pick}_{grip}_o{100 * over:g}_i{1000 * inset:g}_c{closed * 1000:g}_t{tilt:g}_{r['size_cm']}_v{speed:g}"
    np.savez_compressed(out / f"{name}.npz", cloth=np.array(frames[::10], np.float16), hand=np.array(hands[::10]), tris=tri,
                        layer=layer, result=json.dumps(r, default=float))
    path = out / "carry.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, r.keys())
        if new:
            w.writeheader()
        w.writerow(r)
    print("  ".join(f"{k}={x}" for k, x in r.items()), flush=True)
    return r


def sticks(robot, closed, cell, opened, device, out, width=0.20, length=0.22):
    """Does cloth come along when the hand lets go? The hand takes the folded edge of a garment
    lying on the table, from above and without lifting it, opens, and goes straight up."""
    t0 = time.perf_counter()
    urdf, fingers = gb.make_hand(robot)
    fn.au.ROBOT_URDF = urdf
    v, tri, layer, depth = folded(width, length, cell, -0.08, "spine")

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(),
                               rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0),
                               density=0.02, scale=1.0, **{**prm, "edge_ke": gb.fg.BEND_KE})

    sim = fn.FoldSim("bench", device, add_cloth=add)
    sim.prismatic |= {"bench_x", "bench_y", "bench_z"}
    R = gb.rot("z", np.pi / 2) @ gb.FLIP
    low = -min(((vf + q * ax) @ R.T)[:, 2].min() for q in (0.03, closed / 2) for vf, ax in fingers.values())
    st = dict(p=np.array([X_TABLE + 0.08 + 0.02, 0, TT + low + 0.08]), g=0.03)

    def pose():
        return dict(bench_x=st["p"][0], bench_y=st["p"][1], bench_z=st["p"][2], bench_yaw=np.pi / 2,
                    bench_lean=0.0, joint_r7r=st["g"], joint_r7l=-st["g"])

    def cloth():
        return sim.state_0.particle_q.numpy() / CM

    def go(seconds, dz=0.0, g=None):
        k = max(1, round(seconds * sim.fps))
        z0, g0, top = st["p"][2], st["g"], 0.0
        for i in range(1, k + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * i / k)
            st["p"][2] = z0 + f * dz
            st["g"] = g0 + f * ((g if g is not None else g0) - g0)
            sim.set_robot_target(pose())
            sim.step()
            top = max(top, float(cloth()[:, 2].max()))
        return top

    sim.set_robot_pose(pose())
    go(0.4)
    go(0.8, dz=-0.079)
    go(0.6, g=closed / 2)
    rel = (cloth() - st["p"]) @ R
    pinched = int(((np.abs(rel[:, 0]) < 0.02) & (np.abs(rel[:, 1]) < st["g"] + 0.012) & (rel[:, 2] > -0.03) & (rel[:, 2] < 0.02)).sum())
    before = cloth()
    go(0.5, g=opened)
    rest = cloth()[:, 2].max()
    top = go(0.8, dz=0.12)
    up = cloth()[:, 2] - before[:, 2]
    go(0.6)
    moved = np.linalg.norm(cloth() - before, axis=1) * 100
    r = dict(robot=robot, closed_mm=round(closed * 1000, 1), opened_cm=round(200 * opened, 1), pinched=pinched,
             came_along_cm=round(100 * float(top - rest), 1), still_up=int((up > 0.03).sum()),
             moved_cm=round(float(moved.mean()), 1), moved_max=round(float(np.percentile(moved, 95)), 1),
             wall_s=round(time.perf_counter() - t0))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sticks.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, r.keys())
        if new:
            w.writeheader()
        w.writerow(r)
    print("  ".join(f"{k}={x}" for k, x in r.items()), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def num(t):
        return lambda s: [t(x) for x in s.split(",")]

    ap.add_argument("--robot", type=num(str), default=["tall"], help="whose fingers (robot/aharobot/variants.py)")
    ap.add_argument("--pick", type=num(str), default=["30"],
                    help="front = level hand at an overhanging edge; or a number: from above at the edge of a garment "
                         "lying on the table, fingers leaning in over it by so many degrees")
    ap.add_argument("--grip", type=num(str), default=["spine"], help="spine and/or open")
    ap.add_argument("--closed", type=num(float), default=[0.012], help="m between the closed fingers")
    ap.add_argument("--tilt", type=num(float), default=[35.0], help="deg from straight down while hanging and laying down")
    ap.add_argument("--speed", type=num(float), default=[1.0], help="1 = as written, 2 = twice as fast")
    ap.add_argument("--width", type=float, default=0.20)
    ap.add_argument("--length", type=float, default=0.22)
    ap.add_argument("--cell", type=float, default=0.01)
    ap.add_argument("--over", type=num(float), default=[0.04], help="m of the garment past the table's edge")
    ap.add_argument("--inset", type=num(float), default=[0.02], help="m, from above: the grasp point this far inside the edge")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("runs/carry"))
    ap.add_argument("--sticks", action="store_true", help="only test whether cloth comes along when the hand lets go")
    ap.add_argument("--opened", type=num(float), default=[0.03], help="with --sticks: m each finger opens to let go")
    a = ap.parse_args()
    if a.sticks:
        for robot, closed, opened in itertools.product(a.robot, a.closed, a.opened):
            sticks(robot, closed, a.cell, opened, a.device, a.out)
        return
    for robot, pick, grip, over, inset, closed, tilt, speed in itertools.product(
            a.robot, a.pick, a.grip, a.over, a.inset, a.closed, a.tilt, a.speed):
        bench(robot, pick, grip, closed, tilt, a.width, a.length, a.cell, over, inset, speed, a.device, a.out)


if __name__ == "__main__":
    main()
