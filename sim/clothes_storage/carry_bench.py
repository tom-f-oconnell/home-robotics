"""Does a folded garment stay folded when one hand, or two side by side (--apart), picks it up, carries it and lays it down?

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
import tangle_check as tc  # noqa: E402

CM, TT = fn.CM, fn.TABLE_TOP
X_TABLE = fn.TABLE["x"][0]

SUBSTEPS = [20]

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
    z[2 * nl] = 2.5  # the first fold's turn, at the open side: it joins layers 2 and 3 (was 0.5 until 2026-12-31: through layer 1)
    d = (nl - x if grip == "spine" else x) * cell  # from the edge the hand takes
    # the outer layer goes round the inner one at the spine
    d = d + np.where((a == nl) & (first == 0), -gap if grip == "spine" else gap, 0)
    y = np.linspace(-width / 2, width / 2, nw + 1)
    v = np.stack([np.repeat(X_TABLE - over + d, nw + 1), np.tile(y, len(s)), np.repeat(TT + 0.009 + gap * z, nw + 1)], 1)
    tri = []
    for i, j in itertools.product(range(len(s) - 1), range(nw)):
        p, q, r, t = i * (nw + 1) + j, (i + 1) * (nw + 1) + j, (i + 1) * (nw + 1) + j + 1, i * (nw + 1) + j + 1
        tri += [(p, q, r), (p, r, t)] if (i + j) % 2 else [(p, q, t), (q, r, t)]
    return v, np.array(tri), np.repeat(layer, nw + 1), np.repeat(x if grip == "open" else nl - x, nw + 1)


def crossed(frames, tri, every=30):
    """Edges that pass through another part of the cloth: "at the start/at worst/at the end". A sound run stays near 0."""
    e = tc.edges_of(tri)
    n = [len(tc.crossings(np.asarray(f, float), tri, e)) for f in [*frames[::every], frames[-1]]]
    return f"{n[0]}/{max(n)}/{n[-1]}"


def rigid_fit(a, b):
    """b moved by the horizontal shift and turn (and height) that bring it closest to a."""
    ca, cb = a.mean(0), b.mean(0)
    H = (b - cb)[:, :2].T @ (a - ca)[:, :2]
    t = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    return (b - cb) @ gb.rot("z", t).T + ca


def bench(robot, pick, grip, closed, tilt, width, length, cell, over, inset, speed, device, out, tip_gap=None, opened=0.03, sway=True, close_s=0.7,
          pad_backing=0.0, lay_s=2.5, apart=0.0, ready=False):
    t0 = time.perf_counter()
    if pick != "front":
        over = -0.08  # lying on the table, away from its edge
    urdf, fingers = gb.make_hand(robot, pad_backing=pad_backing, apart=apart)
    fn.au.ROBOT_URDF = urdf
    v, tri, layer, depth = folded(width, length, cell, over, grip)

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(),
                               rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0),
                               density=0.02, scale=1.0, **{**prm, "edge_ke": gb.fg.BEND_KE})

    sim = fn.FoldSim("bench", device, substeps=SUBSTEPS[0], add_cloth=add)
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
                    bench_lean=np.radians(-st["lean"]), **{f"joint_{h}7{f}": s * st["g"] for h in ("rb" if apart else "r") for f, s in (("r", 1), ("l", -1))})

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
        return (np.abs(np.abs(rel[:, 0]) - apart / 2) < 0.02) & (np.abs(rel[:, 1]) < st["g"] + 0.012) & (rel[:, 2] > -0.03) & (rel[:, 2] < 0.02)

    solid = [(p, ax) for ps, ax in gb.make_hand(robot, pieces=True, pad_backing=pad_backing, apart=apart)[1].values() for p in ps]
    bary = np.array([(i, j, 12 - i - j) for i in range(13) for j in range(13 - i)]) / 12

    def stabbed():
        """Cloth triangles with a finger through them. Newton only keeps cloth *vertices* out of the
        fingers, so a thin finger or pad can slip between them. Cloth then hangs on the finger,
        which looks like a good grip and a bad release, and is neither."""
        from scipy.spatial import Delaunay

        c = (cloth() - st["p"]) @ Rh()
        t = c[tri]
        t = t[np.abs(t).max((1, 2)) < 0.12 + apart / 2]
        q = np.einsum("bk,tkd->tbd", bary, t)
        hit = np.zeros(len(t), bool)
        for p, ax in solid:
            hit |= (Delaunay(p + st["g"] * ax, qhull_options="QJ").find_simplex(q) >= 0).any(1)
        return int(hit.sum())

    edge_mid = (depth == 0) & (np.abs(np.abs(v[:, 1]) - apart / 2) < 0.02)

    def edge_gap():  # to the nearest hand
        rel = (cloth()[edge_mid] - st["p"]) @ Rh()
        rel[:, 0] = np.abs(rel[:, 0]) - apart / 2
        return float(np.linalg.norm(rel, axis=1).mean())

    if ready:  # the fingers are round the edge before the cloth can sag: this skips the question of how to get hold of it
        reach = max(u[:, 2].max() for u, _ in fingers.values())
        st |= dict(p=np.array([min(X_TABLE - over + 0.018, X_TABLE - reach - 0.005), 0, TT + 0.015]), g=0.011)
    sim.set_robot_pose(pose())
    if ready:
        go(seconds=0.25 * speed, g=closed / 2)
    go(seconds=0.5 * speed)
    start = cloth()
    zmid = float(start[edge_mid, 2].mean())
    x_edge = X_TABLE - over
    if ready:
        pass
    elif pick == "front":
        # the fingertips stay in front of the table's edge: a real lower finger would bump into it,
        # this one would go into it and crush the cloth
        reach = max(v[:, 2].max() for v, _ in fingers.values())
        st_grab = np.array([min(x_edge + 0.018, X_TABLE - reach - 0.005), 0, zmid])
        go(st_grab - [0.07, 0, 0], 0.4)
        go(st_grab, 0.8)
    else:  # from above: one finger outside the edge, the other on top of the garment
        st["lean"], st["g"] = float(pick), 0.03
        R = Rh()
        low = -min(((vf + q * ax) @ R.T)[:, 2].min() for q in (0.03, closed / 2) for vf, ax in fingers.values())
        st_grab = np.array([x_edge + inset, 0, TT + low + 0.001])
        go(st_grab, 1.0)
    if not ready:
        go(seconds=close_s, g=closed / 2)
    gap0, held0 = edge_gap(), in_hand()
    drop0 = float(zmid - start[:, 2].max())
    if not held0.any():  # the overhang sagged out of the fingers' way
        print(f"robot={robot}  pick={pick}  grip={grip}  over_cm={100 * over:g}  not picked up: the edge hangs {-100 * drop0:.1f} cm below the top layer", flush=True)
        return None
    per_layer = lambda h: "/".join(str(int(h[layer == k].sum())) for k in range(4))  # noqa: E731
    print(f"  pinched, per layer: {per_layer(held0)}", flush=True)
    go(st["p"] + [-0.02, 0, 0.12], 1.0)
    print(f"  after lifting 12 cm: {per_layer(in_hand())}", flush=True)
    if in_hand().sum() < 4:
        print(f"robot={robot}  pick={pick}  grip={grip}  inset={inset:g}  closed={closed:g}: slipped out when lifted", flush=True)
        return None
    go(st["p"] + [-0.10, 0, 0.18], 1.5, lean=tilt)
    if sway:
        go(st["p"] + [0, 0.15, 0], 1.0)
        go(st["p"] + [0, -0.15, 0], 1.0)
    go(seconds=0.4)
    held, gap1, stab0 = in_hand(), edge_gap(), stabbed()
    c = cloth()
    # neighbouring layers at the same spot: same column, same distance from the edge
    key = {}
    nw = round(width / cell) + 1
    for i in range(len(v)):
        key[(layer[i], depth[i], i % nw)] = i
    opening = max(np.linalg.norm(c[key[(k, dd, j)]] - c[key[(k + 1, dd, j)]])
                  for (k, dd, j) in key if (k + 1, dd, j) in key)
    low = c[:, 2].min()
    hang_wide = np.ptp(c[:, 1])
    # lay down: the garment is to lie from x0 to x0 + length, held edge nearest
    x0 = X_TABLE + 0.12
    hang = st["p"][2] - low
    hand_end = np.array([x0 + 0.018, 0, TT + 0.045 if tilt < 80 else TT + 0.025])
    if tip_gap is not None:  # by the height of the fingertips, open or closed
        tips = -min(((vf + q * ax) @ Rh().T)[:, 2].min() for q in (opened, closed / 2) for vf, ax in fingers.values())
        hand_end[2] = TT + tips + tip_gap
    # The far edge touches down where it is to lie, and the hand goes round it, sideways first and then
    # down, so that the cloth stays stretched. (Down first piles it up under the hand.)
    go([x0 + length * 0.97, 0, TT + hang + 0.03], 1.5)
    go([x0 + length * 0.97, 0, TT + hang - 0.005], 0.5)
    top = st["p"].copy()
    go(None, lay_s, path=lambda f: np.array([hand_end[0] + (top[0] - hand_end[0]) * (1 - np.sin(f * np.pi / 2)), 0,
                                             hand_end[2] + (top[2] - hand_end[2]) * np.cos(f * np.pi / 2)]))
    laid, stab1 = cloth(), stabbed()
    go(seconds=0.5, g=opened)
    dropped = cloth()
    a = np.radians(tilt)
    go(st["p"] - 0.12 * np.array([np.sin(a), 0, -np.cos(a)]), 0.8)
    along = float((cloth()[:, 2] - dropped[:, 2]).max())
    go(seconds=0.5 * speed)
    c = cloth()
    goal = v.mean(0) + [x0 - (X_TABLE - over), 0, 0]
    d = np.linalg.norm((rigid_fit(c, start) - c)[:, :2], axis=1) * 100
    r = dict(robot=robot, pick=pick, grip=grip, faces=fn.FACES, ready=ready, over_cm=round(100 * over, 1), inset_cm=round(100 * inset, 1), sag_cm=round(-100 * drop0, 1), closed_mm=round(closed * 1000, 1), tilt=tilt, size_cm=f"{100 * width:.0f}x{100 * length:.0f}",
             speed=speed, held0="/".join(str(int(held0[layer == k].sum())) for k in range(4)),
             held="/".join(str(int(held[layer == k].sum())) for k in range(4)),
             slip_cm=round((gap1 - gap0) * 100, 1), open_cm=round(opening * 100, 1),
             spread_cm=round(float(d.mean()), 1), spread_max=round(float(np.percentile(d, 95)), 1),
             cover=round(fn.footprint_area(c, tri) / fn.footprint_area(start, tri), 2),
             off_cm=round(float(np.linalg.norm((c.mean(0) - goal)[:2])) * 100, 1),
             height_cm=round(100 * float(c[:, 2].max() - TT), 1), hang_wide_cm=round(100 * float(hang_wide), 1), apart_cm=round(100 * apart, 1), lay_s=lay_s, close_s=close_s, pad_backing_mm=round(1000 * pad_backing, 1), low_cm=None if tip_gap is None else round(100 * tip_gap, 1), opened_cm=round(200 * opened, 1),
             # triangles stabbed by a finger while hanging and just before letting go: unless both are 0
             # or nearly, the grip and the release can't be believed. Then how far any cloth rose with
             # the leaving hand, how much still stands 3 cm above where it lay, and how far the garment
             # shifted from just before the hand opened
             stabbed_held=stab0, stabbed_laid=stab1, came_along_cm=round(100 * along, 1), still_up=int((c[:, 2] - laid[:, 2] > 0.03).sum()),
             shifted_cm=round(100 * float(np.linalg.norm((c.mean(0) - laid.mean(0))[:2])), 1),
             on_table=bool(c[:, 2].min() > TT - 0.02), stretch=fn.STRETCH, substeps=SUBSTEPS[0], cell_mm=round(1000 * cell, 1), wall_s=round(time.perf_counter() - t0))
    out.mkdir(parents=True, exist_ok=True)
    name = f"{robot}_{pick}_{grip}_o{100 * over:g}_i{1000 * inset:g}_c{closed * 1000:g}_t{tilt:g}_{r['size_cm']}_v{speed:g}" + ("" if tip_gap is None else f"_l{1000 * tip_gap:g}") + f"_op{1000 * opened:g}" + (f"_a{100 * apart:g}" if apart else "")
    r["crossed"] = crossed(frames, tri)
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
    ap.add_argument("--low", type=num(float), default=[None],
                    help="m between the fingertips and the table when letting go (default: the grasp point 4.5 cm up)")
    ap.add_argument("--lay-s", type=float, default=2.5, help="seconds for the arc that lays the garment down")
    ap.add_argument("--close-s", type=float, default=2.0, help="seconds for closing; 0.7 cuts the cloth")
    ap.add_argument("--pad-backing", type=float, default=0.008, help="m added behind the 4 mm pads, so that cloth can't get through them")
    ap.add_argument("--opened", type=num(float), default=[0.03], help="m each finger opens to let go")
    ap.add_argument("--apart", type=num(float), default=[0.0], help="m between two hands side by side; 0 = one hand")
    ap.add_argument("--friction", type=num(float), default=None,
                    help="cloth on cloth, on the table, on the fingers, with commas; default 0.25,0.61,0.61 (a guess)")
    ap.add_argument("--no-sway", action="store_true", help="skip the moves sideways, to test laying down only")
    ap.add_argument("--faces", action="store_true", help="keep the cloth's faces out of the fingers too, not only its corners; use it with --pad-backing 0")
    ap.add_argument("--ready", action="store_true", help="start with the fingers already round the edge, before it can sag")
    ap.add_argument("--radius", type=float, default=0.2, help="cm, with --faces: how far cloth is kept from everything else")
    ap.add_argument("--stretch", type=float, default=10.0, help="stiffness against stretching, times 27 N/m; runs until 2027-01-01 had 1 and 10 substeps, with which cloth stretches far too easily")
    ap.add_argument("--substeps", type=int, default=20)
    a = ap.parse_args()
    fn.STRETCH, SUBSTEPS[0] = a.stretch, a.substeps
    if a.faces:
        fn.FACES, fn.CLOTH_RADIUS = True, a.radius
    fn.MU = tuple(a.friction) if a.friction else None
    for robot, pick, grip, over, inset, closed, tilt, speed, low, opened, apart in itertools.product(
            a.robot, a.pick, a.grip, a.over, a.inset, a.closed, a.tilt, a.speed, a.low, a.opened, a.apart):
        bench(robot, pick, grip, closed, tilt, a.width, a.length, a.cell, over, inset, speed, a.device, a.out, low, opened, not a.no_sway,
              a.close_s, a.pad_backing, a.lay_s, apart, a.ready)


if __name__ == "__main__":
    main()
