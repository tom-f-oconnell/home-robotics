"""A whole garment, as a recorded fold left it, lying partly on a table and partly on what sticks out in front of it: a
pull-out shelf (--shelf) or a drop leaf. Does the fold survive the shelf being pushed in, or the leaf swinging
down under its edge? Starts from the last cloth frame of a recording from sim/laundry_folding/fold_garment.py.
No robot. plate_bench.py does the same with a neat four-layer pile.

    python sim/clothes_storage/shelf_bench.py RECORDING.npz [...] --edge near --device cuda:0

--edge says which side of the fold is to stick out, as seen by the robot that folded it: near (folded edge of long
tops and short trousers), right (folded edge of long trousers), left (their open edge).

  before_cm       how much the cloth moved by itself while settling, before the shelf or leaf moved (95th percentile)
  moved_cm, moved_max   how far the cloth that lies on the table moved meanwhile (median, 95th percentile)
  hangs_cm        how far the edge hangs below the table's top, in 8 strips along it: lowest cloth, least to most
  pushes          how often the shelf was pushed in: again when the edge had ridden in with it
  strips_to_grip  longest row of neighbouring strips (of 8) that stick out 2 to 5 cm, measured along the hanging cloth
  stays           nothing slid off, and moved_max is under 1 cm
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "laundry_folding")]
import carry_bench as cb  # noqa: E402
import fold_newton as fn  # noqa: E402
import plate_bench as pb  # noqa: E402

CM, TT = fn.CM, fn.TABLE_TOP
STEP = 0.003  # m, thickness of the table top above the shelf
TURN = {"near": 0.0, "right": -np.pi / 2, "left": np.pi / 2}  # brings that side to face -x


def bench(rec, edge, over, leaf, mu, device, out, sticks=None, furthest=0.045):
    """sticks: a pull-out shelf instead of the leaf, pushed in until this much of the edge sticks out (m), at its middle; less if the
    edge lies askew or is wavy and more than `furthest` would stick out somewhere, from where it slides off."""
    t0 = time.perf_counter()
    if rec == "pile":
        v, tri, _, _ = cb.folded(0.20, 0.22, 0.01, 0.0, "spine")
        top = TT
    else:
        with np.load(rec, allow_pickle=False) as z:
            v, tri, top = z["cloth"][-1].astype(float), z["tris"].reshape(-1, 3), float(z["table_top"])
    a = TURN[edge]
    v = v @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    v[:, 1] -= 0.5 * (v[:, 1].min() + v[:, 1].max())
    lo, hi = np.percentile(v[:, 1], [15, 85])
    cuts = np.linspace(lo, hi, 9)
    strips = [(v[:, 1] >= p) & (v[:, 1] <= q) for p, q in zip(cuts, cuts[1:])]
    v[:, 0] += fn.TABLE["x"][0] - over - np.median([v[s, 0].min() for s in strips if s.any()])
    v[:, 2] += TT - top + 0.002
    if sticks is not None:
        past = max(fn.TABLE["x"][0] - over - v[s, 0].min() for s in strips if s.any())  # the edge's furthest strip, past its middle
        sticks = max(0.01, min(sticks, furthest - past))
    fn.MU = mu
    fn.au.ROBOT_URDF = pb.plate_urdf(leaf if sticks is None else 0.5, 0.7)

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(),
                               rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0),
                               density=0.02, scale=1.0, **{**prm, "edge_ke": cb.gb.fg.BEND_KE})

    sim = fn.FoldSim("bench", device, add_cloth=add)
    sim.prismatic |= {"bench_x", "bench_y", "bench_z"}
    frames, angles = [], []

    def cloth():
        return sim.state_0.particle_q.numpy() / CM

    def pose(ang):
        if sticks is not None:  # ang: 0 = shelf out, 1 = in
            f = fn.TABLE["x"][0] - leaf + ang * (leaf - over + sticks)  # its front edge
            return dict(bench_x=f + 0.5, bench_y=0.0, bench_z=TT - STEP, bench_lean=0.0)
        return dict(bench_x=fn.TABLE["x"][0] - 0.002, bench_y=0.0, bench_z=TT, bench_lean=ang)

    def go(seconds, a0, a1):
        k = round(seconds * sim.fps)
        for i in range(1, k + 1):
            ang = a0 + (a1 - a0) * (0.5 - 0.5 * np.cos(np.pi * i / k))
            sim.set_robot_target(pose(ang))
            sim.step()
            frames.append(cloth())
            angles.append(ang)

    sim.set_robot_pose(pose(0.0))
    go(0.7, 0.0, 0.0)
    start = cloth()
    end = -np.pi / 2 if sticks is None else 1.0
    go(1.5, 0.0, end)
    go(0.8, end, end)
    pushes = 1
    if sticks is not None:  # the edge may have ridden in with the shelf: look again and push further
        for _ in range(3):
            lip, c = fn.TABLE["x"][0] - leaf + end * (leaf - over + sticks), cloth()
            out_by = np.median([lip - c[s, 0].min() + 0.6 * max(0.0, TT - c[s, 2].min()) for s in strips if s.any()])  # roughly, along the hanging cloth
            lacks = min(sticks - out_by, fn.TABLE["x"][0] - lip)
            if lacks < 0.008:
                break
            to = end + lacks / (leaf - over + sticks)
            go(0.6, end, to)
            go(0.6, to, to)
            end, pushes = to, pushes + 1
    c = cloth()
    front = fn.TABLE["x"][0]
    lip = front if sticks is None else front - leaf + end * (leaf - over + sticks)  # what the cloth hangs over
    on = start[:, 0] > lip + 0.01
    moved = 100 * np.linalg.norm((c - start)[on], axis=1)
    hangs = sorted(100 * (TT - c[s & ~on, 2].min()) for s in strips if (s & ~on).any())
    r = dict(recording=Path(rec).stem, vertices=len(v), size_cm="x".join(f"{100 * np.ptp(start[:, i]):.0f}" for i in (1, 0)), edge=edge, over_cm=round(100 * over, 1), sticks_cm=None if sticks is None else round(100 * sticks, 1), cloth=mu[0], table=mu[1], leaf=mu[2],
             before_cm=round(100 * float(np.percentile(np.linalg.norm((start - v)[:, :2], axis=1), 95)), 1),
             moved_cm=round(float(np.median(moved)), 2), moved_max=round(float(np.percentile(moved, 95)), 2),
             sticks_out_cm="/".join(f"{100 * (lip - c[s, 0].min()):.1f}" for s in strips if s.any()),
             hangs_cm="/".join(f"{h:.1f}" for h in hangs), strips_hanging=len(hangs), pushes=pushes,
             height_cm=round(100 * float(c[:, 2].max() - TT), 1), lowest_cm=round(100 * float(TT - c[:, 2].min()), 1),
             wall_s=round(time.perf_counter() - t0))
    # enough of the edge for the jaws, along 12 cm of it (4 strips next to each other or more), and none of it far down
    ok = [2.0 <= 100 * (lip - c[s, 0].min()) + 60 * max(0.0, TT - c[s, 2].min()) <= 5.0 if s.any() else False for s in strips]
    r["strips_to_grip"] = max(len(k) for k in "".join("x" if o else " " for o in ok).split(" "))
    r["stays"] = bool(r["moved_max"] < 1.0 and r["lowest_cm"] < 100 * (over if sticks is None else sticks) + 6)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{Path(rec).parent.name}_{r['recording']}_{edge}_{'leaf' if sticks is None else 'shelf'}_o{100 * over:g}_{mu[0]}_{mu[1]}_{mu[2]}.npz", cloth=np.array(frames[::6], np.float16), angle=np.array(angles[::6]), tris=tri, result=json.dumps(r))
    f = out / "shelf_bench.csv"
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, r.keys())
        if new:
            w.writeheader()
        w.writerow(r)
    print("  ".join(f"{k}={x}" for k, x in r.items()), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def num(s):
        return tuple(float(x) for x in s.split(","))

    ap.add_argument("recording", nargs="+", help='or "pile": the neat four-layer pile')
    ap.add_argument("--edge", choices=list(TURN), default="near")
    ap.add_argument("--over", type=num, default=(0.04,), help="m past the hinge; several with commas")
    ap.add_argument("--leaf", type=float, default=0.26, help="m, its depth")
    ap.add_argument("--shelf", type=float, default=None, metavar="M", help="a pull-out shelf instead of the leaf, pushed in until M metres of the edge stick out")
    ap.add_argument("--furthest", type=float, default=0.045, help="m that no part of the edge may stick out further than")
    ap.add_argument("--friction", type=num, nargs="+", default=[(0.25, 0.61, 0.61)], help="cloth on cloth, on the table, on the leaf; several sets, with spaces between")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("runs/shelf_bench"))
    a = ap.parse_args()
    for rec in a.recording:
        for over in a.over:
            for mu in a.friction:
                bench(rec, a.edge, over, a.leaf, mu, a.device, a.out, a.shelf, a.furthest)


if __name__ == "__main__":
    main()
