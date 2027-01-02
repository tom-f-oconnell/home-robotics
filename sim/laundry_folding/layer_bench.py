"""Do layers of cloth stay apart when a hand grabs a stack, carries it and lets go?

    python sim/laundry_folding/layer_bench.py --robot tall_onepost --substeps 10 --iterations 20

One gripper without its arm grabs `--layers` loose sheets lying on the table, from above as in a fold, lifts them 8 cm, moves
them 6 cm and lets go. Counted: cloth edges that pass through other cloth. Real cloth has none. A tangle of them pins the
garment, as in the long trousers' runs of 2026-12-30.
"""

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fold_garment as fg  # noqa: E402
import fold_newton as fn  # noqa: E402
import grasp_bench as gb  # noqa: E402

CM, TT = fn.CM, fn.TABLE_TOP


def crossings(c, tri):
    """Number of (edge, triangle) pairs that cut through each other; pairs that share a point don't count."""
    e = np.unique(np.sort(np.r_[tri[:, :2], tri[:, 1:], tri[:, ::2]], 1), axis=0)
    a, b = c[e[:, 0]], c[e[:, 1]]
    p = c[tri]
    me, mt = (a + b) / 2, p.mean(1)
    re, rt = np.linalg.norm(a - b, axis=1) / 2, np.linalg.norm(p - mt[:, None], axis=2).max(1)
    near = cKDTree(me).query_ball_point(mt, rt + re.max())
    t = np.repeat(np.arange(len(tri)), [len(x) for x in near])
    i = np.concatenate([np.asarray(x, int) for x in near]) if len(t) else np.zeros(0, int)
    ok = (tri[t][:, :, None] != e[i][:, None, :]).all((1, 2))
    t, i = t[ok], i[ok]
    o, d = a[i], b[i] - a[i]
    u, v = p[t, 1] - p[t, 0], p[t, 2] - p[t, 0]  # Moller-Trumbore
    h = np.cross(d, v)
    det = (u * h).sum(1)
    det = np.where(np.abs(det) < 1e-15, np.nan, det)
    s = o - p[t, 0]
    x = (s * h).sum(1) / det
    q = np.cross(s, u)
    y, w = (d * q).sum(1) / det, (v * q).sum(1) / det
    return int(((x >= 0) & (y >= 0) & (x + y <= 1) & (w >= 0) & (w <= 1)).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--closed", type=float, default=8.0, help="mm between the closed fingers")
    ap.add_argument("--cell", type=float, default=6.0, help="mm")
    ap.add_argument("--size", type=float, default=0.10, help="m, of the square sheets")
    ap.add_argument("--friction", type=float, nargs="+", default=(0.25, 0.61, 1.0, 0.61))
    ap.add_argument("--substeps", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=fn.ITERATIONS)
    ap.add_argument("--stretch", type=float, default=1.0)
    ap.add_argument("--press", type=float, default=fn.PRESS, help="fold_newton.PRESS")
    ap.add_argument("--near", type=float, default=fn.IGNORE_NEAR, help="fold_newton.IGNORE_NEAR")
    ap.add_argument("--rings", type=int, default=fn.IGNORE_RINGS, help="fold_newton.IGNORE_RINGS")
    ap.add_argument("--points-only", action="store_true", help="only the points of the cloth collide with the fingers, as fold_newton.FACES = False")
    ap.add_argument("--radius", type=float, default=fn.CLOTH_RADIUS, help="cm, fold_newton.CLOTH_RADIUS")
    ap.add_argument("--tip", type=float, default=1000 * (fn.GRASP_HEIGHT - fn.FINGER_REACH), help="mm of the fingertips above the table at the grab")
    ap.add_argument("--inset", type=float, default=None, help="mm from the sheets' edge to the middle of the grab; default: the middle of the sheets")
    ap.add_argument("--csv", type=Path, default=None, help="add one line with the result to this file")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    fn.MU, fn.STRETCH, fn.IGNORE_NEAR, fn.IGNORE_RINGS, fn.PRESS = tuple(a.friction), a.stretch, a.near, a.rings, a.press
    fn.FACES, fn.CLOTH_RADIUS = not a.points_only, a.radius
    fn.au.ROBOT_URDF, _ = gb.make_hand(a.robot)
    solid = gb.solids(a.robot)
    cell = a.cell / 1000
    k = round(a.size / cell)
    g = (np.arange(k + 1) - k / 2) * cell
    x, y = np.meshgrid(0.45 + g, g, indexing="ij")
    n = x.size
    v = np.concatenate([np.c_[x.ravel(), y.ravel(), np.full(n, TT + 0.009 + 0.0021 * j)] for j in range(a.layers)])
    tri = []
    for i, j in itertools.product(range(k), range(k)):
        p = i * (k + 1) + j
        tri += [(p, p + k + 1, p + k + 2), (p, p + k + 2, p + 1)]
    tri = np.concatenate([np.array(tri) + j * n for j in range(a.layers)])

    def add(b, prm):
        b.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(), rot=wp.quat_identity(),
                         pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0), density=0.02, scale=1.0, **{**prm, "edge_ke": fg.BEND_KE})

    sim = fn.FoldSim("bench", a.device, substeps=a.substeps, iterations=a.iterations, add_cloth=add)
    sim.prismatic |= {"bench_x", "bench_y", "bench_z"}
    low = TT + fn.FINGER_REACH + a.tip / 1000
    X = 0.45 if a.inset is None else 0.45 - k * cell / 2 + a.inset / 1000
    at = np.array([X, TT + 0.06, 0.03])  # x, z, opening

    def pose():
        return dict(bench_x=at[0], bench_y=0.0, bench_z=at[1], bench_yaw=0.0, bench_lean=0.0, joint_r7r=at[2], joint_r7l=-at[2])

    print(f"{a.robot} {a.layers} layers, {a.closed:g} mm, {a.cell:g} mm mesh, {a.substeps} x {a.iterations}, stretch x{a.stretch:g}, press x{a.press:g}, ignoring {a.near:g} cm and {a.rings} rings, {'points' if a.points_only else 'faces'} against the fingers, radius {a.radius:g} cm, tips {a.tip:g} mm up, inset {a.inset}: {crossings(v, tri)} at the start", flush=True)
    sim.set_robot_pose(pose())
    edge = np.unique(np.sort(np.r_[tri[:, :2], tri[:, 1:], tri[:, ::2]], 1), axis=0)
    rest = np.linalg.norm(v[edge[:, 0]] - v[edge[:, 1]], axis=1)
    t0, frames, row = time.perf_counter(), 0, {}
    shut = a.closed / 2000
    for name, sec, to in (("down", 0.4, (X, low, 0.03)), ("closed", 0.6, (X, low, shut)), ("lifted", 0.8, (X, low + 0.08, shut)),
                          ("moved", 0.6, (X + 0.06, low + 0.08, shut)), ("laid", 0.6, (X + 0.06, low + 0.02, shut)), ("opened", 0.4, (X + 0.06, low + 0.02, 0.05)),
                          ("left", 0.6, (X + 0.06, low + 0.12, 0.05))):
        p0, m = at.copy(), round(sec * sim.fps)
        worst = 0
        for i in range(1, m + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * i / m)
            at[:] = p0 + f * (np.array(to) - p0)
            sim.set_robot_target(pose())
            sim.step()
            if i % 6 == 0 or i == m:
                now = crossings(sim.state_0.particle_q.numpy() / CM, tri)
                worst = max(worst, now)
        frames += m
        c = sim.state_0.particle_q.numpy() / CM
        up = [int((c[j * n:(j + 1) * n, 2] > TT + 0.05).sum()) for j in range(a.layers)]
        inside = gb.through(solid, c.astype(float), tri, np.array([at[0], 0.0, at[1], 0.0, 0.0, at[2]]))
        long = (np.linalg.norm(c[edge[:, 0]] - c[edge[:, 1]], axis=1) / rest).max()
        row |= {f"{name}_crossings": now, f"{name}_faces_in_fingers": inside, f"{name}_longest_edge": round(float(long), 2),
                f"{name}_up": "/".join(f"{u / n:.2f}" for u in up)}
        print(f"  {name:7s} crossings {now:4d} (most {worst}), faces in the fingers {inside:3d}, longest edge x{long:.2f}, points up per layer {up} of {n}", flush=True)
    print(f"  {(time.perf_counter() - t0) / frames:.2f} s/frame", flush=True)
    if a.csv:
        new = not a.csv.exists()
        row = {k: v for k, v in vars(a).items() if k not in ("csv", "device")} | row | {"s_per_frame": round((time.perf_counter() - t0) / frames, 2)}
        with open(a.csv, "a", newline="") as fh:
            w = csv.DictWriter(fh, row.keys())
            if new:
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    main()
