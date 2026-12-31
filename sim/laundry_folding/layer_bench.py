"""Do layers of cloth stay apart when a hand grabs a stack, carries it and lets go?

    python sim/laundry_folding/layer_bench.py --robot tall_onepost --substeps 10 --iterations 20

One gripper without its arm grabs `--layers` loose sheets lying on the table, from above as in a fold, lifts them 8 cm, moves
them 6 cm and lets go. Counted: cloth edges that pass through other cloth. Real cloth has none. A tangle of them pins the
garment, as in the long trousers' runs of 2026-12-30.
"""

import argparse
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
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    fn.MU, fn.STRETCH, fn.IGNORE_NEAR, fn.IGNORE_RINGS, fn.PRESS = tuple(a.friction), a.stretch, a.near, a.rings, a.press
    fn.au.ROBOT_URDF, _ = gb.make_hand(a.robot)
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
    low = TT + fn.GRASP_HEIGHT
    at = np.array([0.45, TT + 0.06, 0.03])  # x, z, opening

    def pose():
        return dict(bench_x=at[0], bench_y=0.0, bench_z=at[1], bench_yaw=0.0, bench_lean=0.0, joint_r7r=at[2], joint_r7l=-at[2])

    print(f"{a.robot} {a.layers} layers, {a.closed:g} mm, {a.cell:g} mm mesh, {a.substeps} x {a.iterations}, stretch x{a.stretch:g}, press x{a.press:g}, ignoring {a.near:g} cm and {a.rings} rings: {crossings(v, tri)} at the start", flush=True)
    sim.set_robot_pose(pose())
    t0, frames = time.perf_counter(), 0
    shut = a.closed / 2000
    for name, sec, to in (("down", 0.4, (0.45, low, 0.03)), ("closed", 0.6, (0.45, low, shut)), ("lifted", 0.8, (0.45, low + 0.08, shut)),
                          ("moved", 0.6, (0.51, low + 0.08, shut)), ("laid", 0.6, (0.51, low + 0.02, shut)), ("opened", 0.4, (0.51, low + 0.02, 0.05)),
                          ("left", 0.6, (0.51, low + 0.12, 0.05))):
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
        print(f"  {name:7s} edges through other cloth {now} (most {worst})" + (f", points up per layer {up} of {n}" if name in ("lifted", "moved") else ""), flush=True)
    print(f"  {(time.perf_counter() - t0) / frames:.2f} s/frame", flush=True)


if __name__ == "__main__":
    main()
