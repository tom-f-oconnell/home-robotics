"""How hard can a stack of cloth be pulled before it slips out of the closed fingers?

    python sim/laundry_folding/pull_bench.py --robot tall_onepost --layers 4 --closed 8

The gripper of one robot, without the arm, closes on `--layers` flat sheets hanging between its pads, 6 cm
wide. Then the sheets are pulled straight down out of the fingers, 0.4 s each at the forces in PULLS (by
making gravity stronger; their real weight is a few grams). Printed: how far the middle of each layer's
part between the pads has slipped. Slipping more than SLIP counts as lost.

The same by hand, for fingers pressing with N each: the outer layers are held by the pads, the inner
ones only by their neighbours, so the block of inner layers comes out at 2 * mu_cloth * N and the whole stack at
2 * mu_pad * N. With N = 40 N (an estimate, robot/aharobot/README.md) and mu_cloth = 0.25: 20 N.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fold_garment as fg  # noqa: E402
import fold_newton as fn  # noqa: E402
import grasp_bench as gb  # noqa: E402

CM, TT = fn.CM, fn.TABLE_TOP
PULLS = (0.1, 0.3, 1.0, 3.0, 10.0, 20.0)  # N, on the whole stack
SLIP = 0.005  # m
WIDE, TALL = 0.06, 0.09


def pleat(a, cell):
    nx, ny = round(0.12 / cell), round(0.12 / cell)
    x, y = np.meshgrid(0.5 + (np.arange(nx + 1) - nx / 2) * cell, (np.arange(ny + 1) - ny / 2) * cell, indexing="ij")
    n = x.size
    v = np.concatenate([np.c_[x.ravel(), y.ravel(), np.full(n, TT + 0.009 + 0.0021 * k)] for k in range(a.layers)])
    q = np.array([(i * (ny + 1) + j, (i + 1) * (ny + 1) + j, (i + 1) * (ny + 1) + j + 1, i * (ny + 1) + j + 1) for i in range(nx) for j in range(ny)])
    tri = np.concatenate([np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]] + k * n for k in range(a.layers)])

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(), rot=wp.quat_identity(),
                               pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0), density=0.02, scale=1.0, **{**prm, "edge_ke": fg.BEND_KE})

    sim = fn.FoldSim("bench", a.device, add_cloth=add)
    sim.prismatic |= {"bench_x", "bench_y", "bench_z"}
    m = sim.model.particle_mass.numpy()
    low, z, g = TT + fn.GRASP_HEIGHT, TT + 0.10, 0.03

    def go(k, z1, g1):
        nonlocal z, g
        z0, g0 = z, g
        for i in range(1, k + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * i / k)
            z, g = z0 + f * (z1 - z0), g0 + f * (g1 - g0)
            sim.set_robot_target(pose())
            sim.step()

    def pose():
        return dict(bench_x=0.5, bench_y=0.0, bench_z=z, bench_yaw=0.0, bench_lean=0.0, joint_r7r=g, joint_r7l=-g)

    sim.set_robot_pose(pose())
    go(30, low, g)
    go(36, low, a.closed / 2000)
    c = sim.state_0.particle_q.numpy() / CM
    ids = np.flatnonzero((np.abs(c[:, 0] - 0.5) < 0.010) & (np.abs(c[:, 1]) < a.closed / 2000 + 0.002) & (c[:, 2] < z + 0.02))
    sim.hold("r", ids, a.closed / 2000)
    sim.hold_limit = np.inf  # measure only
    print(f"{a.robot} {a.layers} layers on the table, {a.closed:g} mm: {len(ids)} points held; just closed, measured {sim.pull('r'):.2f} N", flush=True)
    go(60, TT + 0.25, g)
    print(f"  hardest while lifting {sim.pulled['r']:.2f} N", flush=True)
    outside = m.copy()
    near = fn.scipy.sparse.csgraph.dijkstra(sim.net, directed=False, indices=ids, min_only=True, limit=fn.PULL_RING * CM)
    outside[np.isfinite(near)] = 0
    for times in (1, 20):
        sim.gravity_earth = wp.full(sim.model.gravity.shape[0], wp.vec3(0.0, 0.0, -981.0 * times), dtype=wp.vec3, device=sim.model.device)
        got = []
        for k in range(30):
            go(1, z, g)
            got.append(sim.pull("r"))
        up = (sim.state_0.particle_q.numpy()[:, 2] / CM > TT + 0.02).all()
        print(f"  hanging at {times} g: measured {np.mean(got[-10:]):.2f} N ({min(got[-10:]):.2f} to {max(got[-10:]):.2f}), weight beyond the line "
              f"{outside.sum() * 981 * times * 1e-5:.2f} N, all {m.sum() * 981 * times * 1e-5:.2f} N{'' if up else '  (part still on the table)'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--closed", type=float, default=8.0, help="mm between the closed fingers")
    ap.add_argument("--cell", type=float, default=5.0, help="mm")
    ap.add_argument("--friction", type=float, nargs="+", default=(0.25, 0.61, 1.0, 0.61))
    ap.add_argument("--firm", action="store_true")
    ap.add_argument("--stiff", type=float, default=1.0, help="times the cloth's usual stretch stiffness")
    ap.add_argument("--pleat", action="store_true", help="grab the stack lying on the table from above, as in a fold, and lift it "
                    "clear: the pull is then the weight of a crumpled bundle, a check on fold_newton.pull(). Use with --firm")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--press", type=float, default=fn.PRESS, help="fold_newton.PRESS")
    ap.add_argument("--near", type=float, default=fn.IGNORE_NEAR, help="fold_newton.IGNORE_NEAR")
    ap.add_argument("--rings", type=int, default=fn.IGNORE_RINGS)
    ap.add_argument("--substeps", type=int, default=10)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    fn.MU, fn.IGNORE_NEAR, fn.IGNORE_RINGS, fn.PRESS = tuple(a.friction), a.near, a.rings, a.press
    fn.au.ROBOT_URDF, _ = gb.make_hand(a.robot)
    nx, nz, cell = round(WIDE / a.cell * 1000), round(TALL / a.cell * 1000), a.cell / 1000
    if a.pleat:
        return pleat(a, cell)
    hand = np.array([0.5, 0.0, TT + 0.3])
    top = hand[2] + 0.015
    x, z = np.meshgrid(hand[0] + (np.arange(nx + 1) - nx / 2) * cell, top - np.arange(nz + 1) * cell, indexing="ij")
    n = x.size
    v = np.concatenate([np.c_[x.ravel(), np.full(n, y), z.ravel()] for y in (np.arange(a.layers) - (a.layers - 1) / 2) * 0.0021])
    q = np.array([(i * (nz + 1) + j, (i + 1) * (nz + 1) + j, (i + 1) * (nz + 1) + j + 1, i * (nz + 1) + j + 1) for i in range(nx) for j in range(nz)])
    tri = np.concatenate([np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]] + k * n for k in range(a.layers)])

    def add(builder, prm):
        prm = {**prm, "edge_ke": fg.BEND_KE, "tri_ke": prm["tri_ke"] * a.stiff, "tri_ka": prm["tri_ka"] * a.stiff}
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(), rot=wp.quat_identity(),
                               pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0), density=0.02, scale=1.0, **prm)

    sim = fn.FoldSim("bench", a.device, substeps=a.substeps, add_cloth=add, **({"iterations": a.iterations} if a.iterations else {}))
    sim.prismatic |= {"bench_x", "bench_y", "bench_z"}
    grams = float(sim.model.particle_mass.numpy().sum())  # lengths are in cm and the cloth's density in g/cm2

    def pull(newtons):
        g = newtons * 1e5 / grams  # dyn / g = cm/s2
        sim.gravity_earth = wp.full(sim.model.gravity.shape[0], wp.vec3(0.0, 0.0, -g), dtype=wp.vec3, device=sim.model.device)

    def pose(g):
        return dict(bench_x=hand[0], bench_y=0.0, bench_z=hand[2], bench_yaw=0.0, bench_lean=0.0, joint_r7r=g, joint_r7l=-g)

    def cloth():
        return sim.state_0.particle_q.numpy() / CM

    pull(0.0)
    sim.set_robot_pose(pose(0.02))
    for i in range(30):
        sim.set_robot_target(pose(0.02 + (i + 1) / 30 * (a.closed / 2000 - 0.02)))
        sim.step()
    c = cloth()
    inside = (np.abs(c[:, 0] - hand[0]) < 0.008) & (np.abs(c[:, 2] - hand[2]) < 0.012)
    layer = np.arange(len(c)) // n
    if a.firm:
        sim.hold("r", np.flatnonzero(inside), a.closed / 2000)
    z0 = c[:, 2]
    y = [round(1000 * float(c[inside & (layer == k), 1].mean()), 1) for k in range(a.layers)]
    print(f"{a.robot} {a.layers} layers, {a.closed:g} mm, friction {a.friction}, stiff x{a.stiff:g}, iterations {a.iterations or fn.ITERATIONS}, substeps {a.substeps}, ignoring {a.near:g} cm, press x{a.press:g}{', firm' if a.firm else ''}: "
          f"{int(inside.sum())} points between the pads, {grams:.1f} g, layers at y {y} mm", flush=True)
    held = 0.0
    for p in PULLS:
        pull(p)
        for _ in range(24):
            sim.set_robot_target(pose(a.closed / 2000))
            sim.step()
        s = z0 - cloth()[:, 2]
        slip = [float(np.median(s[inside & (layer == k)])) for k in range(a.layers)]
        print(f"  pulled with {p:5.1f} N: slipped mm, layer by layer {[round(1000 * x, 1) for x in slip]}"
              + (f"; measured pull {sim.pull('r'):.2f} N" if "r" in sim.holds else ""), flush=True)
        if max(slip) > SLIP:
            break
        held = p
    print(f"  holds {held:g} N")


if __name__ == "__main__":
    main()
