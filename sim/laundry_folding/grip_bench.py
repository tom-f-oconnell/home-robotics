#!/usr/bin/env python3
"""How fast does cloth creep out of fingers that press on it, with a weight hanging from it?

    python sim/laundry_folding/grip_bench.py --epsilon 0.01 1.0

The gripper without the arm closes on `--layers` flat sheets with `--force` N, as the adult routine does (fold_garment.press_on, cloth
faces kept out of the fingers), and the sheets' lower edge gets heavier. By hand the whole stack should hold 2 * 1.0 * N (friction of
the pads times the force on both sides) and the inner layers 2 * 0.25 * N, and not move at all below that.

One run each (2 sheets, 5 N; slip in cm/s at 0.3, 1 and 3 N), 2026-12-31:
    epsilon 0.01 (Newton's default, meant in m/s, but this simulation counts in cm)   0.1 to 0.2    2.2    15
    epsilon 1.0  (the same speed in cm/s)                                             0.03          0.2     3
So at 3 N it still slips, where 10 N should hold. With 10 N of grip: 0.04, 0.1 and 2 cm/s. Four sheets at 1.0, 3 N: 60 with 5 N of
grip, 1 with 10 N."""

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


def trial(a, eps):
    fn.FRICTION_EPSILON = eps
    fn.au.ROBOT_URDF, _ = gb.make_hand(a.robot)
    cell, nx, nz, high = 0.005, 8, 14, TT + 0.2
    x, z = np.meshgrid(0.5 + (np.arange(nx + 1) - nx / 2) * cell, high + 0.015 - np.arange(nz + 1) * cell, indexing="ij")
    n = x.size
    v = np.concatenate([np.c_[x.ravel(), np.full(n, y), z.ravel()] for y in (np.arange(a.layers) - (a.layers - 1) / 2) * 0.0021])
    q = np.array([(i * (nz + 1) + j, (i + 1) * (nz + 1) + j, (i + 1) * (nz + 1) + j + 1, i * (nz + 1) + j + 1) for i in range(nx) for j in range(nz)])
    tri = np.concatenate([np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]] + k * n for k in range(a.layers)])

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(), rot=wp.quat_identity(),
                               pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0), density=0.02, scale=1.0, **{**prm, "edge_ke": fg.BEND_KE})

    sim = fn.FoldSim("bench", a.device, add_cloth=add)
    sim.prismatic |= {"bench_x", "bench_y", "bench_z"}
    mass = sim.model.particle_mass.numpy().copy()
    low = np.arange(len(mass)) % (nz + 1) >= nz - 1
    st = dict(h=high, g=0.012, push=0.0)

    def step(up=0.0):
        st["h"] += up / 100 / sim.fps
        st["g"] = fg.press_on(st["g"], st["push"])
        sim.set_robot_target(pose())
        sim.step()
        st["push"] = sim.squeeze("r")

    def pose():
        return dict(bench_x=0.5, bench_y=0.0, bench_z=st["h"], bench_yaw=0.0, bench_lean=0.0, joint_r7r=st["g"], joint_r7l=-st["g"])

    def gravity(g):
        sim.gravity_earth = wp.full(sim.model.gravity.shape[0], wp.vec3(0.0, 0.0, -g), dtype=wp.vec3, device=sim.model.device)

    def below():
        return st["h"] - sim.state_0.particle_q.numpy()[:, 2] / CM

    gravity(0.0)
    sim.set_robot_pose(pose())
    for _ in range(75):
        step()
    c = sim.state_0.particle_q.numpy() / CM
    held = (np.abs(c[:, 0] - 0.5) < 0.008) & (np.abs(c[:, 2] - st["h"]) < 0.012)
    print(f"epsilon {eps:g}, {a.layers} layers, {a.force:g} N, rising {a.rise:g} cm/s, {int(held.sum())} points between the pads", flush=True)
    gravity(981.0)
    for newtons in a.weights:
        m = mass.copy()
        m[low] += newtons * 1e5 / 981 / low.sum()
        sim.model.particle_mass.assign(m)
        sim.model.particle_inv_mass.assign(1 / m)
        for _ in range(10):
            step(a.rise)
        b0 = below()
        push = []
        for _ in range(10):
            step(a.rise)
            push.append(st["push"])
        slip = (below() - b0) * 100 * sim.fps / 10
        by = [round(float(np.median(slip[held & (np.arange(len(m)) // n == k)])), 2) for k in range(a.layers)]
        print(f"  {newtons:g} N hanging: slips {by} cm/s, layer by layer; pressed with {np.mean(push):.1f} N, gap {st['g'] * 2000:.1f} mm", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--force", type=float, default=5.0)
    ap.add_argument("--rise", type=float, default=0.0, help="cm/s, the hand's speed upward")
    ap.add_argument("--weights", type=float, nargs="+", default=(0.3, 1.0, 3.0), help="N")
    ap.add_argument("--epsilon", type=float, nargs="+", default=(fn.FRICTION_EPSILON,), help="fold_newton.FRICTION_EPSILON")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    fn.MU, fn.FACES, fn.CLOTH_RADIUS, fn.SHAPE_PRESS = (0.25, 0.61, 1.0, 0.61), True, 0.1, 4.0
    fg.GRIP_FORCE, fg.GRIP_CLOSED = a.force, 0.00125
    for eps in a.epsilon:
        trial(a, eps)


if __name__ == "__main__":
    main()
