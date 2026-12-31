"""Does friction between two layers of cloth work in FoldSim? Two 12 cm squares lie on each other on the table, and gravity is
slanted, as if the table were tilted. With friction `mu` between layers, the upper one should stay below a slope of mu and slide above it.

    python sim/laundry_folding/layer_friction.py --slope 0.1 0.3 0.7

    slid_cm   how far the upper sheet moved over the lower one; free_cm: how far without any friction
    under_cm  how far the lower one moved over the table

Slides over about 4 cm read too low: the upper sheet then leaves the lower one and rubs on the table.
At the defaults of 48f4faf (one run each): friction 0.5 holds at 0.3 and 0.45, slides only 0.65 cm at 0.7 (about 20 expected) and
8.6 cm at 1.0. So layers hold when they should, but start to slide late.
With FRICTION_EPSILON 1.0 (45a4a99) the same: 0.2 cm at 0.3, 0.34 at 0.45, 1.1 at 0.7 and 12.5 at 1.0.
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fold_newton as fn  # noqa: E402

CM, TT = fn.CM, fn.TABLE_TOP
CHANGE = {}  # arguments of the cloth solver to change
_VBD = fn.SolverVBD


def _solver(model, **kw):
    return _VBD(model, **{**kw, **CHANGE})


def sheet(side, cell, z, at):
    n = round(side / cell)
    v = [(at[0] + i * cell, at[1] + j * cell, z) for i in range(n + 1) for j in range(n + 1)]
    q = lambda i, j: i * (n + 1) + j  # noqa: E731
    t = [f for i, j in itertools.product(range(n), range(n)) for f in ((q(i, j), q(i + 1, j), q(i + 1, j + 1)), (q(i, j), q(i + 1, j + 1), q(i, j + 1)))]
    return v, t


def trial(slope, seconds, device, cell=0.01, gap=0.004, mu=(0.5, 0.8, 0.6)):
    fn.SolverVBD, fn.MU = _solver, mu
    fn.au.ROBOT_URDF = '<robot name="none"><link name="world"/><link name="a"><inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial></link>' \
        '<joint name="bench_x" type="prismatic"><parent link="world"/><child link="a"/><axis xyz="1 0 0"/><limit lower="-10" upper="10" effort="1" velocity="1"/></joint></robot>'
    a, ta = sheet(0.16, cell, TT + 0.009, (0.35, -0.08))
    b, tb = sheet(0.12, cell, TT + 0.009 + gap, (0.37 + cell / 3, -0.06 + cell / 3))

    def add(builder, prm):
        for v, t in ((a, ta), (b, tb)):
            builder.add_cloth_mesh(vertices=[wp.vec3(*(np.array(p) * CM)) for p in v], indices=np.array(t).reshape(-1).tolist(), rot=wp.quat_identity(),
                                   pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0), density=0.02, scale=1.0, **prm)

    sim = fn.FoldSim("bench", device, add_cloth=add)
    sim.prismatic |= {"bench_x"}
    n = len(a)
    for _ in range(round(0.5 * sim.fps)):
        sim.step()
    p0 = sim.state_0.particle_q.numpy().copy()  # on the CPU .numpy() is a view
    g = np.array([slope, 0.0, -1.0], np.float32) / np.hypot(1, slope) * 9.81 * CM
    sim.gravity_earth.assign(np.tile(g, (sim.model.gravity.shape[0], 1)).astype(np.float32))
    for _ in range(round(seconds * sim.fps)):
        sim.step()
    p1 = sim.state_0.particle_q.numpy().copy()  # on the CPU .numpy() is a view
    d = p1 - p0
    low, up = d[:n, 0].mean(), d[n:, 0].mean()
    return dict(slope=slope, slid_cm=round(float(up - low), 2), free_cm=round(0.5 * float(g[0]) * seconds**2, 1), under_cm=round(float(low), 2),
                between_mm=round(10 * float(p1[n:, 2].mean() - p1[:n, 2].mean()), 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slope", type=float, nargs="+", default=[0.1, 0.3, 0.7])
    ap.add_argument("--seconds", type=float, default=0.5)
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="arguments of Newton's SolverVBD to change")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    for s in a.set:
        k, v = s.split("=")
        CHANGE[k] = int(v) if v.isdigit() else float(v)
    for s in a.slope:
        print("  ".join(f"{k}={v}" for k, v in {**trial(s, a.seconds, a.device), **CHANGE}.items()), flush=True)


if __name__ == "__main__":
    main()
