"""Does the simulated cloth stretch as cotton does? Run this before long cloth runs, after any change to the solver or the cloth.

    python sim/laundry_folding/drag_bench.py                                   # adult_fold.py's settings: passes
    python sim/laundry_folding/drag_bench.py --stretch 1 --substeps 10         # those until 2027-01-01: 6 cm longer, fails

A strip 70 cm long and 4 cm wide lies on the table. Its near end is moved 10 cm over the table in 0.8 s and held for 0.7 s, and the
far end should simply come along. Printed: by how much the strip got longer, and what friction alone would stretch it by hand.
Cotton is at 250 to 10,400 N/m (Penava et al. 2014: 0.8 to 32.6 MPa at 0.32 mm), so about 1 mm longer at most. --stretch 10 is 270 N/m.
Takes about 4 minutes on one CPU core.
"""

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fold_newton as fn  # noqa: E402

CM, TT = fn.CM, fn.TABLE_TOP
LONG, WIDE, PULL = 0.70, 0.04, 0.10  # m
DENSITY = 0.02  # g/cm2
LIMIT = 0.8  # cm longer at most, on the way or at the end. Chosen: about 1% of the strip
# a robot of one part that touches nothing, since FoldSim wants one
NO_ROBOT = ('<robot name="none"><link name="world"/><link name="a"><inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/>'
            '</inertial></link><joint name="bench_x" type="prismatic"><parent link="world"/><child link="a"/><axis xyz="1 0 0"/><limit lower="-10" upper="10" effort="1" velocity="1"/>'
            '</joint></robot>')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stretch", type=float, default=10.0)
    ap.add_argument("--substeps", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=fn.ITERATIONS)
    ap.add_argument("--cell", type=float, default=5.0, help="mm, mesh spacing; the garments' is about 5. A coarse mesh hides the fault")
    ap.add_argument("--friction", type=float, default=0.61, help="cloth on table")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    fn.STRETCH, fn.MU = a.stretch, (0.25, a.friction, 1.0)
    fn.TABLE.update(x=(0.1, 1.6))
    fn.au.ROBOT_URDF = NO_ROBOT
    cell = a.cell / 1000
    nx, ny = round(LONG / cell), max(4, round(WIDE / cell))
    v = [(0.5 + i * cell, j * cell, TT + 0.007) for i in range(nx + 1) for j in range(ny + 1)]
    at = lambda i, j: i * (ny + 1) + j  # noqa: E731
    tri = [t for i, j in itertools.product(range(nx), range(ny)) for t in ((at(i, j), at(i + 1, j), at(i + 1, j + 1)), (at(i, j), at(i + 1, j + 1), at(i, j + 1)))]

    def add(b, prm):
        b.add_cloth_mesh(vertices=[wp.vec3(*(np.array(p) * CM)) for p in v], indices=np.array(tri).reshape(-1).tolist(), rot=wp.quat_identity(),
                         pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0), density=DENSITY, scale=1.0, **prm)

    sim = fn.FoldSim("bench", a.device, substeps=a.substeps, iterations=a.iterations, add_cloth=add)
    sim.prismatic |= {"bench_x"}
    near, far = np.arange(ny + 1), -ny - 1
    for _ in range(20):
        sim.step()
    m = sim.model.particle_inv_mass.numpy().copy()
    m[near] = 0  # the near end goes where it's put
    sim.model.particle_inv_mass.assign(m)
    p0 = sim.state_0.particle_q.numpy().copy()
    long0 = float(p0[far:, 0].mean() - p0[near, 0].mean())
    longer, t0, n = [], time.perf_counter(), round(1.5 * sim.fps)
    for f in range(n):
        dx = -PULL * CM * (0.5 - 0.5 * np.cos(np.pi * min(1.0, (f + 1) / (0.8 * sim.fps))))
        for st in (sim.state_0, sim.state_1):
            p, w = st.particle_q.numpy().copy(), st.particle_qd.numpy().copy()
            p[near], w[near] = p0[near] + [dx, 0, 0], 0
            st.particle_q.assign(p)
            st.particle_qd.assign(w)
        sim.step()
        p = sim.state_0.particle_q.numpy()
        longer.append(float(p[far:, 0].mean() - p[near, 0].mean()) - long0)
    came = float((p0 - sim.state_0.particle_q.numpy())[far:, 0].mean())
    by_hand = a.friction * DENSITY * 981 * (LONG * CM) ** 2 / 2 / (2.7e4 * a.stretch)
    ok = max(np.abs(longer)) <= LIMIT
    print(f"{'ok' if ok else 'NO'}: stretch x{a.stretch:g}, {a.substeps} substeps of {a.iterations} iterations, {a.cell:g} mm mesh: longer by {max(longer):.2f} cm at most (limit {LIMIT}), "
          f"{longer[-1]:.2f} at the end, by hand {by_hand:.2f}. The far end came {came:.1f} of {PULL * CM:.0f} cm. {(time.perf_counter() - t0) / n:.2f} s/frame", flush=True)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
