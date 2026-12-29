"""How far does carrying a trouser leg over drag the crease? A floating hand, a leg-sized strip.

    python sim/laundry_folding/leg_bench.py --path low --short 0.012     # about 7 min on one CPU core

The strip (two layers, 9 cm wide, 5 mm mesh) is a leg with the part of the seat above it. The
hand takes its end, carries it over and lets go `--short` m before the far end (the waistband).
Reported in cm from where the waistband started: where a mark `--crotch` m from the waistband
ends up (unmoved = the crease stayed at or outside the crotch), and where the cuff ends up.

Paths: low and peak as in fold_garment.LEG_PATHS; arc = round, 0.8 of a half circle; tri =
slantwise up to half the length and slantwise down.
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

CM, TT, EDGE, INSET = fn.CM, fn.TABLE_TOP, 0.30, 0.012


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", choices=("low", "peak", "arc", "tri"), default="low")
    ap.add_argument("--length", type=float, default=0.29)
    ap.add_argument("--crotch", type=float, default=0.145)
    ap.add_argument("--short", type=float, default=0.012)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    gb.DEPTH, gb.X_EDGE = a.length, EDGE
    urdf, fingers = gb.make_hand("stock")
    fn.au.ROBOT_URDF = urdf
    v, tri, _, _ = gb.patch(0.09, 0.005)

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(),
                               rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0),
                               density=0.02, scale=1.0, **{**prm, "edge_ke": fg.BEND_KE})

    sim = fn.FoldSim("bench", a.device, add_cloth=add)
    sim.prismatic |= {"bench_x", "bench_y", "bench_z"}
    reach = -min(((vf + g * ax) @ gb.FLIP.T)[:, 2].min() for g in (fg.GRIP_OPEN, fg.GRIP_CLOSED, fg.GRIP_RELEASE)
                 for vf, ax in fingers.values())
    st = dict(p=np.array([EDGE + INSET, 0, TT + reach + 0.06]), g=fg.GRIP_OPEN)

    def pose():
        return dict(bench_x=st["p"][0], bench_y=st["p"][1], bench_z=st["p"][2], bench_yaw=0.0, bench_lean=0.0,
                    joint_r7r=st["g"], joint_r7l=-st["g"])

    def go(seconds, to=None, g=None):
        p0, g0, k = st["p"].copy(), st["g"], round(seconds * sim.fps)
        for i in range(1, k + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * i / k)
            if to is not None:
                st["p"] = p0 + f * (np.asarray(to) - p0)
            if g is not None:
                st["g"] = g0 + f * (g - g0)
            sim.set_robot_target(pose())
            sim.step()

    waist = EDGE + a.length
    grab = np.array([EDGE + INSET, 0, TT + reach + 0.001])
    drop = np.array([waist - a.short, 0, TT + reach + 0.02 + fg.DROP_CLEAR])
    far, mid = drop[0] - grab[0], (grab[0] + drop[0]) / 2

    def at(x, z):
        return np.array([x, 0, grab[2] + z])

    way = {"low": [(at(grab[0], 0.07), 1.0), (at(mid, 0.10), 1.5)],
           "peak": [(at(mid - 0.01, far / 2), 2.0), (at(mid + 0.25 * far, 0.16 * far), 1.2)],
           "arc": [(grab + f * (drop - grab) + [0, 0, 0.4 * far * h], 1.0) for f, h in ((0.146, 0.707), (0.5, 1), (0.854, 0.707))],
           "tri": [(at(mid, far / 2), 2.0)]}[a.path]
    mark = np.abs(v[:, 0] - (waist - a.crotch)) < 0.003

    def crotch():
        return round(float(waist - sim.state_0.particle_q.numpy()[mark, 0].mean() / CM) * 100, 1)

    sim.set_robot_pose(pose())
    go(0.3)
    go(0.7, grab)
    go(0.6, g=fg.GRIP_CLOSED)
    seen = []
    for p, t in [*way, (drop, 1.5)]:
        go(t, p)
        seen.append(crotch())
    go(0.6, g=fg.GRIP_RELEASE)
    go(0.7, st["p"] + [0, 0, 0.08])
    go(0.6)
    cuff = waist - sim.state_0.particle_q.numpy()[np.abs(v[:, 0] - EDGE) < 1e-6, 0].mean() / CM
    print(f"path={a.path}  length={a.length}  short={a.short}  crotch_start={100 * a.crotch:.1f}  crotch_end={crotch()}  "
          f"cuff_end={100 * cuff:.1f}  crotch after each move={seen}")


if __name__ == "__main__":
    main()
