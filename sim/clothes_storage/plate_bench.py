"""Newton cloth: ways to leave an edge of a finished fold sticking out over the table's front, ready for a
gripper, without pulling the fold along the table. The garment is the one from carry_bench.py: folded into
quarters, four layers. The support under it moves along a given path (the cloth can't push it); no robot.

    python sim/clothes_storage/plate_bench.py --over 0.04 --leaf 0.26 --tilt 0       a table leaf swings down
    python sim/clothes_storage/plate_bench.py --over 0.04 --press 0.03 --tilt 0      a slippery plate is drawn out while
                                                                                     fingertips press the far edge down
    python sim/clothes_storage/plate_bench.py --over 0.04 --stop 0.12 --tilt 0       ... while a bar holds the near edge back
    python sim/clothes_storage/plate_bench.py --over 0.04 --tilt 5                   ... tilted, nothing holds the garment
    python sim/clothes_storage/plate_bench.py --tilt 9                               carried on the plate and slid off

  cover         area it covers at the end, seen from above, as a share of before (the hanging edge counts less)
  spread_cm     how far its points lie from a flat garment's, after the best shift and turn
  off_cm        how far its middle moved along the pull
  sticks_out_cm, sag_cm   how far each layer reaches in front of the table, and how far the lowest point hangs down
  on_plate      vertices still on the plate at the end
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "laundry_folding")]
import carry_bench as cb  # noqa: E402
import fold_newton as fn  # noqa: E402

CM, TT = fn.CM, fn.TABLE_TOP
THICK = 0.006  # m, the plate; a real one could be thinner
PRESSED = 0.006  # m between the pressing fingertips and the table


def plate_urdf(length, width, stop=None, press=0.0, press_x=0.0):
    """stop: (x, y width, z of its underside) of a bar that stays put while the plate slides out below it. The plate on x, y, z and tilt joints. Its origin is the middle of its far edge, on its top."""
    axes = [("bench_x", "prismatic", "1 0 0"), ("bench_y", "prismatic", "0 1 0"), ("bench_z", "prismatic", "0 0 1"), ("bench_lean", "revolute", "0 1 0")]
    inertial = '<inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial>'
    bar = f'<collision><origin xyz="{stop[0] - 0.01} 0 {stop[2] + 0.02}"/><geometry><box size="0.02 {stop[1]} 0.04"/></geometry></collision>' if stop else ""
    out, at = [f'<link name="bench">{inertial}{bar}</link>'], "bench"
    for i, (name, kind, axis) in enumerate(axes):
        box = f'<collision><origin xyz="{-length / 2} 0 {-THICK / 2}"/><geometry><box size="{length} {width} {THICK}"/></geometry></collision>' if i == 3 else ""
        link = "link_t7r" if i == 3 else f"{name}_l"  # the plate, named like a finger for fold_newton.FACES
        out.append(f'<link name="{link}">{inertial}{box}</link><joint name="{name}" type="{kind}"><parent link="{at}"/><child link="{link}"/>'
                   f'<axis xyz="{axis}"/><limit lower="-10" upper="10" effort="100" velocity="10"/></joint>')
        at = link
    if press:  # closed fingertips of the other hand, 2 cm deep, named like a finger for fold_newton.FACES; origin at the middle of their underside
        out.append(f'<link name="link_p7r">{inertial}<collision><origin xyz="0 0 0.02"/><geometry><box size="0.02 {press} 0.04"/></geometry></collision></link>'
                   f'<joint name="bench_press" type="prismatic"><parent link="bench"/><child link="link_p7r"/><origin xyz="{press_x} 0 0"/><axis xyz="0 0 1"/><limit lower="-10" upper="10" effort="100" velocity="10"/></joint>')
    f = Path(tempfile.mkdtemp(prefix="plate_")) / "plate.urdf"
    f.write_text(f'<robot name="plate">{"".join(out)}</robot>')
    return f


def bench(width, length, cell, tilt, pull, speed, mu, device, out, carry=True, over=None, stop=0.0, press=0.0, leaf=0.0):
    t0 = time.perf_counter()
    fn.MU = mu
    L, W = leaf or length + 0.04, width + 0.03
    fn.au.ROBOT_URDF = plate_urdf(L, W, (fn.TABLE["x"][0] - over, stop, TT + 0.004 + THICK) if stop else None,
                                  press, fn.TABLE["x"][0] - (over or 0) + length - 0.015)
    v, tri, layer, depth = cb.folded(width, length, cell, 0.0, "spine")
    at = np.array([fn.TABLE["x"][0] + 0.02 + L, 0.0, TT + 0.12])  # the plate's far edge
    v = v - [v[:, 0].max() - (at[0] - 0.01), 0, TT - at[2]]

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(),
                               rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0),
                               density=0.02, scale=1.0, **{**prm, "edge_ke": cb.gb.fg.BEND_KE})

    sim = fn.FoldSim("bench", device, add_cloth=add)
    sim.prismatic |= {"bench_x", "bench_y", "bench_z", "bench_press"}
    st, frames, path = dict(p=at.copy(), a=0.0, h=TT + 0.06), [], []

    def cloth():
        return sim.state_0.particle_q.numpy() / CM

    def pose():
        return (dict(bench_press=st["h"]) if press else {}) | dict(bench_x=st["p"][0], bench_y=st["p"][1], bench_z=st["p"][2], bench_lean=st["a"])

    def go(d=(0, 0, 0), seconds=1.0, tilt_to=None, press_to=None):
        k = max(1, round(seconds / speed * sim.fps))
        p0, a0, h0 = st["p"].copy(), st["a"], st["h"]
        for i in range(1, k + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * i / k)
            st["p"] = p0 + f * np.asarray(d, float)
            if tilt_to is not None:
                st["a"] = a0 + f * (tilt_to - a0)
            if press_to is not None:
                st["h"] = h0 + f * (press_to - h0)
            sim.set_robot_target(pose())
            sim.step()
            frames.append(cloth())
            path.append([*st["p"], st["a"]])

    def on_plate(c):
        """Points in the plate's frame: x back from its far edge, y, z above it."""
        ca, sa = np.cos(st["a"]), np.sin(st["a"])
        r = c - st["p"]
        return np.stack([r[:, 0] * ca - r[:, 2] * sa, r[:, 1], r[:, 0] * sa + r[:, 2] * ca], 1)

    a = np.radians(tilt)
    down = TT + 0.002 + THICK * np.cos(a)  # height of the far edge when it rests on the table
    if over is not None:  # folded on the plate, which lies on the table; to end over the table's front edge
        far = fn.TABLE["x"][0] - over + length  # where the garment's far edge is to lie
        shift = np.array([far + (0.0 if press or leaf else 0.05) + 0.01, 0, TT + 0.002 + THICK]) - at
        st["p"] = st["p"] + shift - [0.04 if press else 0.0, 0, 0]
        q = sim.state_0.particle_q.numpy()
        for state in (sim.state_0, sim.state_1):
            state.particle_q.assign(np.float32(q + shift * CM))
    if leaf:  # hinged to the table's front edge, level with its top
        st["p"] = np.array([fn.TABLE["x"][0] - 0.002, 0, TT])
        q = sim.state_0.particle_q.numpy() - np.array([0, 0, 0.002 + THICK]) * CM
        for state in (sim.state_0, sim.state_1):
            state.particle_q.assign(np.float32(q))
    sim.set_robot_pose(pose())
    go(seconds=0.5)
    start = cloth()
    rel0 = on_plate(start).mean(0)
    if leaf:
        pass
    elif press:  # the plate already sticks out over the table's front, and the garment's far 3 cm lie on the table
        go(seconds=0.6, press_to=TT + PRESSED)
    elif over is not None:
        go([-0.05, 0, 0], 1.0)  # the garment rides along
    elif carry:  # as quickly as carry_bench.py
        go([0, 0.15, 0], 1.0)
        go([0, -0.15, 0], 1.0)
        go(seconds=0.3)
    slid = float(np.linalg.norm((on_plate(cloth()).mean(0) - rel0)[:2]))
    if over is None and not leaf:  # let down level, or the garment slides off in the air
        go([0, 0, down - st["p"][2]], 1.2)
    before = cloth()
    # drawn out from under it at 15 cm/s, the near end rising meanwhile
    if not press and not leaf:
        go([-0.03, 0, down - st["p"][2]], 0.6, tilt_to=a)
    if leaf:
        go(seconds=1.5, tilt_to=-np.pi / 2)
    elif press:
        go([-pull, 0, 0], pull / 0.15)
        go(seconds=0.4, press_to=TT + 0.08)
    elif stop:  # until its far edge is just clear of the table, then straight down: drawn out any further, it would
        # take the overhanging edge along, which has sagged below the bar by then
        clear = st["p"][0] - (fn.TABLE["x"][0] - 0.004)
        go([-clear, 0, 0], clear / 0.15)
        go([0, 0, -0.10], 0.5)
    else:
        go([-pull, 0, 0], pull / 0.15)
    if not leaf:
        go([-0.02, 0, 0.05], 0.4)
    go(seconds=0.6)
    c = cloth()
    d = np.linalg.norm((cb.rigid_fit(c, start) - c)[:, :2], axis=1) * 100
    rel = on_plate(c)
    r = dict(size_cm=f"{100 * width:.0f}x{100 * length:.0f}", cloth=mu[0], table=mu[1], plate=mu[2], tilt=tilt, speed=speed, cell_mm=1000 * cell,
             slid_cm=round(100 * slid, 1), cover=round(fn.footprint_area(c, tri) / fn.footprint_area(start, tri), 2),
             spread_cm=round(float(d.mean()), 1), spread_max=round(float(np.percentile(d, 95)), 1),
             off_cm=round(100 * float(before[:, 0].mean() - c[:, 0].mean()), 1), off_side_cm=round(100 * float(c[:, 1].mean() - before[:, 1].mean()), 1),
             height_cm=round(100 * float(c[:, 2].max() - TT), 1),
             on_plate=int(((rel[:, 0] < 0) & (rel[:, 0] > -L) & (abs(rel[:, 1]) < W / 2) & (rel[:, 2] > 0) & (rel[:, 2] < 0.03)).sum()),
             on_table=bool(c[:, 2].min() > TT - 0.02), wall_s=round(time.perf_counter() - t0))
    if over is not None:
        out_by = [100 * (fn.TABLE["x"][0] - float(c[layer == k][:, 0].min())) for k in range(4)]
        r |= dict(stop_cm=100 * stop, press_cm=100 * press, leaf_cm=100 * leaf, sticks_out_cm="/".join(f"{x:.1f}" for x in out_by), sag_cm=round(100 * (TT - float(c[:, 2].min())), 1))
        r["on_table"] = bool(c[:, 2].min() > TT - 0.06)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if over is None else f"_o{100 * over:g}_s{100 * stop:g}_p{100 * press:g}_l{100 * leaf:g}"
    np.savez_compressed(out / f"plate_{r['size_cm']}_{mu[0]}_{mu[1]}_{mu[2]}_t{tilt:g}{tag}.npz", cloth=np.array(frames[::6], np.float16), plate=np.array(path[::6]),
                        tris=tri, layer=layer, size=[L, W], result=json.dumps(r))
    f = out / ("plate.csv" if over is None else "plate_over.csv")
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, r.keys())
        if new:
            w.writeheader()
        w.writerow(r)
    print("  ".join(f"{k}={x}" for k, x in r.items()), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def num(s):
        return [float(x) for x in s.split(",")]

    ap.add_argument("--friction", type=num, nargs="+", default=[[0.25, 0.61, 0.2]], help="cloth on cloth, on the table, on the plate; several sets, with spaces between")
    ap.add_argument("--tilt", type=num, default=[30.0], help="deg, while drawing the plate out")
    ap.add_argument("--width", type=float, default=0.20)
    ap.add_argument("--length", type=float, default=0.22)
    ap.add_argument("--cell", type=float, default=0.01)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--no-carry", action="store_true", help="only lay it down")
    ap.add_argument("--over", type=float, default=None, help="m: instead of carrying it, leave it sticking out this far over the table's front edge")
    ap.add_argument("--stop", type=float, default=0.0, help="m, with --over: width of a bar that holds the garment back while the plate leaves")
    ap.add_argument("--press", type=float, default=0.0, help="m, with --over: width of the fingertips that press the garment's far edge onto the table while the plate leaves")
    ap.add_argument("--leaf", type=float, default=0.0, help="m, with --over: instead of a plate, a table leaf this deep that swings down")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("runs/plate"))
    a = ap.parse_args()
    for mu, tilt in itertools.product(a.friction, a.tilt):
        bench(a.width, a.length, a.cell, tilt, a.length + 0.06, a.speed, tuple(mu), a.device, a.out, not a.no_carry, a.over, a.stop, a.press, a.leaf)


if __name__ == "__main__":
    main()
