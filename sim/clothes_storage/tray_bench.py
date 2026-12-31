"""Newton cloth: a garment is folded on top of a thin tray that lies on the table, and the robot carries the tray, not
the garment. In the drawer the other hand's fingertips press the garment's far edge down, and the tray is drawn out from
under it: level until its near end reaches the drawer's front, then tilted up over it. Does the fold arrive neat?
Nothing has to grip the fold, and it may land a few cm off on the tray. No robot; the tray and fingertips follow a path.

    python sim/clothes_storage/tray_bench.py pile --friction 0.5,0.4,0.4
    python sim/clothes_storage/tray_bench.py RECORDING.npz [...] --edge near --device cuda:0

A recording is one of sim/laundry_folding/fold_garment.py; its last cloth frame is used. --edge is the side of the fold, as
the folding robot saw it, that is nearest to the hand carrying the tray. The drawer is the bare table with an imaginary
back wall 1 cm behind the garment and an imaginary front 40 cm before that, 15 cm high.

  carry_cm   how far the garment shifted on the tray while carried (the middle of the cloth)
  spread_cm, spread_max   how far its points lie from where they'd be if it had stayed as folded, after the best shift and turn
             (mean, 95th percentile)
  cover      area it covers at the end, seen from above, as a share of before
  off_cm     how far its middle ended from where the tray had it when it was let down; + = dragged towards the robot
  height_cm  highest point at the end (as folded: height0_cm)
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

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "laundry_folding")]
import carry_bench as cb  # noqa: E402
import fold_newton as fn  # noqa: E402
import plate_bench as pb  # noqa: E402

CM, TT = fn.CM, fn.TABLE_TOP
TURN = {"near": 0.0, "right": -np.pi / 2, "left": np.pi / 2}  # brings that side to face -x
DRAWER, WALL = 0.40, 0.17  # m, depth inside, and height to clear at the front


def bench(rec, edge, beyond, press, mu, device, out, sway=True, slope=False, sweep=False, pile=(0.20, 0.22), hold=False, squeeze=0.7, inside=0.03):
    """beyond: m of the fold past the tray's far edge."""
    t0 = time.perf_counter()
    if rec == "pile":
        v, tri, _, _ = cb.folded(*pile, 0.01, 0.0, "spine")
        top = TT
    else:
        with np.load(rec, allow_pickle=False) as z:
            v, tri, top = z["cloth"][-1].astype(float), z["tris"].reshape(-1, 3), float(z["table_top"])
    a = TURN[edge]
    v = v @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    v[:, 1] -= 0.5 * (v[:, 1].min() + v[:, 1].max())
    length, width = np.ptp(v[:, 0]), np.ptp(v[:, 1])
    L = length - beyond + 0.01  # the tray reaches 1 cm past the near edge
    far = fn.TABLE["x"][1] - 0.07  # where the garment's far edge is, with room for the sweep before the table ends
    v[:, 0] += far - v[:, 0].max()
    lift = 0.002 + pb.THICK
    v[:, 2] += TT - top + lift + 0.001
    mid = np.abs(v[:, 1]) < press / 2 + 0.02
    grip_x = float(v[mid, 0].max()) - (beyond + inside if hold else 0.015)  # where the fingertips come down: near the garment's far edge
    fn.MU = mu[:3]
    fn.au.ROBOT_URDF = pb.plate_urdf(L, width + 0.02, None, press, grip_x)

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(),
                               rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0),
                               density=0.02, scale=1.0, **{**prm, "edge_ke": cb.gb.fg.BEND_KE})

    sim = fn.FoldSim("bench", device, add_cloth=add)
    if len(mu) > 3:  # fingertips with another friction than the tray's
        k = [i for i, b in enumerate(sim.model.shape_body.numpy()) if b >= 0 and sim.model.body_label[b].split("/")[-1] == "link_p7r"]
        m = sim.model.shape_material_mu.numpy().copy()
        m[k] = mu[3] ** 2 / mu[0]
        sim.model.shape_material_mu.assign(m)
    sim.prismatic |= {"bench_x", "bench_y", "bench_z", "bench_press"}
    st = dict(p=np.array([far - beyond, 0.0, TT + lift]), a=0.0, h=TT + 0.25, hold=None)
    frames, path = [], []

    def cloth():
        return sim.state_0.particle_q.numpy() / CM

    def pose():
        return dict(bench_x=st["p"][0], bench_y=st["p"][1], bench_z=st["p"][2], bench_lean=st["a"], bench_press=st["h"])

    def held_at():
        """Height of the fingertips (1 cm either way along the slope) that holds the garment on the tray, or on the floor once the tray is gone."""
        x, t = st["p"][0] - grip_x, np.tan(st["a"])
        return st["hold"] + (st["p"][2] + (x + 0.01) * t if x > -0.01 else TT)

    def go(d=(0, 0, 0), seconds=1.0, tilt=None, press_to=None):
        k = max(1, round(seconds * sim.fps))
        p0, a0, h0 = st["p"].copy(), st["a"], st["h"]
        for i in range(1, k + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * i / k)
            st["p"] = p0 + f * np.asarray(d, float)
            if tilt is not None:
                st["a"] = a0 + f * (tilt - a0)
            if press_to is not None:
                st["h"] = h0 + f * (press_to - h0)
            elif st["hold"] is not None:
                st["h"] = max(held_at(), st["h"] - 0.15 / sim.fps)
            sim.set_robot_target(pose())
            sim.step()
            frames.append(cloth())
            path.append([*st["p"], st["a"], st["h"]])

    sim.set_robot_pose(pose())
    go(seconds=0.4)
    start = cloth()
    go([0, 0, 0.12], 0.8)
    if sway:
        go([0, 0.15, 0], 1.0)
        go([0, -0.15, 0], 1.0)
    go(seconds=0.3)
    carried = float(np.linalg.norm(np.median(cloth() - start, 0)[:2]))
    spot = mid & (abs(v[:, 0] - grip_x) < 0.012)

    def pinch(c, under):
        """Gap between the fingertips and what's below, where the cloth itself is squeezed to a share `squeeze` of its thickness.
        The simulator keeps cloth CLOTH_RADIUS away on both sides."""
        r = fn.CLOTH_RADIUS / 100
        return float(2 * r + squeeze * max(0.0, np.percentile(c[spot, 2], 95) - under - r))

    if hold:
        pressed = pinch(cloth(), st["p"][2])
        go(seconds=0.5, press_to=float(cloth()[spot, 2].max()) + 0.01)
        go(seconds=0.4, press_to=st["p"][2] + pressed)
        st["hold"] = pressed
    level, steep = 0.0, np.arctan2(WALL, DRAWER - 0.01 - beyond)
    if slope:
        go([0, 0, -0.05], 0.5, tilt=steep)
        flap = min(beyond, 0.03)  # the part hanging past the tray touches the floor first: draw it flat
        if sweep:
            go([flap, 0, 0.002 - 0.07 + flap], 0.5)
            go([-flap, 0, -flap], 0.5)
        else:
            go([0, 0, 0.002 - 0.07], 0.6)
    else:
        go([0, 0, -0.12], 1.0)
    before = cloth()
    if not hold:
        pressed = pinch(before, TT)
        go(seconds=0.6, press_to=TT + pressed)
    if slope:
        x0, front = st["p"][0], far + 0.01 - DRAWER  # its far end stays down while the tray gets steeper, resting on the front
        for k in range(1, 13):
            x = x0 - (length - beyond + 0.02) * k / 12
            go([x - st["p"][0], 0, 0], 0.17, tilt=np.arctan2(WALL, x - front))
        steep = st["a"]
        go([-0.06 * np.cos(steep), 0, 0.06 * np.sin(steep)], 0.5)
    else:
        level = max(0.0, DRAWER - 0.01 - beyond - L)  # until its near end is at the drawer's front
        if level:
            go([-level, 0, 0], max(0.4, level / 0.15))
        steep = np.arctan2(WALL, DRAWER - 0.01 - beyond - level - 0.02)
        left = L - level + 0.03
        go([0, 0, pb.THICK], 0.8, tilt=steep)
        go([-left * np.cos(steep), 0, left * np.sin(steep)], left / 0.12)
    st["hold"] = None
    go(seconds=0.4, press_to=TT + 0.12)
    go(seconds=0.4)
    c = cloth()
    d = np.linalg.norm((cb.rigid_fit(c, start) - c)[:, :2], axis=1) * 100
    r = dict(recording=Path(rec).stem, vertices=len(v), size_cm=f"{100 * width:.0f}x{100 * length:.0f}", edge=edge, slope=slope, sweep=sweep, hold=hold, inside_cm=round(100 * inside, 1), faces=fn.FACES, radius_cm=fn.CLOTH_RADIUS, squeeze=squeeze, beyond_cm=round(100 * beyond, 1), cloth=mu[0], table=mu[1], tray=mu[2], fingertips=mu[-1],
             press_mm=round(1000 * pressed, 1), carry_cm=round(100 * carried, 1), level_cm=round(100 * level, 1), steep_deg=round(float(np.degrees(steep))),
             spread_cm=round(float(d.mean()), 1), spread_max=round(float(np.percentile(d, 95)), 1),
             cover=round(fn.footprint_area(c, tri) / fn.footprint_area(start, tri), 2),
             off_cm=round(100 * float(before[:, 0].mean() - c[:, 0].mean()), 1),
             height0_cm=round(100 * float(start[:, 2].max() - TT - lift), 1), height_cm=round(100 * float(c[:, 2].max() - TT), 1), crossed=cb.crossed(frames, tri), wall_s=round(time.perf_counter() - t0))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{Path(rec).parent.name}_{r['recording']}{r['size_cm'] if rec == 'pile' else ''}_{edge}{'_slope' * slope}{'_sweep' * sweep}{f'_hold{100 * inside:g}' if hold else ''}{f'_faces{fn.CLOTH_RADIUS:g}' if fn.FACES else ''}_s{squeeze:g}{''}_b{100 * beyond:g}_{'_'.join(map(str, mu))}.npz", cloth=np.array(frames[::6], np.float16),
                        path=np.array(path[::6]), tris=tri, tray=[L, width + 0.02], grip_x=grip_x, result=json.dumps(r))
    f = out / "tray_bench.csv"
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

    ap.add_argument("recording", nargs="+", help='or "pile": a neat four-layer pile, 20 x 22 cm')
    ap.add_argument("--pile", type=num, default=(0.20, 0.22), help="m, width and length of the neat pile")
    ap.add_argument("--edge", choices=list(TURN), default="near")
    ap.add_argument("--beyond", type=num, default=(0.015,), help="m of the fold past the tray's far edge; several with commas")
    ap.add_argument("--press", type=float, default=0.03, help="m, width of the pressing fingertips")
    ap.add_argument("--friction", type=num, nargs="+", default=[(0.25, 0.61, 0.4)], help="cloth on cloth, on the drawer's floor, on the tray, on the fingertips (if not like the tray); several sets, with spaces between")
    ap.add_argument("--slope", action="store_true", help="the tray (with a long handle) slopes over the drawer's front all the time; its far end slides along the floor as it's drawn out")
    ap.add_argument("--sweep", action="store_true", help="with --slope: draw the overhanging part of the fold flat while setting the tray down (doesn't help)")
    ap.add_argument("--hold", action="store_true", help="the fingertips hold the garment on the tray from before it tilts until the tray is out")
    ap.add_argument("--inside", type=num, default=(0.03,), help="m from the tray's far end to where --hold presses; several with commas")
    ap.add_argument("--faces", action="store_true", help="keep the cloth's faces out of the fingertips and the tray too, not only its corners (without it they cut into the cloth: tray_stab_check.py)")
    ap.add_argument("--radius", type=float, default=0.2, help="cm, with --faces: how far cloth is kept from everything else")
    ap.add_argument("--squeeze", type=num, default=(0.7,), help="the fingertips squeeze the garment to this share of its thickness; several with commas")
    ap.add_argument("--no-sway", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("runs/tray"))
    a = ap.parse_args()
    if a.faces:
        fn.FACES, fn.CLOTH_RADIUS = True, a.radius
    for rec in a.recording:
        for beyond in a.beyond:
            for mu, squeeze, inside in itertools.product(a.friction, a.squeeze, a.inside):
                bench(rec, a.edge, beyond, a.press, mu, a.device, a.out, not a.no_sway, a.slope, a.sweep, a.pile, a.hold, squeeze, inside)


if __name__ == "__main__":
    main()
