"""How well the head camera finds a garment's six points, against the simulator's own.

    python sim/laundry_folding/seeing.py --robot tall_onepost,pitch_onepost            # all LeHome garments, adult size
    python sim/laundry_folding/seeing.py --size doll --kinds top_long --picture see.png

Each garment is laid flat on a table at a random place, angle and colour, looked at once with
the camera faults of robot/vision/camera.py, and its points found by robot/vision/garment.py. The network was
trained on FoldNet's garments only, so every LeHome garment is new to it. Errors are
horizontal, in cm, against LeHome's own points after lehome_points.shift.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HOMEBOT_VISION_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "robot" / "aharobot"), str(HERE.parents[1] / "robot" / "vision")]
import garments as G  # noqa: E402

# A table an adult garment fits on, as near as the robot can stand to it: x0, x1, y0, y1 (m)
TABLES = {"adult": (0.22, 1.12, -0.80, 0.80), "doll": (0.22, 0.82, -0.40, 0.40)}
# Laid down like this (degrees; 0 is collar or waistband to the robot's left): adult tops with the collar away
YAWS = {"top_long": -90, "top_short": -90, "pant_long": 0, "pant_short": -90}
# The points a fold is planned from; the trousers' crotch sides aren't
USED = {k: [0, 1, 2, 3, 4, 5] if k.startswith("top") else [0, 1, 4, 5] for k in G.ASSETS}
# Joint angles that keep both arms out of the head camera's view of the table (found by trying random ones)
LOOK_POSE = {
    "tall": dict(r=(0.99, -0.72, -1.44, -3.04, 0.98, 1.30), l=(1.30, -0.98, -0.56, 3.00, -1.34, -0.51)),
    "pitch": dict(r=(0.75, -0.40, -1.65, -1.95, 0.72, 0.81), l=(0.75, -2.33, 0.77, -0.88, 0.07, -0.05)),
}


def lay(v, kind, size, rng):
    """The garment flat on the table, pressed to 1.2 cm, at a random place and angle that keep it on the table."""
    import fold_newton as fn

    x0, x1, y0, y1 = TABLES[size]
    v = v.copy()
    v[:, 2] = fn.TABLE_TOP + 0.003 + 0.012 * (v[:, 2] - v[:, 2].min()) / max(np.ptp(v[:, 2]), 1e-6)
    for spread in (15, 8, 4, 0):
        a = np.radians(YAWS[kind] + rng.uniform(-spread, spread))
        q = v[:, :2] @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T
        room = np.array([x1 - x0, y1 - y0]) - np.ptp(q, axis=0) - 0.03
        if (room > 0).all():
            break
    q -= 0.5 * (q.min(0) + q.max(0))
    v[:, :2] = q + [(x0 + x1) / 2, (y0 + y1) / 2] + np.clip(rng.uniform(-0.5, 0.5, 2), -0.5, 0.5) * np.clip(room, 0, 0.12)
    return v, a


def colours(rng):
    """Cloth and table colours at random, but not nearly the same (see one())."""
    while True:
        a, b = rng.uniform(0.05, 0.95, 3), np.array([0.55, 0.42, 0.30]) * rng.uniform(0.6, 1.6)
        if np.linalg.norm(a - b) > 0.25:
            return a, np.clip(b, 0, 1)


def one(job):
    robot, kind, asset, size, seed, keep = job
    import aharobot_utils as au

    au.use_robot(robot)
    import garment
    import garment_scene
    import garment_shapes as S
    import lehome_points

    rng = np.random.default_rng([seed, list(G.ASSETS).index(kind), list(G.ASSETS[kind]).index(asset)])
    g = G.load(kind, rel=G.ASSETS[kind][asset], size=size)
    edge = S.on_outline(kind, g.vertices, g.vertices[g.check_points])
    v, a = lay(g.vertices, kind, size, rng)
    # the same move for the points on the outline
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    true = edge @ R.T + (v[0, :2] - R @ g.vertices[0, :2])
    cloth, wood = colours(rng)
    sc = garment_scene.GarmentScene(v, g.triangles, TABLES[size], cloth=cloth, wood=wood, seed=seed)
    try:
        for s, q in LOOK_POSE["pitch" if robot.startswith("pitch") else "tall"].items():
            sc.pose({f"joint_{s}{i + 1}": x for i, x in enumerate(q)})
        t = garment.Table(sc.look(), sc.table, sc.z, sc.own())
        f = sc.look(v)
        r = garment.find(f, t, kind.startswith("pant"), sc.own())
    finally:
        sc.close()
    row = dict(robot=robot, kind=kind, asset=asset, size=size, seed=seed, found=r is not None)
    if r is not None:
        # as the folding code gets them, against the points it otherwise reads from the simulator
        e = np.linalg.norm(lehome_points.shift(r.p, kind) - v[g.check_points][:, :2], axis=1) * 100
        row.update({f"p{i}_cm": round(float(x), 1) for i, x in enumerate(e)}, worst_cm=round(float(e[USED[kind]].max()), 1), least_sure=round(float(r.sure.min()), 2))
    pic = None
    if keep and r is not None:
        import cv2

        pic = garment.from_above(f, f.rgb, sc.z + garment.CLOTH)[..., ::-1].copy()
        cs, _ = cv2.findContours(r.seen, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(pic, cs, -1, (0, 0, 255), 1)
        to = lambda p: (int(round((garment.SPAN[3] - p[1]) / garment.RES)), int(round((garment.SPAN[1] - p[0]) / garment.RES)))  # noqa: E731
        for i in range(6):
            cv2.circle(pic, to(true[i]), 6, (0, 255, 0), 1)
            cv2.circle(pic, to(r.p[i]), 3, (0, 0, 255), -1)
        x0, x1, y0, y1 = TABLES[size]
        (u0, v0), (u1, v1) = to((x1, y1)), to((x0, y0))
        pic = cv2.copyMakeBorder(pic[v0:v1, u0:u1], 0, 20, 0, 4, cv2.BORDER_CONSTANT)
        cv2.putText(pic, f"{robot} {kind} {asset} worst {row['worst_cm']} cm", (4, pic.shape[0] - 6), 0, 0.42, (255, 255, 255), 1)
    return row, pic


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost,pitch_onepost")
    ap.add_argument("--kinds", default=",".join(G.ASSETS))
    ap.add_argument("--n", type=int, default=99, help="garments of each kind at most")
    ap.add_argument("--size", choices=G.SIZES, default="adult")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("fold_runs/seeing.csv"))
    ap.add_argument("--picture", type=Path, default=None)
    a = ap.parse_args()
    jobs = [(r, k, n, a.size, a.seed, bool(a.picture)) for r in a.robot.split(",") for k in a.kinds.split(",")
            for n in list(G.ASSETS[k])[: a.n] if not (a.size == "adult" and n in G.NOT_ADULT.get(k, ()))]
    with Pool(a.jobs, maxtasksperchild=1) as p:
        res = p.map(one, jobs, chunksize=1)
    rows = [r for r, _ in res]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    names = max((list(r) for r in rows), key=len)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, names, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"{'robot':14s} {'kind':11s} found   median error per point p0..p5 (cm)      worst point used in each garment: median, max")
    for r in a.robot.split(","):
        for k in a.kinds.split(","):
            s = [x for x in rows if x["robot"] == r and x["kind"] == k]
            f = [x for x in s if x["found"]]
            if f:
                med = " ".join(f"{np.median([x[f'p{i}_cm'] for x in f]):5.1f}" for i in range(6))
                wo = [x["worst_cm"] for x in f]
                print(f"{r:14s} {k:11s} {len(f):2d}/{len(s):2d}  {med}     {np.median(wo):.1f}, {max(wo):.1f}")
            elif s:
                print(f"{r:14s} {k:11s}  0/{len(s)}")
    if a.picture:
        import cv2

        ps = [p for _, p in res if p is not None]
        h, w = max(p.shape[0] for p in ps), max(p.shape[1] for p in ps)
        ps = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, w - p.shape[1], cv2.BORDER_CONSTANT) for p in ps]
        c = min(5, len(ps))
        ps += [np.zeros_like(ps[0])] * (-len(ps) % c)
        cv2.imwrite(str(a.picture), np.vstack([np.hstack(ps[i:i + c]) for i in range(0, len(ps), c)]))


if __name__ == "__main__":
    main()
