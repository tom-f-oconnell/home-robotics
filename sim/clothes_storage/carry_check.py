"""Recordings of carry_bench.py: was a finger through the cloth? No GPU needed.

    python sim/clothes_storage/carry_check.py carry_runs/front_1229_1117

Per recording, as "triangles touching a finger's inside / more than 2 mm inside / greatest depth in
mm": just after the pinch, while hanging (median of the carry), just before the hand opens, and at the
end. A firm grip presses cloth 1 to 3 mm into the soft contact (sim/laundry_folding/stab_check.py, whose
depth measure this is); a finger through the cloth has triangles deep inside, and still has them
after it has opened. The pads are only 4 mm thick, so they count as 8 mm, backed by the finger.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laundry_folding"))
import grasp_bench as gb  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

BARY = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6

DEEP = 0.002  # m


def solid(robot, backing=0.0, apart=0.0):
    """[(half-spaces of a convex piece when closed, opening direction)]"""
    out = []
    for ps, ax in gb.make_hand(robot, pieces=True, pad_backing=backing, apart=apart)[1].values():
        for p in ps:
            if len(p) == 8 and np.ptp(p @ ax) < 0.005:  # a pad
                p = np.concatenate([p, p + 0.004 * ax])
            out.append((ConvexHull(p, qhull_options="QJ").equations, ax, p.min(0), p.max(0)))
    return out


def counts(cloth, hand, tri, pieces, apart=0.0):
    out = []
    for c, h in zip(cloth.astype(float), hand):
        R = gb.rot("y", np.radians(-h[3])) @ gb.rot("z", np.pi / 2) @ gb.FLIP
        t = ((c - h[:3]) @ R)[tri]
        t = t[np.abs(t).max((1, 2)) < 0.12 + apart / 2]
        q, best = np.einsum("bk,tkd->tbd", BARY, t), np.zeros(len(t))
        for eq, ax, lo, hi in pieces:
            u = t - h[4] * ax
            k = np.flatnonzero(((u.max(1) > lo) & (u.min(1) < hi)).all(1))
            if len(k):
                depth = -((q[k] - h[4] * ax) @ eq[:, :3].T + eq[:, 3]).max(-1)
                best[k] = np.maximum(best[k], depth.max(1))
        out.append((int((best > 0).sum()), int((best > DEEP).sum()), round(1000 * float(best.max(initial=0)), 1)))
    return np.array(out)


def show(x):
    return f"{x[0]:.0f}/{x[1]:.0f}/{x[2]:.1f}"


def main():
    folder = Path(sys.argv[1])
    solids, rows = {}, []
    for f in sorted(folder.glob("*.npz")):
        z = np.load(f)
        r = json.loads(str(z["result"]))
        if "robot" not in r:  # a tray case in the same folder
            continue
        rob, apart = r["robot"], r.get("apart_cm", 0) / 100
        if (rob, apart) not in solids:
            solids[rob, apart] = solid(rob, r.get("pad_backing_mm", 0) / 1000, apart)
        n, g = counts(z["cloth"], z["hand"], z["tris"], solids[rob, apart], apart), z["hand"][:, 4]
        shut = np.flatnonzero(g < g.min() + 1e-4)  # from the pinch until it lets go
        hang = shut[len(shut) // 4: 3 * len(shut) // 4]
        rows.append(dict(robot=rob, apart_cm=round(100 * apart, 1), over_cm=r["over_cm"], closed_mm=r["closed_mm"], tilt=r["tilt"], speed=r["speed"], held=r["held"],
                         pinched=show(n[shut[0]]), hanging=show(np.median(n[hang], 0)), before_opening=show(n[shut[-1]]), end=show(n[-1]),
                         came_along_cm=r.get("came_along_cm"), tip_gap_cm=r.get("low_cm"), opened_cm=r.get("opened_cm")))
        print("  ".join(f"{k}={v}" for k, v in rows[-1].items()), flush=True)
    with open(folder / "stabbed.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
