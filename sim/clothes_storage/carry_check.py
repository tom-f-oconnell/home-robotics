"""Recordings of carry_bench.py: was a finger through the cloth? No GPU needed.

    python sim/clothes_storage/carry_check.py carry_runs/front_1229_1117

Per recording, the number of cloth triangles with a finger through them (see `stabbed` in
carry_bench.py): just after the pinch, while hanging (median of the carry), just before the hand
opens, and at the end. A grip that only holds while this is above 0 isn't a grip.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "laundry_folding"))
import grasp_bench as gb  # noqa: E402
from scipy.spatial import Delaunay  # noqa: E402

BARY = np.array([(i, j, 12 - i - j) for i in range(13) for j in range(13 - i)]) / 12


def counts(cloth, hand, tri, solid):
    out = []
    for c, h in zip(cloth.astype(float), hand):
        R = gb.rot("y", np.radians(-h[3])) @ gb.rot("z", np.pi / 2) @ gb.FLIP
        t = ((c - h[:3]) @ R)[tri]
        t = t[np.abs(t).max((1, 2)) < 0.12]
        q = np.einsum("bk,tkd->tbd", BARY, t)
        hit = np.zeros(len(t), bool)
        for p, ax in solid:
            hit |= (Delaunay(p + h[4] * ax, qhull_options="QJ").find_simplex(q) >= 0).any(1)
        out.append(int(hit.sum()))
    return np.array(out)


def main():
    folder = Path(sys.argv[1])
    solids, rows = {}, []
    for f in sorted(folder.glob("*.npz")):
        z = np.load(f)
        r = json.loads(str(z["result"]))
        rob = r["robot"]
        if rob not in solids:
            solids[rob] = [(p, ax) for ps, ax in gb.make_hand(rob, pieces=True)[1].values() for p in ps]
        n, g = counts(z["cloth"], z["hand"], z["tris"], solids[rob]), z["hand"][:, 4]
        shut = np.flatnonzero(g < g.min() + 1e-4)  # from the pinch until it lets go
        hang = shut[len(shut) // 4: 3 * len(shut) // 4]
        rows.append(dict(robot=rob, over_cm=r["over_cm"], closed_mm=r["closed_mm"], tilt=r["tilt"], speed=r["speed"], held=r["held"],
                         pinched=n[shut[0]], hanging=int(np.median(n[hang])), before_opening=n[shut[-1]], end=n[-1]))
        print("  ".join(f"{k}={v}" for k, v in rows[-1].items()), flush=True)
    with open(folder / "stabbed.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
