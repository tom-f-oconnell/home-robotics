"""Were the fingers through the cloth? Checks fold_garment.py recordings; no GPU needed.

    python sim/laundry_folding/stab_check.py --robot tall_onepost fold_runs/types_x/tall_onepost/*.npz --csv out.csv

Newton keeps the cloth's *points* out of the fingers, not the faces between them, so a finger
can go through the cloth. Cloth hanging on such a finger looks like a good grip.

For each time a hand closes and opens again: the number of cloth triangles that reach inside a
finger by more than 0 and by more than DEEP. A firm pinch presses cloth a little way into the
soft contact; a finger through the cloth has triangles deep inside. `held`: median while closed.
`open`: just after opening. `leave`: the most in the 1.5 s after that. `end`: the last of those.
"""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot" / "aharobot"))
import itertools  # noqa: E402

import variants  # noqa: E402

DEEP = 0.002  # m
N = 6
BARY = np.array([(i, j, N - i - j) for i in range(N + 1) for j in range(N + 1 - i)]) / N


def fingers(m, side):
    """[(geom id, half-space equations in the geom's frame, bounding radius)]"""
    out = []
    for f in "lr":
        b = m.body(f"link_{side}7{f}").id
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            if m.geom_contype[g] == 0:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                i = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[i]:][: m.mesh_vertnum[i]]
            else:
                v = np.array(list(itertools.product((-1, 1), repeat=3))) * m.geom_size[g]
            h = ConvexHull(v)
            out.append((g, h.equations, np.linalg.norm(v, axis=1).max()))
    return out


def count(d, solids, cloth, tri):
    """Triangles inside a finger by more than 0 / more than DEEP, and the greatest depth (mm)."""
    a = b = 0
    deepest = 0.0
    best = np.zeros(len(tri))
    for g, eq, rad in solids:
        c = (cloth - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
        t = np.flatnonzero((np.abs(c) < rad + 0.02).all(1)[tri].any(1))
        if len(t):
            q = np.einsum("bk,tkd->tbd", BARY, c[tri[t]])
            depth = (-(q @ eq[:, :3].T + eq[:, 3]).max(-1)).max(1)
            best[t] = np.maximum(best[t], depth)
    a, b, deepest = (best > 0).sum(), (best > DEEP).sum(), best.max() * 1000
    return int(a), int(b), float(deepest)


def check(job):
    path, robot = job
    z = np.load(path)
    m = variants.make_spec(robot).compile()
    d = mujoco.MjData(m)
    adr = [m.jnt_qposadr[m.joint(str(n)).id] for n in z["joint_names"]]
    names = [str(n) for n in z["joint_names"]]
    q, cloth, tri, fps = z["qpos"], z["cloth"], z["tris"].reshape(-1, 3), float(z["fps"])
    res = Path(str(path)[:-4] + "_trace.json")
    passed = json.loads(res.read_text())["result"].get("success", "") if res.exists() else ""

    def at(i, solids):
        d.qpos[adr] = q[i]
        mujoco.mj_kinematics(m, d)
        return count(d, solids, cloth[i].astype(float), tri)

    rows = []
    for side in "lr":
        solids = fingers(m, side)
        g = q[:, names.index(f"joint_{side}7r")]
        lo, hi = g.min(), g.max()
        if hi - lo < 0.01:
            continue
        shut = np.abs(g) < min(abs(lo), abs(hi)) + 0.15 * (hi - lo)
        edge = np.flatnonzero(np.diff(np.r_[False, shut, False].astype(int)))
        for s, e in zip(edge[::2], edge[1::2]):
            if e - s < 0.7 * fps:
                continue
            held = np.array([at(i, solids) for i in np.linspace(s + 0.25 * (e - s), e - 0.1 * (e - s), 9).astype(int)])
            after = np.array([at(i, solids) for i in range(min(e + int(0.3 * fps), len(q) - 1), min(e + int(1.8 * fps), len(q)), max(1, int(fps / 12)))])
            if not len(after):
                after = np.zeros((1, 3))
            rows.append(dict(run=f"{path.parent.name}/{path.stem}", passed=passed, hand=side, closed_s=round(s / fps, 1), opened_s=round(e / fps, 1),
                             held=int(np.median(held[:, 0])), held_deep=int(np.median(held[:, 1])), held_mm=round(float(np.median(held[:, 2])), 1),
                             open=int(after[0, 0]), open_deep=int(after[0, 1]), leave=int(after[:, 0].max()), leave_deep=int(after[:, 1].max()),
                             leave_mm=round(float(after[:, 2].max()), 1), end=int(after[-1, 0])))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", type=Path, nargs="+")
    ap.add_argument("--robot", required=True)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for rs in ex.map(check, [(p, a.robot) for p in a.npz]):
            rows += rs
            for r in rs:
                print("  ".join(f"{k}={v}" for k, v in r.items()), flush=True)
    if a.csv and rows:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
