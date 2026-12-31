"""Count where cloth passes through cloth in a recording: layers that got pushed through each other hold on to one
another, and the simulation can't pull them apart again.

    python sim/laundry_folding/tangle_check.py fold_runs/NAME/ROBOT_onepost/GARMENT_0.npz [--at 2 14 30]

For each time: the number of cloth edges passing through a triangle they share no corner with, and the 5 cm squares of
the table with the most of them. No GPU; about 10 s per time for an adult garment. Edges or triangles stretched far beyond
the rest are searched for only within 12 mm of their middle, so a few crossings of badly stretched cloth can be missed.
"""

import argparse

import numpy as np
from scipy.spatial import cKDTree


def edges_of(tris):
    return np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1), axis=0)


def crossings(pts, tris, edges):
    """Middles (n x 3) of the edges that pass through a triangle, once per triangle passed through."""
    centre = pts[tris].mean(1)
    radius = np.linalg.norm(pts[tris] - centre[:, None], axis=2).max(1)
    mid = pts[edges].mean(1)
    half = np.linalg.norm(pts[edges[:, 0]] - pts[edges[:, 1]], axis=1) / 2
    reach = min(np.quantile(radius, 0.999) + np.quantile(half, 0.999), 0.012)
    tree = cKDTree(centre)
    found = [np.zeros((0, 3))]
    for k in range(0, len(edges), 20000):
        near = tree.query_ball_point(mid[k : k + 20000], reach, workers=8)
        n = np.array([len(x) for x in near])
        e = np.repeat(np.arange(k, k + len(near)), n)
        t = np.fromiter((y for x in near for y in x), int, n.sum())
        ok = np.linalg.norm(mid[e] - centre[t], axis=1) < radius[t] + half[e]
        ok &= ~(tris[t][:, :, None] == edges[e][:, None, :]).any((1, 2))
        e, t = e[ok], t[ok]
        # Moeller-Trumbore: the edge from p along d against the triangle (a, a + u, a + v)
        a, u, v = pts[tris[t, 0]], pts[tris[t, 1]] - pts[tris[t, 0]], pts[tris[t, 2]] - pts[tris[t, 0]]
        d, s = pts[edges[e, 1]] - pts[edges[e, 0]], pts[edges[e, 0]] - a
        h, q = np.cross(d, v), np.cross(s, u)
        det = (u * h).sum(1)
        ok = np.abs(det) > 1e-15
        f = 1 / np.where(ok, det, 1)
        b1, b2, w = f * (s * h).sum(1), f * (d * q).sum(1), f * (v * q).sum(1)
        found.append(mid[e[ok & (b1 >= 0) & (b2 >= 0) & (b1 + b2 <= 1) & (w >= 0) & (w <= 1)]])
    return np.concatenate(found)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("--at", type=float, nargs="+", default=None, help="seconds; default: 12 times evenly spaced")
    a = ap.parse_args()
    for f in a.recordings:
        z = np.load(f, allow_pickle=False)
        cloth, fps, tris = z["cloth"], float(z["fps"]), z["tris"].reshape(-1, 3)
        edges = edges_of(tris)
        print(f"{f}: {len(edges)} edges", flush=True)
        for t in a.at or np.linspace(0, (len(cloth) - 1) / fps, 12):
            x = crossings(cloth[min(len(cloth) - 1, round(t * fps))].astype(float), tris, edges)
            sq, n = np.unique((x[:, :2] * 20).round().astype(int) * 5, axis=0, return_counts=True)
            most = " ".join(f"({sq[i][0]}, {sq[i][1]}) {n[i]}" for i in np.argsort(-n)[:4])
            print(f"  {t:6.1f} s  {len(x):6d} crossings" + (f"   most at x, y cm: {most}" if len(x) else ""), flush=True)


if __name__ == "__main__":
    main()
