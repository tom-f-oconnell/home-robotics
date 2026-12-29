"""Turn RoboCasa's drawn dishwasher rack into capsules (wires and tines) for physics.

RoboCasa's own collision shape for this rack is a solid floor and flat walls, so a plate
can't stand between the tines you see. This traces every wire of the drawn mesh instead
and writes dish_unloading/assets/rack_067.json, which the scene uses. You only need to
run it again to change the fit. It needs three extra packages:

    pip install trimesh scipy rtree
    python sim/dish_unloading/scripts/fit_rack.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import trimesh
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dish_unloading import real_dishwasher as rd  # noqa: E402

# Parts that aren't wires, recognised by face count: wheels (188), the fold-down cup
# shelf (280 and 40) and the clips that hold it (36).
SKIP_FACES = (188, 280, 40, 36)
TINE_FACES = 20
ORIGIN = np.array([-0.0025, 0.0275, -0.200])  # rack centre at floor-wire level, mesh coordinates
TOL = 0.0015  # how far a fitted segment may be from the traced wire


def parts(path):
    t = trimesh.load(path, force="mesh", process=False)
    v, inv = np.unique(np.round(t.vertices, 6), axis=0, return_inverse=True)
    t = trimesh.Trimesh(v, inv.ravel()[t.faces], process=False)
    cc = trimesh.graph.connected_components(t.face_adjacency, nodes=np.arange(len(t.faces)), min_len=1)
    return [t.submesh([c], append=True, repair=False) for c in cc]


def centreline(c):
    """Points on the wire's centreline, and its radius: shoot rays inward from the surface."""
    n = int(np.clip(c.area / 2e-6, 400, 4000))
    p, fi = trimesh.sample.sample_surface(c, n, seed=0)
    nrm = c.face_normals[fi]
    o = p - nrm * 1e-6
    loc, ri, _ = c.ray.intersects_location(o, -nrm, multiple_hits=True)
    d = np.linalg.norm(loc - o[ri], axis=1)
    best = np.full(len(o), np.inf)
    np.minimum.at(best, ri, np.where(d > 1e-5, d, np.inf))
    ok = np.isfinite(best)
    med = np.median(best[ok])
    ok &= (best < 1.2 * med) & (best > 0.75 * med)
    return (p - nrm * (best / 2)[:, None])[ok], med / 2


def polyline(P, step=0.004):
    """Order the points along the wire (longest path through their spanning tree)."""
    Q, left, T = [], np.ones(len(P), bool), cKDTree(P)
    for i in range(len(P)):
        if left[i]:
            nb = T.query_ball_point(P[i], step / 2)
            left[nb] = False
            Q.append(P[nb].mean(0))
    Q = np.array(Q)
    D = np.linalg.norm(Q[:, None] - Q[None], axis=2)
    M = minimum_spanning_tree(D)
    S = (M + M.T).tocsr()

    def far(s):
        order, pred = breadth_first_order(S, s, directed=False)
        L = np.zeros(len(Q))
        for k in order[1:]:
            L[k] = L[pred[k]] + D[k, pred[k]]
        return int(np.argmax(L)), pred, L.max()

    a, _, _ = far(0)
    b, pred, length = far(a)
    path = [b]
    while path[-1] != a:
        path.append(pred[path[-1]])
    X = Q[path]
    if np.linalg.norm(X[0] - X[-1]) < 0.02 and length > 0.1:
        X = np.vstack([X, X[0]])  # closed loop
    return X


def simplify(X, tol):
    """Ramer-Douglas-Peucker: indices of the points to keep."""
    if len(X) < 3:
        return list(range(len(X)))
    a, u = X[0], X[-1] - X[0]
    n = np.linalg.norm(u)
    d = np.linalg.norm(np.cross(X - a, u / n), axis=1) if n > 1e-6 else np.linalg.norm(X - a, axis=1)
    i = int(np.argmax(d))
    if d[i] < tol:
        return [0, len(X) - 1]
    return simplify(X[: i + 1], tol) + [i + k for k in simplify(X[i:], tol)[1:]]


def main():
    path = rd.fetch(["visuals/rack0.obj"])["visuals/rack0.obj"]
    wires, tines, off = [], [], []
    for c in parts(path):
        if len(c.faces) in SKIP_FACES:
            continue
        P, r = centreline(c)
        X = polyline(P)
        K = X[simplify(X, TOL)]
        A, B = K[:-1], K[1:]
        t = np.clip(((P[:, None] - A) * (B - A)).sum(2) / ((B - A) ** 2).sum(1), 0, 1)
        off.append(np.percentile(np.linalg.norm(P[:, None] - A - t[..., None] * (B - A), axis=2).min(1), 99))
        rec = dict(r=round(float(r), 5), pts=(K - ORIGIN).round(4).tolist())
        (tines if len(c.faces) == TINE_FACES and np.ptp(P[:, 2]) > 0.04 else wires).append(rec)
    out = dict(
        source=f"{rd.REPO} (Apache-2.0), {rd.FOLDER}/visuals/rack0.obj, revision {rd.REVISION}",
        note="Wires and tines traced by scripts/fit_rack.py. Metres, origin at the rack's centre at floor-wire "
             "level, y toward the back of the machine. The fold-down cup shelf, its clips and the wheels are left out.",
        wires=wires, tines=tines)
    rd.RACK_JSON.parent.mkdir(exist_ok=True)
    rd.RACK_JSON.write_text(json.dumps(out, separators=(",", ":")).replace('{"r"', '\n{"r"') + "\n")
    print(f"{len(wires)} wires, {len(tines)} tines, "
          f"{sum(len(o['pts']) - 1 for o in wires + tines)} capsules; worst wire is {max(off) * 1000:.1f} mm off (99th pct)")


if __name__ == "__main__":
    main()
