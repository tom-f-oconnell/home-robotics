"""From the points the network marks (corners on the outline) to the ones the fold routines were
written for (LeHome's, a little further in, the shoulders nearer the collar).

    python sim/laundry_folding/lehome_points.py        # work the shifts out again, after training; prints errors

The shift of each point is the median over LeHome's "Seen" garments, as a share of the
garment's length and in its own directions, one pair of numbers for left and right together.
Its "Unseen" garments aren't used; for the Seen ones the errors printed leave the garment itself out.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "robot" / "vision")]
FILE = HERE / "lehome_points.json"
PAIRS = ((0, 1), (2, 3), (4, 5))


def _axes(p):
    """(along: hem or legs to collar, across: left to right, length) of six points."""
    u = 0.5 * (p[0] + p[1]) - 0.5 * (p[4] + p[5])
    long = np.linalg.norm(u)
    u = u / long
    return u, np.array([u[1], -u[0]]), long


def shares(p, want):
    """The shifts from p to want: (3 pairs, 2 sides, along and inward)."""
    u, n, long = _axes(p)
    d = (want - p) / long
    return np.array([[[d[j] @ u, d[j] @ n * s] for j, s in zip(pair, (1, -1))] for pair in PAIRS])


def shift(p, kind, table=None):
    table = np.array((table or json.loads(FILE.read_text()))[kind]) if not isinstance(table, np.ndarray) else table
    u, n, long = _axes(p)
    out = p.copy()
    for pair, (a, b) in zip(PAIRS, table):
        for j, s in zip(pair, (1, -1)):
            out[j] = p[j] + long * (a * u + s * b * n)
    return out


def main():
    import garment
    import garment_shapes as S
    import garments as G

    res = {}
    for kind in G.ASSETS:
        rows = {}
        for a in G.ASSETS[kind]:
            if a in G.NOT_ADULT.get(kind, ()):
                continue
            g = G.load(kind, rel=G.ASSETS[kind][a], size="adult")
            s = S.Shape(kind, g.vertices, g.triangles, g.vertices[g.check_points][:, :2])
            m, q = s.mask(400, 40)
            p, _ = garment.points_in(m, kind.startswith("pant"), up=(0, -1))
            A = np.polyfit(q[:, 0], s.p[:, 0], 1), np.polyfit(q[:, 1], s.p[:, 1], 1)  # pixels to m
            rows[a] = np.c_[np.polyval(A[0], p[:, 0]), np.polyval(A[1], p[:, 1])], s.p
        seen = [a for a in rows if a.startswith("Seen")]
        med = lambda names: np.median(np.concatenate([shares(*rows[b]) for b in names], axis=1), axis=1)  # noqa: E731
        res[kind] = med(seen).round(4).tolist()
        err = {a: np.linalg.norm(shift(p, kind, med([b for b in seen if b != a])) - t, axis=1) * 100 for a, (p, t) in rows.items()}
        e = np.array(list(err.values()))
        print(f"{kind:11s} median error p0..p5 (cm)", np.median(e, 0).round(1), " largest", e.max(0).round(1),
              " Unseen", {a: x.round(1).tolist() for a, x in err.items() if a.startswith("Unseen")})
    FILE.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
