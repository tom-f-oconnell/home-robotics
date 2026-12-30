"""How accurately does a finished fold's folded edge land where it was planned? For folding on a drop-leaf
table (sim/clothes_storage): the edge has to end about 4 cm past the hinge, on the raised leaf. The cloth
doesn't feel the hinge, so any recording made on the plain table answers this. CPU, a few seconds each.

    python sim/laundry_folding/fold_edge.py RUN_DIR/tall_onepost/*.npz > edges.csv

The robot is the folder's name. Planned = the same folds on a sheet of paper (paper_fold.py), from the same start.
  edge     which side the folded edge is on, seen from the robot: near, or right (long trousers, short tops)
  off_mm   how much further onto the leaf (toward the robot, or to its right) the edge's middle ended than planned
  worst_mm the same for the strip of the edge that is furthest off, over the middle 70% of its length
  tilt_deg how far the edge is turned from the planned one
  askew_deg, spread_mm  how far it is turned from the table's edge, and between its nearest and furthest strip. These
           two hold for --square too; the ones above compare with a plan without it
"""

from __future__ import annotations

import contextlib
import csv
import io
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import fold_garment as fg
import garments as G
import paper_fold

SIDE = {"top_long": "near", "pant_short": "near", "pant_long": "right", "top_short": "right"}


def edge(v, side, span=None):
    """Outermost cloth in 8 strips over the middle 70% of the garment: (strip middles, distance toward that side)."""
    out, along = (-v[:, 0], v[:, 1]) if side == "near" else (-v[:, 1], v[:, 0])
    lo, hi = span or np.percentile(along, [15, 85])
    b = np.linspace(lo, hi, 9)
    strips = [out[(along >= p) & (along <= q)] for p, q in zip(b, b[1:])]
    return 0.5 * (b[1:] + b[:-1]), np.array([x.max() if len(x) else np.nan for x in strips]), (lo, hi)


def one(path):
    path = Path(path)
    kind, asset, seed = re.fullmatch(r"(top_long|top_short|pant_long|pant_short)_(\w+_\d+)_(\d+)", path.stem).groups()
    row = dict(robot=path.parent.name, garment=kind, asset=asset, seed=int(seed), edge=SIDE[kind])
    try:
        fg.au.use_robot(path.parent.name)
        with np.load(path) as d:
            first, last = d["cloth"][0], d["cloth"][-1]
        with contextlib.redirect_stdout(io.StringIO()):
            if kind == "top_short":
                x, y, turn = fg.choose_layout(kind, int(seed), asset, path.parent.name)
                fg.CENTRE[kind], fg.BASE_YAW[kind] = (x, y), np.radians(turn)
            ep = paper_fold.PaperEpisode(G.load(kind, rel=G.ASSETS[kind][asset]), int(seed))
            row["start_off_mm"] = round(1000 * float(np.abs(first.min(0)[:2] - ep.v0.min(0)[:2]).max()), 1)  # not 0: another layout
            ep.wait(0.1)
            ep.fold()
        _, want, span = edge(ep.states[-1], SIDE[kind])
        at, got, _ = edge(last, SIDE[kind], span)
        off = got - want
        there = np.isfinite(got)
        row |= dict(askew_deg=round(float(np.degrees(np.arctan(np.polyfit(at[there], got[there], 1)[0]))), 1), spread_mm=round(1000 * float(np.ptp(got[there]))))
        ok = np.isfinite(off)
        row |= dict(off_mm=round(1000 * float(np.median(off[ok]))), worst_mm=round(1000 * float(off[ok][np.abs(off[ok]).argmax()])),
                    tilt_deg=round(float(np.degrees(np.arctan(np.polyfit(at[ok], off[ok], 1)[0]))), 1), error="")
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"[:120]
    return row


if __name__ == "__main__":
    names = ["robot", "garment", "asset", "seed", "edge", "start_off_mm", "off_mm", "worst_mm", "tilt_deg", "askew_deg", "spread_mm", "error"]
    w = csv.DictWriter(sys.stdout, names)
    w.writeheader()
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, sys.argv[1:]):
            w.writerow(r)
            sys.stdout.flush()
