"""Which way of grabbing holds up when it isn't done exactly? Repeats grasp_bench.py.

    python sim/laundry_folding/grasp_sweep.py --cell 0.01 --jobs 4 --device cpu    # coarse, CPU
    python sim/laundry_folding/grasp_sweep.py --device cuda:0 --jobs 1             # LeHome-like mesh

One run of the bench says little: moving the hand 2 mm can change a neat fold into a missed
one. This tries every combination of the options below several times, each time with the
hand off by a few mm and degrees (the same offsets for every combination), and counts how
often the fold is good:

  good   the edge lies within `--off` cm of where a clean fold puts it (mean over the 6 cm
         around the hand) and no cloth came up with the open hand.

The second half matters: with only the first, a patch hanging from the fingers after
"letting go" scores as a neat fold, because the bench measures the edge's place seen from
above. Results are added to <out>/sweep.csv, and finished cases are skipped on a rerun.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import itertools
from multiprocessing import get_context
from pathlib import Path

import numpy as np

KEYS = ("robot", "yaw", "lean", "inset", "opening", "release", "drop_clear", "cell", "rep")


def one(job):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fold_garment as fg
    import grasp_bench as gb

    case, device, out = job
    c = dict(zip(KEYS, case))
    rng = np.random.default_rng(1000 + c["rep"])
    di, dy, dl = rng.uniform(-1, 1, 3) * (0.003, 4.0, 3.0) if c["rep"] else (0, 0, 0)
    with contextlib.redirect_stdout(io.StringIO()):
        r = gb.bench(c["robot"], device, c["yaw"] + dy, c["lean"] + dl, c["inset"] + di, c["opening"],
                     2 * fg.GRIP_CLOSED, c["release"], c["drop_clear"], c["cell"], 0.12, Path(out) / f"rep{c['rep']}")
    return {**c, **{k: r[k] for k in ("held_lo", "held_hi", "gather", "off_mid", "off_all", "off_worst", "up", "wall_s")}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def num(t):
        return lambda s: [t(x) for x in s.split(",")]

    ap.add_argument("--robot", type=num(str), default=["tall", "stock"], help="whose fingers")
    ap.add_argument("--yaw", type=num(float), default=[0.0, 45.0, 90.0])
    ap.add_argument("--lean", type=num(float), default=[0.0])
    ap.add_argument("--inset", type=num(float), default=[0.012, 0.025], help="m; LeHome's demonstrations: 0.025")
    ap.add_argument("--opening", type=num(float), default=[0.04])
    ap.add_argument("--release", type=num(str), default=["in_place"])
    ap.add_argument("--drop-clear", type=num(float), default=[0.012, 0.06], help="m; LeHome's demonstrations: about 0.07")
    ap.add_argument("--cell", type=float, default=0.005)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--off", type=float, default=2.5, help="cm")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=Path("fold_runs/sweep"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "sweep.csv"
    done = {}
    if path.exists():
        for r in csv.DictReader(path.open()):
            r = {k: v if k in ("robot", "release") else int(float(v)) if k == "rep" else float(v) for k, v in r.items()}
            done[tuple(r[k] for k in KEYS)] = r
    # every combination once before any is repeated, so an interrupted sweep is still useful
    cases = [(*c, rep) for rep in range(a.reps) for c in
             itertools.product(a.robot, a.yaw, a.lean, a.inset, a.opening, a.release, a.drop_clear, [a.cell])]
    todo = [(c, a.device, str(a.out)) for c in cases if c not in done]
    with get_context("spawn").Pool(a.jobs) as p:
        for r in p.imap_unordered(one, todo):
            new = not path.exists()
            with path.open("a", newline="") as f:
                w = csv.DictWriter(f, r.keys())
                if new:
                    w.writeheader()
                w.writerow(r)
            done[tuple(r[k] for k in KEYS)] = r
            print("  ".join(f"{k}={v}" for k, v in r.items()), flush=True)
    groups = {}
    for c in cases:
        if c in done:
            groups.setdefault(c[:-1], []).append(done[c])
    print(f"\n{'fingers':8s} yaw lean inset open  drop  good   off_mid (cm)      gather  hooked")
    for c, rs in sorted(groups.items(), key=lambda g: (g[0][0], -np.mean([r["off_mid"] <= a.off and r["up"] == 0 for r in g[1]]))):
        good = sum(r["off_mid"] <= a.off and r["up"] == 0 for r in rs)
        print(f"{c[0]:8s} {c[1]:3.0f} {c[2]:4.0f} {c[3] * 1000:4.0f}  {c[4] * 1000:3.0f}  {c[6] * 1000:4.0f}  {good}/{len(rs)}   "
              + f"{' '.join(str(r['off_mid']) for r in rs):18s} {np.mean([r['gather'] for r in rs]):.2f}   {sum(r['up'] > 0 for r in rs)}/{len(rs)}")


if __name__ == "__main__":
    main()
