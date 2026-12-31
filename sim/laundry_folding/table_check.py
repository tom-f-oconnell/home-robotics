"""Did cloth sink into the table? Checks recordings; no GPU needed.

    python sim/laundry_folding/table_check.py fold_runs/*/*/*.npz --csv table_check.csv

Until 2026-12-31 a few points of the cloth could pass through the table top and stick there, which ties the garment
down. For each recording: the most points more than 2 mm inside the table in any frame, when they first were, and how
many at the end. Cloth hanging over an edge doesn't count.
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fold_newton import in_table  # noqa: E402


def check(path):
    try:
        with np.load(path, allow_pickle=False) as z:
            c = z["cloth"]
            x, y = z["table_x"], z["table_y"]
        every = 6
        n = [len(in_table(f, x, y)) for f in c[::every]] + [len(in_table(c[-1], x, y))]
        first = next((i * every / 60 for i, k in enumerate(n) if k), "")
        return dict(file=str(path), points=c.shape[1], most_in_table=max(n), first_at_s=first, at_end=n[-1])
    except (KeyError, OSError, ValueError) as e:
        return dict(file=str(path), error=str(e)[:100])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--jobs", type=int, default=2, help="each holds a whole recording in memory")
    a = ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(check, a.files))
    for r in rows:
        print("  ".join(f"{k} {v}" for k, v in r.items()))
    bad = sum(bool(r.get("most_in_table")) for r in rows)
    print(f"cloth in the table in {bad} of {sum('error' not in r for r in rows)} recordings")
    if a.csv:
        with a.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, ["file", "points", "most_in_table", "first_at_s", "at_end", "error"])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
