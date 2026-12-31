"""Recordings of tray_bench.py and carry_bench.py: did cloth sink into the table or the tray? No GPU needed.

    python sim/clothes_storage/sink_check.py carry_runs/tray_1230_0933 [more folders or .npz files]

A point stuck inside the table is held there, which could keep a fold neat for the wrong reason. Points of the cloth more than
2 mm below the table's top (over the table, not beside it): at the start, the most at any time, at the end; then how deep the deepest ever was, in mm.
For tray_bench.py also the points more than 2 mm inside the tray: at the start, the most, at the end.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plate_bench as pb  # noqa: E402

fn = pb.fn
DEEP = 0.002  # m


def under(c):
    x, y = fn.TABLE["x"], fn.TABLE["y"]
    on = (c[..., 0] > x[0] + 0.01) & (c[..., 0] < x[1] - 0.01) & (c[..., 1] > y[0] + 0.01) & (c[..., 1] < y[1] - 0.01)
    return np.where(on, fn.TABLE_TOP - c[..., 2], -1.0)


def in_tray(c, path, size):
    """Depth below the tray's upper face of points inside it, -1 elsewhere."""
    out = np.full(c.shape[:2], -1.0)
    for k, (x, y, z, a, *_) in enumerate(path):
        d = c[k] - [x, y, z]
        u = d[:, 0] * np.cos(a) - d[:, 2] * np.sin(a)  # as bench_lean turns it, about +y
        w = d[:, 0] * np.sin(a) + d[:, 2] * np.cos(a)
        inside = (u < -0.004) & (u > -size[0] + 0.004) & (np.abs(d[:, 1]) < size[1] / 2 - 0.004) & (w < 0) & (w > -pb.THICK)
        out[k, inside] = -w[inside]
    return out


def main():
    files = [f for a in sys.argv[1:] for f in (sorted(Path(a).rglob("*.npz")) if Path(a).is_dir() else [Path(a)])]
    bad = 0
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            if "result" not in z or "cloth" not in z:
                continue
            c, r = z["cloth"].astype(float), json.loads(str(z["result"]))
            tray = in_tray(c, z["path"], z["tray"]) if "tray" in z else None
        d = under(c)
        n = (d > DEEP).sum(1)
        line = f"{f.stem}  points={c.shape[1]}  table={n[0]}/{n.max()}/{n[-1]}  deepest_mm={1000 * max(d.max(), 0):.1f}"
        if tray is not None:
            t = (tray > DEEP).sum(1)
            line += f"  in_tray={t[0]}/{t.max()}/{t[-1]}  tray_deepest_mm={1000 * max(tray.max(), 0):.1f}"
        bad += bool(n[-1])
        print(line + f"  cover={r.get('cover')}  spread_cm={r.get('spread_cm')}", flush=True)
    print(f"{len(files)} files, {bad} end with cloth more than 2 mm inside the table")


if __name__ == "__main__":
    main()
