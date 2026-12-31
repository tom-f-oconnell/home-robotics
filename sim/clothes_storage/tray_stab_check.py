"""Did cloth faces go through the pressing fingertips or the tray in recordings of tray_bench.py? The simulator by default keeps
only the cloth's corners out of them, so a finger or the tray's edge can cut through between corners and drag the cloth along.

    python sim/clothes_storage/tray_stab_check.py carry_runs/hold_*/with

One line per recording: triangles that reach over 1 mm into the fingertips / into the tray, at worst and at the end, and how deep at worst.
"""

import argparse
import json
from pathlib import Path

import numpy as np

THICK, TIP = 0.006, 0.03  # m: plate_bench.THICK, tray_bench's --press
n = 8
BARY = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)]) / n


def depth(q, half):
    """How far the points q (in the box's frame, from its middle) are inside it."""
    return (half - np.abs(q)).min(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    for folder in ap.parse_args().folders:
        for f in sorted(folder.glob("*.npz")):
            with np.load(f) as z:
                if "tray" not in z:
                    continue
                cloth, path, tris, (L, W), gx = z["cloth"].astype(float), z["path"], z["tris"], z["tray"], float(z["grip_x"])
                r = json.loads(str(z["result"]))
            found = []
            for c, (x, y, zt, a, h) in zip(cloth, path):
                pts = np.einsum("kb,nbd->nkd", BARY, c[tris])
                tip = depth(pts - [gx, 0, h + 0.02], np.array([0.01, TIP / 2, 0.02])).max(1)
                q = pts - [x, y, zt]
                u = np.stack([q[..., 0] * np.cos(a) - q[..., 2] * np.sin(a), q[..., 1], q[..., 0] * np.sin(a) + q[..., 2] * np.cos(a)], -1)
                tray = depth(u + [L / 2, 0, THICK / 2], np.array([L / 2, W / 2, THICK / 2])).max(1)
                found.append([(tip > 0.001).sum(), (tray > 0.001).sum(), 1000 * tip.max(), 1000 * tray.max()])
            t = np.array(found)
            print(f"{f.stem}: spread_cm={r['spread_cm']}  hold={r.get('hold', False)}  fingertips worst {t[:, 0].max():.0f}, end {t[-1, 0]:.0f}, {max(0, t[:, 2].max()):.1f} mm deep"
                  f"   tray worst {t[:, 1].max():.0f}, end {t[-1, 1]:.0f}, {max(0, t[:, 3].max()):.1f} mm deep", flush=True)


if __name__ == "__main__":
    main()
