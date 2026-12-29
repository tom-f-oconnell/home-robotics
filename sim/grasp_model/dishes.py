"""The dishes to grasp, and what a depth camera would see of them.

    python dishes.py --out outputs/clouds.npz              # points from all round each dish
    python dishes.py --out outputs/clouds_1view.npz --one-view   # from one head-height camera

Dish names are "simple:<type>" for the shapes in dish_unloading/items.py and
"<name>" for the realistic ones in dish_unloading/scanned.py. Points are in metres in the
item's own frame.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "sim" / "dish_unloading"))
from dish_unloading import items, scanned  # noqa: E402

SIMPLE = [f"simple:{t}" for t in items.ITEM_TYPES]
ALL = SIMPLE + list(scanned.DISHES)


def select(name: str) -> str:
    """Make scenes use this dish; returns its item type."""
    scanned.reset()
    if name.startswith("simple:"):
        return name.split(":")[1]
    scanned.use(name)
    return scanned.DISHES[name].type


def cloud(name: str, one_view: bool = False, n: int = 3500, seed: int = 0) -> np.ndarray:
    t = select(name)
    m = mujoco.MjModel.from_xml_string(
        '<mujoco><default><default class="item"/></default><asset>' + items.asset_xml() + "</asset><worldbody>"
        + items.item_xml("it", t, [0, 0, 0], [1, 0, 0, 0]) + "</worldbody></mujoco>")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    mid = m.stat.center.copy()
    size = 1.1 * m.stat.extent
    if one_view:  # a head camera about 60 cm away, looking 45 degrees down from the -y side
        eyes = [mid + 0.6 * np.array([0, -0.707, 0.707])]
    else:
        k = np.arange(40) + 0.5
        ph, th = np.arccos(1 - 2 * k / 40), np.pi * (1 + 5**0.5) * k
        eyes = mid + 0.6 * np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]
    group = np.array([1, 1, 1, 0, 0, 0], np.uint8)  # drawn surfaces only
    rng = np.random.default_rng(seed)
    pts = []
    for e in np.atleast_2d(eyes):
        z = (mid - e) / np.linalg.norm(mid - e)
        x = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.95 else np.array([1.0, 0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        k = 160 if one_view else 60
        u = (np.stack(np.meshgrid(np.arange(k), np.arange(k)), -1).reshape(-1, 2) + rng.random((k * k, 2))) / k - 0.5
        v = z * 0.6 + size * (u[:, :1] * x + u[:, 1:] * y)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        dist, gid = np.zeros(len(v)), np.zeros(len(v), np.int32)
        mujoco.mj_multiRay(m, d, e, v.ravel(), group, 1, -1, gid, dist, None, len(v), 5.0)
        pts.append((e + dist[:, None] * v)[gid >= 0])
    p = np.vstack(pts)
    scanned.reset()
    return p[rng.choice(len(p), n, replace=len(p) < n)].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/clouds.npz")
    ap.add_argument("--one-view", action="store_true")
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **{n: cloud(n, args.one_view) for n in ALL})
    print(f"{len(ALL)} dishes -> {args.out}")


if __name__ == "__main__":
    main()
