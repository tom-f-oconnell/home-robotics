"""How LeHome's demonstrations hold cloth: the hand at every grasp, without the arm.

    python sim/laundry_folding/lehome_grasps.py            # needs pandas and pyarrow; about 55 MB

LeHome's released demonstrations (huggingface.co/datasets/lehome/dataset_challenge_merged,
Apache-2.0: 1,000 episodes, 25 on each of 40 garments) hold only the joint angles of its two
SO-101 arms and camera pictures. This turns the joint angles into hand positions and finds
each time a gripper closes low over the table and carries something. What is left is a list
of grasps that means something for another robot: where, how high, facing which way, how far
open, how far and how high carried, and from what height let go. Written to --out as CSV.

The joint frames are those of the robot file LeHome simulates (so101_follower_good.usd) and
the arms stand where its task puts them (garment_bi_cfg_v2.py). Checked by drawing the hand
positions into LeHome's own top-camera pictures: they land on the fingertips.

SO-101's gripper is a fixed jaw with one that swings shut against it, so "opening direction"
is from the fixed fingertip to the moving one just before closing.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://huggingface.co/datasets/lehome/dataset_challenge_merged/resolve/main/four_types_merged/"
CACHE = Path(os.environ.get("LEHOME_DEMO_CACHE", Path.home() / ".cache" / "lehome_demos"))
# parent frame -> joint frame: position (m), quaternion (w, x, y, z); each joint turns about its z
JOINTS = [((0.0207909, -0.0230745, 0.0948817), (0, -0.7071, -0.7071, 0)),
          ((-0.0303992, -0.0182778, -0.0542), (0.5, -0.5, -0.5, -0.5)),
          ((-0.11257, -0.028, 0), (0.7071, 0, 0, 0.7071)),
          ((-0.1349, 0.0052, 0), (0.7071, 0, 0, -0.7071)),
          ((0, -0.0611, 0.0181), (0, 0, 0.7071, 0.7071)),
          ((0.0202, 0.0188, -0.0234), (0.7071, 0.7071, 0, 0))]
ARMS = {"left": (-0.23, -0.25, 0.5), "right": (0.23, -0.25, 0.5)}  # both turned to face +y
FIXED_TIP = np.array([-0.0100, -0.0002, -0.1035])  # in the gripper's frame
MOVING_TIP = np.array([-0.0093, -0.081, 0.019])  # in the moving jaw's frame
TABLE = 0.5245  # m, the lowest the fingertips go
SHUT = 0.022  # m between the fingertips: closer counts as closed


def _fetch(rel):
    dst = CACHE / Path(rel).name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(BASE_URL + rel, headers={"User-Agent": "home-robotics-sim"})
        with urllib.request.urlopen(req, timeout=120) as r:
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(r.read())
        tmp.replace(dst)
    return dst


def _rot(q):
    w, x, y, z = np.array(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def fingertips(q, arm):
    """Joint angles (n, 6), rad -> fixed tip, moving tip (n, 3), and the way the gripper points."""
    R = np.tile(np.diag([-1.0, -1.0, 1.0]), (len(q), 1, 1))
    p = np.tile(np.array(ARMS[arm]), (len(q), 1))
    for k, (t, r) in enumerate(JOINTS):
        c, s, o, i = np.cos(q[:, k]), np.sin(q[:, k]), np.zeros(len(q)), np.ones(len(q))
        turn = np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, i], -1)], -2)
        p = p + R @ np.array(t)
        R = R @ _rot(r) @ turn
        if k == 4:
            fixed, points = p + R @ FIXED_TIP, -R[:, :, 2]
    return fixed, p + R @ MOVING_TIP, points


def grasps():
    import pandas as pd

    d = pd.read_parquet(_fetch("data/chunk-000/file-000.parquet"), columns=["observation.state", "episode_index"])
    state, episode = np.stack(d["observation.state"]), d["episode_index"].to_numpy()
    names = [n for n, eps in json.loads(_fetch("meta/garment_info.json").read_text()).items() for _ in eps]
    rows = []
    for ep, name in enumerate(names):
        s = state[episode == ep]
        for arm, o in (("left", 0), ("right", 6)):
            a, b, points = fingertips(s[:, o:o + 6], arm)
            gap, mid, low = np.linalg.norm(a - b, axis=1), (a + b) / 2, np.minimum(a[:, 2], b[:, 2])
            shut = gap < SHUT
            t = 1
            while t < len(s):
                if not shut[t] or shut[t - 1]:
                    t += 1
                    continue
                start, wide = t, t
                while t < len(s) and shut[t]:
                    t += 1
                end = min(t, len(s) - 1)
                while wide > 0 and not shut[wide - 1]:
                    wide -= 1
                carry = (mid[end] - mid[start])[:2]
                moved = np.linalg.norm(mid[start:t] - mid[start], axis=1).max()
                if low[start] > TABLE + 0.02 or moved < 0.05 or np.linalg.norm(carry) < 0.01:
                    continue  # closing in the air, or not carrying
                opening = (b - a)[max(start - 3, 0), :2]
                along = abs(opening @ carry) / np.linalg.norm(opening) / np.linalg.norm(carry)
                rows.append(dict(
                    episode=ep, garment=name, kind=name.split("_Seen")[0].lower(), arm=arm, start_frame=start,
                    end_frame=end, x=mid[start, 0], y=mid[start, 1], drop_x=mid[end, 0], drop_y=mid[end, 1],
                    tip_above_table_mm=(low[start] - TABLE) * 1000, opening_cm=gap[wide:start].max() * 100,
                    yaw_deg=np.degrees(np.arcsin(np.clip(along, 0, 1))),  # 0: opens across the carry, 90: along it
                    lean_deg=np.degrees(np.arccos(np.clip(-points[start, 2], -1, 1))),
                    carry_cm=np.linalg.norm(carry) * 100, rise_cm=(mid[start:t, 2].max() - mid[start, 2]) * 100,
                    seconds=(end - start) / 30, let_go_cm=(low[end] - TABLE) * 100,
                    lean_at_let_go_deg=np.degrees(np.arccos(np.clip(-points[end, 2], -1, 1)))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("fold_runs/lehome_grasps.csv"))
    a = ap.parse_args()
    g = grasps()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    g.to_csv(a.out, index=False, float_format="%.4f")
    cols = list(g.columns[10:])
    print(f"{len(g)} grasps in {g.episode.nunique()} episodes -> {a.out}\n")
    print("median by garment type\n", g.groupby("kind")[cols].median().round(1).T.to_string())
    print("\nspread over all\n", g[cols].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(1).T.to_string())


if __name__ == "__main__":
    main()
