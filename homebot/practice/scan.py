"""Photograph a dish from around with a wrist camera, for a 3D model of it.

    python -m homebot.practice.scan mug --robot pitch --data ~/practice      # stand-in

The dish stands on the counter and the hand carries the camera over and round it. Every
picture is saved with its depth and camera pose, and all of them in transforms.json, the
format that Nerfstudio and most Gaussian splatting tools read (COLMAP can take the pictures
alone). One place at the counter shows only the near side: turn the dish a third of a turn
between --parts. Each part has its own frame, so join them in the photogrammetry program.

Worth doing for opaque things with a pattern or a glaze that the program can hold on to, and
for the dishwasher's racks. Clear glass, shiny cutlery and plain white plates come out badly:
measure those with calipers and use a simple shape, or dust them with something that washes off.

size() fuses the depth pictures into points and measures the dish, as a check that the poses
are right and to fill in the sizes the dish finder needs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .record import code_version, save_frame, write_json
from .robot_api import OnlySensors, Stopped


def looking_at(target, azimuth, elevation, distance):
    """Camera pose (position, axes right/down/forward as columns) on a sphere round target."""
    d = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    f = -d
    right = np.cross(f, [0, 0, 1.0])
    right = right / np.linalg.norm(right) if np.linalg.norm(right) > 1e-3 else np.array([1.0, 0, 0])
    return target + distance * d, np.stack([right, np.cross(f, right), f], axis=1)


def mounted(robot, hand):
    """Where the camera sits on the hand (position and axes in the hand's frame)."""
    fr, (p, R) = robot.look(f"{hand}_wrist"), robot.hand_pose(hand)
    return R.T @ (fr.pos - p), R.T @ fr.R


def view_pose(robot, hand, mount, target, azimuth, elevation, distance):
    """A reachable hand pose from which its camera looks at target, or None. In degrees."""
    pos, Rc = looking_at(np.asarray(target, float), np.radians(azimuth), np.radians(elevation), distance)
    for flip in (1, -1):  # the camera may be upside down
        R = Rc @ np.diag([flip, flip, 1]) @ mount[1].T
        pose = (pos - R @ mount[0], R)
        if robot.reachable(hand, [pose]):
            return pose
    return None


def scan(robot, target, folder, hands=("right", "left"), distance=0.30, elevations=(25, 40, 55, 75), step=20, meta=None):
    """Take every view of the grid that a hand can reach from here. Returns the list saved."""
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=False)
    target = np.asarray(target, float)
    saved = []
    robot.rest()
    mount = {h: mounted(robot, h) for h in hands}
    for h in hands:
        for k, el in enumerate(elevations):
            az = np.arange(0, 360, step)
            for a in az if k % 2 == 0 else az[::-1]:
                if any(s["elevation"] == el and s["azimuth"] == int(a) for s in saved):
                    continue
                pose = view_pose(robot, h, mount[h], target, a, el, distance)
                if pose is None:
                    continue
                try:
                    if robot.move(h, pose, 1.0, straight=False) > 0.02 and robot.move(h, pose, 1.0, straight=False) > 0.02:
                        continue  # held up on the way: the dish wouldn't be in the picture
                except Stopped:
                    continue
                robot.wait(0.3)
                fr = robot.look(f"{h}_wrist")
                name = f"{len(saved):03d}"
                save_frame(folder / "images", name, fr)
                saved.append(dict(name=name, hand=h, azimuth=int(a), elevation=int(el), f=fr.f, pos=fr.pos, R=fr.R, shape=fr.depth.shape))
        robot.rest()
    frames = []
    for v in saved:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = v["R"] * [1, -1, -1], v["pos"]  # these tools have y up and look along -z
        frames.append(dict(file_path=f"images/{v['name']}.png", depth_file_path=f"images/{v['name']}_depth.png", transform_matrix=T,
                           azimuth=v["azimuth"], elevation=v["elevation"]))
    if saved:
        h, w = saved[0]["shape"]
        write_json(folder / "transforms.json", dict(camera_model="PINHOLE", fl_x=saved[0]["f"], fl_y=saved[0]["f"], cx=w / 2, cy=h / 2, w=w, h=h,
                                                    frames=frames, target=target, code=code_version(), when=time.strftime("%Y-%m-%d %H:%M"), **(meta or {})))
    return saved


def points(folder, floor, radius=0.20, tall=0.35):
    """Depth readings on the dish from all pictures (home frame)."""
    from .record import load_frame

    t = json.loads((Path(folder) / "transforms.json").read_text())
    c, out = np.array(t["target"]), []
    for f in t["frames"]:
        fr = load_frame(Path(folder) / "images", Path(f["file_path"]).stem)
        p = fr.points(np.ones(fr.depth.shape, bool))
        out.append(p[(np.hypot(*(p[:, :2] - c[:2]).T) < radius) & (p[:, 2] > floor + 0.006) & (p[:, 2] < floor + tall)])
    return np.concatenate(out) if out else np.zeros((0, 3))


def depth_share(folder) -> float:
    """How much of the middle of the pictures has depth. Near 1 with a depth camera; two ordinary
    cameras side by side can't match things as near as the wrist gets."""
    from .record import load_frame

    t = json.loads((Path(folder) / "transforms.json").read_text())
    out = []
    for f in t["frames"]:
        d = load_frame(Path(folder) / "images", Path(f["file_path"]).stem).depth
        h, w = d.shape
        out.append((d[h // 3: 2 * h // 3, w // 3: 2 * w // 3] > 0).mean())
    return float(np.median(out)) if out else 0.0


def size(p, floor, voxel=0.003):
    """Height and radius of a round dish from its points: the largest connected lump of them
    (the robot's own arm or another dish may be in some pictures), and a circle through its
    outside that a handle doesn't pull off centre."""
    from scipy import ndimage

    v, n = np.unique(np.floor(p / voxel).astype(int), axis=0, return_counts=True)
    v = v[n >= max(2, np.quantile(n, 0.3))]
    grid = np.zeros(np.ptp(v, axis=0) + 1, bool)
    at = tuple((v - v.min(0)).T)
    grid[at] = True
    lab = ndimage.label(grid, np.ones((3, 3, 3)))[0][at]
    v = v[lab == np.bincount(lab).argmax()] * voxel + voxel / 2
    xy, w = v[:, :2], np.ones(len(v))
    for _ in range(20):
        A = np.c_[2 * xy, np.ones(len(xy))]
        k = np.linalg.lstsq(A * w[:, None], (xy ** 2).sum(1) * w, rcond=None)[0]
        mid = k[:2]
        r = np.hypot(*(xy - mid).T)
        w = np.exp(-0.5 * ((r - np.sqrt(max(k[2] + mid @ mid, 1e-9))) / 0.006) ** 2)
    return dict(height=float(np.quantile(v[:, 2], 0.99) - floor), radius=float(np.average(r, weights=w)), reach=float(np.quantile(r, 0.995)), centre=mid.round(4).tolist(), voxels=len(v))


def write_ply(path, p):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(p)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
        np.savetxt(f, p, fmt="%.4f")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item")
    ap.add_argument("--robot", default="tall_stock_gripper")
    ap.add_argument("--data", type=Path, default=Path("practice_data"))
    ap.add_argument("--home", type=Path, default=Path(__file__).parent / "homes" / "dishes_example.yaml")
    ap.add_argument("--name", default=None)
    ap.add_argument("--step", type=int, default=30, help="degrees between views round the dish")
    a = ap.parse_args()
    from . import standin
    from .dishes import ITEM_TYPES, g
    from .stations import Home

    home = Home.load(a.home)
    c = home.stations["counter"]
    at = np.array([c.center[0], c.lo()[1] + 0.13, c.floor])
    real = standin.dish_stand_in(home, a.item, a.robot, start=(at + [0, 0, 0.002], np.eye(3)))
    robot = OnlySensors(real)
    base = robot.stand_for("right", [(at + [0, 0, 0.25], g.tcp_frame([0, 0, -1.0], [0, 1.0, 0]))], at[:2])
    robot.drive(base or home.options["look_from"])
    folder = a.data / "scans" / (a.name or time.strftime("%Y%m%d_%H%M%S_") + a.item)
    s = scan(robot, at + [0, 0, 0.05], folder, step=a.step, meta=dict(item=a.item, robot=a.robot))
    az = sorted({v["azimuth"] for v in s})
    print(f"{len(s)} pictures from {len(az)} directions round the dish: {az}")
    if s:
        share = depth_share(folder)
        if share < 0.5:
            print(f"not measured: only {share:.0%} of the middle of the pictures has depth (too close for two ordinary cameras). "
                  "The pictures and camera poses are fine for photogrammetry; measure the dish by hand.")
        else:
            p = points(folder, c.floor)
            write_ply(folder / "points.ply", p[:: max(1, len(p) // 60000)])
            print("measured:", size(p, c.floor), " catalogue:", ITEM_TYPES[a.item].dims)
    print(folder)


if __name__ == "__main__":
    main()
