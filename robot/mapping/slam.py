"""Where the robot is, and where it took each picture, by RTAB-Map (slam/build.sh installs it).

    s = Slam("home.db", "new")                     # "extend" goes on with a map, "locate" only finds the way in one
    fix = s.add(rgb, depth, f, cam, odom, sd)      # Fix: corrected pose, and which earlier picture it recognised
    s.poses()                                      # {number of the picture: (x, y, yaw)}, all corrected so far
    s.close()

The wheels' odometry goes in with every picture. Between pictures the robot goes by its wheels from the last Fix.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PARAMS = {
    "Rtabmap/DetectionRate": "0",  # we choose when a picture is worth adding
    "RGBD/LinearUpdate": "0", "RGBD/AngularUpdate": "0",
    "Reg/Force3DoF": "true",  # a robot on a level floor
    "Reg/Strategy": "0",  # match pictures, not clouds: stereo depth is too rough for the latter
    "RGBD/NeighborLinkRefining": "true",  # correct the wheels by what both pictures show
    "RGBD/ProximityBySpace": "true", "RGBD/ProximityMaxGraphDepth": "0",
    "RGBD/OptimizeMaxError": "3",  # refuse a recognition that would bend the map more than the wheels allow
    "Vis/MinInliers": "25", "Vis/MaxDepth": "5", "Vis/FeatureType": "8", "Kp/DetectorStrategy": "8", "Kp/MaxFeatures": "800",
    "Kp/MaxDepth": "5", "Vis/MaxFeatures": "1500", "Vis/EstimationType": "1", "Vis/PnPReprojError": "2",
    "Mem/STMSize": "10", "Mem/ImagePreDecimation": "1", "Mem/NotLinkedNodesKept": "false",
}


def compose(a, b):
    """Level poses (x, y, yaw): b as seen from a, in a's frame's frame."""
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def inverse(a):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Fix:
    id: int
    pose: np.ndarray  # x, y, yaw on the map
    seen: int  # the earlier picture it recognised, 0 if none
    inliers: int


def server() -> Path:
    p = Path(os.environ.get("HOMEBOT_RTABMAP", Path.home() / ".cache/home-robotics/rtabmap")) / "build/rtab_server"
    if not p.exists():
        raise FileNotFoundError(f"{p}: run robot/mapping/slam/build.sh first")
    return p


class Slam:
    def __init__(self, db, how="new", **params):
        self.p = subprocess.Popen([str(server())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        for k, v in (PARAMS | params).items():
            self._ask(f"param {k} {v}")
        self._ask(f"open {db} {how}")
        self.n = 100000 if how != "new" else 0  # numbers of its own for new pictures
        self.last = None

    def _ask(self, line, *blobs):
        self.p.stdin.write(line.encode() + b"\n" + b"".join(blobs))
        self.p.stdin.flush()
        a = self.p.stdout.readline().decode().split()
        if not a or a[0] == "what:":
            raise RuntimeError(f"rtab_server: {' '.join(a) or 'died'} at {line[:60]}")
        return a

    def add(self, rgb, depth, f, cam, odom, sd=(0.02, 0.02)) -> Fix:
        """cam = (pos, R) of the camera in the robot's frame (R: x right, y down, z ahead); odom: the wheels' (x, y, yaw);
        sd: how far off (m, rad) the wheels may be since the last picture."""
        self.n += 1
        h, w = depth.shape
        L = np.hstack([cam[1], np.asarray(cam[0])[:, None]]).ravel()
        mm = np.clip(np.nan_to_num(depth) * 1000, 0, 65535).astype(np.uint16)
        nums = [self.n, self.n, w, h, f, f, w / 2 - 0.5, h / 2 - 0.5, *L, *odom, max(sd[0], 1e-3), max(sd[1], 1e-3)]
        a = self._ask("add " + " ".join(f"{x:.9g}" for x in nums), np.ascontiguousarray(rgb[..., ::-1]).tobytes(), mm.tobytes())
        self.last = Fix(self.n, np.array([float(x) for x in a[5:8]]), int(a[2]) or int(a[3]), int(a[4]))
        return self.last

    def poses(self) -> dict:
        a = self._ask("poses")
        v = np.array(a[2:], float).reshape(-1, 4)
        return {int(r[0]): r[1:] for r in v}

    def close(self):
        if self.p.poll() is None:
            try:
                self._ask("close")
            finally:
                self.p.stdin.close()
                self.p.wait(30)
