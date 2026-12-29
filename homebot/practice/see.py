"""What a session reads out of the robot's own pictures: is something there, where could it be
grabbed, is it in the hand, did it arrive. Works on vision.camera.Frame, from a real camera or
the stand-in's.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot"))
from vision.camera import Frame  # noqa: E402,F401

from .stations import CELL, Station  # noqa: E402


def steady(robot, camera, n=4):
    """Several depth pictures averaged: stereo depth flickers by a centimetre at 1.2 m, about
    as much as a thin shirt is thick."""
    frames = [robot.look(camera) for _ in range(n)]
    d = np.array([f.depth for f in frames])
    ok = (d > 0).sum(0)
    med = np.nanmedian(np.where(d > 0, d, np.nan), axis=0) if (ok > 0).all() else _nanmedian(d)
    f = frames[-1]
    return Frame(f.rgb, np.where(ok > n // 2, med, 0.0), f.f, f.pos, f.R)


def _nanmedian(d):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nan_to_num(np.nanmedian(np.where(d > 0, d, np.nan), axis=0))


def biggest_patch(on) -> np.ndarray:
    """Only the patches of at least 25 joined cells (25 cm2); specks are depth noise."""
    import cv2

    n, lab, stats, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=4)
    return np.isin(lab, [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= 25])


def beside(own, share=1 / 80) -> np.ndarray:
    """The robot's own outline, widened by a share of the picture's width. Matching two pictures
    smears the arm's depth over what is next to it: up to 150 false readings under an empty hand
    in a 640 x 360 picture, of which up to 64 were left with 1/80 (8 pixels)."""
    import cv2

    k = 2 * int(np.ceil(own.shape[1] * share)) + 1
    return cv2.dilate(own.astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def hanging(fr, hand_pos, clear_of: float, radius=0.15, below=(0.025, 0.30), own=None) -> int:
    """Depth readings on something hanging from a hand that points down: under the fingertips,
    and higher than `clear_of` (whatever lies below). own: where the robot sees itself."""
    p = fr.points(np.ones(fr.depth.shape, bool) if own is None else ~beside(own))
    near = np.hypot(*(p[:, :2] - hand_pos[:2]).T) < radius
    z = p[:, 2]
    return int((near & (z < hand_pos[2] - below[0]) & (z > max(hand_pos[2] - below[1], clear_of))).sum())


def gained(before, after, i, j, r=8) -> float:
    """Mean rise (m) of a height map within r cells of (i, j)."""
    a, b = np.ogrid[: before.shape[0], : before.shape[1]]
    d = (after - before)[(a - i) ** 2 + (b - j) ** 2 <= r * r]
    d = d[~np.isnan(d)]
    return float(np.clip(d, -0.2, 0.2).mean()) if len(d) else 0.0


def volume(station: Station, h) -> float:
    """Litres between the station's floor and what lies on it (cells not seen are skipped)."""
    return float(np.nansum(np.clip(h - station.floor, 0, None)) * CELL * CELL * 1000)


def relief(h):
    """(slope x, slope y, height above the 5 cm around) for each cell of a height map."""
    import cv2

    seen = ~np.isnan(h)
    w = seen.astype(np.float32)
    v = np.where(seen, h, 0).astype(np.float32)
    k = (11, 11)
    mean = cv2.blur(v, k) / np.maximum(cv2.blur(w, k), 1e-3)
    full = np.where(seen, h, mean).astype(np.float32)
    sm = cv2.GaussianBlur(full, (5, 5), 1.2)
    gx, gy = np.gradient(sm, CELL)
    return gx, gy, full - mean
