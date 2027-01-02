"""Which floor of the mapped home is hard and which is carpet or a rug, from the pictures taken while mapping.

    layer = soft_floor(shots, poses, state, x0)     # grid like state: UNSEEN, HARD, SOFT
    rugs(layer, x0)                                 # patches of soft floor with hard floor round them: [(middle, size)]

The pictures are judged by robot/vision/floor_kind.py, a room at a time, since it compares each piece with the room's surest hard floor.
It only counts what was seen from nearer than about 1.7 m, so after mapping part of the floor is UNSEEN: keep that dry, or go and look.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])) if p not in sys.path]
from floor_map import CELL, FREE, TAKEN, level, points
from slam import compose

UNSEEN, HARD, SOFT = 0, 1, 2
DOOR = 0.52  # m: floor nearer to a wall than this on both sides is a doorway, not part of a room
SMALLEST_ROOM = 1.5  # m2
NEAR = 2.0  # m: no picture from further off says anything
EVERY = 2  # of the finder's pieces of floor, 12 cm apart, every second one each way: a quarter of the work, and they still overlap
MOST = 0.15, 12.0  # m2: what is called a rug; larger soft floor is a carpeted room


def rooms(state, top, wall=1.6):
    """Each free cell's room, 1, 2, ..., by where the walls come close together: 0 for what isn't free. top: highest thing seen in each cell."""
    from scipy import ndimage as nd

    free = state == FREE
    walls = (state == TAKEN) & (top > wall)
    wide = nd.distance_transform_edt(~walls) * CELL
    core, n = nd.label((free | (state == TAKEN)) & ~walls & (wide > DOOR))
    size = nd.sum(np.ones_like(core), core, np.arange(n + 1)) * CELL**2
    core[(size < SMALLEST_ROOM)[core]] = 0
    if not core.any():
        return free.astype(int)
    i = nd.distance_transform_edt(core == 0, return_distances=False, return_indices=True)
    out = core[tuple(i)]
    out[~free] = 0
    return np.unique(out, return_inverse=True)[1].reshape(out.shape) if (out == 0).any() else out


def frame_of(shot, pose):
    """A picture as floor_kind.py wants it: the camera in the map's frame, with the floor that the picture itself shows at height 0."""
    from vision.camera import Frame

    p, R = shot.cam
    depth = shot.depth / 1000.0  # kept in mm
    q, z = points(depth, shot.f, shot.cam)
    a, b, c = level(q, z)
    c_, s_ = np.cos(pose[2]), np.sin(pose[2])
    turn = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1.0]])
    n = np.array([-b, -c, 1.0]) / np.sqrt(1 + b * b + c * c)  # the floor's upright, in the robot's frame
    x = np.array([1.0, 0, 0]) - n[0] * n
    x /= np.linalg.norm(x)
    flat = np.stack([x, np.cross(n, x), n])
    pos = flat @ (np.asarray(p, float) - [0, 0, a])
    return Frame(shot.rgb, depth, shot.f, turn @ pos + [pose[0], pose[1], 0], turn @ flat @ R)


def bare(frame, free, x0):
    """Which pixels show floor: flat by depth, and bare on the map."""
    import cv2

    h, w = frame.depth.shape
    v, u = np.mgrid[0:h, 0:w]
    ray = np.stack([(u - w / 2 + 0.5) / frame.f, (v - h / 2 + 0.5) / frame.f, np.ones((h, w))], -1) @ frame.R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ray[..., 2] < -0.05, -frame.pos[2] / ray[..., 2], np.inf)
    ok = (t < NEAR * 1.5) & (np.abs(frame.depth - t) < 0.03 + 0.05 * np.minimum(t, 9))
    t = np.where(ok, t, 0)
    ij = np.floor((frame.pos[:2] + t[..., None] * ray[..., :2] - x0) / CELL).astype(int).clip(0, free.shape[0] - 1)
    ok &= free[ij[..., 1], ij[..., 0]]
    return cv2.erode(cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), np.ones((7, 7), np.uint8)) > 0


def soft_floor(shots, poses, state, x0, top, log=None):
    from vision.floor_kind import STEP, FloorKind

    free, of = state == FREE, rooms(state, top)
    out = np.zeros(state.shape, np.uint8)
    at = {k: np.asarray(poses[k], float) for k in poses if k in shots}
    for r in range(1, of.max() + 1):
        it = of == r
        ij = np.argwhere(it)
        if len(ij) * CELL**2 < 0.5:
            continue
        a, b = ij.min(0), ij.max(0) + 1
        kinds = FloorKind((x0 + a[1] * CELL, x0 + a[0] * CELL), (b[1] - a[1], b[0] - a[0]), CELL)
        mid = x0 + (ij[::11, ::-1] + 0.5) * CELL
        mine = lambda q: it[tuple(np.floor((np.asarray(q)[:, ::-1] - x0) / CELL).astype(int).clip(0, it.shape[0] - 1).T)]  # noqa: E731, B023
        away = {k: np.hypot(*(mid - p[:2]).T) for k, p in at.items()}
        for k in sorted((k for k in at if away[k].min() < NEAR), key=lambda k: -np.exp(-away[k]).sum()):  # those in the middle of the room first
            f = frame_of(shots[k], at[k])
            kinds.look(f, bare(f, it, x0), ask=lambda q, k=kinds: mine(q) & (np.round((np.asarray(q) - k.xy0) / STEP).astype(int) % EVERY == 0).all(1))  # noqa: B023
        here = it[a[0]:b[0], a[1]:b[1]]
        g = lambda x: np.asarray(x).reshape(kinds.shape).T  # noqa: E731, B023
        flat = here.T.ravel()
        if not (kinds.weight > 0).any():
            continue
        seen, hard = g(kinds.seen()), g(kinds.hard(floor=flat))
        part = out[a[0]:b[0], a[1]:b[1]]
        part[here & seen] = SOFT
        part[here & seen & hard] = HARD
        if log:
            log(f"room {r}: {it.sum() * CELL**2:.1f} m2, {np.isin(out[it], (HARD, SOFT)).mean():.0%} judged, {(out[it] == SOFT).sum() * CELL**2:.1f} m2 of it soft")
    return out


def rugs(layer, x0):
    """Patches of soft floor of a rug's size: [(middle (x, y), size (x, y))] in the map's frame, largest first."""
    from scipy import ndimage as nd

    lb, n = nd.label(nd.binary_opening(layer == SOFT, np.ones((3, 3))))
    out = []
    for s in nd.find_objects(lb):
        k = lb[s].max() if s else 0
        area = (lb == lb[s][lb[s] > 0][0]).sum() * CELL**2 if k else 0
        if MOST[0] <= area <= MOST[1]:
            lo, hi = np.array([s[1].start, s[0].start]), np.array([s[1].stop, s[0].stop])
            out.append((x0 + (lo + hi) / 2 * CELL, (hi - lo) * CELL))
    return sorted(out, key=lambda r: -np.prod(r[1]))
