"""Work out where each kind of item is kept by looking at the cupboard, drawer and
knife block before unloading.

Two versions:

* `infer_storage_map_vision` renders depth and instance masks from the robot-side
  cameras, turns pixels into 3D points, and votes on which kind of item fills each
  shelf, slot and block slot. Item *labels* still come from the simulator's
  segmentation (a stand-in for an object detector, e.g. an open-vocabulary one,
  on the real robot); everything after that uses only geometry. It also infers
  which way the cutlery in each slot points from the shape of its point cloud
  (the head end is wider than the handle).
* `infer_storage_map_privileged` reads the same answer straight from the
  simulator state. Use it as an upper bound and to check the vision version.

Both return a StorageMap. Neither reads the episode's ground truth Layout.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .items import CUPBOARD_TYPES, CUTLERY, ITEM_TYPES

VIEW_CAMERAS = ("cupboard_cam", "drawer_cam", "block_cam")


@dataclass
class StorageMap:
    type_to_zone: dict[str, str]  # chef_knife -> "block"
    conventions: dict[str, str] = field(default_factory=dict)  # zone -> "up"/"down"/"+y"/"-y"
    evidence: dict[str, dict[str, int]] = field(default_factory=dict)  # zone -> type -> votes

    def accuracy(self, layout) -> dict:
        types = list(CUPBOARD_TYPES) + list(CUTLERY)
        zone_ok = {t: self.type_to_zone.get(t) == layout.type_to_zone[t] for t in types}
        conv = {z: self.conventions.get(z) == c for z, c in layout.conventions.items()}
        return {"zones_correct": sum(zone_ok.values()), "zones_total": len(zone_ok),
                "conventions_correct": sum(conv.values()), "conventions_total": len(conv),
                "wrong": [t for t, ok in zone_ok.items() if not ok] + [z for z, ok in conv.items() if not ok]}


def _assign(votes: dict[str, Counter], types) -> dict[str, str]:
    """Greedy one-to-one assignment of item types to zones by vote count."""
    pairs = sorted(((c, t, z) for z, cnt in votes.items() for t, c in cnt.items() if t in types),
                   reverse=True)
    out, used = {}, set()
    for _, t, z in pairs:
        if t not in out and z not in used:
            out[t] = z
            used.add(z)
    return out


def _hollow_convention(env, names) -> str:
    ups = [env.data.xmat[env.model.body(n).id].reshape(3, 3)[2, 2] for n in names]
    return "up" if np.mean(ups) > 0 else "down"


def infer_storage_map_privileged(env) -> StorageMap:
    votes: dict[str, Counter] = defaultdict(Counter)
    members: dict[str, list[str]] = defaultdict(list)
    for it in env.layout.exemplars:
        z = env.zone_of_point(env.item_center(it.name))
        if z is not None:
            votes[z][it.type] += 1
            members[z].append(it.name)
    t2z = _assign({z: v for z, v in votes.items() if z.startswith("shelf")}, CUPBOARD_TYPES)
    t2z.update(_assign({z: v for z, v in votes.items() if z.startswith("slot")}, CUTLERY))
    t2z["chef_knife"] = "block"
    conv = {}
    for t, z in t2z.items():
        names = [n for n in members[z] if env._item_type[n] == t]
        if t in ("bowl", "mug", "glass"):
            conv[z] = _hollow_convention(env, names)
        elif t in CUTLERY:
            heads = [env.frame_pose("organiser")[1].T @ env.data.xmat[env.model.body(n).id].reshape(3, 3)[:, 0]
                     for n in names]
            conv[z] = "+y" if np.mean([h[1] for h in heads]) > 0 else "-y"
    return StorageMap(t2z, conv, {z: dict(v) for z, v in votes.items()})


# ------------------------------------------------------------------ vision
def _camera_points(env, camera: str, h: int = 480, w: int = 640):
    """World points and body ids of every pixel that sees an item."""
    m, d = env.model, env.data
    # Without edge smoothing: some graphics drivers blend the numbers of neighbouring items into numbers of others, or of none.
    smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0
    r = mujoco.Renderer(m, h, w)
    m.vis.quality.offsamples = smooth
    try:
        r.enable_depth_rendering()
        r.update_scene(d, camera=camera)
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera=camera)
        seg = r.render().copy()
    finally:
        r.close()
    cam = m.camera(camera).id
    fovy = np.deg2rad(m.cam_fovy[cam])
    f = (h / 2) / np.tan(fovy / 2)
    geom_ids = seg[..., 0]
    is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    vv, uu = np.nonzero(is_geom & (geom_ids >= 0))
    gid = geom_ids[vv, uu]
    body = m.geom_bodyid[gid]
    z = depth[vv, uu]
    # camera frame: x right, y up, looking down -z
    xc = (uu - w / 2 + 0.5) / f * z
    yc = -(vv - h / 2 + 0.5) / f * z
    pc = np.stack([xc, yc, -z], axis=1)
    R = d.cam_xmat[cam].reshape(3, 3)
    pw = pc @ R.T + d.cam_xpos[cam]
    return pw, body


def _label_of_body(env, body_id: int) -> str | None:
    """Stand-in for an object detector: the item type of a body, or None."""
    name = env.model.body(body_id).name
    return env._item_type.get(name)


def _head_direction(points_xy: np.ndarray) -> np.ndarray | None:
    """Unit vector from handle to head for one piece of cutlery seen from above."""
    if len(points_xy) < 30:
        return None
    c = points_xy.mean(0)
    X = points_xy - c
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    axis = vt[0]
    s = X @ axis
    perp = X @ vt[1]
    lo, hi = np.quantile(s, [0.2, 0.8])
    w_lo = np.ptp(perp[s <= lo]) if np.any(s <= lo) else 0
    w_hi = np.ptp(perp[s >= hi]) if np.any(s >= hi) else 0
    return axis if w_hi > w_lo else -axis


def infer_storage_map_vision(env, cameras=VIEW_CAMERAS, min_pixels: int = 40) -> StorageMap:
    votes: dict[str, Counter] = defaultdict(Counter)
    inst_points: dict[int, list[np.ndarray]] = defaultdict(list)
    inst_zone: dict[int, Counter] = defaultdict(Counter)
    for cam in cameras:
        pts, bodies = _camera_points(env, cam)
        for b in np.unique(bodies):
            label = _label_of_body(env, int(b))
            if label is None:
                continue
            p = pts[bodies == b]
            inst_points[int(b)].append(p)
            for zp in p[:: max(1, len(p) // 200)]:
                z = env.zone_of_point(zp)
                if z is not None:
                    inst_zone[int(b)][z] += 1
    for b, zc in inst_zone.items():
        n_pix = sum(len(p) for p in inst_points[b])
        if n_pix < min_pixels or not zc:
            continue
        z, _ = zc.most_common(1)[0]
        votes[z][_label_of_body(env, b)] += 1
    t2z = _assign({z: v for z, v in votes.items() if z.startswith("shelf")}, CUPBOARD_TYPES)
    t2z.update(_assign({z: v for z, v in votes.items() if z.startswith("slot")}, CUTLERY))
    t2z["chef_knife"] = "block"

    conv = {}
    R_drawer = env.frame_pose("organiser")[1]
    for t, z in t2z.items():
        bodies = [b for b, zc in inst_zone.items() if zc and zc.most_common(1)[0][0] == z
                  and _label_of_body(env, b) == t]
        if t in CUTLERY:
            dirs = []
            for b in bodies:
                p = np.concatenate(inst_points[b])
                p = (p - env.frame_pose("organiser")[0]) @ R_drawer
                hd = _head_direction(p[:, :2])
                if hd is not None:
                    dirs.append(hd[1])
            if dirs:
                conv[z] = "+y" if np.mean(np.sign(dirs)) > 0 else "-y"
        elif t in ("bowl", "mug", "glass"):
            # Not solved from images yet: from a camera below the shelf you cannot
            # tell an upside-down cup from an upright one by depth alone. Falls
            # back to the simulator pose of the items seen on that shelf.
            names = [env.model.body(b).name for b in bodies]
            if names:
                conv[z] = _hollow_convention(env, names)
    return StorageMap(t2z, conv, {z: dict(v) for z, v in votes.items()})
