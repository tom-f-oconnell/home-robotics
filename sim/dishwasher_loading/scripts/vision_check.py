"""How well the head camera finds dishes: scatter one of each kind on the counter, look
once, and compare with the simulator. No arm moves.

    MUJOCO_GL=egl python sim/dishwasher_loading/scripts/vision_check.py --robots tall_stock_gripper pitch --seeds 0 1
    ... --scanned        # textured scans of real dishes instead of simple shapes
    ... --perfect-camera # no depth faults, camera exactly where the robot thinks it is
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore", category=UserWarning)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from dishwasher_loading import seeing  # noqa: E402
from dishwasher_loading.seeing import ITEM_TYPES, VIEW, VIEW_LIFT, Camera, Locator, detector, scene, variants  # noqa: E402

LOOKS = [  # sets of scans, one per seed in turn
    ("dinner_plate_ruby_ring", "side_plate_turquoise", "bowl_patterned", "mug_white_yellow", "glass_tapered",
     "fork_red", "spoon_red", "table_knife_red"),
    ("dinner_plate_red", "side_plate_turquoise", "bowl_turquoise", "mug_tall_red", "glass_faceted",
     "fork_red", "spoon_red", "table_knife_red"),
    ("dinner_plate_ruby_ring", "side_plate_turquoise", "bowl_white", "mug_enamel_red", "glass_tall",
     "fork_red", "spoon_red", "table_knife_red"),
]


def scatter(rng, types):
    """Random places without overlaps, big things first."""
    items, taken = [], []
    size = {t: (ITEM_TYPES[t].dims[0] if ITEM_TYPES[t].kind == "plate" else
                max(ITEM_TYPES[t].dims[:2]) + 0.02 if ITEM_TYPES[t].kind == "hollow" else 0.03) for t in types}
    for t in sorted(types, key=lambda t: -size[t]):
        s = ITEM_TYPES[t]
        cut = s.kind == "cutlery"
        half = 0.4 * s.dims[0] if cut else 0.0
        for _ in range(3000):
            yaw = rng.uniform(-np.pi, np.pi)
            ax = np.array([np.cos(yaw), np.sin(yaw)])
            r = size[t]
            c = rng.uniform([-1.0 + r + half, r + half], [-0.32 - r - half, 0.52 - r])
            pts = c + np.linspace(-half, half, 5 if cut else 1)[:, None] * ax
            if all(np.linalg.norm(pts[:, None] - q[None], axis=-1).min() > r + rq + 0.008 for q, rq in taken):
                break
        else:
            continue  # no room
        taken.append((pts, r))
        z = scene.COUNTER_Z + (s.dims[1] / 2 + 0.002 if s.kind == "plate" else 0.012 if cut else 0.002)
        pose = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        items.append(scene.PlacedItem(f"{t}_0", t, np.r_[c, z], np.array(pose), "counter"))
    return items


def check(robot, seed, scanned=False, perfect=False, save=None, line_up=True):
    if scanned:
        from dish_unloading import scanned as sc

        sc.reset()
        sc.use(*LOOKS[seed % len(LOOKS)])
    types = [t for t in ITEM_TYPES if not (scanned and t in ("teaspoon", "chef_knife"))]
    items = scatter(np.random.default_rng(seed), types)
    m = variants.attach(scene.build_mjcf(scene.Layout(seed, {}, {}, items), gripper=False), robot).compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, robot, base=VIEW, lift=VIEW_LIFT)
    if os.environ.get("HOMEBOT_HEAD") == "oakd":
        t = seeing.tilt_for(m, d, seeing.box(seeing.X_SPAN, seeing.Y_SPAN, (scene.COUNTER_Z, scene.COUNTER_Z + 0.13)))
        d.joint("joint_head_tilt").qpos[0] = d.actuator("head_tilt").ctrl[0] = t
    mujoco.mj_step(m, d, 500)
    cam = Camera(m, seed=seed, perfect=perfect)
    fr = cam.see(d)
    cam.close()
    if line_up:
        from vision.landmarks import Landmarks, fixed_furniture

        marks = Landmarks(m, geoms=fixed_furniture(m))
        fr = marks.line_up(d, fr, VIEW)
        marks.close()
    t0 = time.time()
    z = scene.COUNTER_Z
    loc = Locator(ITEM_TYPES, z)
    loc.measure_surface(fr, seeing.COUNTER_X, seeing.COUNTER_Y)
    c = fr.project([[x, y, h] for x in seeing.X_SPAN for y in seeing.Y_SPAN for h in (z, z + 0.13)])
    dets = detector.detect(fr.rgb, np.r_[c.min(0), c.max(0)])
    t1 = time.time()
    dets += loc.standing_out(fr, seeing.X_SPAN, seeing.Y_SPAN)
    found = loc.locate_all(fr, dets)
    t2 = time.time()
    rows, used = [], set()
    for it in items:
        b = d.body(it.name)
        R = b.xmat.reshape(3, 3)
        near = [(np.linalg.norm(o.pos[:2] - b.xpos[:2]), k) for k, o in enumerate(found) if k not in used]
        row = dict(robot=robot, seed=seed, item=it.type, seen_as=None)
        if near and min(near)[0] < 0.05:
            e, k = min(near)
            used.add(k)
            o = found[k]
            ax = 0 if ITEM_TYPES[it.type].kind == "cutlery" else 2
            row |= dict(seen_as=o.type, resting=o.resting, fit=round(o.fit, 2), mm=round(1000 * float(e), 1),
                        axis_deg=round(float(np.degrees(np.arccos(np.clip(o.R[:, ax] @ R[:, ax], -1, 1)))), 1))
        rows.append(row)
    info = dict(robot=robot, seed=seed, extra=[o.type for k, o in enumerate(found) if k not in used],
                detect_s=round(t1 - t0, 1), locate_s=round(t2 - t1, 1))
    if save:
        import cv2
        from PIL import Image

        im = detector.draw(fr.rgb, [])
        for o in found:
            for p in loc.parts[o.type]:
                hull = cv2.convexHull(fr.project(p @ o.R.T + o.pos).astype(np.float32)).astype(int)
                cv2.polylines(im, [hull], True, (40, 220, 90), 2, cv2.LINE_AA)
            u, v = fr.project(o.pos[None])[0].astype(int)
            cv2.putText(im, o.type, (u - 30, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 40, 40), 2, cv2.LINE_AA)
        g = (np.clip((fr.depth - 0.5) / 1.5, 0, 1) * 255).astype(np.uint8)
        dep = cv2.applyColorMap(255 - g, cv2.COLORMAP_VIRIDIS)[..., ::-1].copy()
        dep[fr.depth == 0] = 0
        x0, y0, x1, y1 = np.clip(np.r_[c.min(0) - 30, c.max(0) + 30], 0, [*fr.rgb.shape[1::-1]] * 2).astype(int)
        Image.fromarray(np.hstack([im[y0:y1, x0:x1], dep[y0:y1, x0:x1]])).save(save)
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="+", default=["tall_stock_gripper", "pitch"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--scanned", action="store_true")
    ap.add_argument("--perfect-camera", action="store_true")
    ap.add_argument("--as-mounted", action="store_true", help="don't line the picture up on the furniture first")
    ap.add_argument("--out", default="outputs/vision_check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = ("scanned" if a.scanned else "simple") + ("_perfect" if a.perfect_camera else "")
    rows, extra = [], {}
    for r in a.robots:
        for s in a.seeds:
            rs, info = check(r, s, a.scanned, a.perfect_camera, os.path.join(a.out, f"{tag}_{r}_{s}.png"), not a.as_mounted)
            print(json.dumps(info), flush=True)
            for x in rs:
                print("  ", json.dumps(x), flush=True)
            rows += rs
            extra[r] = extra.get(r, 0) + len(info["extra"])
            with open(os.path.join(a.out, f"{tag}.json"), "w") as f:
                json.dump(rows, f, indent=1)
    for r in a.robots:
        q = [x for x in rows if x["robot"] == r]
        hit = [x for x in q if x["seen_as"]]
        ok = [x for x in hit if x["seen_as"] == x["item"]]
        print(f"{r}: found {len(hit)} of {len(q)}, named right {len(ok)}, {extra[r]} found that aren't there, position error median "
              f"{np.median([x['mm'] for x in hit]):.1f} mm, worst {max(x['mm'] for x in hit):.1f} mm")


if __name__ == "__main__":
    main()
