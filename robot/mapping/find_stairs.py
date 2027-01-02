"""Does the robot see stairs going down before it gets near them? Simulated stairs, seen by the head camera with its faults.

    export MUJOCO_GL=egl HOMEBOT_HEAD=oakd
    python robot/mapping/find_stairs.py 0 20        # layouts 0 to 19, and as many rooms without stairs
    HOMEBOT_LIGHT=1 python robot/mapping/find_stairs.py 0 20     # lit like a home

Each layout: a room whose floor ends at stairs or at a single step, with another floor pattern, step height, width, direction and side walls. The robot drives
towards it from about 3 m, looking once every 40 cm. Reported: how far the front of its base still is from the edge when the map first has a drop
there. Its place is taken as known to 1 cm.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent), str(HERE.parent / "aharobot")) if p not in sys.path]
os.environ.setdefault("HOMEBOT_HEAD", "oakd")
import variants  # noqa: E402
from floor_map import FloorMap, put_right, stereo_offset, view  # noqa: E402
from vision.camera import OAKD, Camera, CameraPair  # noqa: E402

ROBOT = "tall_onepost"
FLOORS = {"boards": (0.62, 0.45, 0.30), "pale": (0.86, 0.84, 0.80), "dark": (0.16, 0.12, 0.10), "grey": (0.5, 0.5, 0.52), "carpet": (0.55, 0.5, 0.42)}


def scene(seed, stairs=True):
    """(model, what it is). The floor's edge is at x = 0 and the stairs go down from there, towards +x."""
    rng = np.random.default_rng(seed)
    kind = list(FLOORS)[seed % len(FLOORS)]
    rise, run, n = rng.uniform(0.16, 0.20), rng.uniform(0.24, 0.30), int(rng.integers(3, 14))
    if rng.random() < 0.25:
        rise, n = rng.uniform(0.10, 0.19), 1  # one step down, as into a sunken living room
    width = rng.uniform(0.8, 1.6) if rng.random() < 0.7 else 4.0
    a, b = np.array(FLOORS[kind]), np.array(FLOORS[kind]) * rng.uniform(0.8, 0.95)
    tex = {"boards": "checker", "carpet": "flat", "pale": "flat"}.get(kind, "checker")
    other = rng.random() < 0.5  # the steps in another colour than the floor
    col = lambda c: " ".join(f"{v:.2f}" for v in c)  # noqa: E731
    g = []
    box = lambda x0, x1, y0, y1, z0, z1, mat: g.append(  # noqa: E731
        f'<geom type="box" material="{mat}" pos="{(x0 + x1) / 2} {(y0 + y1) / 2} {(z0 + z1) / 2}" size="{(x1 - x0) / 2} {(y1 - y0) / 2} {(z1 - z0) / 2}"/>')
    box(-5, 0 if stairs else 5, -2, 2, -0.3, 0, "floor")
    if stairs:
        for y0, y1 in ((-2, -width / 2), (width / 2, 2)):
            if y1 - y0 > 0.02:
                box(0, 5, y0, y1, -0.3, 0 if rng.random() < 0.5 else 2.4, "floor" if rng.random() < 0.5 else "wall")
        for k in range(1, n + 1):
            box(run * (k - 1), run * k if k < n else 7, -width / 2, width / 2, -rise * k - 0.3, -rise * k, "step" if other else "floor")
    else:
        for _ in range(3):  # rugs, and a thing or two
            x, y = rng.uniform(-2, 1.5), rng.uniform(-1.3, 1.3)
            box(x - 0.5, x + 0.5, y - 0.4, y + 0.4, 0, rng.uniform(0.004, 0.012), "step")
        box(1.0, 1.4, 0.9, 1.3, 0, 0.5, "wall")
    box(-5, 5, 2, 2.1, -3, 2.4, "wall"), box(-5, 5, -2.1, -2, -3, 2.4, "wall"), box(5, 5.1, -2.1, 2.1, -3, 2.4, "wall")
    xml = f"""<mujoco><visual><headlight ambient="0.35 0.35 0.35" diffuse="0.35 0.35 0.35"/><map znear="0.01"/></visual><asset>
      <texture name="t" type="2d" builtin="{tex}" rgb1="{col(a)}" rgb2="{col(b)}" width="256" height="256"/>
      <material name="floor" texture="t" texrepeat="{rng.uniform(2, 9):.1f} {rng.uniform(2, 9):.1f}" texuniform="true"/>
      <material name="step" rgba="{col(rng.uniform(0.15, 0.8, 3))} 1"/><material name="wall" rgba="0.9 0.89 0.86 1"/></asset>
      <worldbody><light pos="-2 0 2.3" diffuse="0.5 0.5 0.5"/>{''.join(g)}</worldbody></mujoco>"""
    parent = mujoco.MjSpec.from_string(xml)
    parent.worldbody.add_frame().attach_body(variants.make_spec(ROBOT).body("base_link"), "", "")
    return parent.compile(), dict(floor=kind, steps=n if stairs else 0, rise_cm=round(100 * rise, 1), width_m=round(width, 2)), rng


def approach(seed, stairs=True, log=False):
    m, what, rng = scene(seed, stairs)
    d = mujoco.MjData(m)
    variants.set_home(m, d, ROBOT, (0.0, 0.0, 0.0))
    low = variants._base_points(m)
    low = low[low[:, 2] < 0.35]
    body = (float(low[:, 0].min()), float(low[:, 0].max()), float(np.abs(low[:, 1]).max()))
    cam = Camera(m, "head_cam", size=(720, 960), pair=OAKD if os.environ["HOMEBOT_HEAD"] == "oakd" else CameraPair(), seed=seed)
    off = rng.uniform(-0.6, 0.6)  # where along the edge it is heading, and how slantwise
    turn = rng.uniform(-0.6, 0.6)
    adr = [int(m.joint(j).qposadr[0]) for j in ("base_x", "base_y", "base_yaw")]
    f, squint, poses, found = FloorMap(14.0), None, {}, None
    for k, gap in enumerate(np.arange(3.0, 0.15, -0.4)):  # m between the base's front and the edge, along its way
        r = gap + body[1]
        q = np.array([-r * math.cos(turn), np.clip(off * 0.5 - r * math.sin(turn), -1.5, 1.5), turn])
        d.qpos[adr] = q
        mujoco.mj_forward(m, d)
        fr = cam.see(d)
        c, s = math.cos(q[2]), math.sin(q[2])
        Z = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        pose = (Z @ (fr.pos - [*q[:2], 0]), Z @ fr.R)
        if squint is None:
            squint = stereo_offset(fr.depth, fr.f, pose) or 0.0
        f.add(k, view(put_right(fr.depth, squint), fr.f, pose, body, rgb=fr.rgb))
        poses[k] = q + np.r_[rng.normal(0, 0.01, 2), rng.normal(0, 0.004)]
        f.draw(poses)
        fall = f.falls()
        iy, ix = np.nonzero(fall)
        x, y = f.centre(ix, iy)
        true = (x > -0.05) & (np.abs(y) < what["width_m"] / 2 + 0.1) if stairs else np.zeros(len(x), bool)
        if log:
            print(f"   {gap:.1f} m: {true.sum()} squares of drop, {(~true).sum()} wrong")
        if found is None and true.sum() >= 6:
            found = float(-max(q[0] + body[1] * c + w * s for w in (-body[2], body[2])))  # nearest corner of its front to the edge
    cam.close()
    return {**what, "seed": seed, "found_m": None if found is None else round(found, 2), "wrong": int((~true).sum())}


def main():
    a, b = int(sys.argv[1]), int(sys.argv[2])
    for stairs in (True, False):
        rows = []
        for s in range(a, b):
            rows.append(approach(s, stairs))
            print(json.dumps(rows[-1]), flush=True)
        if stairs:
            far = [r["found_m"] for r in rows if r["found_m"] is not None]
            print(f"seen from 50 cm or more: {sum(v >= 0.5 for v in far)} of {len(rows)}; typically from {np.median(far):.2f} m, at worst {min(far):.2f} m" if far else "none seen")
        print(f"layouts with a drop where there is none: {sum(r['wrong'] > 0 for r in rows)} of {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
