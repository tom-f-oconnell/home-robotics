"""Can the robot find itself, and a shifted knife block, in kitchens none of this was made for?

    python robot/vision/kitchen_check.py FOLDER... [--robot tall_onepost] [--pictures OUT]

Each FOLDER holds one kitchen: kitchen.xml, assets/ and poses.json, here exported from RoboCasa (assets CC BY 4.0).
The robot is put at places in front of the dishwasher and of the knife block, thinks it is a few cm and degrees from there,
and looks once. Its map has the kitchen's furniture, but small things on it only hide what is behind them.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "aharobot")]
import belief  # noqa: E402
import variants  # noqa: E402
from vision import landmarks  # noqa: E402

SMALL = re.compile("knife|toaster|coffee|paper|plant|stool|utensil|accessory|outlet|switch|cube|floor")


def load(folder, robot):
    folder = Path(folder)
    xml = (folder / "kitchen.xml").read_text().replace('"assets"', f'"{(folder / "assets").resolve()}"')
    m = variants.attach(xml, robot).compile()
    for g in range(m.ngeom):  # what is only there to be bumped into isn't seen
        if m.geom_group[g] == 0 and not _robot(m, g):
            m.geom_rgba[g, 3], m.geom_matid[g] = 0, -1
    d = mujoco.MjData(m)
    return m, d, json.loads((folder / "poses.json").read_text())


def _robot(m, g):
    return m.body(int(m.body_rootid[m.geom_bodyid[g]])).name == "base_link"


def _room(m, d, adr, at):
    """Can the robot stand there without touching anything but the floor?"""
    d.qpos[adr] = at
    mujoco.mj_forward(m, d)
    for g, k in d.contact.geom[: d.ncon]:
        if _robot(m, g) != _robot(m, k) and "floor" not in _names(m, k if _robot(m, g) else g):
            return False
    return True


class _Sight:
    """How many pixels of a thing the head camera would see from a place, by the map (540 x 960)."""

    def __init__(self, m, d, body):
        m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, 960), max(m.vis.global_.offheight, 540)
        smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0
        self.r = mujoco.Renderer(m, 540, 960)
        m.vis.quality.offsamples = smooth
        self.r.enable_segmentation_rendering()
        self.d, under = d, lambda g: body in _names(m, g).split()
        self.geoms = [g for g in range(m.ngeom) if under(g)]

    def __call__(self):
        """From where the robot stands now."""
        self.r.update_scene(self.d, "head_cam")
        seen = self.r.render()
        return int((np.isin(seen[..., 0], self.geoms) & (seen[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))).sum())


def _names(m, g):
    b, names = int(m.geom_bodyid[g]), m.geom(int(g)).name
    while b:
        names += " " + m.body(b).name
        b = int(m.body_parentid[b])
    return names


def marks(m):
    out = []
    for g in range(m.ngeom):
        if m.geom_rgba[g, 3] > 0 and not _robot(m, g) and not SMALL.search(_names(m, g)):
            out.append(g)
    return out


def front(thing):
    """Its place, and the way out of its front."""
    x, y, _ = thing["pos"]
    w, *_, z = thing["quat_wxyz"]
    a = 2 * np.arctan2(z, w)
    return np.array([x, y]), a - np.pi / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--pictures")
    ap.add_argument("--map-error", type=float, default=0.0,
                    help="m, 1 sigma, x and y: how far each cupboard, counter and machine is from where the map has it")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for folder in args.folders:
        name = Path(folder).name
        m, d, poses = load(folder, args.robot)
        rng = np.random.default_rng(args.seed)
        one = lambda k: poses[k][0] if isinstance(poses[k], list) and poses[k] else poses[k]  # noqa: E731
        places = []
        o, a = front(one("dishwasher"))
        for side, away, turn in ((0, 1.35, 0), (-0.4, 1.1, 0.15), (0.4, 1.1, -0.15), (0.1, 0.85, 0.0)):
            c, s = np.cos(a), np.sin(a)
            places.append(("dishwasher", (o[0] + away * c - side * s, o[1] + away * s + side * c, a + np.pi + turn)))
        block = one("knife_block")
        variants.set_home(m, d, args.robot, base=places[0][1])
        adr = [int(m.joint(k).qposadr[0]) for k in belief.Belief.BASE]
        if block:
            o, a = front(block)
            sight = _Sight(m, d, block["body"])
            for away in (0.95, 1.1, 0.85, 1.25):  # the block may stand in a corner: come at it from where there is room
                for turn in np.radians((0, 15, -15, 30, -30, 45, -45, 60, -60)):
                    c, s = np.cos(a + turn), np.sin(a + turn)
                    at = o[0] + away * c, o[1] + away * s, a + turn + np.pi
                    if sum(p[0] == "knife block" for p in places) < 2 and _room(m, d, adr, at) and sight() > 1500:
                        places.append(("knife block", at))
            sight.r.close()
        places = [p for p in places if _room(m, d, adr, p[1])]
        b = belief.Belief(m, d, wheels=belief.Wheels(start=(0, 0, 0)), seed=args.seed)
        if block:
            b.shift_real(block["body"], *rng.uniform(-0.04, 0.04, 2), np.radians(rng.uniform(-18, 18)))
        if args.map_error:
            for k in range(1, m.nbody):
                n = m.body(k).name
                if m.body_parentid[k] == 0 and n != "base_link" and not SMALL.search(n) and m.body_dofnum[k] < 6:
                    b.bm.body_pos[k, :2] += rng.normal(0, args.map_error, 2)
            b.refresh()
        eyes = landmarks.Eyes(b, args.seed)
        eyes.marks.close()
        eyes.marks = landmarks.Landmarks(b.bm, geoms=marks(b.bm))
        found = False
        for k, (what, at) in enumerate(places):
            t0 = time.time()
            d.qpos[b.base] = at
            mujoco.mj_forward(m, d)
            b.last = d.qpos[b.base].copy()
            b.at = b.last + rng.normal(0, (0.015, 0.015, np.radians(1.0)))
            b.unsure, b.since = np.array([0.02, 0.02, np.radians(1.5)]), 9.0
            b.refresh()
            eyes(None)
            out = dict(kitchen=name, robot=args.robot, at=what) | {k: v for k, v in eyes.log[-1].items() if k not in ("t", "at")}
            if args.pictures:
                import imageio.v2 as imageio

                Path(args.pictures).mkdir(parents=True, exist_ok=True)
                f = eyes.camera.see(b.bd)
                P, _ = eyes.marks.expect(b.bd)
                f = eyes.marks.line_up(b.bd, f, b.at)
                uv = f.project(P).round().astype(int)
                im = f.rgb.copy()
                for i in range(-1, 2):
                    for j in range(-1, 2):
                        im[np.clip(uv[:, 1] + i, 0, 1079), np.clip(uv[:, 0] + j, 0, 1919)] = (255, 0, 0)
                imageio.imwrite(Path(args.pictures) / f"{name}_{args.robot}_{k}.jpg", im)
            if what == "knife block" and not found:
                tilt = m.joint("joint_head_tilt").qposadr[0]
                d.qpos[tilt] += eyes.aim(block["body"])
                mujoco.mj_forward(m, d)
                b.refresh()
                fix = eyes.find(block["body"])
                d.qpos[tilt] = 0
                found = bool(fix and fix.sure)
                out |= dict(block_sure=found, block_before=eyes.log[-1]["before"], share_block=eyes.log[-1]["share"],
                            block_miss=(b.miss(block["body"]) * [1e3, 1e3, 57.3]).round(1).tolist())
            print(json.dumps(out | dict(edges=eyes.edges) | dict(s=round(time.time() - t0, 1))), flush=True)
        eyes.close()


if __name__ == "__main__":
    main()
