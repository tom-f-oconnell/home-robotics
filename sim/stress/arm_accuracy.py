#!/usr/bin/env python
"""How far off is the hand when the arm's joints are a little wrong, and what brings it back?

    python sim/stress/arm_accuracy.py                 # about half a minute

Arithmetic with the arm's real geometry, not a run of a chore. Each made-up arm has a fixed error in the zero of its
five turning joints and some play in each gearbox. What counts is where the hand is compared with what the head camera sees, in mm.

    as built          both errors, nothing done about them
    one side          every joint comes to its place from the same side, so that its play always lies the same way
    calibrated        the head camera looks at three marks on the hand in some poses, and the zeros are worked out from that
    both              calibrated, and every joint always comes from the same side
    look and correct  before each grasp the camera looks at the marks near the spot, and the hand moves by what it is off by
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "robot"), str(ROOT / "robot" / "aharobot")]

PLAY = 0.5  # degrees, all of a gearbox's play: the STS3215's data sheet allows that much
LEFT = 0.1  # degrees of it that stay uncertain though the joint always comes from the same side. A GUESS
PIXEL = 0.5  # how well a mark is found, 1 sigma
DISPARITY = 0.25  # and its distance, in pixels of disparity
FOCAL, BASELINE = 800.0, 0.075  # of an OAK-D, pixels and m
CAMERA = 0.003, np.radians(0.3)  # how wrong the robot is about where its camera sits, 1 sigma
MARKS = np.array([[0.0, 0.0, 0.0], [0.03, 0.02, -0.06], [-0.03, 0.02, -0.06]])  # m, in the hand's frame


class Arm:
    def __init__(self, robot="tall_onepost", side="r"):
        import variants

        self.m = variants.make_spec(robot).compile()
        self.d = mujoco.MjData(self.m)
        self.j = [self.m.joint(f"joint_{side}{k}").id for k in range(2, 7)]
        self.adr = self.m.jnt_qposadr[self.j]
        self.lift = self.m.jnt_qposadr[self.m.joint(f"joint_{side}1").id]
        self.site, self.cam = self.m.site(f"{side}_tcp").id, self.m.camera("head_cam").id
        self.span = self.m.jnt_range[self.j]
        self.lifts = self.m.jnt_range[self.m.joint(f"joint_{side}1").id]

    def marks(self, lift, q):
        """The marks in the camera's frame (3, 3), z forward."""
        self.d.qpos[self.lift], self.d.qpos[self.adr] = lift, q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        p = self.d.site_xpos[self.site] + MARKS @ self.d.site_xmat[self.site].reshape(3, 3).T
        return (p - self.d.cam_xpos[self.cam]) @ self.d.cam_xmat[self.cam].reshape(3, 3) * [1, -1, -1]

    def poses(self, rng, n):
        """Poses with the hand where the camera sees it, 35 to 90 cm away."""
        out = []
        while len(out) < n:
            lift, q = rng.uniform(*self.lifts), rng.uniform(self.span[:, 0], self.span[:, 1])
            p = self.marks(lift, q)
            if 0.35 < p[0, 2] < 0.9 and (np.abs(p[:, 0]) < 0.6 * p[:, 2]).all() and (np.abs(p[:, 1]) < 0.4 * p[:, 2]).all():
                out.append((lift, q))
        return out


def turned(p, e):
    """Points as a camera moved by e[:3] and turned by e[3:] (small) sees them."""
    return p + e[:3] + np.cross(e[3:], p)


def seen(p, rng, frames=1):
    z = p[:, 2:]
    s = np.hstack([PIXEL * z / FOCAL, PIXEL * z / FOCAL, DISPARITY * z**2 / FOCAL / BASELINE]) / np.sqrt(frames)
    return p + s * rng.standard_normal(p.shape)


def calibrate(arm, poses, looks):
    def off(x):
        return np.concatenate([((turned(arm.marks(l, q + x[:5]), x[5:]) - s) / 0.002).ravel() for (l, q), s in zip(poses, looks)]
                              + [x[:5] / np.radians(3), x[5:8] / 0.01, x[8:] / np.radians(1)])

    return least_squares(off, np.zeros(11), method="lm").x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--zeros", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0], help="error of each joint's zero, degrees, 1 sigma")
    ap.add_argument("--poses", type=int, nargs="+", default=[10, 30], help="poses the calibration looks at")
    ap.add_argument("--play", type=float, default=PLAY, help="degrees of play in each gearbox, from one side to the other")
    ap.add_argument("--arms", type=int, default=40)
    a = ap.parse_args()
    arm = Arm(a.robot)
    half, left = np.radians(a.play) / 2, np.radians(LEFT) / 2
    print("mm between the hand and where the robot takes it to be, middle / 9 in 10 within")
    for sd in a.zeros:
        rng = np.random.default_rng(1)
        got = {}
        for _ in range(a.arms):
            zero = np.radians(sd) * rng.standard_normal(5)
            cam = np.concatenate([CAMERA[0] * rng.standard_normal(3), CAMERA[1] * rng.standard_normal(3)])
            test = arm.poses(rng, 10)
            fits = {}
            for n in a.poses:
                for how, play in (("calibrated", half), ("both", left)):
                    ps = arm.poses(rng, n)
                    looks = [seen(turned(arm.marks(l, q + zero + rng.uniform(-play, play, 5)), cam), rng, 4) for l, q in ps]
                    fits[how, n] = calibrate(arm, ps, looks), play
            for l, q in test:
                def err(x, play):  # the hand, as the camera sees it, less where the robot believes it sees it
                    real = turned(arm.marks(l, q + zero + rng.uniform(-play, play, 5)), cam)[0]
                    return 1000 * np.linalg.norm(real - turned(arm.marks(l, q + x[:5]), x[5:])[0])

                no = np.zeros(11)
                got.setdefault("as built", []).append(err(no, half))
                got.setdefault("one side", []).append(err(no, left))
                for (how, n), (x, play) in fits.items():
                    got.setdefault(f"{how}, {n} poses", []).append(err(x, play))
                p = arm.marks(l, q)  # the last few cm after the look are made with the play anywhere, or always on one side
                for how, play in (("look and correct", half), ("look and correct, one side", left)):
                    at, then = rng.uniform(-play, play, 5), rng.uniform(-play, play, 5)
                    moved = arm.marks(l, q + then)[0] - arm.marks(l, q + at)[0]
                    got.setdefault(how, []).append(1000 * np.linalg.norm((seen(p, rng, 4) - p).mean(0) + moved))
        print(f"\nzeros off by {sd} degrees")
        for k, v in got.items():
            print(f"  {k:28} {np.median(v):5.1f} / {np.percentile(v, 90):5.1f}")


if __name__ == "__main__":
    main()
