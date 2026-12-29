"""Eyes for aharobot_loading: item poses from the robot's head camera instead of the
simulator (set aharobot_loading.EYES = Eyes(...), or --vision in aharobot_trials.py).

What still comes from the simulator: where the kitchen is (counter, racks: a map the robot
would have made beforehand), where the robot is in it, whether the fingers touch the item,
and the final score.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
for p in (REPO / "robot", REPO / "robot" / "aharobot", REPO / "sim" / "dish_unloading"):
    sys.path.insert(0, str(p))
import grasping as g  # noqa: E402
import variants  # noqa: E402
from dish_unloading import scene  # noqa: E402
from dish_unloading.items import ITEM_TYPES  # noqa: E402
from vision import detector  # noqa: E402
from vision.camera import Camera, Mounting  # noqa: E402
from vision.locate import Locator  # noqa: E402

VIEW = (-0.62, -0.55, np.pi / 2)  # where the robot stands to look at the counter
VIEW_LIFT = 0.6  # arms below the counter top, out of the picture
X_SPAN, Y_SPAN = (-1.0, -0.33), (-0.10, 0.55)  # part of the counter searched
COUNTER_X, COUNTER_Y = (-1.0, -0.2), (0.03, 0.6)  # empty counter in view


class NotSeen(RuntimeError):
    pass


class Eyes:
    def __init__(self, seed=0, mounting: Mounting | None = None, drive_error=0.003, map_error=0.002,
                 perfect=False, keep=False):
        """drive_error: m (1 sigma) the robot is off after driving from where it looked to
        where it picks. map_error: m (1 sigma), the counter's height in its map.
        perfect: no camera faults and no errors, to separate causes."""
        self.args = dict(mounting=mounting, seed=seed, perfect=perfect)
        self.rng = np.random.default_rng(900 + seed)
        self.drive_error = 0.0 if perfect else drive_error
        # how wrong the robot's map is about the counter's height (m)
        self.map_error = 0.0 if perfect else map_error * float(np.random.default_rng(700 + seed).standard_normal())
        self.camera = None
        self.pos = self.R = None  # where the item is believed to be, once looked for
        self.fell_toward = np.pi  # direction (rad) a cup was last pushed over in; its opening faces there
        self.log: list[dict] = []  # one entry per look: what was found, and the true error
        self.keep, self.pictures = keep, []

    def look(self, ctrl, env, item, moment):
        from . import aharobot_loading as al

        m, d = env.model, env.data
        if self.camera is None:
            self.camera = Camera(m, "head_cam", **self.args)
            self.locator = Locator(ITEM_TYPES, scene.COUNTER_Z + self.map_error)
        fr = self._go_and_see(ctrl, al, back=moment == "tipped")
        self.locator.measure_surface(fr, COUNTER_X, COUNTER_Y)
        z = scene.COUNTER_Z
        xs, ys = X_SPAN, Y_SPAN
        if moment == "tipped":  # it can't have gone far
            xs, ys = self.pos[0] + np.array([-0.25, 0.25]), self.pos[1] + np.array([-0.25, 0.25])
        c = fr.project([[x, y, zz] for x in xs for y in ys for zz in (z, z + 0.13)])
        t = env._item_type[item]
        # A low bar for the detector: what it names is checked against the outline of a real dish
        dets = detector.detect(fr.rgb, np.r_[c.min(0), c.max(0)], threshold=0.03)
        dets += self.locator.standing_out(fr, xs, ys)
        entry = dict(moment=moment, item=t, detections=len(dets))
        self.log.append(entry)
        if self.keep:
            self.pictures.append((fr, dets))
        found = self.locator.locate_all(fr, dets)
        entry["seen_as"] = found[0].type if found else None
        # The robot was told what it is loading, so whatever it was named, look at each find
        # again as a `t`. Nothing? Then try every outline in the picture.
        rest = {"tipped": ("side",)}.get(moment)
        yaw0 = self.fell_toward if moment == "tipped" else None
        best = self._best(fr, dets, t, rest, yaw0)
        if best is None or best.fit < 0.6:
            more = detector.segments(fr.rgb, np.r_[c.min(0), c.max(0)])
            entry["outlines_tried"] = len(more)
            best = self._best(fr, more, t, rest, yaw0)
        if best is None or best.fit < 0.6:
            raise NotSeen(f"nothing on the counter has the outline of a {t} ({moment})")
        b = m.body(item).id
        true_R = d.xmat[b].reshape(3, 3)
        ax = 0 if ITEM_TYPES[t].kind == "cutlery" else 2
        entry |= dict(fit=round(best.fit, 3), resting=best.resting,
                      error_mm=[round(1000 * float(e), 1) for e in best.pos - d.xpos[b]],
                      axis_deg=round(float(np.degrees(np.arccos(np.clip(best.R[:, ax] @ true_R[:, ax], -1, 1)))), 1))
        if ITEM_TYPES[t].handle and best.resting == "up":
            entry["handle_deg"] = round(float(np.degrees(np.arccos(np.clip(best.R[:, 0] @ true_R[:, 0], -1, 1)))), 1)
        self.pos = best.pos + np.r_[self.drive_error * self.rng.standard_normal(2), 0]
        self.R = best.R
        return self.pos.copy(), self.R.copy()

    def _go_and_see(self, ctrl, al, back=False):
        """Drive to where the counter is in view, take the picture, and return to the start
        spot, or with `back` to where the robot was, its arm as it was: a cup just pushed over
        is best picked from there. (Re-picking it from a new spot dropped 6 of 6 glasses even
        with exact positions, against 0 of 6 from the old one.)"""
        m, d = ctrl.m, ctrl.d
        base = [float(d.qpos[m.joint(j).qposadr[0]]) for j in ("base_x", "base_y", "base_yaw")]
        arm = d.qpos[ctrl.qadr[al.SIDE]].copy()
        self._stand(ctrl, al, VIEW_LIFT, VIEW)
        frame = self.camera.see(d)
        self._stand(ctrl, al, 1.0, al.START_BASE)
        if getattr(ctrl, "planner", None) is not None:
            ctrl.planner.park("l" if al.SIDE == "r" else "r")
        if back:
            ctrl.move_joints(al.SIDE, arm, 1.5)
            g.drive_base(ctrl, *base, clear_y=al.clear_y(), keep_out=al.chassis_blocked)
        return frame

    def _best(self, fr, dets, t, rest, yaw0):
        tries = [(self.locator.locate(fr, x, types=[t], resting=rest, yaw0=yaw0), x) for x in dets]
        return max((q for q in tries if q[0] is not None), default=(None, None),
                   key=lambda q: q[0].score + 0.03 * np.log(q[1].score))[0]

    def _stand(self, ctrl, al, lift, base):
        """Back away from the counter, put both arms in the ready pose at `lift`, drive to `base`."""
        d, m = ctrl.d, ctrl.m
        x, yaw = (d.qpos[m.joint(j).qposadr[0]] for j in ("base_x", "base_yaw"))
        y = d.qpos[m.joint("base_y").qposadr[0]]
        if y > al.START_BASE[1] + 0.05:
            g.drive_base(ctrl, x, al.START_BASE[1], yaw, clear_y=None)
        home = variants.home(al.VARIANT, lift)
        for s in "rl":
            ctrl.move_joints(s, [home.get(f"joint_{s}{k}", 0.0) for k in range(1, 7)], 1.5)
        g.drive_base(ctrl, *base, clear_y=al.clear_y(), keep_out=al.chassis_blocked)

    def closing(self, m, d, side, planned):
        """Call just before the fingers close. The item is still where it was seen, and the
        joint sensors say where the hand is; along the closing direction the fingers will
        centre it, so there the plan holds."""
        p, R = g.tcp_pose(m, d, side)
        rp = R.T @ (self.pos - p)
        rp[1] = (planned[1].T @ (self.pos - planned[0]))[1]
        self.rel = rp, R.T @ self.R

    def pinched(self, tcp, inward, t):
        """The fingers hold the wall of an upright `t` at `tcp`, so the arm's own joints say
        where its centre is along `inward` (unit, from the wall to the centre)."""
        rb, rt, h, w = ITEM_TYPES[t].dims
        up = np.clip((tcp[2] - self.pos[2]) / h, 0, 1)
        radius = rb + (rt - rb) * up - w / 2  # the wall leans outwards
        off = self.pos - tcp
        beside = np.linalg.norm(off[:2] - (off @ inward) * inward[:2])
        reach = np.sqrt(max(radius**2 - beside**2, 0.0))
        self.pos = self.pos + (reach - off @ inward) * inward

    def held(self, m, d, side, item):
        true = g.grasp_transform(m, d, side, item)
        self.log.append(dict(moment="held", error_mm=[round(1000 * float(e), 1) for e in self.rel[0] - true[0]],
                             turn_deg=round(float(np.degrees(np.arccos(np.clip(
                                 (np.trace(self.rel[1].T @ true[1]) - 1) / 2, -1, 1)))), 1)))
        return self.rel
