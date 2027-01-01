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
import together  # noqa: E402
from dish_unloading import scene  # noqa: E402
from dish_unloading.items import ITEM_TYPES  # noqa: E402
from compute import job  # noqa: E402
from vision import detector  # noqa: E402
from vision.camera import Camera, Mounting  # noqa: E402
from vision.aim import box, look_at, nod, tilt_for  # noqa: E402
from vision.landmarks import Landmarks, fixed_furniture  # noqa: E402
from vision.locate import Locator  # noqa: E402

VIEW = np.array([-0.62, -0.55, np.pi / 2])  # where the robot stands to look at the counter
VIEW_LIFT = 0.6  # arms below the counter top, out of the picture
X_SPAN, Y_SPAN = np.array([-1.0, -0.33]), np.array([-0.10, 0.55])  # part of the counter searched
COUNTER_X, COUNTER_Y = np.array([-1.0, -0.2]), np.array([0.03, 0.6])  # empty counter in view
SURVEY = ((-1.0, -0.36), (0.42, 1.06), (1.02, 1.70))  # stretches of counter to look over, m

GOOD_FIT = 0.88  # overlap with a cup's outline above which one look is enough


class NotSeen(RuntimeError):
    pass


_marks: dict = {}  # the furniture's edges to go by, for the last model seen


def _line_up(m, d, fr, base):
    if _marks.get("m") is not m:
        _marks.update(m=m, marks=Landmarks(m, geoms=fixed_furniture(m)))
    return _marks["marks"].line_up(d, fr, base)


@job(lane="eyes")
def find_one(m, d, fr, base, locator, shift, xs, ys, t, rest, yaw0, near, z0, keep=False):
    """All the thinking about one picture, looking for a `t`. base: where the robot stood, or None to take the camera's place as
    given. Returns (the camera's place put right, what stood out, the measured counter, a dict for the log, the find or None)."""
    fr = fr if base is None else _line_up(m, d, fr, base)
    locator.measure_surface(fr, COUNTER_X + shift, COUNTER_Y)
    z = scene.COUNTER_Z
    c = fr.project([[x, y, zz] for x in xs for y in ys for zz in (z, z + 0.13)])
    # A low bar for the detector: what it names is checked against the outline of a real dish
    dets = detector.detect(fr.rgb, np.r_[c.min(0), c.max(0)], threshold=0.03)
    dets += locator.standing_out(fr, xs, ys)
    found = locator.locate_all(fr, dets)
    log = dict(detections=len(dets), seen_as=found[0].type if found else None)
    # The robot was told what it is loading, so whatever it was named, look at each find
    # again as a `t`. Nothing? Then try every outline in the picture.
    best = _best(locator, fr, dets, t, rest, yaw0, near, z0)
    if best is None or best.fit < 0.6:
        more = detector.segments(fr.rgb, np.r_[c.min(0), c.max(0)])
        log["outlines_tried"] = len(more)
        best = _best(locator, fr, more, t, rest, yaw0, near, z0)
    return (fr.pos, fr.R), dets if keep else None, locator.plane, log, best


@job(lane="eyes")
def find_all(m, d, fr, base, locator, shift, x0, x1, keep=False):
    """Every dish on one stretch of the counter: (the camera's place, what stood out, the measured counter, the dishes)."""
    fr = fr if base is None else _line_up(m, d, fr, base)
    locator.measure_surface(fr, COUNTER_X + shift, COUNTER_Y)
    z = scene.COUNTER_Z
    c = fr.project([[x, y, zz] for x in (x0, x1) for y in Y_SPAN for zz in (z, z + 0.13)])
    dets = detector.detect(fr.rgb, np.r_[c.min(0), c.max(0)], threshold=0.03)
    dets += locator.standing_out(fr, (x0, x1), Y_SPAN)
    return (fr.pos, fr.R), dets if keep else None, locator.plane, locator.locate_all(fr, dets)


def _best(locator, fr, dets, t, rest, yaw0, near=None, z0=None):
    def find(x):
        r = rest
        if r is None and ITEM_TYPES[t].kind == "hollow" and near is not None:
            r = ("up",)  # as it was left on the counter: half hidden, one can look as if it's lying down
        return locator.locate(fr, x, types=[t], resting=r, yaw0=yaw0, z0=z0)
    tries = [(find(x), x) for x in dets]
    # a plate lower in a pile may have been pushed along a little
    off = lambda q: 0.0 if near is None else float(np.linalg.norm(q.pos[:2] - near[:2]))  # noqa: E731
    return max((q for q in tries if q[0] is not None and off(q[0]) < (0.10 if ITEM_TYPES[t].kind == "plate" else 0.06)), default=(None, None),
               key=lambda q: q[0].score + 0.03 * np.log(q[1].score) - 4.0 * off(q[0]))[0]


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
        self.fit = 0.0  # overlap of its outline with the picture, 0 to 1
        self.fresh = None  # (item, moment) of the last look, until the item is touched
        self.fell_toward = np.pi  # direction (rad) a cup was last pushed over in; its opening faces there
        self.stands_on = {}  # item -> height of what it lies on, felt by pressing on it
        self.shift = 0.0  # how far right of VIEW it looks from
        self.expected = {}  # item -> where it was seen in the survey of a full counter
        self.log: list[dict] = []  # one entry per look: what was found, and the true error
        self.keep, self.pictures = keep, []

    def look(self, ctrl, env, item, moment):
        """Where the item is (position, rotation), looking for it unless it was just looked at."""
        if self.fresh == (item, moment):
            return self.pos.copy(), self.R.copy()
        near = self.expected.get(item)
        if near is None or moment != "pick" or ITEM_TYPES[env._item_type[item]].kind != "hollow":
            return self._look(ctrl, env, item, moment)[:2]
        # A cup among others may be half hidden, or a glass hard to tell from what's behind it:
        # when the outline fits badly, look from further along the counter too, and keep the best.
        shift, best = self.shift, None
        for aside in (0.0, 0.25, -0.25):
            self.shift, self.expected[item] = shift + aside, near
            try:
                self._look(ctrl, env, item, moment)
            except NotSeen:
                continue
            if best is None or self.fit > best[0]:
                best = self.fit, self.pos, self.R, self.seen_from
            if self.fit > GOOD_FIT:
                break
        self.shift, self.expected[item] = shift, near
        if best is None:
            raise NotSeen(f"nothing on the counter has the outline of a {env._item_type[item]} ({moment}), from three spots")
        self.fit, self.pos, self.R, self.seen_from = best
        self.expected[item] = self.pos.copy()
        self.fresh = (item, moment)
        return self.pos.copy(), self.R.copy()

    def _look(self, ctrl, env, item, moment):
        """One picture. Sets where the item is and how well its outline fits (0 to 1)."""
        from . import aharobot_loading as al

        m, d = env.model, env.data
        self._open_eyes(m)
        t = env._item_type[item]
        xs, ys = X_SPAN + self.shift, Y_SPAN
        near = self.expected.get(item)
        if near is not None:  # seen before, among others
            room = 0.03 + ITEM_TYPES[t].dims[0] * (0.6 if ITEM_TYPES[t].kind == "cutlery" else 1.2)
            xs, ys = near[0] + np.array([-room, room]), near[1] + np.array([-room, room])
        if moment == "tipped":  # it can't have gone far
            xs, ys = self.pos[0] + np.array([-0.25, 0.25]), self.pos[1] + np.array([-0.25, 0.25])
        rest = {"tipped": ("side",)}.get(moment)
        yaw0 = self.fell_toward if moment == "tipped" else None
        fr, found = self._go_and_see(ctrl, al, find_one, dict(xs=xs, ys=ys, t=t, rest=rest, yaw0=yaw0, near=near, z0=self.stands_on.get(item)),
                                     back=moment == "tipped")
        (fr.pos, fr.R), dets, self.locator.plane, seen, best = found.result()
        entry = dict(moment=moment, item=t) | seen
        self.log.append(entry)
        if self.keep:
            self.pictures.append((fr, dets))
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
        self.R, self.seen_from = best.R, fr.pos.copy()
        self.fresh, self.fit = (item, moment), best.fit
        if near is not None:
            self.expected[item] = self.pos.copy()
        return self.pos.copy(), self.R.copy()

    def _open_eyes(self, m):
        if self.camera is None:
            self.camera = Camera(m, "head_cam", **self.args)
            self.locator = Locator(ITEM_TYPES, scene.COUNTER_Z + self.map_error)

    def survey(self, ctrl, spans=SURVEY) -> list:
        """Drive along the counter and list every dish seen on it (vision.locate.Located)."""
        from . import aharobot_loading as al

        self._open_eyes(ctrl.m)
        out, looks = [], []
        for x0, x1 in spans:  # drives on to the next stretch while it thinks about this one
            self.shift = 0.5 * (x0 + x1) - np.mean(X_SPAN)
            looks.append((x0, x1, *self._go_and_see(ctrl, al, find_all, dict(x0=x0, x1=x1))))
        for x0, x1, fr, found in looks:
            (fr.pos, fr.R), dets, self.locator.plane, dishes = found.result()
            if self.keep:
                self.pictures.append((fr, dets))
            for o in dishes:
                if x0 <= o.pos[0] <= x1 and Y_SPAN[0] <= o.pos[1] <= Y_SPAN[1] \
                        and all(self.locator._apart(o, k) for k in out):
                    out.append(o)
        return out

    def next_item(self, item, seen):
        """Turn to another item, last seen at `seen`."""
        self.pos = self.R = self.fresh = None
        self.expected[item] = np.array(seen, float)
        span = min(SURVEY, key=lambda s: abs(seen[0] - np.mean(s)))
        self.shift = np.mean(span) - np.mean(X_SPAN)

    def touched(self, item, top, thick):
        """The hand has felt that a plate's top is at height `top`: where the plate is, then, is
        further along, or less far along, the line of sight it was seen on."""
        self.stands_on[item] = top - thick
        z = top - thick / 2
        self.pos = self.seen_from + (self.pos - self.seen_from) * (z - self.seen_from[2]) / (self.pos[2] - self.seen_from[2])
        return self.pos.copy()

    def _go_and_see(self, ctrl, al, think, what, back=False):
        """Drive to where the counter is in view, take the picture, start to `think` (find_one or find_all, with `what`) about it, and
        return to the start spot, or with `back` to where the robot was, its arm as it was: a cup just pushed over
        is best picked from there. (Re-picking it from a new spot dropped 6 of 6 glasses even
        with exact positions, against 0 of 6 from the old one.)"""
        m, d = ctrl.m, ctrl.d
        base = [float(d.qpos[m.joint(j).qposadr[0]]) for j in ("base_x", "base_y", "base_yaw")]
        arm = d.qpos[ctrl.qadr[al.SIDE]].copy()
        aside = np.array([self.shift, 0.0, 0.0])
        self._stand(ctrl, al, VIEW_LIFT, VIEW + aside)
        look_at(ctrl, box(X_SPAN + self.shift, Y_SPAN, (scene.COUNTER_Z, scene.COUNTER_Z + 0.13)))
        stood = None if self.args["perfect"] else [float(d.qpos[m.joint(j).qposadr[0]]) for j in ("base_x", "base_y", "base_yaw")]
        frame = self.camera.see(d)
        found = think.soon(m=m, d=d, fr=frame, keep=self.keep, base=stood, locator=self.locator, shift=self.shift, **what)
        nod(ctrl, 0.0)
        self._stand(ctrl, al, 1.0, al.START_BASE + aside, parked=True)
        if getattr(ctrl, "planner", None) is not None:
            ctrl.planner.park("l" if al.SIDE == "r" else "r")
        if back:
            ctrl.move_joints(al.SIDE, arm, 1.5)
            g.drive_base(ctrl, *base, clear_y=al.clear_y(), keep_out=al.chassis_blocked)
        return frame, found  # found: a Job

    def _stand(self, ctrl, al, lift, base, parked=False):
        """Back away from the counter, put both arms in the ready pose at `lift`, drive to `base`.
        All on the way if together.ON. parked: the arm that isn't used goes straight on to the top of its lift."""
        d, m = ctrl.d, ctrl.m
        x, yaw = (d.qpos[m.joint(j).qposadr[0]] for j in ("base_x", "base_yaw"))
        y = d.qpos[m.joint("base_y").qposadr[0]]
        home = variants.home(al.VARIANT, lift)
        ready = {s: np.array([home.get(f"joint_{s}{k}", 0.0) for k in range(1, 7)]) for s in "rl"}
        if together.ON and ctrl.planner is not None:
            other = together.OTHER[al.SIDE]
            if parked:
                ready[other][0] = m.jnt_range[ctrl.jids[other][0], 1]
            if together.go(ctrl, base, al.chassis_blocked, al.SIDE, first=ready[al.SIDE], other=ready[other]):
                return
        if y > al.START_BASE[1] + 0.05:
            g.drive_base(ctrl, x, al.START_BASE[1], yaw, clear_y=None)
        for s in "rl":
            ctrl.move_joints(s, ready[s], 1.5)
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
