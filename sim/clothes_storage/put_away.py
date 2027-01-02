"""The robot puts one folded garment away: it opens the drawer, looks in, picks the garment
off the side table, lays it where its kind goes, facing the same way, and closes the drawer.

    MUJOCO_GL=egl python sim/clothes_storage/put_away.py --robot tall_onepost --homes 0-3
    MUJOCO_GL=egl python sim/clothes_storage/put_away.py --robot pitch_onepost --homes 1 --types tshirt --mp4 runs/clothes

Real contact and friction throughout, nothing is welded. What is assumed:

* the garment has been folded and lies with one edge 6 cm over the table's front edge. Which
  edge (the folded one or the one opposite) is chosen here from the way the garments in the
  drawer face, so the folding step would have to be told;
* what is in every drawer was learned beforehand (storage_map.learn, with the drawers slid
  open by the simulator); the target drawer is opened by the robot and looked into again;
* garments can't come unfolded (see dresser.py and carry_bench.py).

How it lays a garment down: held by one edge it hangs from the hand. The far edge touches
down first and the hand then moves over and down in an arc, like closing a book. For a
standing row the garment is simply lowered, folded edge up. The other hand holds the drawer.
Garments that belong at the back, under the drawers above, are laid down nearer the front and
dragged back with closed fingertips; between drags the simulator says where the garment is.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "design_study", HERE.parent / "dish_unloading", HERE.parent / "dishwasher_loading"):
    sys.path.insert(0, str(p))
import dresser as dr  # noqa: E402
import first_shelf as fs  # noqa: E402  (its base + arm planner)
import storage_map as sm  # noqa: E402
from planning import ArmPlanner  # noqa: E402
from self_check import judge as judge_self  # noqa: E402

g, al = fs.g, fs.al
S = fs.S  # the right arm
X, Y, Z = np.eye(3)
CLEAR_Y = -1.25  # the robot drives sideways at this distance
PRESS_N = (5.0, 15.0)  # N, how hard the fingertips press on a garment while dragging it
PRESS_FRICTION = [None]  # of the fingertips while they press on a garment to drag it (--press-friction); None: the model's 1.5
MAX_DOWN = 0.03  # m the hand may go below the planned height to get there
PRESS = 0.006  # how far the fingertips aim below the garment's top when dragging it
TIP = 0.02  # from the grasp point to the fingertips
PADS_LOWER = 0.006  # m that the flat pads reach further than the stock fingertips
STICKS = 0.032  # how much of a fold's edge the robot leaves sticking out over the table's shelf
SHELF_MORE = 0.012  # m the hand may go further to get the shelf where it should be
UNDER = 0.13  # how far in front of the drawers above a hand low in a drawer has to stay
NUDGE = 0.02  # how far the hand's grasp point goes in past the garment's edge


def nudge(size):
    """The same, but no further than the garment sticks out: the fingertips would hit the table."""
    return min(NUDGE, min(dr.OVERHANG, 0.4 * size[1]) - TIP - 0.002)


@dataclass
class Trial:
    robot: str
    home: int
    type: str
    stage: str = "start"
    success: bool = False
    notes: list = field(default_factory=list)
    result: dict = field(default_factory=dict)


# the planner in first_shelf.py was written for a kitchen counter at y = 0; here only real
# overlaps count, which it checks itself
al.chassis_blocked = lambda x, y, yaw: False
fs.front_y = lambda yaw: -0.30
fs.BACK_Y = -1.15


def body_points(w):
    d = w.d
    names = ["garment"] + [f"garment_{i}" for i in range(1, dr.SEGMENTS)]
    return np.array([d.body(n).xpos for n in names])


def others(w):
    return {it.name: w.d.body(it.name).xpos.copy() for it in w.home.items}


def held(w):
    return g.holding(w.m, w.d, S, "garment")


# --------------------------------------------------------------------------------- drawers
def handle_pose(w, i):
    o, _ = w.drawer_pose(i)
    yf = -(dr.IN_D + dr.T) / 2 - 0.004 - dr.T / 2 - dr.HANDLE_OUT
    return o + [dr.HANDLE_X, yf, 0.09], g.tcp_frame(Y, Z)


STAYS_N = 60.0  # N it takes to move an open drawer that stays put by itself (--drawer-stays); 4 N otherwise


def open_drawer(w, ctrl, i, tr):
    m, d = w.m, w.d
    p, R = handle_pose(w, i)
    tr.stage = "open drawer"
    pl = fs.plan(ctrl, [[(p - 0.10 * Y, R), (p + 0.012 * Y, R)]], 1, [f"drawer{i}"], st := {})
    if pl is None:
        tr.notes.append(f"can't reach the handle {st}")
        return False
    base, qs, _ = pl
    g.set_gripper(ctrl, S, 0.03)
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
    ctrl.move_joints(S, qs[0], 2.5, transit=False)
    g.drive_base(ctrl, *base, clear_y=None)
    fs.go(ctrl, qs[1], 1.0)
    g.close_gripper(ctrl, S)
    q = lambda: d.qpos[m.joint(f"drawer{i}").qposadr[0]]  # noqa: E731
    # pull straight back with the base
    sight = getattr(w, "sight", None)  # a robot that goes by its camera: tray_eyes.py
    if sight:
        sight.pulled(i, 0.0)
    g.drive_base(ctrl, base[0], base[1] - dr.OPEN - 0.005, base[2], clear_y=None, speed=0.2)
    g.set_gripper(ctrl, S, 0.03)
    if sight:
        sight.pulled(i, base[1] - d.qpos[m.joint("base_y").qposadr[0]])
    x, y, yaw = (d.qpos[m.joint(j).qposadr[0]] for j in ("base_x", "base_y", "base_yaw"))
    g.drive_base(ctrl, x, min(y - 0.12, CLEAR_Y), yaw, clear_y=None)
    seen = not sight or sight.find_drawer(i, q())
    for back in (0.06, 0.12):  # again from a little further back
        if not seen:
            g.drive_base(ctrl, x, min(y - 0.12, CLEAR_Y) - back, yaw, clear_y=None)
            seen = sight.find_drawer(i, q())
    if not seen:
        tr.notes.append("can't see the drawer open")
        return False
    tr.notes.append(f"drawer pulled out {100 * q():.0f} cm")
    return q() > 0.9 * dr.OPEN


def close_drawer(w, ctrl, i, tr):
    m, d = w.m, w.d
    o, _ = w.drawer_pose(i)
    tr.stage = "close drawer"
    # closed fingertips on the front, between the handles
    p = o + [0.05, -(dr.IN_D + dr.T) / 2 - 0.004 - dr.T / 2, 0.075]
    R = g.tcp_frame(Y, X)
    pl = fs.plan(ctrl, [[(p - 0.10 * Y, R), (p - 0.03 * Y, R)]], 1, ["garment"], st := {})
    if pl is None:
        tr.notes.append(f"can't reach the drawer front {st}")
        return False
    base, qs, _ = pl
    g.drive_base(ctrl, d.qpos[m.joint("base_x").qposadr[0]], CLEAR_Y, base[2], clear_y=None)
    g.close_gripper(ctrl, S, seconds=0.5)
    if hasattr(w, "rest_left"):  # with two hands: also the arms clear of each other
        import two_hands as th

        th.swing(w, ctrl, qs[0], w.rest_left)
    else:
        ctrl.move_joints(S, qs[0], 2.5, transit=False)
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
    g.drive_base(ctrl, *base, clear_y=None)
    fs.go(ctrl, qs[1], 0.6)
    sight, far = getattr(w, "sight", None), d.qpos[m.joint(f"drawer{i}").qposadr[0]]
    if sight:
        sight.pulled(i, far)  # its place isn't to be trusted from here on
    g.drive_base(ctrl, base[0], base[1] + far + 0.03, base[2], clear_y=None, speed=0.2)
    if sight:
        sight.pulled(i, 0.0)
        g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
        if not sight.find_drawer(i, 0.0):
            tr.notes.append("can't see the drawer shut")
            return False
    left = d.qpos[m.joint(f"drawer{i}").qposadr[0]]
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
    tr.notes.append(f"drawer left {100 * left:.1f} cm open")
    return left < 0.03


class Holder:
    """The other hand keeps the drawer from sliding: it pinches the top edge of the drawer's
    front from above. Finds a place for it next to a planned motion of the working arm."""

    side = "l" if S == "r" else "r"
    UP = 0.09  # m above the edge before and after

    def __init__(self, w, ctrl, i):
        self.w, self.i = w, i
        self.d2 = mujoco.MjData(w.m)
        self.d2.qpos[:] = ctrl.d.qpos
        self.c2 = al.Controller(w.m, self.d2)
        self.found = {}  # base pose -> (arm targets above, arm targets at the edge)
        self.hanging = Hanging(w)

    def __call__(self, base, qs, opt):
        m, d2, c2, s = self.w.m, self.d2, self.c2, self.side
        g._set_base(m, d2, *base)
        o, _ = self.w.drawer_pose(self.i)
        edge = o + [0, -(dr.IN_D + dr.T) / 2 - 0.004, dr.WALL_H / 2 - 0.008 + (dr.WALL_H + 0.045) / 2 - 0.012]
        d2.qpos[c2.qadr[S]] = qs[len(qs) // 2]
        for x in (-0.25, -0.33, -0.15, 0.25, 0.33, 0.15, -0.05, 0.05):
            for sgn in (1, -1):
                for lean in (0.0, 0.5):  # leaning: fingers point down and into the drawer
                    a = -np.cos(lean) * Z + np.sin(lean) * Y
                    R = g.tcp_frame(a, sgn * (np.cos(lean) * Y + np.sin(lean) * Z))
                    q1, e1 = c2._ik_search(s, edge + [x, 0, 0], R, 120, 0.004)
                    if e1 > 0.006:
                        continue
                    d2.qpos[c2.qadr[s]] = q1
                    q0, e0 = c2._ik_once(s, edge + [x, 0, self.UP], False, 120, None, R)
                    if e0 > 0.008 or np.abs(q0[1:] - q1[1:]).max() > 0.7:
                        continue
                    if self._clear(q0, qs[:1]) and self._clear(q1, qs) and self._off_garment((q0, q1), qs):
                        self.found[tuple(base)] = (q0, q1)
                        return True
        return False

    def _clear(self, q, qs):
        """Nothing touches while this hand is at q and the working arm goes through qs."""
        d2, c2, s = self.d2, self.c2, self.side
        d2.qpos[c2.qadr[s]] = q
        a = np.array([x for x in qs if x is not None])
        path = [a[0]] + [u + (v - u) * t for u, v in zip(a[:-1], a[1:]) for t in (0.5, 1.0)]
        for r in path:
            d2.qpos[c2.qadr[S]] = r
            mujoco.mj_forward(self.w.m, d2)
            if g.robot_collisions(self.w.m, d2, ["garment"], touch_ok=g.FINGERS[s] + g.FINGERS[S], touch_tol=0.02, self_collide=True):
                return False
        return True

    def _off_garment(self, mine, qs):
        """This hand doesn't touch the garment that hangs from the other one."""
        d2, c2 = self.d2, self.c2
        for q in mine:
            d2.qpos[c2.qadr[self.side]] = q
            high = qs[0] + 0.10 * np.eye(len(qs[0]))[0]  # where it hangs while this hand moves in
            for r in (high, qs[0], qs[1]):
                d2.qpos[c2.qadr[S]] = r
                if self.hanging.touched(d2):
                    return False
        return True


class Hanging:
    """Where the garment is while it hangs from the hand, for any arm pose, to keep the other arm off it."""

    def __init__(self, w):
        self.w = w
        m = w.m
        self.across = g.tcp_frame(Y, Z).T @ X  # its width, as seen from the hand that picks it up (pick)
        self.seg = np.linalg.norm(body_points(w)[1] - body_points(w)[0])
        self.free = m.joint("garment_free").qposadr[0]
        self.hinges = [m.joint(f"garment_h{i}").qposadr[0] for i in range(1, dr.SEGMENTS)]
        self.cloth = {m.body("garment").id, *(m.body(f"garment_{i}").id for i in range(1, dr.SEGMENTS))}
        mine = (f"link_{Holder.side}",)
        self.arm = {b for b in range(m.nbody) if m.body(b).name.startswith(mine)}

    def touched(self, d2):
        m = self.w.m
        mujoco.mj_kinematics(m, d2)
        p, R = g.tcp_pose(m, d2, S)
        x = R @ self.across * [1, 1, 0]
        x /= np.linalg.norm(x)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack([x, -Z, np.cross(x, -Z)]).ravel())
        d2.qpos[self.free:self.free + 7] = [*(p - Z * (self.seg / 2 - NUDGE)), *quat]
        d2.qpos[self.hinges] = 0
        mujoco.mj_forward(m, d2)
        for i in range(d2.ncon):
            a, b = (m.geom_bodyid[k] for k in (d2.contact[i].geom1, d2.contact[i].geom2))
            if (a in self.cloth and b in self.arm) or (b in self.cloth and a in self.arm):
                return True
        return False


# --------------------------------------------------------------------------------- garment
def pull_out(w, ctrl, tr):
    """The garment lies flat on the table, as folding left it, and there is no edge to grip. The closed
    right hand pulls it towards the robot until its near edge sticks out over the table's: a flat garment
    by pressing on top, a small thick one (folded to stand in a drawer) from behind its far edge."""
    hook = w.style == "filed"
    size = dr.TYPES[w.kind][0 if w.style == "flat" else 1]
    want = min(dr.OVERHANG, 0.4 * size[1])  # more, and it tips over the edge
    longer = PADS_LOWER if w.gripper != "stock" else 0.0
    rng = np.random.default_rng(1)
    tr.stage = "pull out"
    g.close_gripper(ctrl, S, seconds=0.5)
    press = Press(w, ctrl)
    came = 1.0  # how much of the last pull the garment followed; the fingers slip a little
    for n in range(6):
        b = body_points(w)
        near = b[0] - (b[1] - b[0]) / 2  # the middle of its near edge; a camera would tell to about 0.5 cm
        left = near[1] - (dr.TABLE_Y - want) + rng.normal(0, 0.005)
        if left < 0.012:
            break
        # press where the fingers are still over the table at the end
        along = (b[1] - b[0]) / np.linalg.norm(b[1] - b[0])
        at = near + along * min(max(want + 0.025, size[1] / 2), size[1] - 0.015)
        at[2] = dr.TABLE_Z + size[2] + TIP + longer - PRESS
        pull = min(left / came, at[1] - dr.TABLE_Y - 0.018)
        up = 0.08
        if hook:
            gap = 0.03  # fingertips come down this far behind it
            at = near + along * (size[1] + gap)
            at[2] = dr.TABLE_Z + 0.012 + TIP + longer
            pull, up = left + gap - 0.018, 0.05 + size[2]  # the finger is about 2 cm deep
        paths = []
        for lean in np.radians((0, 15, 30, 45)):
            a = -np.cos(lean) * Z + np.sin(lean) * Y
            for s in (1, -1):
                R = g.tcp_frame(a, s * (np.cos(lean) * Y + np.sin(lean) * Z))
                end = at - pull * Y
                paths.append([(at + up * Z, R), (at, R), (end, R), (end + (up + 0.02) * Z + (0.02 * Y if hook else 0), R)])
        for pair in (paths[k:k + 2] for k in range(0, len(paths), 2)):
            if pl := fs.plan(ctrl, pair, 1, ["garment"], st := {}, tries=200):
                break
        if pl is None:
            tr.notes.append(f"can't reach the fold to pull it out {st}")
            return False
        here, qs, _ = pl
        g.drive_base(ctrl, here[0], CLEAR_Y, here[2], clear_y=CLEAR_Y)
        ctrl.move_joints(S, qs[0], 2.5, transit=False)
        g.drive_base(ctrl, *here, clear_y=None)
        fs.go(ctrl, qs[0], 0.5)
        if hook:
            fs.go(ctrl, qs[1], 0.8)
            fs.go(ctrl, qs[2], max(1.0, pull / 0.06))
            fs.go(ctrl, qs[2] + 0.35 * (qs[1] - qs[2]), 0.6)  # let go of it first: lifted while it still pulled, the hand flung the fold off the table
        else:
            usual = w.m.geom_friction.copy()
            slippery(w, PRESS_FRICTION[0])
            press.lower(qs[1])
            press.drag(qs[1], qs[2], max(1.0, pull / 0.06))
            w.m.geom_friction[:] = usual
        fs.go(ctrl, qs[3], 0.8)
        g.drive_base(ctrl, here[0], CLEAR_Y, here[2], clear_y=None)
        tr.result["pulls"] = n + 1
        if body_points(w)[:, 2].min() < dr.TABLE_Z - 0.10:
            tr.notes.append("it fell off the table")
            return False
        came = np.clip((b[0] - body_points(w)[0])[1] / pull, 0.4, 1.0)
    b = body_points(w)
    near = b[0] - (b[1] - b[0]) / 2
    tr.result["sticks_out_cm"] = round(100 * float(dr.TABLE_Y - near[1]), 1)
    if dr.TABLE_Y - near[1] < 0.5 * want:
        tr.notes.append("couldn't pull the fold out over the table's edge")
        return False
    return True


def shelf_front(w):
    """y of the pull-out shelf's front edge."""
    return dr.TABLE_Y - dr.SHELF_D + w.d.qpos[w.m.joint("shelf").qposadr[0]]


def slide_shelf(w, ctrl, tr, front):
    """The right hand takes a bar on the shelf's front and slides the shelf until its front edge is at y = `front`."""
    tr.stage = "slide the shelf"
    now = shelf_front(w)
    into = front > now
    R = g.tcp_frame(Y, Z)
    options = []
    for x in (dr.SHELF_BAR_X, -dr.SHELF_BAR_X):
        bar = np.array([dr.TABLE_X + x, now - dr.SHELF_BAR + 0.010, dr.TABLE_Z - dr.SHELF_STEP - dr.SHELF_T / 2])
        end = bar + (front - now) * Y
        more = end + np.sign(front - now) * SHELF_MORE * Y  # in case the bar gave way between the fingers
        options.append([(bar - 0.10 * Y, R), (bar, R), ((bar + end) / 2, R), (end, R), (more, R), (end - 0.10 * Y, R)])
    # the plan has the shelf where it is now, so contact with it doesn't count
    pl = fs.plan(ctrl, options, 1, ["shelf"], st := {}, tries=600, keep=3)
    if pl is None:
        tr.notes.append(f"can't slide the shelf {dict(sorted(st.items(), key=lambda kv: -kv[1])[:4])}")
        return False
    base, qs, _ = pl
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=CLEAR_Y)
    g.set_gripper(ctrl, S, 0.018)
    ctrl.move_joints(S, qs[0], 2.5, transit=False)
    g.drive_base(ctrl, *base, clear_y=None)
    fs.go(ctrl, qs[1], 1.0)
    g.close_gripper(ctrl, S)
    for q in qs[2:4]:
        fs.go(ctrl, q, max(0.5, abs(front - now) / 2 / 0.12))
    ctrl.run(0.2)
    short = np.clip(abs(front - now) - abs(shelf_front(w) - now), 0, SHELF_MORE)
    if short > 0.002:
        fs.go(ctrl, qs[3] + short / SHELF_MORE * (qs[4] - qs[3]), 0.5)
        ctrl.run(0.2)
    g.set_gripper(ctrl, S, 0.018)
    fs.go(ctrl, qs[5], 0.8)
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
    off = shelf_front(w) - front
    tr.result["shelf_in_off_mm" if into else "shelf_out_off_mm"] = round(1000 * float(off), 1)
    if abs(off) > 0.01:
        tr.notes.append(f"the shelf stopped {1000 * off:.0f} mm off")
        return False
    return True


def free_edge(w, ctrl, tr):
    """Push the shelf in until the fold's near edge, wherever it landed, sticks out over the shelf's front. The edge
    can ride in with the shelf, so the robot looks again."""
    b = body_points(w)
    size = dr.TYPES[w.kind][0 if w.style == "flat" else 1]
    want = min(STICKS, 0.35 * size[1])  # more, and a short one tips over
    rng = np.random.default_rng(2)
    for n in range(3):
        b2 = body_points(w)
        near = (b2[0] - (b2[1] - b2[0]) / 2)[1]  # the middle of the edge; a camera would tell to about 0.5 cm
        lacks = near + rng.normal(0, 0.005) + want - shelf_front(w)
        if n and lacks < 0.010:
            break
        if not slide_shelf(w, ctrl, tr, min(shelf_front(w) + lacks, dr.TABLE_Y)):
            return False
        tr.result["shelf_pushes"] = n + 1
    b2 = body_points(w)
    tr.result["sticks_out_cm"] = round(100 * float(shelf_front(w) - (b2[0] - (b2[1] - b2[0]) / 2)[1]), 1)
    tr.result["fold_moved_cm"] = round(100 * float(np.linalg.norm(b2 - b, axis=1).max()), 1)
    return True


def pick(w, ctrl, tr):
    m, d = w.m, w.d
    size = dr.TYPES[w.kind][0 if w.style == "flat" else 1]
    p0 = d.body("garment").xpos.copy()
    into = body_points(w)[1] - p0  # square to its edge, however it lies
    into = into * [1, 1, 0] / np.linalg.norm(into[:2])
    edge = p0 - into * size[1] / dr.SEGMENTS / 2
    R = g.tcp_frame(into, Z)
    into_by = nudge(size)
    if w.shelf:  # no further than the garment sticks out now
        into_by = min(into_by, shelf_front(w) - 0.003 - edge[1] - TIP)
    grasp = edge + into_by * into
    tr.stage = "pick"
    pl = fs.plan(ctrl, [[(grasp - 0.10 * into, R), (grasp, R), (grasp + 0.10 * Z, R)]], 1, ["garment"], st := {})
    if pl is None:
        tr.notes.append(f"can't reach the garment {st}")
        return False
    base, qs, _ = pl
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=CLEAR_Y)
    g.set_gripper(ctrl, S, size[2] / 2 + 0.018)
    ctrl.move_joints(S, qs[0], 2.5, transit=False)
    g.drive_base(ctrl, *base, clear_y=None)
    fs.go(ctrl, qs[1], 1.0)
    g.close_gripper(ctrl, S)
    fs.go(ctrl, qs[2], 1.0)
    ctrl.run(0.3)
    if not held(w) or d.body("garment").xpos[2] < p0[2] + 0.05:
        tr.notes.append("didn't get hold of the garment")
        return False
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
    return True


def lay_paths(w, spot, size, held, tilts=(0, 25, 45), lows=(0.022, 0.045, 0.08), clear=0.09):
    """Hand paths (lists of TCP poses) that put the garment, held by its edge `held`, on the
    spot, best first, and for each the index of the pose where the hand lets go. Any poses
    after the next one (backing off) drag the garment to the back with closed fingers. `clear`: how far
    the hand stays in front of the drawers above while the garment still hangs (their handles stick out 4.5 cm)."""
    o, _ = w.drawer_pose(spot.drawer)
    mid = o + [*spot.pos, spot.z]
    wd, ln, t = size
    longer = PADS_LOWER if w.gripper != "stock" else 0.0
    over = o[2] + dr.WALL_H / 2 - 0.008 + (dr.WALL_H + 0.045) / 2 + 0.02  # to clear the drawer's front going in
    out = []
    if spot.style == "filed":  # lower it, folded edge up, a finger on either side
        end = mid + [0, 0, ln - nudge(size) + 0.006]
        for lean in np.radians((0, 12, -12, 20, -20)):  # leaning keeps the wrist off the drawer's front
            a = -np.cos(lean) * Z + np.sin(lean) * Y
            for s in (1, -1):
                R = g.tcp_frame(a, s * (np.cos(lean) * Y + np.sin(lean) * Z))
                end = mid + [0, -0.35 * ln * np.sin(lean), ln - nudge(size) + 0.006]  # its lower edge swings out
                out.append(([(np.r_[end[:2], over + ln - nudge(size)], R), (end + [0, 0, 0.08], R), (end, R), (end + [0, 0, 0.16], R)], 2))
        return out
    away = {"front": -Y, "back": Y, "left": -X, "right": X}[spot.facing]
    if held == "open":
        away = -away
    for tilt in (np.radians(t_) for t_ in tilts):
        a = -np.cos(tilt) * Z - np.sin(tilt) * away  # fingers point down, and in over the garment
        n = np.cross(np.cross(a, Z if tilt else away), a)
        n = away if not tilt else np.cos(tilt) * away - np.sin(tilt) * Z
        for low in lows:
            end = mid + away * (ln / 2 - nudge(size) - 0.015) + [0, 0, t / 2 + low + longer]
            # The hand goes round the far edge, where the garment touches down first: sideways
            # at first, then down. (Down first makes the cloth belly out ahead of the hand and
            # fold up under it.)
            tail = mid - away * ln / 2
            r = ln - nudge(size)
            high = r - 0.012 - (end[2] - mid[2])  # from where the hanging far edge just touches
            arc = [end + (tail + 0.04 * ln * away - end) * (1 - np.sin(f)) * [1, 1, 0] + [0, 0, high * np.cos(f)]
                   for f in np.linspace(0, np.pi / 2, 9)]
            # The hand can't go in under the drawers above. If the far edge lies there, lay the
            # garment down nearer to the robot, let go, and drag it back with closed fingers
            # pressing on its top. (Pushed by its near edge, it buckles instead of sliding.)
            short, least = (max(0.0, max(q[1] for q in arc[:4]) + c, arc[-1][1] + UNDER) for c in (clear, 0.09))
            # no nearer than fits behind the drawer's front, where the near edge would end up standing
            fits = mid[1] - (ln if abs(away[1]) else wd) / 2 - (o[1] - dr.IN_D / 2) - 0.015
            short = min(short, max(least, fits))
            arc = [q - short * Y for q in arc]
            drag = []
            if short > 0.02:
                press = np.r_[mid[0], min(mid[1] + 0.3 * (ln if abs(away[1]) else wd), -UNDER), mid[2] + t + TIP + longer - PRESS]
                drag = [press - short * Y + 0.07 * Z, press - short * Y, press - short / 2 * Y, press, press + 0.10 * Z - 0.10 * Y]
            for s in (1, -1):
                R = g.tcp_frame(a, s * n)
                lay = [np.r_[arc[0][:2], max(arc[0][2] + 0.03, over + r)], *arc, arc[-1] - 0.14 * a - (0.10 * Y if short > 0.02 else 0)]
                out.append(([(q, R) for q in lay + drag], len(lay) - 2))
    return out


def plan_place(w, ctrl, spot, hold=True, edges=("spine", "open")):
    """Find how to lay the garment down: which edge to hold and the motion.
    Returns (edge, base pose, arm targets, index of letting go, way, holding
    hand's targets or None), or None and why."""
    size = dr.TYPES[w.kind][0 if spot.style == "flat" else 1]
    holder = Holder(w, ctrl, spot.drawer) if hold else None
    one_handed, st = None, {}
    ways = {e: lay_paths(w, spot, size, e) for e in edges}
    for k in range(0, max(map(len, ways.values())), 2):  # the least tilt that works
        for e in edges:
            pair, at = [p for p, _ in ways[e][k:k + 2]], ways[e][k][1]
            pl = fs.plan(ctrl, pair, at, ["garment"], st := {}, tries=200 if k == 0 else 100, keep=2, accept=holder)
            if pl:
                return (e, *pl[:2], at, k // 2, holder.found[tuple(pl[0])] if holder else None), st
            if one_handed is None and st.get("vetoed"):  # this way works, but only without holding the drawer
                one_handed = (e, pair, at, k // 2)
    if one_handed:
        e, pair, at, way = one_handed
        pl = fs.plan(ctrl, pair, at, ["garment"], st := {}, tries=400, keep=2)
        if pl:
            return (e, *pl[:2], at, way, None), st
    return None, st


def hand_y(w, ctrl, q):
    """y of the hand's grasp point at arm targets q, with the base where it is."""
    d2 = mujoco.MjData(w.m)
    d2.qpos[:] = w.d.qpos
    d2.qpos[ctrl.qadr[S]] = q
    mujoco.mj_kinematics(w.m, d2)
    return g.tcp_pose(w.m, d2, S)[0][1]


def pressing(w):
    """N with which the closed fingers press on the garment being put away. On the robot, the
    lift's and the arm's motor currents would have to tell; here it is the simulator's contact force."""
    w = getattr(w, "real", w)
    m, d, total, f = w.m, w.d, 0.0, np.zeros(6)
    parts = {"garment", *(f"garment_{i}" for i in range(1, dr.SEGMENTS))}
    for i in range(d.ncon):
        names = [m.body(m.geom_bodyid[x]).name for x in (d.contact[i].geom1, d.contact[i].geom2)]
        if any(n in g.FINGERS[S] for n in names) and any(n in parts for n in names):
            mujoco.mj_contactForce(m, d, i, f)
            total += abs(f[0] * d.contact[i].frame[2])  # the vertical part
    return total


def slippery(w, mu):
    """Sets the friction of the fingertips (the simulation's default is 1.5; between cloth, wood and cloth it is 0.6)."""
    if mu:
        for b in g.FINGERS[S]:
            w.m.geom_friction[w.m.geom_bodyid == w.m.body(b).id, 0] = mu


class Press:
    """Moves the hand while the lift goes down until the fingers press on the garment, and
    keeps them pressing as the garment's top rises and falls under them."""

    def __init__(self, w, ctrl):
        self.w, self.ctrl, self.down = w, ctrl, 0.0  # m below the planned height

    def at(self, q):
        q = q.copy()
        q[0] -= self.down
        return q

    def feel(self):
        n = pressing(self.w)
        # small steps: the arm and the pile of clothes are stiff, about 10 N per mm
        if n < 0.5:
            self.down = min(self.down + 0.0015, MAX_DOWN)
        elif n < PRESS_N[0]:
            self.down = min(self.down + 0.0005, MAX_DOWN)
        elif n > PRESS_N[1]:
            self.down = max(self.down - min(0.0015, (n - PRESS_N[1]) * 1e-4), -0.01)
        return n

    def lower(self, q):
        self.down = 0.0
        fs.go(self.ctrl, q, 0.6)
        while self.feel() < PRESS_N[0] and self.down < MAX_DOWN:
            self.ctrl.move_joints(S, self.at(q), 0.12, transit=False)

    def drag(self, a, b, seconds):
        """From arm targets a to b on a straight line."""
        m, d2 = self.ctrl.m, mujoco.MjData(self.ctrl.m)
        d2.qpos[:] = self.w.d.qpos
        d2.qpos[self.ctrl.qadr[S]] = b
        mujoco.mj_kinematics(m, d2)
        pose = [x.copy() for x in g.tcp_pose(m, d2, S)]
        path = fs.follow(al.Controller(m, d2), d2, a.copy(), pose, 0.005) or [b]
        for q in path:
            self.ctrl.move_joints(S, self.at(q), max(seconds / len(path), 0.05), transit=False)
            self.feel()


def still_to_go(w, ctrl, spot, tr):
    """How far (m) the garment in the drawer still has to go to the back, from the head camera's picture; or None."""
    size = dr.TYPES[w.kind][0]
    d = w.d
    at = [float(d.qpos[w.m.joint(j).qposadr[0]]) for j in ("base_x", "base_y", "base_yaw")]
    th_ = sys.modules["two_hands"]
    th_.stand_firm(w, None)
    arms = [th_.raised(d.qpos[ctrl.qadr[s]], 0.12, ctrl, s) for s in (S, Holder.side)]
    th_.play(ctrl, [tuple(arms)], 1.0)  # out over the drawer's front, not into it
    g.drive_base(ctrl, at[0], CLEAR_Y, at[2], clear_y=None)
    out = [np.r_[q[0], sg * 1.5, 0.0, rest[3:]] for q, sg, rest in zip(arms, (-1, 1), (w.rest_right, w.rest_left))]  # as for learning where things go
    if n := th_.swing(w, ctrl, *out, 1.5):
        tr.notes.append(f"arms were close to something when making way for the camera ({n})")
    f = w.sight.photo.see(w.sight.bd)
    th_.swing(w, ctrl, *arms, 1.5)
    g.drive_base(ctrl, *at, clear_y=None, speed=0.25)
    th_.stand_firm(w, at)
    got = where_in_drawer(f, w.drawer_pose(spot.drawer)[0], w.sight.looks_like, size, spot)
    tr.result.setdefault("fold_match", []).append(round(got[2], 2))
    return float(spot.pos[1] - got[1]) if got[2] < 0.5 else None


def from_above(f, points):
    """Colour without brightness, and a little of the brightness, of the picture at `points` (..., 3) of the room: (..., 4)."""
    from drawer_eyes import hue_of

    uv = f.project(points.reshape(-1, 3)).astype(np.float32).reshape(*points.shape[:-1], 2) - 0.5
    hue, light = hue_of(np.ascontiguousarray(f.rgb))
    return cv2.remap(np.dstack([hue, 0.25 * np.log(light + 8)]).astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def grid(size, step=0.005):
    """Points on the top of a fold, from its middle: x, y."""
    return np.stack(np.meshgrid(*(np.arange(-v / 2 + step / 2, v / 2, step) for v in size[:2]), indexing="ij"), -1)


def where_in_drawer(f, o, like, size, spot):
    """(x, y, misfit) of the middle of the fold just laid at about `spot`, in the drawer's frame `o`: where the picture looks most like it did on the
    table (`like`, from_above of grid(size)). What the drawer's front hides isn't counted."""
    step, z = 0.005, spot.z + size[2]
    p = grid(size)
    xs, ys = np.arange(-dr.IN_W / 2, dr.IN_W / 2, step), np.arange(-dr.IN_D / 2, dr.IN_D / 2, step)
    G = np.stack([*np.meshgrid(xs, ys, indexing="ij"), np.full((len(xs), len(ys)), z)], -1)
    I = from_above(f, G + o)  # noqa: E741
    eye = f.pos - o
    k = (-dr.IN_D / 2 - eye[1]) / (G[..., 1] - eye[1] + 1e-9)
    seen = eye[2] + k * (z - eye[2]) > dr.WALL_H + 0.01  # the line of sight passes over the drawer's front
    best = (np.inf,)
    for yaw in np.radians(np.arange(-9, 10, 3)):
        c, s = np.cos(yaw), np.sin(yaw)
        q = p @ np.array([[c, s], [-s, c]])
        for x in np.arange(spot.pos[0] - 0.05, spot.pos[0] + 0.051, 0.01):
            for y in np.arange(spot.pos[1] - 0.15, spot.pos[1] + 0.041, step):
                a = np.round((q + [x - xs[0], y - ys[0]]) / step).astype(int)
                ok = (a >= 0).all(-1) & (a < [len(xs), len(ys)]).all(-1)
                a = np.where(ok[..., None], a, 0)
                ok &= seen[a[..., 0], a[..., 1]]
                if ok.mean() < 0.4:
                    continue
                d = (I[a[..., 0], a[..., 1]] - like)[ok]
                d[:, 3] -= np.median(d[:, 3])  # another light
                e = float(np.minimum(np.linalg.norm(d, axis=-1) / 0.3, 1).mean())
                if e < best[0]:
                    best = e, x, y
    return best[1], best[2], best[0]


def drag_back(w, ctrl, spot, tr, qs):
    """The closed right hand drags the garment to the back, again and again until it is there."""
    press = Press(w, ctrl)
    above, start, half, end, off = qs
    rng = np.random.default_rng(0)
    o, _ = w.drawer_pose(spot.drawer)
    full = hand_y(w, ctrl, end) - hand_y(w, ctrl, start)
    for n in range(6):
        # How far it still has to go. A camera would tell; here it's the simulator, with
        # an error of about 0.7 cm.
        if getattr(w, "sight", None):
            left = full  # at first it's where the hands laid it
            if n:
                left = still_to_go(w, ctrl, spot, tr)
                tr.result.setdefault("saw_left_cm", []).append(None if left is None else round(100 * left, 1))
                if left is None:
                    break
        else:
            left = o[1] + spot.pos[1] - body_points(w)[:, 1].mean() + rng.normal(0, 0.007)
        if left < 0.01:
            break
        part = min(1.0, (left + 0.01) / full)  # the last part of the same stroke
        q0 = half + (start - half) * (2 * part - 1) if part > 0.5 else end + (half - end) * 2 * part
        fs.go(ctrl, q0 + above - start, 0.8)
        usual = w.m.geom_friction.copy()
        slippery(w, PRESS_FRICTION[0])
        press.lower(q0)
        if part > 0.5:
            press.drag(q0, half, 1.0 * (2 * part - 1))
        press.drag(half if part > 0.5 else q0, end, 1.0)
        fs.go(ctrl, off, 0.8)
        w.m.geom_friction[:] = usual
        tr.result["drags"] = n + 1


def place(w, ctrl, spot, tr, plan):
    m, d = w.m, w.d
    size = dr.TYPES[w.kind][0 if spot.style == "flat" else 1]
    _, base, qs, at, k, grip = plan
    tr.result["way"] = k
    tr.result["drawer_held"] = grip is not None
    other = Holder.side
    tr.stage = "carry"
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=CLEAR_Y)
    high = qs[0].copy()
    high[0] = min(max(high[0], d.qpos[ctrl.qadr[S][0]]) + 0.10, m.jnt_range[ctrl.jids[S][0], 1])
    now = d.qpos[ctrl.qadr[S]].copy()
    up = now.copy()
    up[0] = high[0]
    ctrl.move_joints(S, up, 1.0, transit=False)
    ctrl.move_joints(S, high, 3.0, transit=False)
    if grip:
        rest = d.qpos[ctrl.qadr[other]].copy()
        g.set_gripper(ctrl, other, 0.025, seconds=0.2)
        # around the hanging garment, which it would turn in the fingers or knock out of them
        planner = ArmPlanner(ctrl, timeout=20.0)
        if not planner.move(other, grip[0]):
            tr.notes.append("no planned way for the second arm around the garment")
            ctrl.move_joints(other, grip[0], 2.5, transit=False)
    if not held(w):
        tr.notes.append("dropped while carrying")
        return False
    g.drive_base(ctrl, *base, clear_y=None, speed=0.25)
    if grip:
        ctrl.move_joints(other, grip[1], 1.2, transit=False)
        g.close_gripper(ctrl, other, seconds=0.8)
        if not g.holding(m, d, other, f"drawer{spot.drawer}"):
            tr.notes.append("the other hand missed the drawer's edge")
    ctrl.run(0.5)
    q_drawer = lambda: d.qpos[m.joint(f"drawer{spot.drawer}").qposadr[0]]  # noqa: E731
    was = q_drawer()
    fs.go(ctrl, qs[0], 1.0)
    tr.stage = "place"
    for q in qs[1:at + 1]:
        d2 = mujoco.MjData(m)
        d2.qpos[:] = d.qpos
        d2.qpos[ctrl.qadr[S]] = q
        mujoco.mj_kinematics(m, d2)
        far = np.linalg.norm(g.tcp_pose(m, d2, S)[0] - g.tcp_pose(m, d, S)[0])
        fs.go(ctrl, q, max(0.45, far / 0.08) if spot.style == "flat" else 1.0)
    ctrl.run(0.4)
    if not held(w):
        tr.notes.append("lost it while laying it down")
    lies = body_points(w).mean(0)
    g.set_gripper(ctrl, S, size[2] / 2 + 0.012 if spot.style == "filed" else 0.035, seconds=0.6)
    fs.go(ctrl, qs[at + 1], 1.2)
    tr.result["letting_go_moved_cm"] = round(100 * float(np.linalg.norm(body_points(w).mean(0) - lies)), 1)
    if len(qs) > at + 2:
        g.close_gripper(ctrl, S, seconds=0.5)
        drag_back(w, ctrl, spot, tr, qs[at + 2:])
    ctrl.move_joints(S, high, 1.0, transit=False)
    tr.result["drawer_slid_cm"] = round(100 * float(was - q_drawer()), 1)
    if grip:
        g.set_gripper(ctrl, other, 0.025, seconds=0.5)
        ctrl.move_joints(other, grip[0], 1.0, transit=False)
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
    if grip and not planner.move(other, rest):
        far = abs(rest[0] - d.qpos[ctrl.qadr[other]][0])
        ctrl.move_joints(other, rest, max(2.0, far / 0.15), transit=False)  # the lift is slow
    if grip:
        off = np.abs(d.qpos[ctrl.qadr[other]] - rest).max()
        if off > 0.05:
            tr.notes.append(f"second arm not back in its place ({off:.2f})")
    return True


def judge(w, spot, before, tr):
    """Where the garment ended up, from the simulator."""
    o, _ = w.drawer_pose(spot.drawer)
    pts = body_points(w) - o
    mid = pts.mean(0)
    size = dr.TYPES[w.kind][0 if w.style == "flat" else 1]
    off = np.linalg.norm(mid[:2] - spot.pos)
    if w.style == "flat":
        to_spine = (pts[0] - pts[-1]) * (1 if w.held == "spine" else -1)
        want = {"front": -Y, "back": Y, "left": -X, "right": X}[w.truth.facing]
        turn = np.degrees(np.arccos(np.clip(to_spine[:2] @ want[:2] / np.linalg.norm(to_spine[:2]), -1, 1)))
        flat = np.ptp(pts[:, 2]) < 0.025 + 0.4 * size[2]
    else:
        turn = np.degrees(np.arccos(np.clip((pts[0] - pts[-1])[2] / np.linalg.norm(pts[0] - pts[-1]), -1, 1)))
        flat = turn < 25
    top = max(w.d.geom(f"garment_g{i}").xpos[2] for i in range(dr.SEGMENTS)) - o[2]
    top += size[2] / 2 if w.style == "flat" else size[1] / dr.SEGMENTS / 2  # a standing one's thickness is sideways
    now = others(w)
    slid = w.d.qpos[w.m.joint(f"drawer{spot.drawer}").qposadr[0]] - before[1]
    moved = max([np.linalg.norm(now[n] - p + [0, slid * (w.home.regions[it.region].drawer == spot.drawer), 0])
                 for it in w.home.items for n, p in [(it.name, before[0][it.name])]], default=0.0)
    inside = abs(mid[0]) < dr.IN_W / 2 and abs(mid[1]) < dr.IN_D / 2 and -0.01 < mid[2] < dr.WALL_H
    tr.result |= dict(off_cm=round(100 * off, 1), off_xy=[round(100 * float(v), 1) for v in mid[:2] - spot.pos], turn_deg=round(float(turn)), lies_well=bool(flat), top_cm=round(100 * top, 1),
                      others_moved_cm=round(100 * moved, 1), in_drawer=bool(inside))
    return bool(inside and off < 0.04 and turn < (15 if w.style == "flat" else 25) and flat and top < dr.WALL_H + 0.01 and moved < 0.03)


def size_of(kind, spot):
    return dr.TYPES[kind][0 if spot.style == "flat" else 1]


def OVER(size):  # noqa: N802
    return min(dr.OVERHANG, 0.4 * size[1])


def look_first(w, seed, view, spot, on_step=None):
    """(what the robot believes, its controller): it has found its own place, and knows the drawer from when it learnt where things go."""
    from tray_eyes import Sight
    from vision.camera import Camera

    sight = Sight(w, seed)
    sight.deep = Camera(sight.bm, "head_cam", seed=seed)
    sight.expect_on_table(size_of(w.kind, spot), OVER(size_of(w.kind, spot)))
    b = sight.world
    ctrl = al.Controller(b.m, b.d, on_step=on_step and (lambda *_: on_step(w.m, w.d)))
    ctrl.run(0.5)
    sight.since = 9.0  # it has only a rough idea where it is: look whatever the way driven
    sight.eyes(ctrl)
    sight.put_items(spot.drawer, view.seen)
    return b, ctrl


def run(robot, seed, kind, on_step=None, hold=True, gripper=None, two=False, from_fold=False, shelf=False, arranged=False, stays=False, fold=None, eyes=False, top=False):
    """fold: (width, length, thickness, kg) of the piece to put away, if not the usual one of its kind; what's in the drawers stays as it is."""
    warnings.filterwarnings("ignore")
    tr = Trial(robot, seed, kind)
    home = dr.random_home(seed, arranged, kind if top else None)
    if fold:
        was = dr.TYPES[kind]
        dr.TYPES[kind] = (tuple(fold[:3]), (fold[0], fold[1] / 2, was[1][2] * fold[2] / was[0][2]), fold[3])
    look = dr.World(seed, robot, home=home, gripper=gripper)
    look.reset(base=sm.LOOK_BASE)
    sm.arms_aside(look)
    smap = sm.learn(look, eyes=seed if eyes else None)
    if arranged:  # every fold is stored with its folded side in front, so there is nothing to read off the clothes, which can go wrong
        for h in smap.homes.values():
            h.facing = "front" if h.style == "flat" else h.facing
    spot, why = sm.choose_spot(smap, kind)
    if spot is None:
        tr.stage, tr.notes = "choose spot", [why]
        return tr
    if eyes and spot.on == "stack":  # single points of the depth picture are up to 2 cm off; the top of the stack as a whole isn't
        tops = [x.top for x in smap.views[spot.drawer].seen if x.type == kind and np.abs(x.centre - spot.pos).max() < 0.06]
        spot.z = min([spot.z, *(max(tops) + 0.003 for _ in tops[:1])])
    # the hand should end at the near side, or at whichever side is freer; if the wrist or the
    # base would hit something that way, take the other edge or open the drawer less far
    edges = ("spine", "open")
    if spot.facing == "back" or (spot.facing in ("left", "right") and (spot.pos[0] > 0) == (spot.facing == "right")):
        edges = ("open", "spine")
    if spot.style == "filed":
        edges = ("spine",)
    tr.stage = "plan place"
    w = dr.World(seed, robot, kind, home, held=edges[0], gripper=gripper)
    if w.style != spot.style:
        tr.stage, tr.notes = "choose spot", ["took flat for filed or the reverse"]
        return tr
    w.stays = stays
    w.reset(base=(0.0, CLEAR_Y, np.pi / 2))
    if eyes:
        w = look_first(w, seed, smap.views[spot.drawer], spot)[0]
        w.sight.opened[spot.drawer] = dr.OPEN
        w.sight._places()
    ctrl = al.Controller(w.m, w.d)
    g.close_gripper(ctrl, S)  # as it will be with the garment in it
    if not eyes:
        w.open_now(spot.drawer)
    both = plan = None
    if two:
        import two_hands as th

        rest = w.rest_left = w.d.qpos[ctrl.qadr["l" if S == "r" else "r"]].copy()
        rest_right = w.d.qpos[ctrl.qadr[S]].copy()
        both, st = th.plan(w, ctrl, spot, edges)
        if both is None:
            tr.notes.append(f"one hand, because with two: {st}")
        else:
            tr.result["plan_tries"] = st["tries"]
    if eyes and both is None:
        return tr  # only two hands go by the camera
    if both is None:
        plan, st = plan_place(w, ctrl, spot, hold, edges)
    if both is None and plan is None:
        tr.notes.append(f"no way to lay it there: {dict(sorted(st.items(), key=lambda kv: -kv[1])[:4])}")
        return tr
    edge = both.edge if both else plan[0]
    if eyes:
        w.sight.close()  # the pictures take a lot of memory, and the next one has its own
    lies = None
    if from_fold:  # where a finished fold may lie: up to 18 cm in from the table's edge, a little turned
        r = np.random.default_rng([seed, list(dr.TYPES).index(kind)])
        lies = (r.uniform(-0.05, 0.05), r.uniform(0.06, 0.18), np.radians(r.uniform(-6, 6)))
    if shelf:  # the fold's edge lands on the shelf, 4 to 9 cm in front of the table top: folds of real garments vary that much
        lies = (lies[0], -min(r.uniform(0.04, 0.09), 0.5 * dr.TYPES[kind][0 if spot.style == "flat" else 1][1]), lies[2])
    if eyes:  # the fold isn't quite where it was planned for
        r = np.random.default_rng([seed, list(dr.TYPES).index(kind)])
        lies = (r.uniform(-0.02, 0.02), -OVER(size_of(kind, spot)) + r.uniform(-0.01, 0.01), np.radians(r.uniform(-4, 4)))
    w = dr.World(seed, robot, kind, home, held=edge, gripper=gripper, lies=lies, shelf=shelf)
    w.reset(base=(dr.TABLE_X - 0.05, -0.62, np.pi / 2) if eyes else (0.0, CLEAR_Y, np.pi / 2))  # by camera: at the table, as after folding
    if eyes:
        w, ctrl = look_first(w, seed, smap.views[spot.drawer], spot, on_step)
        empty = w.sight.picture_empty()
        off = w.sight.find_on_table(empty)
        if off is None:
            tr.stage, tr.notes = "look at the fold", ["can't see the fold"]
            return tr
        th.shift_pick(w, both, off)
        size, (p, R) = size_of(kind, spot), w.sight.on_table  # what it looks like from above, to know it again in the drawer
        xy = grid(size)
        top = np.concatenate([xy + [0, size[1] / 2 - size[1] / dr.SEGMENTS / 2], np.full((*xy.shape[:2], 1), size[2] / 2)], -1)
        w.sight.looks_like = from_above(w.sight.photo.see(w.sight.bd), p + top @ R.T)
    else:
        ctrl = al.Controller(w.m, w.d, on_step=on_step)
    truth = getattr(w, "real", w)
    if both:
        w.rest_left, w.rest_right = rest, rest_right
    ctrl.run(0.5)
    if not open_drawer(w, ctrl, spot.drawer, tr):
        return tr
    before = (others(truth), truth.d.qpos[w.m.joint(f"drawer{spot.drawer}").qposadr[0]])
    if eyes:  # not quite as far out as planned for
        both.base = both.base + [0, dr.OPEN - w.sight.opened[spot.drawer], 0]
    t0 = w.d.time
    if from_fold and not (free_edge(w, ctrl, tr) if shelf else pull_out(w, ctrl, tr)):
        return tr
    if from_fold:
        tr.result["pull_out_s"] = round(w.d.time - t0)
    if not (th.pick(w, ctrl, tr, both) if both else pick(w, ctrl, tr)):
        return tr
    tr.result.update(edge=edge, spot=[round(float(v), 3) for v in (*spot.pos, spot.z)], style=spot.style, facing=spot.facing, on=spot.on)
    slides = truth.m.dof_frictionloss[w.m.joint(f"drawer{spot.drawer}").dofadr[0]]
    if stays:
        truth.m.dof_frictionloss[w.m.joint(f"drawer{spot.drawer}").dofadr[0]] = STAYS_N
    put = th.place(w, ctrl, spot, tr, both) if both else place(w, ctrl, spot, tr, plan)
    truth.m.dof_frictionloss[w.m.joint(f"drawer{spot.drawer}").dofadr[0]] = slides
    if not put:
        return tr
    ctrl.run(0.5)
    ok = judge(truth, spot, before, tr)
    closed = close_drawer(w, ctrl, spot.drawer, tr)
    if eyes:
        closed = closed and truth.d.qpos[truth.m.joint(f"drawer{spot.drawer}").qposadr[0]] < 0.03
        tr.result |= {k: v for k, v in w.sight.summary().items() if "tray" not in k}
        w.sight.close()
    tr.result["closed"] = bool(closed)
    if shelf:
        t0 = w.d.time
        closed &= slide_shelf(w, ctrl, tr, dr.TABLE_Y - dr.SHELF_D)  # ready for the next piece
        tr.result["shelf_out_s"] = round(w.d.time - t0)
    tr.result["seconds"] = round(w.d.time)  # simulated, the whole job
    tr.stage = "done"
    tr.success = ok and closed
    return tr


def job(a):
    robot, seed, kind, mp4, hold, gripper, two, *more = a
    from_fold = bool(more and more[0])
    shelf, tray, eyes, arranged, stays = (bool(len(more) > k and more[k]) for k in (2, 3, 4, 5, 6))
    fold = more[7] if len(more) > 7 else None
    PRESS_FRICTION[0] = more[1] if len(more) > 1 else None
    t0 = time.time()
    frames, rend, on_step = [], [None], None
    if mp4:
        def on_step(m, d, c=[0]):  # noqa: B006
            c[0] += 1
            if c[0] % 100 == 0:  # 5 pictures a second; drawing takes most of the time
                if rend[0] is None:
                    rend[0] = mujoco.Renderer(m, 480, 640)
                rend[0].update_scene(d, "view")
                frames.append(rend[0].render().copy())
    try:
        if tray:
            import tray_put

            tr = tray_put.run(robot, seed, kind, on_step, eyes, arranged)
        else:
            tr = run(robot, seed, kind, on_step, hold, gripper, two, from_fold, shelf, arranged, stays, fold, eyes, bool(len(more) > 8 and more[8]))
    except Exception as e:  # a crash is a failed trial, not the end of the batch
        import traceback

        tr = Trial(robot, seed, kind, "crash", notes=[repr(e), traceback.format_exc()[-600:]])
    if frames:
        import imageio

        Path(mp4).mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(Path(mp4) / f"{robot}_{seed}_{kind}.mp4"), frames, fps=20)
    return judge_self(dict(robot=robot, gripper=gripper, home=seed, type=kind, success=bool(tr.success), stage=tr.stage, **tr.result, notes=tr.notes,
                           wall_s=round(time.time() - t0)), "success", parts=[kind])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost,pitch_onepost", help="names from robot/aharobot/variants.py, comma separated")
    ap.add_argument("--homes", default="0-1", help="seeds, e.g. 0-3 or 1,5")
    ap.add_argument("--types", nargs="+", default=list(dr.TYPES))
    ap.add_argument("--gripper", choices=("stock", "flat_pads", "wide_flat_pads", "clothes_jaws"), help="overrides the robot's own")
    ap.add_argument("--one-hand", action="store_true", help="don't hold the drawer with the other hand")
    ap.add_argument("--two-hands", action="store_true", help="carry with both hands where they can (two_hands.py), else with one")
    ap.add_argument("--from-fold", action="store_true", help="start with the fold lying flat on the table, no edge sticking out")
    ap.add_argument("--tray", action="store_true", help="the garment was folded on a tray with a long handle: see tray_put.py")
    ap.add_argument("--eyes", action="store_true", help="with --tray: the robot goes by its head camera, not by the simulator: see tray_eyes.py")
    ap.add_argument("--top", action="store_true", help="this kind's drawer is the top one, as thick clothes need it")
    ap.add_argument("--fold", type=float, nargs=4, metavar=("WIDTH", "LENGTH", "THICK", "KG"), help="size of the piece to put away, e.g. 0.30 0.28 0.065 0.65, a thick pullover; use with one --types and not with --tray")
    ap.add_argument("--drawer-stays", action="store_true", help="the open drawer stays where it is when it's pushed, up to 60 N")
    ap.add_argument("--arranged", action="store_true", help="drawers arranged to suit the robot: see dresser.random_home")
    ap.add_argument("--shelf", action="store_true", help="like --from-fold, but on a table with a pull-out shelf: the robot pushes it in under the fold's edge instead of pulling the fold")
    ap.add_argument("--press-friction", type=float, help="fingertip friction while dragging a garment by pressing on it (default 1.5; cloth on wood here has 0.6)")
    ap.add_argument("--mp4", default=None, help="folder for videos")
    ap.add_argument("--out", default=None, help="add one JSON line per trial to this file")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    seeds = [s for part in a.homes.split(",") for s in (range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1))]
    jobs = [(r, s, t, a.mp4, not a.one_hand, a.gripper, a.two_hands, a.from_fold or a.shelf, a.press_friction, a.shelf, a.tray, a.eyes, a.arranged, a.drawer_stays, a.fold, a.top) for r in a.robot.split(",") for s in seeds for t in a.types]
    done = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in (f.result() for f in as_completed([ex.submit(job, j) for j in jobs])):
            done.append(r)
            print(json.dumps(r, default=float), flush=True)
            if a.out:
                with open(a.out, "a") as fh:
                    fh.write(json.dumps(r, default=float) + "\n")
    for robot in a.robot.split(","):
        mine = [r for r in done if r["robot"] == robot]
        print(f"{robot}: {sum(r['success'] for r in mine)} of {len(mine)} put away")


if __name__ == "__main__":
    main()
