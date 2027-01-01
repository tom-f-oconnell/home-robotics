"""The bowls by camera, for robot_bowls.py --vision: the robot knows of a bowl only what it has seen.

Everything in robot_bowls.py then plans on a copy of the scene that holds what the robot believes (robot/aharobot/belief.py):
its own place from its wheels and from looks at the furniture, and a bowl where it last saw it (`BowlBelief`). A bowl in the
hand moves with the hand, and one that was let go of is believed to be where the hand left it, until the next look.

Looks (`BowlEyes`), all with the head camera and robot/vision/bowls.py:
  rack()     three pictures from in front of the door, bowls lying any way round
  counter()  two pictures of the spot on the counter where a bowl was set down
  LoadEyes   the counter look, for aharobot_loading.roll_over to take a bowl from there to the rack
  held()     one picture of a bowl in the hand, because it turns in the fingers when it is lifted out of the rack

Still from the simulator: which finger touches what, how far the rack is out, and for the book-keeping which
of the two bowls it was that the robot saw. Known beforehand: the shape of the bowl, and how many of them are in the rack.
"""

from __future__ import annotations

import sys

import mujoco
import numpy as np
import placements as P
from scipy.optimize import linear_sum_assignment

sys.path[:0] = [str(P.REPO / "robot" / "aharobot"), str(P.REPO / "robot"), str(P.REPO / "sim" / "design_study")]
import belief  # noqa: E402
import unload_onepost as uo  # noqa: E402
from vision.aim import box, look_at, nod, tilt_for  # noqa: E402
from vision.bowls import BowlFinder, right_depth  # noqa: E402
from vision.camera import Camera  # noqa: E402
from vision.landmarks import Eyes, _outline  # noqa: E402
from vision.racks import rack_lines  # noqa: E402

sys.path.insert(0, str(P.REPO / "sim" / "dishwasher_loading"))
from dishwasher_loading import seeing  # noqa: E402

al, g, scene = uo.al, uo.g, uo.scene
ASIDE = (0.0, -0.15, 0.15)  # m, where it stands to look into the rack, as in see_racks.py
HALF = (0.27, 0.27)
GONE = np.array([-5.0, -5.0, 0.5])  # where a bowl is believed to be that hasn't been seen yet
X, Y, Z = np.eye(3)


class BowlBelief(belief.Belief):
    def __init__(self, m, d, bowls, seed=0, **kw):
        self.own, self.grip = {}, {}
        super().__init__(m, d, seed=seed, **kw)
        self.own = {self.nth[m.body(n).id]: (GONE + [k, 0, 0], np.eye(3)) for k, n in enumerate(bowls)}
        self.refresh()

    def see(self, name, p, R):
        """The robot has seen the bowl there."""
        k = self.nth[self.m.body(name).id]
        self.own[k] = np.array(p, float), np.array(R, float)
        self.grip.pop(k, None)
        self._places()

    def _places(self):
        super()._places()
        if not self.own:
            return
        for k in self.own:
            if k in self.held:
                T, Q = g.tcp_pose(self.bm, self.bd, self.held[k])
                if k not in self.grip:
                    p, R = self.own[k]
                    self.grip[k] = Q.T @ (p - T), Q.T @ R
                p, R = self.grip[k]
                self.own[k] = T + Q @ p, Q @ R
            else:
                self.grip.pop(k, None)
            a, q = self.adr[k], np.zeros(4)
            mujoco.mju_mat2Quat(q, self.own[k][1].ravel())
            self.bd.qpos[a:a + 3], self.bd.qpos[a + 3:a + 7] = self.own[k][0], q
        belief.kinematics(self.bm, self.bd)
        mujoco.mj_comPos(self.bm, self.bd)


class BowlEyes:
    def __init__(self, ctrl, b: BowlBelief, shape, seed=0, rack="lower"):
        self.ctrl, self.b, self.shape, self.rack_name = ctrl, b, shape, f"{rack}_rack"
        self.camera = Camera(b.bm, "head_cam", seed=seed)
        self.finder = BowlFinder(shape.mask, shape.h)
        self.lines = rack_lines(b.bm, self.rack_name)
        bx, by = scene.BASKET_X, scene.BASKET_Y
        self.basket = [((bx[0] - 0.03, by[0] - 0.015, 0.0), (bx[-1] + 0.012, by[-1] + 0.015, 0.20))] if rack == "lower" else []
        self.log, self.depth_off = [], 0.0

    def _known(self, f):
        """The depth the furniture on the map should have in this picture, 0 where it isn't seen."""
        m, d, marks = self.b.bm, self.b.bd, self.b.eyes.marks
        c = m.camera("head_cam").id
        keep = d.cam_xpos[c].copy(), d.cam_xmat[c].copy()
        d.cam_xpos[c], d.cam_xmat[c] = f.pos, (f.R * [1, -1, -1]).ravel()
        try:
            z, what = marks._draw(d, "depth"), marks._draw(d, "segmentation")
        finally:
            d.cam_xpos[c], d.cam_xmat[c] = keep
        geom = np.where(what[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), what[..., 0], -1)
        return np.where(marks.use[geom], z, 0.0)

    def close(self):
        self.camera.close()

    def settle_camera(self):
        """Work out how the camera sits before anything depends on it: with the arms at rest, from a few head tilts if need be. Left to the first
        look on the way it now and then wasn't sure, and then a bowl on the counter was seen 2 cm off."""
        eyes = self.b.eyes
        for tilt in (0.0, 0.15, 0.3):
            nod(self.ctrl, tilt)
            eyes.calibrate()
            if self.camera.name in self.b.learned:
                break
        nod(self.ctrl, 0.0)
        return self.camera.name in self.b.learned

    def _error(self, f, real):
        """mm between the middles and degrees between the axes, for scoring only."""
        p, R = real
        h = np.array([0, 0, self.shape.h / 2])
        E = self.b.E
        q, Q = belief.move(E, p, R)  # as the robot would have it from where it thinks it stands
        return [round(1000 * float(np.linalg.norm(f.pos + f.R @ h - q - Q @ h)), 1),
                round(float(np.degrees(np.arccos(np.clip(f.R[:, 2] @ Q[:, 2], -1, 1)))), 1)]

    def _take(self, points, nods=False):
        if nods:  # the pitch robot's camera is lower, and had the far side of the counter cut off
            nod(self.ctrl, tilt_for(self.ctrl.m, self.ctrl.d, points))
        else:
            look_at(self.ctrl, points)
        self.ctrl.run(0.3)
        return self.camera.see(self.b.bd)

    def _name(self, found, names, what):
        """Which bowl of the simulator is which of those seen: the nearest ones. The robot itself would just go for one of them."""
        real = [P.pose(self.b.m, self.b.d, int(n[-1])) for n in names]
        seen = {}
        if found and names:
            cost = np.array([[np.linalg.norm(f.pos - p) for p, _ in real] for f in found])
            for i, j in zip(*linear_sum_assignment(cost)):
                f = found[i]
                seen[names[j]] = f
                self.b.see(names[j], f.pos, f.R)
                self.log.append(dict(look=what, bowl=names[j], off_mm_deg=self._error(f, real[j]), edges=round(f.edges, 2)))
        for n in names:
            if n not in seen:
                self.b.see(n, GONE + [int(n[-1]), 0, 0], np.eye(3))
                self.log.append(dict(look=what, bowl=n, off_mm_deg=None))
        if len(found) > len(names):
            self.log.append(dict(look=what, too_many=len(found) - len(names)))
        return seen

    def rack(self, names, doubt=None):
        """Look into the rack for all bowls there. names: those that are in it. Returns {name: Found}.
        doubt: the one it has just reached for in vain, so that isn't looked for where it was seen last."""
        ctrl, m, d = self.ctrl, self.b.bm, self.b.bd
        clear = al.clear_y()
        frames = []
        for x in sorted(ASIDE, key=lambda x: x * np.sign(d.qpos[m.joint("base_x").qposadr[0]] or 1), reverse=True):
            g.drive_base(ctrl, x, clear, np.pi / 2, clear_y=clear, keep_out=al.chassis_blocked)
            px, py, pz = d.xpos[m.body(self.rack_name).id]
            frames.append(self._take(box((px - HALF[0], px + HALF[0]), (py - HALF[1], py + HALF[1]), (pz, pz + 0.2))))
        nod(ctrl, 0.0)
        b = m.body(self.rack_name).id
        was = {n: self.b.own[self.b.nth[m.body(n).id]] for n in names}
        seen = [q for n, q in was.items() if n != doubt and q[0][0] > GONE[0] + 3]
        self.finder.doubted = [was[doubt]] if doubt else []
        found = self.finder.find(frames, (d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()), HALF, self.lines, most=len(names), skip=self.basket, known=self._known, seen=seen)
        self.depth_off = self.finder.depth_off
        return self._name(found, names, "rack")

    def counter(self, name, x=None, y=0.17):
        """Look for the bowl on the counter round (x, y). None if it isn't there; else "level" or "tilted"."""
        ctrl, m, d = self.ctrl, self.b.bm, self.b.bd
        x = al.STAGE[0] if x is None else x
        frames = []
        for aside in (-0.12, 0.12):
            g.drive_base(ctrl, x + aside, -1.0, np.pi / 2, clear_y=-1.1, keep_out=al.chassis_blocked)
            frames.append(self._take(box((x - 0.2, x + 0.2), (y - 0.15, y + 0.2), (scene.COUNTER_Z, scene.COUNTER_Z + 0.1)), True))
        nod(ctrl, 0.0)
        found = [f for f in [self.finder.level(frames, scene.COUNTER_Z, (x - 0.24, x + 0.24), (max(y - 0.24, 0.02), y + 0.24))] if f]
        if not found:  # leaning, perhaps
            found = self.finder.find(frames, (np.array([x, y, scene.COUNTER_Z]), np.eye(3)), (0.24, 0.24), (), most=1, known=self._known)
        for f in found:  # it stands on a level counter: that says more than the picture does
            up = np.sign(f.R[2, 2])
            if abs(f.R[2, 2]) > np.cos(np.radians(15)):
                mid = f.pos + f.R @ [0, 0, self.shape.h / 2]
                f.R = np.diag([1.0, up, up])
                f.pos = np.array([*mid[:2], scene.COUNTER_Z + (0.0 if up > 0 else self.shape.h)])
        if not self._name(found, [name], "counter"):
            return None
        return "level" if abs(found[0].R[2, 2]) > 0.999 else "tilted"

    def held(self, name):
        """Look at the bowl in the hand, and correct how it hangs there. Returns whether it could tell."""
        b, m, d = self.b, self.b.bm, self.b.bd
        k = b.nth[m.body(name).id]
        if k not in b.held:
            return False
        side = b.held[k]
        p, R = b.own[k]
        mid = p + R @ [0, 0, self.shape.h / 2]
        f = self._take(box(*[(c - 0.08, c + 0.08) for c in mid]))
        nod(self.ctrl, 0.0)
        p, R = b.own[k]
        hinge = g.tcp_pose(m, d, side)[1][:, 1]  # it turns about the line from finger to finger
        turns = [g.rot_about(hinge, a) for a in np.radians([0, 15, -15])]
        hand = [i for i in range(m.nbody) if m.body(i).name.startswith(f"link_{side}") and m.body(i).name[6:7] in "67"]
        got = self.finder.again([right_depth(f, self.depth_off)], p, R, turns, np.concatenate([_outline(m, d, i) for i in hand]))
        off = lambda f: self._error(f, P.pose(b.m, b.d, int(name[-1])))  # noqa: E731
        was = off(type("", (), dict(pos=p, R=R)))
        h = np.array([0, 0, self.shape.h / 2])
        ok = bool(got and got.edges > 0.55 and np.linalg.norm(got.pos + got.R @ h - p - R @ h) < 0.04 and got.R[:, 2] @ R[:, 2] > np.cos(np.radians(25)))  # the simple bowl also fits wrong ways round
        self.log.append(dict(look="held", bowl=name, before=was, off_mm_deg=off(got) if got else None, used=ok))
        if ok:
            b.see(name, got.pos, got.R)
        return ok


class LoadEyes(seeing.Eyes):
    """Stands in for seeing.Eyes in aharobot_loading.py (al.EYES). That one finds any dish with a neural network; this one only bowls, with
    the same finder as in the rack. Feeling for the rim and the rest are as they were."""

    def __init__(self, eyes: BowlEyes, seed=0):
        super().__init__(seed, drive_error=0.0)  # the wheels' errors are in the Belief
        self.eyes = eyes

    def _look(self, ctrl, env, item, moment):
        if self.eyes.counter(item) != "level":
            raise seeing.NotSeen(f"no bowl standing on the counter ({moment})")
        b = self.eyes.b
        self.pos, self.R = (x.copy() for x in b.own[b.nth[b.m.body(item).id]])
        self.fresh, self.fit, self.seen_from = (item, moment), 1.0, None
        return self.pos.copy(), self.R.copy()

    def pinched(self, tcp, inward, t):
        """What the fingers felt at the rim also goes on the map, or the planner swings the hand through the bowl at the counter's edge."""
        super().pinched(tcp, inward, t)
        self.item and self.eyes.b.see(self.item, self.pos, self.R)

    def closing(self, m, d, side, planned):
        super().closing(m, d, side, planned)
        p, R = g.tcp_pose(m, d, side)
        self.item and self.eyes.b.see(self.item, p + R @ self.rel[0], R @ self.rel[1])

    def look(self, ctrl, env, item, moment):
        self.item = item
        return super().look(ctrl, env, item, moment)

    def held(self, m, d, side, item):
        self.eyes.held(item)
        return g.grasp_transform(m, d, side, item)
