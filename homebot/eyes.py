"""The robot goes by what it has seen, not by what the simulator knows.

    env = SimpleEnv(xml, ..., eyes=True)          # or HOMEBOT_EYES=1
    ctx = make_context(env, items, ...)
    ctx.world.pose("cup")                         # where the robot thinks the cup is
    ctx.truth.pose("cup")                         # where it is: for final checks and scoring only
    ctx.world.look(["cup"])                       # takes a picture and corrects the first
    ctx.world.finders["cup"] = my_finder          # my_finder(frames, item, (pos, R)) -> (pos, R) or None

The arms, the base and the planner then run on a copy of the scene that holds only what the robot believes
(robot/aharobot/belief.py), and the real scene runs behind it. In the copy

  * the base is where its wheels say, so it drifts as it drives;
  * every loose thing has a pose of its own, which stays as it was last seen whatever really happens to it. Between
    the fingers it follows the hand, at the offset the robot believed when they closed: a cup taken 3 mm beside
    where it was thought to be stays 3 mm wrong until the next look;
  * a thing never seen is not there at all: not for the planner, not in world.loose_objects();
  * joints that aren't the robot's (knobs, lids, tape) stay as believed, see `believe_joint` and `feel`.

A look finds a thing by the item's own finder, or else by the edges of its known shape (Landmarks.find_thing). Pictures
come from robot/vision/camera.py with its faults and the camera's mounting error.

Still passed on from the simulator: the arms' joints, which finger touches what, and world.touching(), which goes by real
contacts. A thing that is a `movable` piece of furniture without a joint is shifted with Belief.shift_real.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

ROBOT = Path(__file__).resolve().parents[1] / "robot"
sys.path[:0] = [p for p in (str(ROBOT), str(ROBOT / "aharobot")) if p not in sys.path]
import belief as bl  # noqa: E402  (never aharobot.belief: the camera looks for this one)

from .simple_env import SimpleWorld  # noqa: E402

THING_PICTURE = (540, 960)  # height, width (px)
SEEN_SD = (0.012, 0.012, np.radians(4))  # m, m, rad: how far something may be from where it was seen earlier in the run
LOST_SD = (0.08, 0.08, 0.06)  # m, m, rad: how far off the robot may think it stands if a first look at the furniture didn't tell
GRIP_LASTS = 0.25  # s without both fingers touching it until a thing counts as let go of
MISLAID = (0.03, 0.03, np.radians(8))  # m, m, rad, 1 sigma: how far a thing is from where it was last seen, when a run starts

DIM = 4.0  # the camera's gain from which a picture is grainy enough to be worth a longer look


def wanted() -> bool:
    return os.environ.get("HOMEBOT_EYES", "0") not in ("", "0")


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def _mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def _rel(a, b):
    """Pose b as seen from pose a; poses are (pos, R)."""
    return a[1].T @ (b[0] - a[0]), a[1].T @ b[1]


def _on(a, r):
    return a[0] + a[1] @ r[0], a[1] @ r[1]


class HomeBelief(bl.Belief):
    """Belief in which loose things keep the pose they were last seen in."""

    def __init__(self, m, d, **k):
        self.pose = None
        super().__init__(m, d, **k)
        n = len(self.adr)
        self.seven = self.adr[:, None] + np.arange(7) if n else np.zeros((0, 7), int)
        self.pose = d.qpos[self.seven].copy()
        self.known = np.ones(n, bool)
        self.grip = {}  # nth -> (side, pose in that hand)
        self.felt = {}  # nth -> when both fingers last touched it (s)
        self.child = {}  # nth -> (nth of what it moves with, pose in that)
        self.still = set()  # nth of things that stay where they are though a hand grips a part of them
        robot = {int(b) for b in range(m.nbody) if m.body(int(m.body_rootid[b])).name == "base_link"}
        own = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) not in robot and m.jnt_type[j] in (2, 3)]
        self.other = {m.joint(j).name: int(m.jnt_qposadr[j]) for j in own}
        self.joint = {name: float(d.qpos[a]) for name, a in self.other.items()}
        self.tcp = {s: m.site(f"{s}_tcp").id for s in "rl"}
        self._shape = self.bm.geom_contype.copy(), self.bm.geom_conaffinity.copy()
        self._places()

    # what the robot has of a thing -------------------------------------------------------------
    def get(self, k):
        return self.pose[k, :3].copy(), _mat(self.pose[k, 3:])

    def put(self, k, pos, R):
        """It has been seen here. What moves with it comes along."""
        self.pose[k] = np.r_[pos, _quat(R)]
        if k in self.grip:
            self.grip[k] = self.grip[k][0], _rel(self._hand(self.grip[k][0]), (np.asarray(pos, float), np.asarray(R, float)))
        if k in self.child:
            p = self.child[k][0]
            self.child[k] = p, _rel(self.get(p), self.get(k))
        if not self.known[k]:
            self.known[k] = True
            self._solid(k, True)
        self._follow()

    def hide(self, k):
        """The robot has never seen it: it is nowhere."""
        self.known[k] = False
        self.pose[k] = [0.1 * (k % 40), 0.1 * (k // 40), -5.0, 1, 0, 0, 0]  # below the floor, out of every picture
        self._solid(k, False)

    def _solid(self, k, on):
        m, root = self.bm, self.bodies[k]
        g = np.isin(m.geom_bodyid, [b for b in range(m.nbody) if m.body_rootid[b] == root])
        m.geom_contype[g], m.geom_conaffinity[g] = (self._shape[0][g], self._shape[1][g]) if on else (0, 0)

    def attach(self, k, to):
        """k moves with `to` from now on, as they lie now (food in a bowl, a toy on a wand)."""
        self.child[k] = to, _rel(self.get(to), self.get(k))

    def _grips(self):
        """A thin wall between the fingers loses one of them now and then for a moment. It is still held as long as the other
        touches it and the fingers haven't opened: else it stays behind in mid-air on the robot's map."""
        was = dict(self.held)
        super()._grips()
        if not hasattr(self, "gap"):
            self.gap = {}
        for k, side in was.items():
            if k in self.held or k not in self.gap:
                continue
            a, b = self.fingers[side]
            pairs = self.m.body_rootid[self.m.geom_bodyid[self.d.contact.geom[: self.d.ncon]]], self.m.geom_bodyid[self.d.contact.geom[: self.d.ncon]]
            root = self.bodies[k]
            touched = any((np.isin(pairs[1][:, i], (a, b)) & (pairs[0][:, 1 - i] == root)).any() for i in (0, 1)) if self.d.ncon else False
            if touched and self._gap(side) < self.gap[k] + 0.003:
                self.held[k] = side
        self.gap = {k: min(self.gap.get(k, 1.0), self._gap(s)) for k, s in self.held.items()}

    def _gap(self, side):
        a, b = self.fingers[side]
        return float(np.linalg.norm(self.d.xpos[a] - self.d.xpos[b]))

    def _hand(self, side):
        """The hand's believed pose: as the arm's joints have it, on the believed base."""
        i = self.tcp[side]
        return bl.move(self.E, self.d.site_xpos[i], self.d.site_xmat[i].reshape(3, 3))

    def _follow(self):
        for k, (p, rel) in self.child.items():
            q, R = _on(self.get(p), rel)
            self.pose[k] = np.r_[q, _quat(R)]

    def _places(self):
        if self.pose is None:  # still being set up
            return super()._places()
        d, bd = self.d, self.bd
        bd.qpos[:] = d.qpos
        bd.qvel[:] = d.qvel
        bd.time = d.time
        bd.qpos[self.base] = self.at
        for name, a in self.other.items():
            if name in self.joint:
                bd.qpos[a] = self.joint[name]
        # A finger can lose touch for a moment on a bumpy drive. Taken for letting go, the thing would stay behind in the robot's
        # copy while the hand moves on, and be 'taken' again some cm off: this added up to 16 cm once.
        # Touch is only read at the end of a motion, so opening fingers show by themselves: what they held stays behind. One finger often
        # still leans on it while they open and pushes the hand aside, by 14 mm for a candle.
        for k, side in list(self.held.items()):
            if self._gap(side) > getattr(self, "gap", {}).get(k, 1.0) + 0.006:
                del self.held[k]
                self.grip.pop(k, None)
                self.felt.pop(k, None)
        self.felt.update(dict.fromkeys(self.held, d.time))
        for k in [k for k in self.grip if not 0 <= d.time - self.felt.get(k, -1.0) <= GRIP_LASTS]:
            del self.grip[k]
        for k, side in {**{k: g[0] for k, g in self.grip.items()}, **self.held}.items():
            if not self.known[k] or k in self.still:
                continue
            H = self._hand(self.grip[k][0] if k in self.grip else side)
            if k not in self.grip:
                self.grip[k] = side, _rel(H, self.get(k))
            p, R = _on(H, self.grip[k][1])
            self.pose[k] = np.r_[p, _quat(R)]
        if self.child:
            self._follow()
        bd.qpos[self.seven] = self.pose
        bl.kinematics(self.bm, bd)
        mujoco.mj_comPos(self.bm, bd)
        mujoco.mj_camlight(self.bm, bd)


class SeenWorld(SimpleWorld):
    """ctx.world when the robot goes by its eyes: the same questions, answered from what it believes."""

    def __init__(self, env, tools, loose=(), seed=0):
        super().__init__(env, tools, loose)
        self.b = env.belief
        self.m, self.d = self.b.bm, self.b.bd
        self.finders = {}  # item -> f(frames, item, (pos, R)) -> (pos, R) or None
        self.points = {}  # item -> points on its surface (n, 3) in its own frame, where they come from a picture
        self.anchor = None  # an item that stands still: once seen, later looks at it correct the robot's own place instead (for rooms without furniture on the map)
        self.seen = {}  # item -> when it was last seen (simulated s)
        self.doubt = {}  # item -> where one look put it, far from where it was; see _how
        self.shifted = {}  # item -> how far that look moved it from where it was thought to be (m)
        self.cameras, self._marks, self._things, self.log, self.seed = {}, None, {}, [], seed
        self.shifts = set()  # items that are furniture but get pushed about: the robot doesn't go by them to find its own place

    def _nth(self, item):
        """Number of the item's loose body, or None if it is fixed or hangs on something else."""
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, self.body(item))
        return self.b.nth.get(b)

    # ---------------------------------------------------------------- what it believes
    def pose(self, item):
        b = self.m.body(self.body(item)).id
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def known(self, item) -> bool:
        k = self._nth(item)
        return k is None or bool(self.b.known[k])

    def loose_objects(self):
        return [n for n in self._loose if self.known(n)]

    def surface_points(self, item, per_geom=160):
        if item in self.points:
            p, R = self.pose(item)
            return p + self.points[item] @ R.T
        return super().surface_points(item, per_geom)

    @contextmanager
    def stays(self, item):
        """While this is open, the item is taken to stand where it is though a hand grips and pulls a loose part of it,
        such as the loop of a bag in a can. Otherwise a thing gripped with both fingers moves with the hand."""
        k = self._nth(item)
        self.b.still.add(k)
        try:
            yield
        finally:
            self.b.still.discard(k)

    def place(self, item, pos, R, points=None):
        """Put down where an item is: after a look, or after feeling it. points: its surface in the room's axes, if it has
        no known shape."""
        k = self._nth(item)
        if k is None:
            raise ValueError(f"{item} is not a loose thing; use Belief.believe for furniture")
        pos, R = np.asarray(pos, float), np.asarray(R, float)
        for o in self._group(item):
            if o != k and o not in self.b.child:
                self.b.attach(o, k)
        self.b.put(k, pos, R)
        if points is not None:
            self.points[item] = (np.asarray(points, float) - pos) @ R
        self.b._places()

    def _group(self, item):
        """Loose bodies that make up one item: a can with its food and lid, say (`attached_bodies` in the tool list)."""
        names = [self.body(item), *self.tools.items.get(item, {}).get("attached_bodies", ())]
        ids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
        return [self.b.nth[i] for i in ids if i in self.b.nth]

    def forget(self, item):
        """As if the item had never been seen."""
        for k in self._group(item):
            self.b.hide(k)
        self.b._places()

    def mislay(self, item, sd=MISLAID):
        """Somebody has moved the item a little since the robot last saw it. For setting up a run, once things have settled."""
        k, rng = self._nth(item), np.random.default_rng([self.seed, *item.encode()])
        dx, dy, a = np.asarray(sd) * rng.standard_normal(3)
        q = self.b.d.qpos[self.b.seven[k]]
        p, R = q[:3].copy(), _mat(q[3:])
        c, s = np.cos(a), np.sin(a)
        self.place(item, p + [dx, dy, 0], np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R)

    def believe_joint(self, name, value):
        """A knob, lid or tape is at this position, as far as the robot can tell."""
        if name not in self.b.other:
            raise ValueError(f"no joint {name} in the room")
        self.b.joint[name] = float(value)
        self.b._places()

    def feel(self, *names):
        """The robot knows these joints as they are (a door with a sensor). Say so in the scene's proxies."""
        for n in names:
            self.b.joint.pop(n, None)

    # ---------------------------------------------------------------- looking
    def camera(self, name="head_cam", size=None, depth=None):
        from vision.camera import Camera

        key = name, size, depth
        if key not in self.cameras:
            self.cameras[key] = Camera(self.b.bm, name, size=size, depth=depth or "none", seed=self.seed)
        return self.cameras[key]

    def marks(self):
        """The vision thread's Eyes: the robot's own place from the furniture, and how its camera sits from its own arms."""
        if self._marks is None:
            from vision.landmarks import Eyes

            self._marks = Eyes(self.b, seed=self.seed)
            own = {self.m.body(n).id for i in self.shifts for n in self.bodies(i)}
            self._marks.marks.use[:-1] &= ~np.isin(self.m.geom_bodyid, list(own))
        return self._marks

    def calibrate(self):
        """Once per run: how the head camera sits, from the robot's own arms, with the head turned to where they show well."""
        from vision.aim import turn_head

        eyes = self.marks()
        for way in ((0.4, 0.2), (-0.4, 0.2), (0.0, 0.45)):
            if "head_cam" in self.b.learned or not eyes.camera.shared:
                return
            turn_head(self.env.robot.ctrl, *way)
            eyes.calibrate()

    def things(self, size=THING_PICTURE):
        """The same fit for loose things, on pictures of half the size: three times quicker, and within 3 mm of the full size.
        Things under about 10 cm seen from over 1 m need the full size ("look": {"size": [1080, 1920]} in the tool list)."""
        if size not in self._things:
            from vision.landmarks import Landmarks

            self._things[size] = Landmarks(self.m, size=size)
        self._things[size].tilt = self.marks().marks.tilt
        return self._things[size]

    def turn_to(self, points, cam="head_cam"):
        """Turn the head so that the middle of `points` is in the middle of its picture."""
        from vision.aim import turn_head

        r, p = self.env.robot, np.asarray(points, float).reshape(-1, 3).mean(0)
        c, yaw = self.m.camera(cam).id, r.base_pose()[2]
        pan, tilt = (float(self.d.actuator(a).ctrl[0]) for a in ("head_pan", "head_tilt"))
        for _ in range(2):  # a positive pan turns the camera to the right, a positive tilt down
            v, see = p - self.d.cam_xpos[c], -self.d.cam_xmat[c].reshape(3, 3)[:, 2]
            want = yaw - np.arctan2(v[1], v[0])
            now = np.arctan2(see[2], np.hypot(*see[:2]))
            pan = float(np.clip((want + np.pi) % (2 * np.pi) - np.pi, *self.m.actuator("head_pan").ctrlrange))
            tilt = float(np.clip(tilt + now - np.arctan2(v[2], np.hypot(*v[:2])), -1.0, 0.6))
            turn_head(r.ctrl, pan, tilt)

    def face_ahead(self):
        """The head back to where it looks straight ahead and down, for a picture of the furniture."""
        from vision.aim import turn_head

        turn_head(self.env.robot.ctrl, 0.0, 0.0)

    def see(self, cam="head_cam", size=None, depth=None):
        """One picture, with the camera's pose as the robot believes it. In dim light (HOMEBOT_LIGHT) it takes another with a long exposure, as
        the robot stands still while it looks."""
        self.b.refresh()
        c = self.camera(cam, size, depth)
        f = c.see(self.b.bd)
        if f.light is not None and f.light.gain > DIM and c.slow is None:
            c.stand_still()
            try:
                f = c.see(self.b.bd)
            finally:
                c.stand_still(False)
        return f

    def look(self, items, cam="head_cam", turn=True, depth=None, sd=(0.04, 0.04, np.radians(12)), size=None,
             turned=True) -> dict:
        """Look for the items and correct where they are. Returns {item: True if it was found}. What isn't found stays
        where it was thought to be. turned=False: the robot hasn't turned since it last looked at the anchor, so only how far
        off it is counts now (something held over it hides its edges, and its turn comes out worse than before)."""
        items = sorted([items] if isinstance(items, str) else items, key=lambda i: i != self.anchor)
        if cam == "head_cam":
            self.calibrate()
            if turn:
                self.turn_to([self.pose(i)[0] for i in items], cam)
        self.b.refresh()
        frames, out = {}, {}
        for i in items:
            find = self.finders.get(i) or (self._round if self.tools.get(i).get("profile") and self._nth(i) not in self.b.grip else None)
            want = tuple(size or getattr(find, "size", self._how(i).get("size", THING_PICTURE)))
            if want not in frames:
                frames[want] = self.see(cam, want, depth)
            before, guess = self.miss(i), self.pose(i)
            if find:
                got = find([frames[want]], i, guess)
            else:  # close to where it was last seen, or else further off
                got = self._by_shape(frames[want], i, guess, SEEN_SD) if i in self.seen else None
                for _ in range(3):  # it came out further off than expected, so the expectation still holds it back: again from there
                    if got is None or i not in self.seen or i == self.anchor or np.linalg.norm(got[0] - self.pose(i)[0]) < SEEN_SD[0]:
                        break
                    self.place(i, *got)
                    got = self._by_shape(frames[want], i, got, SEEN_SD) or got
                got = self._by_shape(frames[want], i, self.pose(i), sd) if got is None else got
            if got is not None and got is not True and i in self.seen and self._how(i).get("twice"):
                far, last = np.linalg.norm(got[0] - guess[0]), self.doubt.pop(i, None)
                if far > 0.015 and (last is None or np.linalg.norm(got[0] - last) > 0.010):
                    self.doubt[i], self.shifted[i], got = got[0].copy(), float(far), None  # one of the two is wrong: as it was, until another look
                    self.place(i, *guess)
            if got is not None and got is not True and i == self.anchor and i in self.seen:
                self._stand_by(i, got if turned else (got[0], self.pose(i)[1]))
                frames = {}  # what comes next is seen from where the robot now knows it stands
            elif got is not None and got is not True:  # True: the finder has put it where it belongs itself
                self.place(i, *got)
            out[i] = got is not None
            if out[i]:
                self.seen[i] = float(self.b.d.time)
                self.shifted[i] = float(np.linalg.norm(self.pose(i)[0] - guess[0]))
            self.log.append(dict(t=round(float(self.b.d.time), 1), item=i, cam=cam, found=out[i], before_mm=before, after_mm=self.miss(i)))
        return out

    def _stand_by(self, item, got):
        """The landmark shows up at `got`, but it hasn't moved: the robot stands otherwise than it thought."""
        yaw = lambda R: np.arctan2(R[1, 0], R[0, 0])  # noqa: E731
        (p, R), (q, S) = self.pose(item), got
        self._moved_base(np.r_[p[:2], yaw(R)], np.r_[q[:2], yaw(S)], item)

    def _moved_base(self, known, shown, why):
        """Something known to be at `known` (x, y, turn) shows up at `shown`: correct where the robot stands by that."""
        r, before = self.env.robot, self.env.robot.base_pose()
        x, y, yaw = bl.compose(bl.compose(known, bl.inverse(shown)), np.array(before, float))
        self.b.set_base(x, y, yaw, f"by the {why}")
        r._carry_plans(before, r.base_pose())

    def stand_by_fixed(self, body, sd=(0.03, 0.03, np.radians(3))) -> bool:
        """Correct where the robot stands by one fixed thing of the map, such as the stand a tool goes back on: what goes there
        then goes where the stand really is. False if it didn't show well enough."""
        self.calibrate()
        b = self.m.body(body).id
        self.turn_to([self.d.xpos[b]])
        fix = self.things().find_thing(self.b.bd, self.see("head_cam", THING_PICTURE), body, sd)
        if not (fix and fix.sure):
            return False
        p, R = self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        self._moved_base(np.r_[p[:2], yaw], np.r_[p[:2] + [fix.x, fix.y], yaw], body)  # its turn is too rough in something this small
        return True

    def shows(self, item, cam="head_cam", d=None) -> float:
        """Share (0 to 1) of an item's upper rim that nothing hides from the camera, going by what the robot believes: rays through its
        map, its own arms and all. d: the believed data with the robot somewhere else, to ask what it would see from there."""
        d = self.d if d is None else d
        p, size = self.pose(item)[0], self.tools.get(item)["size_m"]
        a, hit, n = np.arange(12) * np.pi / 6, np.zeros(1, np.int32), 0
        body, eye = self.m.body(self.body(item)).id, d.cam_xpos[self.m.camera(cam).id]
        for q in p + np.c_[size[0] / 2 * np.cos(a), size[1] / 2 * np.sin(a), np.full(12, size[2] + 0.002)]:
            far = np.linalg.norm(q - eye)
            v = (q - eye) / far
            t = mujoco.mj_ray(self.m, d, eye + 0.12 * v, v, None, 1, body, hit)  # 0.12: out of the head
            n += t < 0 or t + 0.12 > far - 0.01
        return n / 12

    def arrived(self):
        """The base has come somewhere: correct where it thinks it stands by the furniture, if there is any to see."""
        m = self.marks()
        if not m.marks.use.any():
            i = self.anchor
            if i is None or i not in self.seen or np.linalg.norm(self.pose(i)[0][:2] - np.array(self.env.robot.base_pose()[:2])) > 2.0:
                return False
            return self.look(i)[i]
        ok = m(self.env.robot.ctrl)
        if not ok and self.b.since >= m.every:  # a small error in its turn early on a long drive: 14 cm off once. Search wider
            from vision.landmarks import look as search

            fix = search(self.b, m.marks, m.camera, LOST_SD)
            ok = bool(fix and fix.sure)
        return ok

    def _round(self, frames, item, guess):
        """A round thing that stands upright, by its `profile` in the tool list ([height, radius] from the bottom up)."""
        from vision.levels import find_round

        if self.shows(item) < 0.25:
            return None
        g = find_round(frames[0], [tuple(s) for s in self.tools.get(item)["profile"]], guess[0], guess[0][2])
        return (g.pos, guess[1]) if g is not None and g.sure else None

    _round.size = (1080, 1920)  # a pixel is 1 to 2 mm there; half the picture wouldn't do

    def _how(self, item):
        """The tool list's "look" for an item: picture size, and what find_thing takes (any_turn, foot). twice: a look that shifts
        it over 15 mm only counts once a second one agrees, for thin things that fit in two places."""
        return self.tools.get(item).get("look") or {}

    def _by_shape(self, frame, item, guess, sd):
        how = {k: v for k, v in self._how(item).items() if k not in ("size", "twice")}
        fix = self.things(frame.rgb.shape[:2]).find_thing(self.b.bd, frame, self.body(item), sd, **how)
        # a few edges of something mostly hidden can be fitted far off
        if not (fix and fix.sure) or (fix.edges < 120 and np.hypot(fix.x, fix.y) > 1.5 * max(sd[:2])):
            return None
        c, s = np.cos(fix.turn), np.sin(fix.turn)
        return guess[0] + [fix.x, fix.y, 0], np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ guess[1]

    def miss(self, item):
        """How far beside the thing a hand sent there from here would come (mm level, mm up, degrees). For scoring only."""
        b = self.b.m.body(self.body(item)).id
        p, R = bl.move(self.b.E, self.b.d.xpos[b], self.b.d.xmat[b].reshape(3, 3))
        q, S = self.pose(item)
        a = np.degrees(np.arccos(np.clip((np.trace(R.T @ S) - 1) / 2, -1, 1)))
        return [round(1e3 * float(np.hypot(*(q - p)[:2])), 1), round(1e3 * float(q[2] - p[2]), 1), round(float(a), 2)]


class ColourFinder:
    """For ctx.world.finders: where a thing with a colour of its own stands, from one colour picture. Its known shape is
    slid and turned on the level until it covers the patch of that colour.

    colour(rgb as floats) -> mask; seen(frame, p, R) -> the points (n, 3, own frame) that show, if that isn't all of its
    surface. In a hand it may have turned about the grip a few degrees: with held_part (a test on points in its own frame),
    that is worked out from the part that sticks out of the hand. Without, nothing is found while it is held."""

    CAP = 12.0  # px: anything further off is hidden or something else

    def __init__(self, world, item, colour, seen=None, size=(1080, 1920), reach=0.16, turn=np.radians(15), most_px=5.0,
                 held_part=None):
        self.w, self.item, self.colour, self.size, self.reach, self.turn, self.most = world, item, colour, size, reach, turn, most_px
        p, R = world.pose(item)
        pts = (world.surface_points(item, 250) - p) @ R
        self.seen = seen or (lambda f, p, R: pts)
        self.pts, self.held_part = pts, held_part
        self.log = []
        world.finders[item] = self

    def _clear(self, eye, at):
        """Which of these places the robot's own arms and body, whose joints it knows, don't hide from the camera."""
        m, d = self.w.m, self.w.d
        way = at - eye
        far = np.linalg.norm(way, axis=1)
        geom, dist = np.full(len(at), -1, np.int32), np.zeros(len(at))
        own = m.body_rootid[m.geom_bodyid] == m.body_rootid[m.body("link_head_pan").id]
        keep = m.geom_group.copy()
        head = np.isin(m.geom_bodyid, [b for b in range(m.nbody) if "head" in m.body(b).name or b == m.cam_bodyid[m.camera("head_cam").id]])
        m.geom_group[:] = np.where(own & ~head & (keep <= 2), 0, 5)  # the rays meet only the parts of the robot that a picture shows
        try:
            mujoco.mj_multiRay(m, d, eye, (way / far[:, None]).ravel(), np.array([1, 0, 0, 0, 0, 0], np.uint8), 1, -1, geom, dist, None, len(at), 10.0)
        finally:
            m.geom_group[:] = keep
        return (geom < 0) | (dist > far - 0.004)

    def __call__(self, frames, item, guess):
        """What was seen before is looked for close by first. Further off (after a long drive the robot's idea of its own
        heading is a few degrees wrong, which is 10 cm at 2 m) it has to fit twice as well."""
        again = item in self.w.seen and self.w._nth(item) not in self.w.b.grip
        got = self._fit(frames[0], item, guess, again, self.most)
        for reach in ((self.reach, 0.32) if self.w._nth(item) not in self.w.b.grip else ()):  # m: further and further off
            if got is None and (again or reach > self.reach):
                got = self._fit(frames[0], item, guess, False, self.most / 2, reach)
        return got

    def _fit(self, f, item, guess, again, most, reach=None):
        import cv2
        from scipy.optimize import least_squares
        from scipy.spatial import cKDTree

        p, R = guess
        held = self.w._nth(item) in self.w.b.grip
        if held and self.held_part is None:
            return None
        part_of = self.held_part(self.pts) if held else None
        pts = self.pts[part_of] if held else self.seen(f, p, R)
        pts = pts[self._clear(f.pos, p + pts @ R.T)]
        if len(pts) < 60:
            return None
        uv = f.project(p + pts @ R.T)
        px = f.f / max(0.2, float((p - f.pos) @ f.R[:, 2]))  # per metre
        h, w = f.rgb.shape[:2]
        wide = reach is not None and reach > self.reach
        reach = reach or self.reach
        lo = np.maximum(uv.min(0) - reach * px, 0).astype(int)
        hi = np.minimum(uv.max(0) + reach * px, [w, h]).astype(int)
        if np.any(hi - lo < 10):
            return None
        part = self.colour(f.rgb[lo[1]:hi[1], lo[0]:hi[0]].astype(float)).astype(np.uint8)
        v, u = np.nonzero(part)
        if len(u) < 60:
            return None
        rng = np.random.default_rng(0)
        if held:  # leave out the patch's part that belongs to what the hand hides or half hides
            whose = part_of[cKDTree(f.project(p + self.pts @ R.T)).query(np.c_[u, v] + lo)[1]]
            u, v = u[whose], v[whose]
            if len(u) < 60:
                return None
        mask = (np.c_[u, v] + lo)[rng.permutation(len(u))[:600]].astype(float)
        far = cv2.distanceTransform(1 - cv2.copyMakeBorder(part, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 5)
        cap = lambda e: self.CAP * np.tanh(e / self.CAP)  # noqa: E731
        sd = np.r_[np.radians([3.0, 5.0, 5.0]), 0.006, 0.004, 0.003] if held else np.array([0.02, 0.02, 0.1]) if again else np.array([0.15, 0.15, 0.25]) if wide else np.array([0.05, 0.05, 0.25])

        def pose(q):
            if held:  # turned about its own axes, at the grip, and slid a little
                return p + R @ q[3:], R @ cv2.Rodrigues(np.asarray(q[:3], float))[0]
            c, s = np.cos(q[2]), np.sin(q[2])
            return p + [q[0], q[1], 0], np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R

        def res(q):
            a, B = pose(q)
            at = f.project(a + pts @ B.T)
            x = cv2.remap(far, (at[:, 0] - lo[0] + 20).astype(np.float32), (at[:, 1] - lo[1] + 20).astype(np.float32), cv2.INTER_LINEAR,
                          borderValue=self.CAP * 2).ravel()
            back = cKDTree(at).query(mask)[0]
            return np.r_[cap(x) / np.sqrt(len(x)), cap(np.maximum(back - 1.0, 0)) / np.sqrt(len(back)), 0.3 * q / sd]

        if held:
            starts = [np.r_[np.radians([0, a, b]), 0, 0, 0] for a in (-6, 0, 6) for b in (-6, 0, 6)]
        else:
            far_off = np.arange(-0.18, 0.19, 0.04) if wide else np.arange(-0.03, 0.04, 0.03) if again else np.arange(-0.06, 0.07, 0.03)
            starts = [np.array([x, y, a]) for x in far_off for y in far_off for a in (-self.turn, 0, self.turn)]
        starts = sorted(starts, key=lambda q: float((res(q) ** 2).sum()))[:3]
        best = min((least_squares(res, q, x_scale=sd, diff_step=1e-3, max_nfev=25) for q in starts), key=lambda k: k.cost)
        on = float(np.sqrt((res(best.x)[:len(pts)] ** 2).sum()))  # px, rms: how far the shape lies off the patch
        self.log.append((round(on, 2), np.round(best.x, 3).tolist()))
        if on > most or (again and np.hypot(*best.x[:2]) > 0.045):
            return None
        return pose(best.x)


def sees(ctx) -> bool:
    return hasattr(ctx.world, "look")


def look(ctx, *items, **k):
    """For skills: look for these items if the robot goes by its eyes; does nothing if it is told where things are."""
    if hasattr(ctx.world, "look"):
        return ctx.world.look(items, **k)
    return dict.fromkeys(items, True)
