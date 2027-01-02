"""Working near a cat (or any small animal): where it is, and how fast the robot may move.

A cat can cross a room at about 3 m/s and the robot sees it late, so no rule of the form
"stop when it is close" is enough by itself. The rule here is worked out the other way round:
at any moment the base and the arms may only go so fast that they would be standing still
by the time a cat that set off right now, straight at them, could arrive:

    allowed speed = brake * (distance / cat speed - reaction time)

The nearer the cat, the slower. Below that there is only a creep (10 cm/s), and close to the cat
nothing at all. So a cat that walks up finds the robot standing still, and one that comes at a
run finds it standing still or stopping from a creep. It says
nothing about light things the robot swings, like a toy on a string: skills that use those
have their own limits.

    robot.guard = CatGuard(CatWatch(find_cat), robot)    # find_cat() -> (x, y) or None
    robot.guard = None                                   # off (the default)

Every base drive and arm move of homebot.robot.AhaRobotSim asks the guard. A move that has
been held up for `patience` seconds gives up: it raises CatInTheWay (arms) or stops short (base).
"""

from __future__ import annotations

import os

import numpy as np

CAT_SPEED = 3.0  # m/s: a house cat's burst across a room (it can run faster in the open)
NEAR_ARM = 0.35  # m, level distance from the cat's middle to a hand: arms stand still inside it
CREEP = 0.10  # m/s: at this speed an arm of a kilogram or two can't hurt, and the base stops within 3 cm
BASE_NEAR = 0.70  # m, from the cat's middle to the edge of the base
HIGH, HIGH_SPEED = 0.75, 0.5  # m, m/s


class CatInTheWay(RuntimeError):
    """An arm move was held up by the cat for longer than the guard's patience."""


class CatWatch:
    """What the robot knows about the cat: the last position seen, how old it is, its speed.

    `find()` returns (x, y) in the world, or None when the cat is not in view. In simulation it
    is the simulator's truth, made worse here: looked at `rate` times a second, `delay`
    seconds late, with `noise` metres of error and a share `miss` of looks failing. On the real
    robot it is a camera detector (cats are in every common one); nothing here has seen a
    real picture of a cat."""

    def __init__(self, find, clock, rate=None, delay=0.15, noise=0.04, miss=0.1, seed=0):
        rate = rate or 1 / float(os.environ.get("HOMEBOT_LOOK_S") or 0.1)  # 0.5 s between looks is the estimate for a Raspberry Pi 4
        self.find, self.clock = find, clock
        self.rate, self.delay, self.noise, self.miss = rate, delay, noise, miss
        self.every = 1 / rate  # s between looks that can show the cat
        self.rng = np.random.default_rng(seed)
        self._next = -1.0
        self._pending = []
        self.seen = []  # (time of the picture, xy), newest last

    def update(self):
        t = self.clock()
        if t >= self._next:
            self._next = t + 1.0 / self.rate
            p = self.find()
            if p is not None and self.rng.random() >= self.miss:
                self._pending.append((t, np.asarray(p, float)[:2] + self.rng.normal(0, self.noise, 2)))
        while self._pending and t - self._pending[0][0] >= self.delay:
            self.seen.append(self._pending.pop(0))
            del self.seen[:-20]

    @property
    def age(self) -> float:
        return self.clock() - self.seen[-1][0] if self.seen else float("inf")

    @property
    def xy(self):
        """Where it was at the newest look, or None if never seen. Not averaged: over
        three looks a running cat would be put 30 cm behind where it was."""
        return self.seen[-1][1] if self.seen else None

    def base_unseen(self, v) -> float:
        """Speed the base may have while the cat is out of sight. None, unless the watch knows that the way is free."""
        return 0.0

    def arms_unseen(self, points) -> float:
        """The same for the arms, whose hands and wrists are at `points`."""
        return 0.0

    @property
    def velocity(self) -> np.ndarray:
        s = self.seen[-5:]
        return (s[-1][1] - s[0][1]) / max(s[-1][0] - s[0][0], 1e-3) if len(s) > 1 else np.zeros(2)


class SkirtSwitches:
    """The switches behind the cover's skirt (docs/safety.md), for CatGuard.pressed: which way, seen from the middle of the base, something
    presses on it, as level unit vectors. Give it the real simulation, not the robot's picture of it: a switch feels what no camera sees.
    newtons: what closes one, 3 mm of give at 1 N per mm as in sim/safety/pinch.py. Without the cover there is nothing to press, and it says so with `fitted`."""

    def __init__(self, m, d, newtons=3.0):
        import mujoco

        self.m, self.d, self.newtons = m, d, newtons
        self.base = m.body("base_link").id
        # the roof as well: its upright back starts at 20 cm, and the head of a cat that faces the robot from behind is at 23 cm,
        # where a skirt with switches behind it never feels it. Only what presses on it sideways counts
        self.parts = [i for i in (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("cover_skirt", "cover_roof")) if i >= 0]
        self.fitted = bool(self.parts)
        self.f6 = np.zeros(6)

    def __call__(self):
        import mujoco

        d = self.d
        if not self.fitted or not d.ncon:
            return []
        g1, g2 = d.contact.geom1[:d.ncon], d.contact.geom2[:d.ncon]
        on = []  # (way out of the skirt, N)
        for i in np.flatnonzero(np.isin(g1, self.parts) ^ np.isin(g2, self.parts)):
            mujoco.mj_contactForce(self.m, d, int(i), self.f6)
            u = d.contact.frame[i][:2] * (1.0 if g1[i] in self.parts else -1.0)
            if np.hypot(*u) > 0.3:
                on.append((u / np.hypot(*u), abs(float(self.f6[0])) * float(np.hypot(*u))))
        # the force on a slope counts by its level share. A side feels all that presses on it, at however many points
        return [u for u, _ in on if sum(f * max(0.0, float(u @ w)) for w, f in on) >= self.newtons]


class CatGuard:
    pressed = None  # SkirtSwitches, if the robot has them
    LET_GO = 3.0  # s a switch has to be open again before the base goes on: with half a second it poked a sitting cat over and over

    def __init__(self, watch: CatWatch, robot, base_brake=1.5, arm_brake=3.0, cat_speed=CAT_SPEED, body=0.25,
                 stale=None, patience=30.0, bodies=("cat",)):
        """body: from the cat's middle to its nose (m). stale: with no sighting for this long (0.6 s, or more
        for a watch that looks less than 3 times a second) the
        cat could be anywhere, and the watch decides: CatWatch lets nothing move, cat_eyes.CatSight a creep over floor
        it has just seen to be empty. bodies: what route and arm
        planning leave out (names in the simulator)."""
        self.bodies = tuple(bodies)
        self.watch, self.robot = watch, robot
        self.base_brake, self.arm_brake, self.cat_speed, self.body = base_brake, arm_brake, cat_speed, body
        self.stale, self.patience = stale or max(0.6, 1.5 * watch.every + watch.delay), patience
        self._felt = -1e9, []
        self.react = watch.delay + 1.0 / watch.rate + 0.05
        self.log = {"base_held_s": 0.0, "arms_held_s": 0.0, "nearest_m": float("inf"), "nearest_arm_m": float("inf")}

    @property
    def out_of_sight(self) -> bool:
        """The cat hasn't been seen just now, so it is the unseen floor that holds the robot up, not the cat."""
        return self.watch.age > self.stale

    def _speed(self, gap, brake, age):
        return max(0.0, brake * (max(0.0, gap - self.body - 0.08) / self.cat_speed - self.react - max(0.0, age - 1 / self.watch.rate)))

    def base_speed(self, v=None) -> float:
        """Metres per second the base (its edge) may do now. v: the level velocity it wants. Never less
        than a creep while the cat is further than BASE_NEAR from it, or while it is backing off or turning
        on the spot beside a cat that is not right up against it: slow enough to stop within about 3 cm, and
        without it a cat that sits down in the same room would keep the robot where it is."""
        self.watch.update()
        if self.feels(v):
            return 0.0
        if self.watch.age > self.stale:
            return self.watch.base_unseen(v)
        gap = self.robot.base_gap(self.watch.xy)
        self.log["nearest_m"] = round(min(self.log["nearest_m"], gap), 3)
        fast = self._speed(gap, self.base_brake, self.watch.age)
        if gap > BASE_NEAR:
            return max(fast, CREEP)
        if v is not None and gap > 0.45 and np.hypot(*v) < 0.02:  # turning on the spot, which brings the base's edge hardly nearer
            return CREEP
        if v is not None and gap > 0.45:
            x, y, yaw = self.robot.base_pose()
            to_cat = self.watch.xy - [x - 0.257 * np.cos(yaw), y - 0.257 * np.sin(yaw)]  # from the middle of the base
            if np.dot(v, to_cat) < -0.2 * np.hypot(*v) * np.hypot(*to_cat):
                return CREEP
        return fast

    def feels(self, v=None) -> bool:
        """Something presses on the skirt, or did just now, and the base would not be going away from it. Turning counts as going towards it."""
        if self.pressed is None:
            return False
        t = self.watch.clock()
        now = self.pressed()
        if now:
            self.log["touched_s"] = round(self.log.get("touched_s", 0.0) + min(0.06, t - self._felt[0]), 3)
            self._felt = t, now
        if t - self._felt[0] > self.LET_GO:
            return False
        n = 0.0 if v is None else float(np.hypot(*v))
        return n < 0.02 or max(float(np.dot(u, v)) for u in self._felt[1]) > -0.3 * n

    def arm_speed(self, hands=None) -> float:
        """Metres per second these hands (default: both) may do now. Name only those that move: a cat under an arm that
        stays where it is doesn't have to stop the other one. Worked out by the level distance from the cat to the nearest hand
        or wrist, whatever its height, because cats jump. Nothing within 35 cm. Further off,
        never less than a creep, too slow for a kilogram or two of arm to hurt; and arms that are
        both above HIGH may go at HIGH_SPEED, since a cat has to jump to get there."""
        self.watch.update()
        pts = self.robot.arm_points() if hands is None else self.robot.arm_points(hands)
        if self.watch.age > self.stale:
            return self.watch.arms_unseen(pts)
        xy = self.watch.xy
        gap = min(float(np.hypot(*(p[:2] - xy))) for p in pts)
        self.log["nearest_arm_m"] = round(min(self.log["nearest_arm_m"], gap), 3)
        if gap < NEAR_ARM:
            return 0.0
        least = HIGH_SPEED if min(p[2] for p in pts) > HIGH else CREEP
        return max(least, self._speed(gap, self.arm_brake, self.watch.age))
