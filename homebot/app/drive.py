"""Driving by hand from the phone: slowly, only while a finger is on the button, and never into anything the robot knows of.

    link.drive = Driver(ctx.robot)            # app/feed.py does this
    link.drive.tell(0.5, 0.0)                 # the phone says this about ten times a second while the button is held: ahead, turn to the left, each -1 to 1

Whatever goes wrong stops it: a finger lifted, an app in the background, a phone out of Wi-Fi or a hub that has crashed all mean that no more words come, and after
SILENT_S without one the base brakes. Before each bit of the way it looks at where it would be AHEAD_S from now: zones, the edge of the room, and whatever the
robot knows to stand there, with the arms as they are and what they hold. What it is already too near to it may only leave.

Not an emergency stop, and it knows only what the map and its own plans know: a cat or a bag put down a moment ago is for the person to see.
"""

from __future__ import annotations

import math
import time

import numpy as np

AHEAD, BACK, TURN = 0.15, 0.10, 0.45  # m/s, m/s, rad/s at full push
UP, DOWN = 0.3, 0.6  # m/s2; three times as much in rad/s2
SILENT_S = 0.4  # s (real time) without a word from the phone
LOOK_S = 0.05  # s (simulated) between looks
AHEAD_S = (0.3, 0.6, 0.9)  # s: it stops within 0.25 s from full speed
AROUND = 0.4  # m: how far off it looks for the name of what it may not drive closer to
ROOM = 0.03  # m that stay free, beside what the checker adds by itself


class Driver:
    def __init__(self, robot, near=None, edge=None, clock=time.monotonic, names=None):
        """near(pose) -> {what: distance (m)} of what would be nearer than ROOM; edge(pose) -> whether the base would be off the known floor."""
        self.robot, self.clock, self.names = robot, clock, names or {}  # root body -> what the person calls it
        self.near = near or (lambda p: self._within(p, ROOM))
        self.around = near or (lambda p: self._within(p, AROUND))
        self.edge = edge or (lambda p: getattr(robot, "_keep_out", None) is not None and robot._keep_out(*p))
        self.want, self.heard = (0.0, 0.0), -1e9
        self.v = self.w = 0.0
        self._looked, self._may = -1e9, (0.0, 0.0)
        self.why = None  # what is in the way, for the phone

    def _within(self, p, reach):
        """near_things, and sure to hold everything within reach. MuJoCo first skips whole bodies whose boxes don't overlap, by a margin of their own, which the
        planner leaves at 0: for it a thing can then be missing until it is nearly touched."""
        mc, _ = self.robot._checker()
        was = mc.body_margin.copy()
        mc.body_margin[:] = reach
        try:
            return self.robot.near_things(p, tuple(self._held()), reach)
        finally:
            mc.body_margin[:] = was

    def _held(self):
        import types

        from ..put_down import held_now

        r = self.robot
        return [r.m.body(b).name for b in held_now(types.SimpleNamespace(robot=r))]

    def tell(self, ahead, turn):
        self.want = tuple(max(-1.0, min(1.0, float(x))) if math.isfinite(float(x)) else 0.0 for x in (ahead, turn))
        self.heard = self.clock()

    def stop(self):
        self.want = (0.0, 0.0)

    @property
    def asked(self) -> bool:
        return self.want != (0.0, 0.0) and self.clock() - self.heard < SILENT_S

    @property
    def moving(self) -> bool:
        return self.asked or self.v != 0.0 or self.w != 0.0

    def _ahead(self, p, v, w, t):
        a = p[2] + w * t / 2
        return p[0] + v * t * math.cos(a), p[1] + v * t * math.sin(a), p[2] + w * t

    def blocked(self, p, v, w, zones):
        """Why it can't go on like this, or None."""
        if v == 0.0 and w == 0.0:
            return None
        here = None
        for t in AHEAD_S:
            q = self._ahead(p, v, w, t)
            if zones is not None:
                room, zone = zones.room(*q)
                if room < 0 and room < zones.room(*p)[0] - 1e-3:
                    return f"\"{zone['name']}\""
            if self.edge(q) and not self.edge(p):
                return self.closest(p, q)
            near = self.near(q)
            if near:
                here = self.near(p) if here is None else here
                for what, d in near.items():
                    if d < here.get(what, ROOM) - 0.002:
                        return self.name(what)
        return None

    def closest(self, p, q) -> str:
        """The floor that the base may use ends before things, so none is near yet: the one that q is closest to, of those it comes closer to."""
        was, now = self.around(p), self.around(q)
        nearer = {k: d for k, d in now.items() if d < was.get(k, AROUND) - 1e-3}
        return self.name(min(nearer, key=nearer.get)) if nearer else "the edge of the room"

    def name(self, what) -> str:
        if isinstance(what, str):
            return what
        r = self.robot
        g = next((g for g in what if r.describe_body(int(r.m.geom_bodyid[g])) is None), what[0])
        root = int(r.m.body_rootid[r.m.geom_bodyid[g]])
        b = root if root else int(r.m.geom_bodyid[g])
        if root in self.names:
            return f"the {self.names[root]}"
        b = r.m.body(b).name or r.m.geom(g).name
        if not b or "wall" in b:
            return "a wall"
        return "the " + " ".join(x for x in b.split("_") if not x.isdigit() and len(x) > 1)

    def speed(self, p, t, dt, zones=None) -> tuple:
        """(m/s, m/s, rad/s) for the wheels now, in the home's frame. p: where the base is; t, dt: the robot's clock and its step."""
        v, w = self.want if self.asked else (0.0, 0.0)
        v, w = v * (AHEAD if v > 0 else BACK), w * TURN
        if not 0 <= t - self._looked < LOOK_S:
            self._looked, self.why = t, None
            self._may = v, w
            why = self.blocked(p, v, w, zones)
            if why:  # perhaps one of the two alone works: along a wall
                self._may = next(((a, b) for a, b in ((0.0, w), (v, 0.0)) if (a or b) and self.blocked(p, a, b, zones) is None), (0.0, 0.0))
                self.why = why if self._may == (0.0, 0.0) else None
        if (v, w) != (0.0, 0.0):  # what was found free holds until the next look, but never faster than asked now
            v, w = (x if x * y > 0 else 0.0 for x, y in zip(self._may, (v, w)))
        self.v, self.w = (now + max(-s, min(s, x - now)) for now, x, s in ((self.v, v, self._rate(self.v, v) * dt), (self.w, w, 3 * self._rate(self.w, w) * dt)))
        return self.v * math.cos(p[2]), self.v * math.sin(p[2]), self.w

    @staticmethod
    def _rate(now, x):
        return DOWN if abs(x) < abs(now) or x * now < 0 else UP
