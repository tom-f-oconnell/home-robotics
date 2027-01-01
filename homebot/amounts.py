"""How much is in things, judged by eye: for robots that go by what they have seen (homebot/eyes.py).

    SeenAmounts(ctx.world)        # adds the questions below to ctx.world, answered from pictures and sums

Skills that fill and pour ask `world.fluid_ml(item)`, `world.fullness(item)` and `world.joint_deg(control)`. With the simulator's
answers these are always right; here they hold what the robot last worked out:

  * read_level(item)      looks into an open container (a bowl) for the water line on its far wall;
  * watch(item)           follows the water rising in a clear container that the robot holds still: call .look() again and again;
  * pouring(item, to)     while it pours: a container of known shape, tilted this far, can hold only so much. What it can't hold any
                          more has gone into `to`. No picture needed, and it isn't blinded by the hand or the stream.

Items need `profile` and `inside` in the tool list: lists of (height, radius) from the bottom up, outside and inside, in metres.
"""

from __future__ import annotations

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def radius_at(steps, z):
    return [r for h, r in steps if h <= z + 1e-9][-1] if z >= steps[0][0] else steps[0][1]


def volume(steps, top, z) -> float:
    """ml in a container up to height z. steps: (height, radius) of its inside, from its floor up; top: its rim."""
    hs = [h for h, _ in steps] + [top]
    return float(sum(np.pi * r * r * max(0.0, min(z, b) - a) for (a, r), b in zip(steps, hs[1:])) * 1e6)


def height(steps, top, ml) -> float:
    """The level (m above the bottom) at which it holds ml."""
    hs, left = [h for h, _ in steps] + [top], ml / 1e6
    for (a, r), b in zip(steps, hs[1:]):
        if left <= np.pi * r * r * (b - a):
            return float(a + left / (np.pi * r * r))
        left -= np.pi * r * r * (b - a)
    return float(top)


class SeenAmounts:
    def __init__(self, world, known: dict | None = None):
        """known: item -> ml the robot may take for granted (an empty decanter on its shelf: 0)."""
        self.w, self.ml, self.log = world, dict(known or {}), []
        self.summed = set()  # items whose amount was seen and has been added to since
        self._pts = {}
        for name in ("fluid_ml", "fullness", "read_level", "watch", "pouring", "joint_deg"):
            setattr(world, name, getattr(self, name))

    def _shape(self, item):
        it = self.w.tools.get(item)
        return [tuple(s) for s in it["inside"]], float(it["size_m"][2])

    def capacity(self, item):
        return volume(*self._shape(item), self._shape(item)[1])

    # ------------------------------------------------------------ what it thinks
    def fluid_ml(self, item) -> float:
        return float(self.ml.get(item, 0.0))

    def fullness(self, item) -> float:
        return self.fluid_ml(item) / self.capacity(item)

    def joint_deg(self, control) -> float:
        return float(np.degrees(self.w.b.joint[self.w.tools.get(control)["sim_joint"]]))

    # ------------------------------------------------------------ a bowl
    def read_level(self, item, looks=3) -> float | None:
        """Look at the water line in an open container, a few times with the head turned a little (so that the line falls on
        other pixels), and take the middle one. Returns ml, or None if it can't be seen."""
        from vision.aim import turn_head
        from vision.levels import find_round, water_level

        w = self.w
        steps, top = self._shape(item)
        prof = [tuple(s) for s in w.tools.get(item)["profile"]]
        w.calibrate()
        w.turn_to([w.pose(item)[0]])
        pan, tilt = (w.d.actuator(a).ctrl[0] for a in ("head_pan", "head_tilt"))
        got = []
        for k in range(looks):
            if k:
                turn_head(w.env.robot.ctrl, pan + 0.03 * (-1) ** k, tilt + 0.02 * k)
            f, p = w.see(), w.pose(item)[0]
            self.last = f, p
            g = find_round(f, prof, p, p[2])
            if g is None or not g.sure:
                continue
            l = water_level(f, g.pos, steps[-1][1], steps[0][0], top)
            if l is not None:
                got.append(l.height)
        w.face_ahead()
        if not got:
            self.log.append(dict(t=round(float(w.d.time), 1), item=item, read=None))
            return None
        seen = volume(steps, top, float(np.median(got)))
        # the sum from pouring says something too, but it is up to 60 ml too high, the look some 30 ml off either way
        self.ml[item] = 0.75 * seen + 0.25 * self.ml[item] if item in self.summed else seen
        self.summed.discard(item)
        self.log.append(dict(t=round(float(w.d.time), 1), item=item, read=round(seen), taken=round(self.ml[item]), mm=[round(1e3 * g, 1) for g in got]))
        return self.ml[item]

    # ------------------------------------------------------------ a clear container under the tap
    def watch(self, item, most_ml_s):
        return Rising(self, item, most_ml_s)

    # ------------------------------------------------------------ pouring
    def _most(self, item, R):
        """ml it can hold, tilted like this."""
        if item not in self._pts:
            steps, top = self._shape(item)
            rng, wide = np.random.default_rng(0), max(r for _, r in steps)
            p = np.c_[rng.uniform(-wide, wide, (40000, 2)), rng.uniform(steps[0][0], top, 40000)]
            r = np.array([radius_at(steps, z) for z in p[:, 2]])
            self._pts[item] = p[np.hypot(p[:, 0], p[:, 1]) < r], volume(steps, top, top)
        pts, cap = self._pts[item]
        mouth = self.w.tools.get(item)["mouth"]
        u = R.T @ UP
        lip = float(np.asarray(mouth["pos"]) @ u - mouth["radius"] * np.sqrt(max(0.0, 1 - u[2] ** 2)))
        return float((pts @ u < lip).mean() * cap)

    def pouring(self, item, to):
        left = min(self.fluid_ml(item), self._most(item, self.w.pose(item)[1]))
        if to in self.ml:
            self.summed.add(to)
        self.ml[to] = self.fluid_ml(to) + self.fluid_ml(item) - left
        self.ml[item] = left


class Rising:
    """The water rising in a clear container held still under a running tap. Each look gives several heights where the picture has
    changed along a level circle; the water is the one that climbs at an even rate."""

    def __init__(self, amounts, item, most_ml_s):
        from vision.levels import rise

        self.a, self.item, self.rise, self.fastest = amounts, item, rise, most_ml_s
        w = amounts.w
        self.steps, self.top = amounts._shape(item)
        p, R = w.pose(item)
        w.calibrate()
        w.turn_to([p + R @ [0, 0, 0.55 * self.top]])
        self.first, self.t0, self.seen = w.see(), float(w.d.time), []
        self.rate, self.at0 = None, None

    def look(self) -> float:
        """Another picture. Returns the ml it now holds (0 until the rate is clear)."""
        w = self.a.w
        f, t = w.see(), float(w.d.time) - self.t0
        p, R = w.pose(self.item)
        zs, v = self.rise(self.first, f, p, R, self.steps, self.steps[0][0] + 0.008, self.top - 0.02)
        ring = np.array([h for h, _ in self.steps[1:]])
        for i in range(1, len(v) - 1):
            if v[i] >= v[i - 1] and v[i] > v[i + 1] and v[i] > max(2.5, 0.25 * v.max()) and (not len(ring) or np.abs(ring - zs[i]).min() > 0.007):
                self.seen.append((t, volume(self.steps, self.top, zs[i]), float(v[i] / v.max()), len(self.seen)))
        self._line()
        return self.now()

    def _line(self):
        s = np.array([q[:3] for q in self.seen]).reshape(-1, 3)
        if len(np.unique(s[:, 0])) < 4:
            return
        t, ml, wt = s.T
        q = np.arange(0.15, 1.1, 0.01)[:, None] * self.fastest  # ml/s
        at0 = np.arange(0, 140, 5.0)[None]  # already in it at the first picture
        off = ml[None, None] - (at0[..., None] + q[..., None] * t[None, None])
        good = (np.exp(-0.5 * (off / 12) ** 2) * wt).sum(-1)
        i, j = np.unravel_index(np.argmax(good), good.shape)
        on = np.abs(off[i, j]) < 30
        self.sure = bool(len(np.unique(t[on])) >= 0.6 * len(np.unique(t)) and len(np.unique(t[on])) >= 4)
        if self.sure and np.ptp(t[on]) > 0:
            k = np.polyfit(t[on], ml[on], 1, w=np.sqrt(wt[on]))
            self.rate, self.at0 = float(k[0]), float(k[1])

    def now(self) -> float:
        """ml in it at this moment, going on at the rate seen."""
        if self.rate is None:
            return 0.0
        ml = max(0.0, self.at0 + self.rate * (float(self.a.w.d.time) - self.t0))
        self.a.ml[self.item] = ml
        return ml
