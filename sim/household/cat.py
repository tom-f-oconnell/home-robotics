"""A moving stand-in for a cat, for any scene the robot shares with one.

    from cat import Cat
    xml = room.mjcf(extra_worldbody=Cat.mjcf(xy=(1, 0)))      # one body, "cat"
    cat = Cat(m, d, seed=0, mood="playful")                   # then, on every physics step:
    hooks.append(cat.step)

HYPOTHETICAL throughout. The shape is a few capsules (4.5 kg, about 45 cm long without the tail)
that slide over the floor and hop; there are no legs that walk. What it does is a small set of
rules with random timing, written from general advice on cat play (cats chase what moves away,
lose interest in what stands still too long or comes at them, need to catch it now and then).
It is NOT a model of any real cat, and nothing here says whether a real cat would enjoy
the game. Its use is the opposite: something that turns up in the wrong place at the wrong
time, fast, so that the robot's safety rules get tested.

Moods: "playful"; "lazy" (watches, seldom chases); "bold" (also walks up to the robot, rubs
along its base and jumps at the nearest hand); "grabby" (holds on, pulls hard and drags the toy
away); "still" (never moves).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

MASS = 4.5
SOFT = 'priority="1" solref="0.08 1" solimp="0.1 0.95 0.06"'  # fur and flesh give a few cm (a guess); rigid, a walking cat "hit" the base with 180 N
# a tail bends out of the way: as a stiff rod it wedged the cat between a table and the robot. Now it pushes back with a few N
TAIL = 'priority="1" solref="-0.45 -0.5" solimp="0.5 0.5 0.01"'
RUN, TROT, STALK = 3.0, 1.0, 0.25  # m/s: burst, walk to somewhere, creep
REACH = 0.7  # m: it takes no notice of a toy higher than this (a real one would climb after it)
PUSH = 35.0  # N: the most its feet push with (0.8 of its weight)
PAW = np.array([0.24, 0.0, 0.05])  # where it holds a toy, in its own frame

MOODS = {  # p_chase: chance per second to give chase; hold_s; pull (N); visit: chance per second to walk to the robot
    "playful": dict(p_chase=0.9, hold_s=(1.5, 3.5), pull=3.0, visit=0.0, tire=60.0),
    "lazy": dict(p_chase=0.12, hold_s=(1.0, 2.5), pull=1.0, visit=0.0, tire=18.0),
    "bold": dict(p_chase=0.6, hold_s=(1.5, 4.0), pull=4.0, visit=0.10, tire=60.0),
    "grabby": dict(p_chase=0.9, hold_s=(5.0, 12.0), pull=12.0, visit=0.0, tire=60.0),
    "still": dict(p_chase=0.0, hold_s=(1.0, 1.0), pull=0.0, visit=0.0, tire=1e9),
}


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Cat:
    wants = np.zeros(2)

    @staticmethod
    def mjcf(xy=(1.0, 0.0), yaw: float = 0.0, rgba="0.85 0.55 0.25 1") -> str:
        vis = f'contype="0" conaffinity="0" mass="0" rgba="{rgba}"'
        legs = "".join(f'<geom type="capsule" size="0.018" fromto="{x} {y} 0.14 {x} {y} 0.02" {vis}/>'
                       for x in (-0.11, 0.13) for y in (-0.045, 0.045))
        return f'''<body name="cat" pos="{xy[0]} {xy[1]} 0" gravcomp="1">
  <joint name="cat_x" type="slide" axis="1 0 0"/><joint name="cat_y" type="slide" axis="0 1 0"/>
  <joint name="cat_z" type="slide" axis="0 0 1"/><joint name="cat_yaw" type="hinge" axis="0 0 1" damping="0.05"/>
  <geom name="cat_torso" type="capsule" size="0.075" fromto="-0.12 0 0.17 0.13 0 0.17" mass="{MASS - 0.5}" rgba="{rgba}" friction="0.3 0.005 0.0001" {SOFT}/>
  <geom name="cat_head" type="sphere" size="0.05" pos="0.24 0 0.23" mass="0.4" rgba="{rgba}" friction="0.3 0.005 0.0001" {SOFT}/>
  <geom name="cat_tail" type="capsule" size="0.012" fromto="-0.19 0 0.18 -0.42 0 0.10" mass="0.1" rgba="{rgba}" friction="0.3 0.005 0.0001" {TAIL}/>
  <geom type="sphere" size="0.012" pos="0.225 0.03 0.28" {vis}/><geom type="sphere" size="0.012" pos="0.225 -0.03 0.28" {vis}/>
  <geom type="sphere" size="0.007" pos="0.285 0.018 0.24" contype="0" conaffinity="0" mass="0" rgba="0.1 0.3 0.1 1"/>
  <geom type="sphere" size="0.007" pos="0.285 -0.018 0.24" contype="0" conaffinity="0" mass="0" rgba="0.1 0.3 0.1 1"/>
  {legs}
</body>'''

    @staticmethod
    def hold_equality(toy_body: str) -> str:
        """Goes into <equality>: lets the cat hold the toy (switched on and off by the cat)."""
        return f'<connect name="cat_hold" body1="cat" body2="{toy_body}" anchor="{PAW[0]} {PAW[1]} {PAW[2]}" active="false" solref="0.02 1"/>'

    def __init__(self, m, d, seed: int = 0, mood: str = "playful", toy: str | None = None, robot_base: str = "base_link",
                 roam=None, way=None):
        """toy: the body it plays with. roam: fn(x, y) -> True where its middle may go (default: anywhere).
        way: fn(from, to) -> where to go first, such as a doorway between the two (default: straight there)."""
        self.m, self.d = m, d
        self.rng = np.random.default_rng(1000 + seed)
        self.mood, self.p = mood, MOODS[mood]
        self.toy = m.body(toy).id if toy else None
        self.bid, self.base = m.body("cat").id, m.body(robot_base).id
        j = [m.joint(f"cat_{k}") for k in ("x", "y", "z", "yaw")]
        self.q = [int(x.qposadr[0]) for x in j]
        self.v = [int(x.dofadr[0]) for x in j]
        self.eq = m.equality("cat_hold").id if toy else None
        if toy:  # hold the toy's own middle at the paws (not the point it had at the start of the run)
            m.eq_data[self.eq, 0:3], m.eq_data[self.eq, 3:6] = PAW, 0.0
        self.origin = m.body_pos[self.bid][:2].copy()
        self.roam = roam or (lambda x, y: True)
        self.way = way or (lambda a, b: b)
        self.state, self.until = "watch", 1.0
        self.goal = None
        self.z_v = 0.0
        self.tired = 0.0
        self.catches = 0
        self.log = [(0.0, "watch")]
        self.time_in: dict[str, float] = {}
        self.toy_hist = []
        self.next_think = 0.0

    # ---------------------------------------------------------------- where it is
    @property
    def pos(self) -> np.ndarray:
        """Middle of its body on the floor (x, y) and how high it is off the floor."""
        return np.array([self.origin[0] + self.d.qpos[self.q[0]], self.origin[1] + self.d.qpos[self.q[1]], self.d.qpos[self.q[2]]])

    @property
    def yaw(self) -> float:
        return float(self.d.qpos[self.q[3]])

    @property
    def speed(self) -> float:
        return float(np.hypot(self.d.qvel[self.v[0]], self.d.qvel[self.v[1]]))

    def paw(self) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        p = self.pos
        return np.array([p[0] + c * PAW[0], p[1] + s * PAW[0], p[2] + PAW[2]])

    @property
    def holding(self) -> bool:
        return bool(self.eq is not None and self.d.eq_active[self.eq])

    def let_go(self):
        if self.holding:
            self.d.eq_active[self.eq] = 0

    # ---------------------------------------------------------------- what it does
    def _to(self, state, seconds):
        self.state, self.until = state, float(self.d.time) + seconds
        self.log.append((round(float(self.d.time), 2), state))

    def _stands(self, d) -> bool:
        """Is something under it that carries it: the robot's base, a chair? It then has its feet on that, and can walk off."""
        n = d.ncon
        if not n or abs(d.qvel[self.v[2]]) > 0.3:
            return False
        b1, b2 = self.m.geom_bodyid[d.contact.geom1[:n]] == self.bid, self.m.geom_bodyid[d.contact.geom2[:n]] == self.bid
        up = d.contact.frame[:n, 2] * np.where(b1, -1.0, 1.0)  # the normal points from geom1 to geom2
        return bool(((b1 ^ b2) & (up > 0.5)).any())

    def _hop(self, height):
        if self.pos[2] < 0.02:
            self.z_v = math.sqrt(2 * 9.81 * height)

    def _think(self, dt):
        """10 times a second: change what it is up to. Returns nothing; sets state, goal, want speed."""
        r, t, me = self.rng, float(self.d.time), self.pos
        toy = self.d.xpos[self.toy].copy() if self.toy is not None else None
        if toy is not None and toy[2] > REACH and not self.holding:  # too high to be interesting
            toy, self.toy_hist = None, []
            if self.state in ("stalk", "chase", "pounce"):
                self._to("watch", 1.0)
        if toy is not None:
            self.toy_hist.append((t, toy))
            self.toy_hist = [h for h in self.toy_hist if t - h[0] < 0.5]
            dt_h = max(t - self.toy_hist[0][0], 0.1)
            toy_v = (toy - self.toy_hist[0][1]) / dt_h
            toy_speed, dist = float(np.linalg.norm(toy_v)), float(np.linalg.norm(toy[:2] - me[:2]))
            u = (toy[:2] - me[:2]) / max(dist, 1e-6)
            coming = float(-(toy_v[:2] @ u))  # m/s towards the cat
        self.tired = max(0.0, self.tired - 0.3 * dt)
        if self.state in ("chase", "pounce"):
            self.tired += dt * 1.3
        if self.state == "visit":
            b = self.d.xpos[self.base]
            if t > self.until:
                self._to("watch", 1.0)
            else:  # round the robot, close enough to rub along it
                a = math.atan2(me[1] - b[1], me[0] - b[0]) + 0.5
                yaw = self.d.xquat[self.base]
                h = 2 * math.atan2(yaw[3], yaw[0])
                mid = b[:2] - 0.257 * np.array([math.cos(h), math.sin(h)])
                self.goal = mid + 0.42 * np.array([math.cos(a), math.sin(a)])
                if r.random() < 0.15 * dt * 10 * 0.3:
                    self._hop(0.7)  # up at a hand
            return
        if self.state == "away":
            if t > self.until:
                self._to("watch", 1.0)
            return
        if r.random() < self.p["visit"] * dt and not self.holding:
            self._to("visit", r.uniform(5, 10))
            return
        if toy is None:
            if self.state == "watch" and t > self.until and self.mood != "still":
                self._wander(r)
            return
        if self.state == "hold":
            moving = toy_speed > 0.15
            # a still, slack toy is let go of sooner; a pulled one is gripped for longer
            if t > self.until + (0.8 if moving else 0.0):
                self.let_go()
                self._to("watch", r.uniform(0.6, 1.8))
            return
        if self.tired > self.p["tire"]:
            self._to("rest", r.uniform(10, 20))
            self.tired *= 0.5
            return
        if self.state == "rest":
            if t > self.until:
                self._to("watch", 1.0)
            return
        if self.state == "watch":
            if dist > 1.3 and r.random() < 0.3 * dt * (toy_speed > 0.05):
                self._to("stalk", r.uniform(1, 3))
            elif toy_speed > 0.15 and coming < 0.3 and r.random() < self.p["p_chase"] * dt:
                self._to("chase", r.uniform(1.5, 4.0))
            elif coming > 0.6 and dist < 0.6 and r.random() < 3 * dt:  # something flies at its face
                self.goal = me[:2] - 0.8 * u
                self._to("away", 1.0)
        elif self.state == "stalk":
            self.goal = toy[:2]
            if dist < 0.7 or t > self.until:
                self._to("chase", r.uniform(1.0, 3.0)) if r.random() < self.p["p_chase"] else self._to("watch", 1.0)
        elif self.state == "chase":
            self.goal = toy[:2] + 0.15 * toy_v[:2]
            if t > self.until:
                self._to("watch", r.uniform(0.5, 2.0))
            elif dist < 0.55 and r.random() < 2.5 * dt:
                self._to("pounce", 0.45)
                if toy[2] > 0.10:
                    self._hop(min(0.5, float(toy[2])))
        elif self.state == "pounce":
            self.goal = toy[:2] + 0.05 * toy_v[:2]
            if t > self.until:
                self._to("chase" if r.random() < 0.6 else "watch", r.uniform(0.5, 1.5))

    def _wander(self, r):
        for _ in range(20):
            g = self.pos[:2] + r.uniform(-1.5, 1.5, 2)
            if self.roam(*g):
                self.goal = g
                self._to("away", r.uniform(1, 3))
                self.until += r.uniform(0, 4)
                return

    def step(self, m, d):
        """Call on every physics step."""
        t, dt = float(d.time), m.opt.timestep
        self.time_in[self.state] = self.time_in.get(self.state, 0.0) + dt
        if self.mood != "still" and t >= self.next_think:
            self.next_think = t + 0.1
            self._think(0.1)
        me, toy = self.pos, (d.xpos[self.toy] if self.toy is not None else None)
        want = {"stalk": STALK, "chase": 2.2, "pounce": RUN, "visit": TROT, "away": TROT}.get(self.state, 0.0)
        look = toy if toy is not None and self.state != "visit" else None
        v = np.zeros(2)
        if want and self.goal is not None:
            to = np.asarray(self.way(me[:2], np.asarray(self.goal[:2])))
            e = to - me[:2]
            n = float(np.linalg.norm(e))
            stop = PAW[0] if self.state in ("stalk", "chase", "pounce") and np.allclose(to, self.goal[:2]) else 0.05  # it is the paws that should get there
            if n > stop:
                v = e / n * min(want, 6.0 * (n - stop) + 0.05)
                look = np.r_[to, 0]
        if self.toy is not None and not self.holding and self.state in ("chase", "pounce"):
            gap = float(np.linalg.norm(self.paw() - toy))
            if gap < 0.09:
                self.d.eq_active[self.eq] = 1
                self.catches += 1
                self._to("hold", self.rng.uniform(*self.p["hold_s"]))
                a = self.rng.uniform(-0.5, 0.5)
                away = me[:2] - d.xpos[self.base][:2]
                a += math.atan2(away[1], away[0])
                self.pull_dir = np.array([math.cos(a), math.sin(a)])
        if self.state != "visit":  # goes round the robot, unless it means to get at it
            b, w = self.d.xpos[self.base], self.d.xquat[self.base]
            h = 2 * math.atan2(w[3], w[0])
            away = me[:2] - (b[:2] - 0.257 * np.array([math.cos(h), math.sin(h)]))
            n = float(np.linalg.norm(away))
            if n < 0.75 and v @ away < 0:
                u = away / max(n, 1e-6)
                side = np.array([-u[1], u[0]])
                v = side * float(np.linalg.norm(v)) * (1.0 if side @ v >= 0 else -1.0) + u * 0.3
        self.wants = v  # m/s, where its feet are trying to go
        f = np.clip(40.0 * (v - d.qvel[self.v[:2]]), -PUSH, PUSH)
        if self.state == "hold" and self.p["pull"] > 0:  # tugs in pulses, away from the robot
            f = f * 0.3 + self.pull_dir * self.p["pull"] * (1.0 if math.sin(2 * math.pi * 0.8 * t) > -0.3 else 0.0)
            f -= 4.0 * d.qvel[self.v[:2]]
        if me[2] > 0.02 and not self._stands(d):
            f *= 0.3  # in the air
        n = float(np.linalg.norm(f))
        if n > PUSH:
            f *= PUSH / n
        d.qfrc_applied[self.v[0]], d.qfrc_applied[self.v[1]] = f
        # height: a hop is a throw under gravity; on the floor a stiff spring holds it at 0
        z, vz = d.qpos[self.q[2]], d.qvel[self.v[2]]
        if self.z_v > 0:
            d.qvel[self.v[2]] = self.z_v
            self.z_v = 0.0
        elif z > 0.005:
            d.qfrc_applied[self.v[2]] = -MASS * 9.81 - (60.0 * vz if z < 0.03 else 0.0)
        else:
            d.qfrc_applied[self.v[2]] = -2000.0 * z - 100.0 * vz
        yaw_goal = self.yaw
        if look is not None and np.hypot(look[0] - me[0], look[1] - me[1]) > 0.08:
            yaw_goal = math.atan2(look[1] - me[1], look[0] - me[0])
        d.qfrc_applied[self.v[3]] = np.clip(2.5 * _wrap(yaw_goal - self.yaw) - 0.25 * d.qvel[self.v[3]], -1.5, 1.5)


class WhoPushes:
    """Splits the force between robot and cat into what the robot adds and what the cat brings itself by running, landing or leaning.

    who = WhoPushes(m, d, cat)
    who.step()                          # first thing on every physics step
    N = who.robots(geom, contact, newtons, way)   # the robot's part of this contact's force; way: unit vector, how it presses on the cat

    The first 0.3 s of a touch are a collision: each side gets its share of the speed at which they came together. After that the
    cat's part is what its feet and its weight push with, and the rest is the robot's, if that part of the robot moved towards the cat at
    any time during the touch. A robot that only stands there adds nothing. Checked against the same collision with the base standing
    (tests/test_cat.py)."""

    HIT, APART = 0.3, 0.2  # s: how long a touch counts as a collision; how long apart makes a new touch

    def __init__(self, m, d, cat):
        self.m, self.d, self.cat = m, d, cat
        self.was = []  # the cat's velocity over the last 20 ms: at the first contact it is already being slowed down
        self.touch = {}  # robot body: [began, last, robot's share, whether it ever moved towards the cat]
        self.base = [m.actuator(j).id for j in ("base_x", "base_y", "base_yaw")]
        self.base_b = m.body("base_link").id

    def step(self):
        self.was.append(self.d.qvel[self.cat.v[:3]].copy())
        del self.was[: -max(2, int(0.02 / self.m.opt.timestep))]

    def robots(self, geom, contact, newtons, way):
        m, d, t, b, way = self.m, self.d, float(self.d.time), int(self.m.geom_bodyid[geom]), np.asarray(way, float)
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, int(geom), v6, 0)
        mine = float((v6[3:] + np.cross(v6[:3], d.contact.pos[contact] - d.geom_xpos[geom])) @ way)
        if b == self.base_b:  # told to go on, it pushes even where it can't move
            mine = max(mine, float(d.ctrl[self.base[:2]] @ way[:2])) if np.abs(d.ctrl[self.base]).max() > 0.005 else 0.0
        mine = mine if mine > 0.005 else 0.0
        now = self.touch.get(b)
        if now is None or t - now[1] > self.APART:
            its = max(0.0, -float(self.was[0] @ way)) if self.was else 0.0
            now = self.touch[b] = [t, t, mine / max(mine + its, 1e-6), False]
        now[1], now[3] = t, now[3] or mine > 0
        if not now[3]:
            return 0.0
        if t - now[0] < self.HIT:
            return newtons * now[2]
        own = d.qfrc_applied[self.cat.v[:3]].copy()
        if float(self.cat.wants @ way[:2]) > -0.01:  # it isn't trying to get that way: pushed along, it braces itself
            own[:2] = 0.0
        own[2] = min(own[2], 0.0)  # its weight on something; from below it is the floor that pushes
        return max(0.0, newtons - max(0.0, -float(own @ way)))
