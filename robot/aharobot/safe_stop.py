"""Stopping a scripted chore safely: slow down and hold still near people and the cat, keep count of the battery, and put
down what the hand holds when the chore has to end early. homebot/safe_state.py decides, this moves the robot.

    s = ctrl.safety = SafeStop(ctrl, beings=lambda t: [Seen("cat", (x, y))], wh_left=800)
    s.item("chef_knife_0", "sharp", 0.2, side="r")      # before picking it up; may raise NotStarted
    try:
        ...the chore, as it is...
    except StopChore as why:
        s.put_down(spots, put)                          # waits for a clear way, then calls put(spot) -> done or not

Controller.step asks it before every step. Near somebody the script's own clock runs slower or stops (arm targets and base
speed alike), so no chore has to know about it. StopChore comes out of Controller.step when the battery is down to its
reserve or somebody has been in the way for `patience` seconds with something in the hand.

The phone hears of it through homebot/alerts.py (which only keeps a log unless HOMEBOT_ALERTS=1): an alarm once it has lasted a
minute, or at once with the battery nearly empty or something dropped or left hanging; a chore that ended early or didn't start, once.
The quiet notice stays on the robot. The robot's own light and sound follow `alert` and never wait for the phone.

Where people and the cat are comes from `beings`: in simulation from the script of the test, made late and noisy here. A real
camera detector would go in its place; somebody it doesn't see is not covered.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

import grasping as g
import variants

sys.path.append(str(Path(__file__).resolve().parents[2]))
from homebot import alerts as phone_alerts  # noqa: E402
from homebot.safe_state import CLEAR, HOLD_W, MARGIN, MOVE_W, RESERVE_WH, AbortPlan, Being, Spot, StopChore, may_start, next_action  # noqa: E402

SPEED = {"cat": 3.0, "person": 1.6}  # m/s, how fast they may set off towards the robot
BODY = {"cat": 0.25, "person": 0.30}  # m, from the middle to the nearest part
LATE, NOISE, EVERY = 0.15, 0.04, float(os.environ.get("HOMEBOT_LOOK_S") or 0.1)  # s, m, s: how the robot sees them; 0.5 s between looks for a Raspberry Pi 4 (estimated)
REACT = LATE + EVERY + 0.05
ARM_BRAKE, BASE_BRAKE = 3.0, 1.5  # m/s2
CREEP = 0.10  # m/s
BASE_NEAR = 0.70  # m from somebody's middle to the edge of the base
EARLY = 0.20  # m: while working, stop this much before the distance within which nothing may be put down
EMPTY_WH = 0.25 * RESERVE_WH / MARGIN  # when next_action lowers the arm where it is
CHASSIS = variants.base_extent()  # the base in its own frame
TELL_S = 60.0  # s an alarm may last before the phone hears of it
DOWN_S, UP_S = 0.25, 0.5  # s to slow from full speed to a stop, and back


class NotStarted(Exception):
    """Not safe to pick this up at the moment."""


@dataclass(frozen=True)
class Seen:
    kind: str  # "cat" or "person"
    xy: tuple[float, float]


class SafeStop:
    def __init__(self, ctrl, beings=lambda t: [], wh_left=1000.0, patience=20.0, seed=0, log=None, phone=phone_alerts):
        self.ctrl, self.beings, self.wh, self.patience = ctrl, beings, wh_left, patience
        self.rng = np.random.default_rng(seed)
        self.held = None  # (body name, kind, kg, side) of what is, or is about to be, in the hand
        self.picked = None  # hand pose when the fingers had closed on it
        self.defer = lambda: False  # True while stopping would be worse than finishing the move (an item half in the rack)
        self.ask = False  # somebody pressed "stop the chore"
        self.ending = False
        self.scale, self.credit, self.waited, self.wait_s = 1.0, 0.0, 0.0, 0.0
        self.alert, self.alerts = "none", []
        self.phone, self._since, self._told = phone, 0.0, False  # where messages go, when the alert last changed, the phone knows of this alarm
        self.now, self._look, self._queue, self._last = [], -1.0, [], {}
        self._fast, self._still_until = 0.5, -1.0
        self._tcp, self._before = None, (-1.0, [])
        self.nearest = {}  # kind of being: (nearest a hand came to it while that hand was moving faster than CREEP, when)
        self.print = log
        m = ctrl.m
        self._base = [(m.actuator(j).id, m.joint(j).qposadr[0]) for j in ("base_x", "base_y", "base_yaw")]
        self._hands = [m.site(f"{s}_tcp").id for s in "rl"]
        self._wrists = [m.body(f"link_{s}5").id for s in "rl"]

    # ------------------------------------------------------------------ what the chore calls
    def item(self, name, kind, kg, side, spots=1, wh_for_step=5.0, wait=60.0):
        """Say what is picked up next. Waits up to `wait` seconds for everybody to be far enough from it."""
        plan = AbortPlan(kind, kg, [Spot("there", (0, 0), 1.0)] * spots)
        ok, why = may_start(plan, self.wh, wh_for_step)
        if not ok:
            self._needs_you(f"Didn't start with the {say(name)}: {why}")
            raise NotStarted(why)
        self.held, self.picked = (name, kind, kg, side), None
        at = self.ctrl.d.xpos[self.ctrl.m.body(name).id][:2]
        t0 = self.ctrl.d.time
        while any(np.hypot(*(np.array(b.xy) - at)) < plan.clear + EARLY for b in self.now):
            self._advance(0.0)
            if self.ctrl.d.time - t0 > wait:
                self.held = None
                self._needs_you(f"Didn't start with the {say(name)}: somebody stayed too near")
                raise NotStarted("somebody is too near it")

    def put_down(self, spots, put, lower=None):
        """After StopChore: hold still until a spot is clear, then put(spot), which moves the arm as usual (still slower or
        waiting near somebody). With the battery nearly gone, lower the arm where it is instead. Returns what was done."""
        self.ending = True
        self._set_alert("alarm" if self._plan(spots).risky else "notice")
        while True:
            beings = [Being(tuple(b.xy), tuple(v)) for b, v in zip(self.now, self._speeds())]
            act = next_action(self._plan(spots), beings, self.wh)
            if act.what == "put_down":
                try:
                    done = put(act.spot)
                except StopChore:  # somebody came into the way and stayed until the battery was nearly empty
                    done, self.waited = False, 0.0
                if done:
                    self._set_alert("none")
                    self._needs_you(f"Stopped early and put the {say(self.held[0])} down: {act.spot.name}")
                    return "put down: " + act.spot.name
                if not self.holding():
                    self._set_alert("alarm")
                    self._tell(f"Dropped the {say(self.held[0])}. Look before you walk there")
                    return "dropped"
                spots = [s for s in spots if s is not act.spot]  # no way there: hold it and call for help
                self._set_alert("alarm")
                continue
            if act.what == "lower":
                self._set_alert("alarm")
                self._tell(f"Battery nearly empty: lowering the {say(self.held[0])} where the robot stands")
                (lower or self.lower_here)()
                return "lowered where it was"
            self._advance(0.0)

    def lower_here(self, speed=0.05, lag=0.012):
        """Straight down with the lift, slowly, until something holds the arm up. The fingers stay closed."""
        c, side = self.ctrl, self.held[3]
        a, q = c.aids[side][0], c.qadr[side][0]
        lo = c.m.jnt_range[c.jids[side][0], 0]
        sag = c.d.qpos[q] - c.d.ctrl[a]
        while c.d.ctrl[a] > lo and c.d.qpos[q] - c.d.ctrl[a] - sag < lag:
            c.d.ctrl[a] -= speed * c.m.opt.timestep
            self._advance(0.0)
        c.d.ctrl[a] = c.d.qpos[q] - sag

    def retreat(self, move):
        """After StopChore with nothing in the hand: move(), unless somebody stays in the way until the battery is nearly empty."""
        self.ending = True
        try:
            move()
        except StopChore:
            pass

    def holding(self):
        return self.held is not None and g.holding(self.ctrl.m, self.ctrl.d, self.held[3], self.held[0])

    # ------------------------------------------------------------------ inside Controller.step
    def step(self, last=True):
        """One step of the script: as many of the simulation as it takes at the speed allowed now."""
        while True:
            stop = self._why_stop()
            want = 0.0 if stop else self._allowed()
            if stop and self.scale == 0.0:
                for a, _ in self._base:
                    self.ctrl.d.ctrl[a] = 0.0
                raise StopChore(stop)
            self._advance(want, last)
            self.waited = self.waited + self.ctrl.m.opt.timestep if self.scale < 0.05 else 0.0
            self.credit += self.scale
            if self.credit >= 1.0:
                self.credit -= 1.0
                return

    def _why_stop(self):
        if self.wh < EMPTY_WH and (not self.ending or self.waited > 5.0):  # also halfway into the rack: nothing is left for waiting
            return "battery"
        if self.ending:
            return None
        if self.defer():
            return None
        if self.ask:
            return "asked"
        if self.wh < RESERVE_WH:
            return "battery"
        if self.waited > self.patience and self.holding():
            return "blocked"
        return None

    def _advance(self, want, last=True):
        """One step of the simulation, with the speed moving towards `want` (0 to 1)."""
        c, dt = self.ctrl, self.ctrl.m.opt.timestep
        self.scale = max(want, self.scale - dt / DOWN_S) if want < self.scale else min(want, self.scale + dt / UP_S)
        v = [float(c.d.ctrl[a]) for a, _ in self._base]
        for (a, _), x in zip(self._base, v):
            c.d.ctrl[a] = x * self.scale
        t = c.d.time
        c._move(last)  # with HOMEBOT_PLAN=1 the plan's own limits hold on top, and it may take several steps
        dt = max(dt, float(c.d.time - t))
        for (a, _), x in zip(self._base, v):
            c.d.ctrl[a] = x
        self.wh -= (MOVE_W if self.scale > 0.05 else HOLD_W) * dt / 3600
        self.wait_s += dt * (self.scale < 0.05)
        self._watch()

    def _watch(self):
        t = self.ctrl.d.time
        if t < self._look:
            return
        self._look = t + EVERY
        d = self.ctrl.d
        if self.picked is None and self.holding():
            self.picked = g.tcp_pose(self.ctrl.m, d, self.held[3])
            self.picked = (self.picked[0].copy(), self.picked[1].copy())
        true = list(self.beings(t))
        self._queue.append((t, [Seen(b.kind, tuple(np.array(b.xy) + self.rng.normal(0, NOISE, 2))) for b in true]))
        while self._queue and t - self._queue[0][0] >= LATE:
            self._before, (self._seen_t, self.now) = (getattr(self, "_seen_t", t), self.now), self._queue.pop(0)
        tcp = d.site_xpos[self._hands].copy()
        if self._tcp is not None:
            v = np.linalg.norm(tcp - self._tcp, axis=1) / EVERY
            self._fast = max(0.5, 0.8 * self._fast, v.max() / max(self.scale, 0.2))
            for b in true:
                for p, s in zip(tcp, v):
                    near = round(float(np.hypot(*(p[:2] - b.xy))), 2)
                    if s > 1.2 * CREEP and near < self.nearest.get(b.kind, (9.0,))[0]:
                        self.nearest[b.kind] = near, round(t, 1)
        self._tcp = tcp
        if self.alert == "alarm" and not self._told and t - self._since > TELL_S:
            self._tell(f"Can't put the {say(self.held[0])} down: somebody is too near, or there is no way to its place" if self.held else "Can't finish")
        if not self.ending:
            self._set_alert("notice" if self.picked is not None and self._plan([]).risky and self.holding() else "none")

    def _speeds(self):
        t, old = self._before
        if len(old) != len(self.now):
            return [(0.0, 0.0)] * len(self.now)
        return [tuple((np.array(b.xy) - a.xy) / max(self._seen_t - t, EVERY)) if np.hypot(*(np.array(b.xy) - a.xy)) > 3 * NOISE else (0.0, 0.0)
                for a, b in zip(old, self.now)]

    def _plan(self, spots):
        _, kind, kg, side = self.held or (None, "plain", 0.0, "r")
        return AbortPlan(kind, kg, spots, tuple(self.ctrl.d.site_xpos[self._hands["rl".index(side)]][:2]))

    def _needs_you(self, text):
        self.phone.send("needs you", text, key="chore")

    def _tell(self, text):
        self.phone.send("alarm", text, key="stop")
        self._told = True

    def reset(self):
        """Somebody has looked after it: alarm off."""
        self._set_alert("none")

    def _set_alert(self, level):
        if level != self.alert:
            if self.alert == "alarm" and self._told:
                self.phone.clear("stop", "The robot's alarm is over")
                self._told = False
            self.alert, self._since = level, float(self.ctrl.d.time)
            self.alerts.append((round(float(self.ctrl.d.time), 1), level))

    def _allowed(self):
        """Share of its own speed the script may run at now."""
        if self.ctrl.d.time < self._still_until:  # seen too near within the last second: the sightings jump about
            return 0.0
        if not self.now:
            return 1.0
        d = self.ctrl.d
        v = np.array([d.ctrl[a] for a, _ in self._base])
        near = CLEAR["plain"]
        if self.holding():
            near = self._plan([]).clear + (0.0 if self.ending else EARLY)
        pts = np.vstack([d.site_xpos[self._hands], d.xpos[self._wrists]])[:, :2]
        holder = "rl".index(self.held[3]) if self.held else 0
        x, y, yaw = (d.qpos[q] for _, q in self._base)
        cs, sn = np.cos(yaw), np.sin(yaw)
        out = 1.0
        for b in self.now:
            xy = np.array(b.xy)
            gaps = np.hypot(*(pts - xy).T)
            if gaps[holder] < near or gaps.min() < CLEAR["plain"]:
                self._still_until = d.time + 1.0
                return 0.0
            go = ARM_BRAKE * (max(0.0, gaps.min() - BODY[b.kind] - 0.08) / SPEED[b.kind] - REACT)
            out = min(out, max(CREEP, go) / self._fast)
            speed = np.hypot(*v[:2]) + 0.6 * abs(v[2])
            if speed > 1e-3:
                px, py = np.array([[cs, sn], [-sn, cs]]) @ (xy - [x, y])
                gap = np.hypot(max(CHASSIS[0][0] - px, 0, px - CHASSIS[0][1]), max(CHASSIS[1][0] - py, 0, py - CHASSIS[1][1]))
                go = BASE_BRAKE * (max(0.0, gap - BODY[b.kind] - 0.08) / SPEED[b.kind] - REACT)
                mid = np.array([x, y]) + np.array([[cs, -sn], [sn, cs]]) @ [-0.257, 0.0]
                away = v[:2] @ (xy - mid) < -0.2 * np.hypot(*v[:2]) * np.hypot(*(xy - mid))
                go = max(go, CREEP) if gap > BASE_NEAR or (gap > 0.45 and away) else 0.0
                out = min(out, go / speed)
        return out


def say(name):
    """'chef_knife_0' as a person would say it."""
    return " ".join(w for w in name.split("_") if not w.isdigit())


def item_pose(m, d, name):
    b = m.body(name).id
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()


def mass(m, name):
    return float(m.body_subtreemass[m.body(name).id])


KINDS = {"chef_knife": "sharp", "fork": "plain", "table_knife": "plain", "spoon": "plain", "teaspoon": "plain"}


def kind_of(item_type):
    """Plates, bowls, mugs and glasses break into sharp pieces."""
    return KINDS.get(item_type, "glass")
