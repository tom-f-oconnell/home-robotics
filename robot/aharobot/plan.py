"""The safety plan of docs/safety.md, switched on in any chore: HOMEBOT_PLAN=1.

Controller makes one of these when the switch is set, and asks it before every step of a script. It changes:

- the cover for the pivoting rear axle (variants.cover_outline)
- the wheels push with 60 N at most, the lifts press down with 80 N at most
- speeds of homebot/limits.py whenever the cat isn't known to be far away: base, arm coming down, low hands, a slow start, a low hand held out
- a touch on the skirt or the roof, or from below on an upper arm or forearm, stops the script, backs off 5 cm and waits,
  after the delay of the planned hardware

A script that is slowed down or stopped doesn't notice: its clock runs slower. Simpler than the real thing: the skirt doesn't give, so
the first hit is as hard as the cat is, and the strips under the arms are felt but not there as parts.

Not in it: what a camera sees. A chore with a CatGuard keeps that; the plan then leaves the hands to the guard.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

import variants

sys.path.append(str(Path(__file__).resolve().parents[2]))
from homebot import limits as lim  # noqa: E402

TRIP_N = 3.0  # N that closes a switch
BACK = 0.05  # m
AWAY = 0.10  # m/s, and how fast the lift goes back up
WAIT = (3.0, 6.0, 12.0)  # s before the script goes on, longer if the same side is touched again within a minute
GIVE_UP = 5  # touches at the same place within a minute, after which the robot calls for help instead
LOOK = 0.01  # s between readings of the switches


class Blocked(RuntimeError):
    """The robot stays where it is and asks for a person."""

class Plan:
    def __init__(self, ctrl, limits=None):
        self.ctrl, self.L = ctrl, limits or lim.limits()
        m = self.m = ctrl.m
        self.guard = None  # a CatGuard that knows where the cat is, set by homebot.robot
        self.base = [m.actuator(j).id for j in ("base_x", "base_y", "base_yaw")]
        self.bq = [m.joint(j).qposadr[0] for j in ("base_x", "base_y", "base_yaw")]
        m.actuator_forcelimited[self.base] = 1
        m.actuator_forcerange[self.base[:2]] = [-lim.WHEELS_N, lim.WHEELS_N]
        m.actuator_forcerange[self.base[2]] = [-lim.WHEELS_N * 0.24, lim.WHEELS_N * 0.24]  # N·m: the same wheels, 24 cm from the middle
        self.bd, self._told = [m.joint(j).dofadr[0] for j in ("base_x", "base_y", "base_yaw")], -1.0
        self.lift = {s: (ctrl.aids[s][0], ctrl.qadr[s][0]) for s in "rl"}
        for a, _ in self.lift.values():  # up it may need more, for what it carries
            m.actuator_forcerange[a, 0] = -lim.LIFT_N
        base = m.body("base_link").id
        self.robot = np.array([m.body_rootid[m.geom_bodyid[i]] == m.body_rootid[base] for i in range(m.ngeom)])
        name = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""  # noqa: E731
        self.cover = np.array([name(i) in ("cover_skirt", "cover_roof") for i in range(m.ngeom)])
        self.under = {s: np.isin(m.geom_bodyid, [m.body(f"link_{s}{k}").id for k in (2, 3)]) for s in "rl"}
        self.tcp = [m.site(f"{s}_tcp").id for s in "rl"]
        self.log = {"touches": [], "stopped_s": 0.0, "slowed_s": 0.0}
        self.scale, self.credit, self._read, self._felt_at = 1.0, 0.0, -1.0, []
        self._hands, self._still, self._gone = None, True, 0.0
        self._v = np.zeros((2, 3))
        self.f6 = np.zeros(6)

    def _hold(self):
        """The 60 N are for driving. Told to stand still for 0.3 s, the wheels are locked: they give way to nothing below HOLD_N, like dry
        friction, and press on nobody. Without that a cat leaning on a rear corner turned the robot round, and the arm pushed it away
        from what it was working on."""
        d = self.ctrl.d
        if np.abs(d.ctrl[self.base]).max() > 0.002:
            self._told = d.time
        n = lim.HOLD_N if d.time - self._told > 0.3 else 0.0
        self.m.dof_frictionloss[self.bd] = n, n, n * 0.24

    # ------------------------------------------------------------------ switches
    def touched(self):
        """("base", way out of the skirt) or ("r" or "l", None) for the switch that is pressed, or None."""
        d = self.ctrl.d
        if not d.ncon:
            return None
        g1, g2 = d.contact.geom1[:d.ncon], d.contact.geom2[:d.ncon]
        other = np.flatnonzero(self.robot[g1] ^ self.robot[g2])
        push, up = [], {"r": 0.0, "l": 0.0}
        for i in other:
            mine, sign = (g1[i], 1.0) if self.robot[g1[i]] else (g2[i], -1.0)
            arm = next((s for s in "rl" if self.under[s][mine]), None)
            if not self.cover[mine] and arm is None:
                continue
            mujoco.mj_contactForce(self.m, d, int(i), self.f6)
            n = d.contact.frame[i][:3] * sign  # from the robot towards what it touches
            if arm:
                up[arm] += max(0.0, -n[2]) * abs(self.f6[0])
            elif np.hypot(*n[:2]) > 0.3:
                push.append((n[:2], abs(self.f6[0])))
        for s, f in up.items():
            if f >= TRIP_N:
                return s, None
        for n, _ in push:
            u = n / np.hypot(*n)
            if sum(f * max(0.0, float(u @ w)) for w, f in push) >= TRIP_N:
                return "base", u
        return None

    def _reflex(self, what, way, last):
        """What the ESP32 does by itself: after the delay brake, back off, wait. The script stands still meanwhile."""
        c, d, dt = self.ctrl, self.ctrl.d, self.m.opt.timestep
        t0, want = d.time, d.ctrl[self.base].copy()
        for _ in range(int((self.L.touch_base if what == "base" else self.L.touch_arm) / dt)):
            c._advance(last)
        again = sum(1 for t, w in self._felt_at if w == what and t0 - t < 60.0)
        if again >= GIVE_UP:
            raise Blocked(f"something keeps pressing on the {'cover' if what == 'base' else what + ' arm'}: a person has to look")
        self._felt_at.append((t0, what))
        self.log["touches"].append((round(float(t0), 2), what))
        wait, held = WAIT[min(again, len(WAIT) - 1)], {a: float(d.ctrl[a]) for a, _ in self.lift.values()}
        v = want * self.scale
        start, lift0, done = d.qpos[self.bq[:2]].copy(), dict(held), None
        if what != "base":  # a stepper stops where it is, after braking, not where the script wanted it by now
            a, q = self.lift[what]
            held[a] = float(d.qpos[q]) - min(0.0, float(d.qvel[c.dadr[what][0]])) ** 2 / (2 * lim.LIFT_BRAKE)
        stop = dict(held)
        while done is None or d.time - done < wait:
            go = np.zeros(3)
            if what == "base" and done is None and (d.qpos[self.bq[:2]] - start) @ -way < BACK and d.time - t0 < 3.0:
                go[:2] = -AWAY * way
            elif what != "base" and done is None and held[self.lift[what][0]] < stop[self.lift[what][0]] + BACK and d.time - t0 < 3.0:
                a = self.lift[what][0]
                held[a] = min(held[a] + AWAY * dt, self.m.jnt_range[c.jids[what][0], 1])
            elif done is None:
                done = d.time
            dv = np.clip(go - v, -2.0 * dt, 2.0 * dt)
            v = v + dv
            d.ctrl[self.base] = v
            self._hold()
            for a, x in held.items():
                d.ctrl[a] = x
            c._advance(last)
        d.ctrl[self.base] = want
        # back down at the pace of a touch, to where the script had it
        for a in held:
            while held[a] > lift0[a] + 1e-6:
                held[a] = max(lift0[a], held[a] - 0.05 * dt)
                d.ctrl[a] = held[a]
                c._advance(last)
                if self._pressed_again(what):
                    return self._reflex(what, way, last)
        self.log["stopped_s"] = round(self.log["stopped_s"] + float(d.time - t0), 2)
        self.scale = 0.0

    def _pressed_again(self, what):
        t = self.ctrl.d.time
        if t - self._read < LOOK:
            return False
        self._read = t
        now = self.touched()
        return now is not None and now[0] == what

    # ------------------------------------------------------------------ speeds
    def far(self, v, brake, hand=False):
        """The guard sees the cat, far enough away for v."""
        G = self.guard
        if G is None or G.watch.xy is None or G.out_of_sight:
            return False
        r = G.robot
        gap = min(float(np.hypot(*(p[:2] - G.watch.xy))) for p in r.arm_points()) if hand else r.base_gap(G.watch.xy)
        return gap > self.L.far_enough(v, brake)

    def allowed(self):
        """Share of its own speed the script may run at now."""
        d, L = self.ctrl.d, self.L
        v = d.ctrl[self.base]
        fast = float(np.hypot(v[0], v[1]) + 0.45 * abs(v[2]))
        out = 1.0
        p = d.site_xpos[self.tcp]
        x, y, yaw = d.qpos[self.bq]
        rel = (p[:, :2] - [x, y]) @ np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        (x0, x1), (y0, y1) = variants.base_extent()
        if fast > 0.01:
            low_out = ((p[:, 2] < lim.LOW) & ((rel[:, 0] > x1 + 0.03) | (rel[:, 1] < y0 - 0.03) | (rel[:, 1] > y1 + 0.03))).any()
            top = L.hand_out if low_out else L.start if self._gone < lim.START_M else L.base
            if fast > top and not self.far(fast, lim.BASE_BRAKE):
                out = top / fast
        down = max(0.0, *(-d.qvel[self.ctrl.dadr[s][0]] for s in "rl")) / max(self.scale, 0.1)
        if down > L.arm_down and not self.far(down, lim.ARM_BRAKE, True):
            out = min(out, L.arm_down / down)
        if self.guard is None:  # else the guard looks after the hands
            hv = np.linalg.norm(self._v[:, :2], axis=1)[p[:, 2] < lim.LOW]
            if fast < 0.01 and len(hv) and hv.max() / max(self.scale, 0.1) > L.arm_side:
                out = min(out, L.arm_side / (hv.max() / max(self.scale, 0.1)))
        return out

    def _watch(self):
        """Every LOOK: speeds of the hands, how far the base has gone since it last stood still."""
        d = self.ctrl.d
        p = d.site_xpos[self.tcp].copy()
        if self._hands is not None:
            self._v = (p - self._hands) / LOOK
        self._hands = p
        u = d.qvel[[self.m.jnt_dofadr[self.m.actuator_trnid[a, 0]] for a in self.base]]
        speed = float(np.hypot(u[0], u[1]) + 0.45 * abs(u[2]))
        self._still = self._still + LOOK if speed < 0.01 else 0.0
        self._gone = 0.0 if self._still > 0.5 else self._gone + speed * LOOK

    def step(self, last=True):
        c, d, dt = self.ctrl, self.ctrl.d, self.m.opt.timestep
        while True:
            if d.time - self._read >= LOOK - 1e-9:
                self._read = d.time
                self._watch()
                hit = self.touched()
                if hit and (hit[0] != "base" or float(d.ctrl[self.base[:2]] @ hit[1]) > 0.01 or abs(d.ctrl[self.base[2]]) > 0.02):
                    self._reflex(*hit, last)
                self._want = self.allowed()
            want = getattr(self, "_want", 1.0)
            self.scale = max(want, self.scale - dt / 0.1) if want < self.scale else min(want, self.scale + dt / 0.3)
            v = d.ctrl[self.base].copy()
            d.ctrl[self.base] = v * self.scale
            self._hold()
            c._advance(last)
            d.ctrl[self.base] = v
            self.log["slowed_s"] += dt * (self.scale < 0.95)
            self.credit += max(self.scale, 0.02)
            if self.credit >= 1.0:
                self.credit -= 1.0
                return
