"""Working a floor with a long-handled tool that is pushed along by hand while the base
stands still: mop_floor, and hang_up_tool to lean the tool back in its holder.

Written for a spray mop (Swiffer WetJet), by Claude in the project thread, 2026-12-30.
Picking the mop up needs nothing new: pick_tool and back_away do it."""

import numpy as np

from homebot import control, coverage
from homebot.core import Check, SkillResult, skill
from homebot.robot import hands, tcp_frame
from homebot.eyes import look, sees
from homebot.skills.manipulation import OTHER, item_bodies

SWEEP = 0.28  # m/s of the hand along a stroke
RAISE = 0.05  # m the pad hangs above the floor while driving
LOOK_EVERY, LOOK_SIZE = 0.4, (540, 960)  # s between looks at the mop while it swings; rows, columns
CAUGHT = 0.2  # rad a joint trails its command when the mop is stuck; at most 0.11 in a free stroke
SWING_LIMITS = coverage.Mop.swing  # how far round the hand may go when it leads the head
TICK = 0.04  # s between hand targets


def _wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class _Pole:
    """The hand poses that put a long tool's far end somewhere, in the base's own terms:
    angle about the shoulder (rad), the hand's distance from the shoulder, its height, and
    the handle's lean. Everything a real robot needs is its base and joint readings."""

    def __init__(self, ctx, hand, mop, item="swiffer_wetjet"):
        self.ctx, self.r, self.hand, self.mop, self.item = ctx, ctx.robot, hand, mop, item
        self.at = None  # (angle, rho, z, lean) last commanded
        self.shape = None  # joint values of the carry pose, once chosen
        self.shift = np.zeros(2)  # level correction of the hand, seen from where the tool really is
        self.looked = -9.0  # when it last looked at the mop (s)
        hands.of(self.r.m).hangs.add(int(self.r.m.body_rootid[self.r.m.body(ctx.world.body(item)).id]))  # it gives way, so the base needn't creep with it
        self.dz = 0.0  # how much higher than planned the hand was when the head touched the floor

    def pose(self, ang, rho, z, lean):
        x, y, yaw = self.r.base_pose()
        c, s = np.cos(yaw), np.sin(yaw)
        sx, sy = self.mop.shoulder
        th = yaw + ang
        u = np.array([np.cos(th), np.sin(th), 0.0])
        p = np.array([x + c * sx - s * sy, y + s * sx + c * sy, 0.0]) + u * rho + [*self.shift, z]
        return p, tcp_frame(u * np.cos(lean) + np.array([0, 0, np.sin(lean)]), [np.sin(th), -np.cos(th), 0.0])

    def z(self, lean, raised=0.0):
        return self.mop.length * np.cos(lean) + self.mop.joint_h + self.dz + raised

    def go(self, ang, rho, z, lean, speed=SWEEP, least=0.0, head=None, feel=False):
        """Move there smoothly. head: keep the tool's far end at this distance on the way (the
        height and lean then follow from the hand's distance). feel: stop where the arm cannot
        follow (the tool is caught on something). Returns whether it got there."""
        a = np.array(self.at if self.at is not None else self._measure(), float)
        b = np.array([ang, rho, z, lean], float)
        dist = max(abs(b[1] - a[1]), abs(b[2] - a[2]), abs(b[0] - a[0]) * max(a[1] + self.mop.length * np.sin(a[3]), 0.5), 0.35 * abs(b[3] - a[3]))
        t = max(1.5 * dist / speed, least, 2 * TICK)
        n = max(2, int(round(t / TICK)))
        for i in range(1, n + 1):
            f = i / n
            q = a + (3 * f ** 2 - 2 * f ** 3) * (b - a)
            if head is not None:
                q[3] = np.arcsin(np.clip((head - q[1]) / self.mop.length, 0, 1))
                q[2] = self.z(q[3])
            self.r.stream_hand(self.hand, self.pose(*q), TICK, max_rate=2.0)
            if feel and self.lag() > CAUGHT:
                self.at = tuple(q)
                return False
        self.at = tuple(b)
        return True

    def lag(self):
        """How far the worst arm joint is behind its command (rad), as the servos report it."""
        c, side = self.r.ctrl, {"right": "r", "left": "l"}[self.hand]
        return float(np.abs(self.r.d.qpos[c.qadr[side]] - [self.r.d.ctrl[a] for a in c.aids[side]])[1:].max())

    def _measure(self):
        p, R = self.r.tcp_pose(self.hand)
        x, y, yaw = self.r.base_pose()
        c, s = np.cos(yaw), np.sin(yaw)
        sx, sy = self.mop.shoulder
        d = p[:2] - [x + c * sx - s * sy, y + s * sx + c * sy]
        return _wrap(np.arctan2(d[1], d[0]) - yaw), float(np.hypot(*d)), float(p[2]), float(np.arcsin(np.clip(R[2, 2], -1, 1)))

    def error(self):
        return float(np.linalg.norm(self.r.tcp_pose(self.hand)[0] - self.pose(*self.at)[0]))

    def look(self, every=0.0):
        """See where the mop is in the hand, unless that was done less than `every` seconds ago. Does nothing if the
        robot is told where things are."""
        w = self.ctx.world
        if hasattr(w, "look") and self.r.d.time - self.looked >= every:
            self.looked = self.r.d.time
            return bool(w.look([self.item], turn=False, size=LOOK_SIZE)[self.item])
        return True

    def upright(self, most=np.radians(8)):
        """Whether the handle stands upright over the head, as far as the robot can see."""
        return bool(self.ctx.world.pose(self.item)[1][2, 2] > np.cos(most))

    def on_floor(self, yes):
        """Whether the pad lies on the floor, as far as the robot knows: for its finder and its record of wet floor."""
        self.ctx.memory.get("mop_state", {})["on_floor"] = yes

    def head_out(self):
        """How far the head is from the shoulder."""
        x, y, yaw = self.r.base_pose()
        c, s = np.cos(yaw), np.sin(yaw)
        (sx, sy), p = self.mop.shoulder, self.ctx.world.pose(self.item)[0]
        return float(np.hypot(p[0] - (x + c * sx - s * sy), p[1] - (y + s * sx + c * sy)))

    def head_angle(self):
        """Where the tool's far end is, as an angle about the shoulder."""
        self.look(LOOK_EVERY)
        p, _ = self.ctx.world.pose(self.item)
        x, y, yaw = self.r.base_pose()
        c, s = np.cos(yaw), np.sin(yaw)
        sx, sy = self.mop.shoulder
        return _wrap(np.arctan2(p[1] - (y + s * sx + c * sy), p[0] - (x + c * sx - s * sy)) - yaw)

    def swing(self, ang, speed=SWEEP, tries=3):
        """Take the head sideways to `ang`, then the hand. The handle twists in the fingers
        while the pad drags, so the head trails the hand by 15 to 25 degrees: the hand goes
        past until the head has arrived, and comes back (the head then stays)."""
        a0, rho, z, lean = self.at
        side = np.sign(ang - self.head_angle())
        a, lim = a0, SWING_LIMITS
        step = side * speed * TICK / 0.8
        end = np.clip(ang + side * self.mop.lead, *lim)
        n = 0
        while side * (ang - self.head_angle()) > 0.02 and side * (end - a) > 0:
            n += 1
            a += step * min(1.0, n / 8)
            self.r.stream_hand(self.hand, self.pose(a, rho, z, lean), TICK, max_rate=2.0)
        self.at = (float(a), rho, z, lean)
        self.go(ang, rho, z, lean)
        if tries > 1 and hasattr(self.ctx.world, "look"):  # between looks the head can stop short, or go on
            self.look()
            if abs(ang - self.head_angle()) > 0.05:
                self.swing(ang, speed, tries - 1)

    # the moves mopping is made of
    def carry(self):
        self.go(0.0, self.mop.hand_near, self.z(0, RAISE), 0.0, speed=0.35)
        if self.shape is None:
            return
        # the lift and the arm can share a hand pose in many ways, and drift from one to the
        # next over a long job: go back to the shape that was found to have room
        c, side = self.r.ctrl, {"right": "r", "left": "l"}[self.hand]
        p, R = self.pose(*self.at)
        q, e = c._ik_once(side, p, False, 80, ("cmd", self.shape), R)
        now = np.array([self.r.d.ctrl[a] for a in c.aids[side]])
        if e < 0.005 and np.abs(q - now).max() > 0.02:
            self.r.move_joint_targets({self.hand: q}, max(0.8, float(np.abs(q - now).max()) / 0.5))

    def set_down(self, ang, spot):
        """Step in, lower the head straight down onto the place `ang` and m.set_down from the
        spot, then back up to the spot with the hand kept near: the head stays and the handle
        tips over towards the robot. (Without the step the lean would be too small to push:
        the pad would jam.) Returns why the base stopped, or None."""
        r, m = self.r, self.mop
        x, y, yaw = spot
        c, s = np.cos(yaw), np.sin(yaw)
        why = r._drive_leg(x + m.step_in * c, y + m.step_in * s, yaw, speed=0.25, accel=0.3)
        px, py = m.set_down * np.cos(ang) - m.step_in, m.set_down * np.sin(ang)
        a, rho = float(np.arctan2(py, px)), float(np.hypot(px, py))
        self.go(a, self.at[1], self.at[2], 0.0, speed=0.35)
        self.go(a, rho, self.z(0, RAISE), 0.0, speed=0.35)
        self.regrip()
        # the head's place on the floor, and where the shoulder will be
        n = int(4.0 / TICK)
        q0 = np.array(self.at)
        target = np.array([ang, m.hand_near, 0.0, m.lean_at(m.set_down)])
        start_hand = self.pose(*q0)[0]
        head = start_hand[:2].copy()
        end_sh = np.array([x + c * m.shoulder[0] - s * m.shoulder[1], y + s * m.shoulder[0] + c * m.shoulder[1]])
        u = np.array([np.cos(yaw + ang), np.sin(yaw + ang)])
        end_hand = end_sh + u * m.hand_near
        aids = [r.m.actuator(j).id for j in ("base_x", "base_y")]
        for i in range(1, n + 1):  # the base and the hand move together
            f = i / n
            f = 3 * f ** 2 - 2 * f ** 3
            v = 6 * (i / n) * (1 - i / n) / (n * TICK) * m.step_in
            r.d.ctrl[aids[0]], r.d.ctrl[aids[1]] = -v * c, -v * s
            h = (1 - f) * head + f * end_hand
            d = head - h
            dist = float(np.hypot(*d))
            lean = float(np.arcsin(np.clip(dist / m.length, 0, 0.95)))
            bx, by, byaw = r.base_pose()
            sh = np.array([bx + np.cos(byaw) * m.shoulder[0] - np.sin(byaw) * m.shoulder[1], by + np.sin(byaw) * m.shoulder[0] + np.cos(byaw) * m.shoulder[1]])
            th = float(np.arctan2(*(h - sh)[::-1]))
            self.at = (_wrap(th - byaw), float(np.hypot(*(h - sh))), self.z(lean), lean)
            r.stream_hand(self.hand, self.pose(*self.at), TICK, max_rate=2.0)
        r.d.ctrl[aids[0]] = r.d.ctrl[aids[1]] = 0.0
        late = r._drive_leg(x, y, yaw, speed=0.1, accel=0.3, timeout=3.0)
        b = r.base_pose()
        if np.hypot(b[0] - x, b[1] - y) > 0.02:  # the pushing arm can hold it a few millimetres off
            why = why or late
        self.go(ang, m.hand_near, self.z(target[3]), target[3], least=0.3)
        return why

    def holds(self):
        """Whether the handle is in the hand: a finger on it at some moment within half a second, and the fingers stopped short
        of closed. Not both fingers: the handle can rest on one and the palm for a while. Real robot: where the gripper stalls."""
        for _ in range(10):
            if any(self.r.touching(self.hand, self.ctx.world.body(self.item))) and self.r.gripper_opening(self.hand) > 0.010:
                return True
            self.r.wait(0.05)
        return False

    def held_at(self):
        """How far up the handle the hand is. It slides by a few centimetres per spot. By eye that is a few
        centimetres wrong at worst; touch_floor() then feels it."""
        p, R = self.ctx.world.pose(self.item)
        return float((self.r.tcp_pose(self.hand)[0] - p) @ R[:, 2])

    def regrip(self):
        """Stand the mop on the floor and, if the hand has slid along the handle, let the handle
        slide back through loosened fingers. It then rests against the palm."""
        r = self.r
        self.touch_floor()
        miss = self.mop.length - self.held_at()
        if abs(miss) < 0.012:
            return
        if hasattr(self.ctx.world, "look") and not self.upright(np.radians(20)):
            self.ctx.note("the handle leans, so the grip stays as it is", lean_deg=round(float(np.degrees(np.arccos(self.ctx.world.pose(self.item)[1][2, 2])))))
            return  # loosened fingers would let it fall over
        w = r.gripper_opening(self.hand)
        r.set_gripper(self.hand, w + 0.010, 0.4)
        a, rho, z, lean = self.at
        self.go(a, rho, z + miss, lean, speed=0.12)
        for k in ("held", "felt"):  # the hand is somewhere else on the handle now
            self.ctx.memory.get("mop_state", {}).pop(k, None)
        r.close_gripper(self.hand)
        for _ in range(3):
            if self.holds():
                break
            self.catch()
        self.ctx.note("moved the grip back up the handle", by_mm=round(miss * 1000), held_at_m=round(self.held_at(), 3))
        self.touch_floor()

    def catch(self):
        """The fingers closed beside the handle: open them, see where it stands, and close them round it."""
        r = self.r
        r.set_gripper(self.hand, 0.06, 0.4)
        self.look()
        (q, H), (p, R) = r.tcp_pose(self.hand), self.ctx.world.pose(self.item)
        gap = H.T @ (p + ((q - p) @ R[:, 2]) * R[:, 2] - q)  # from the hand to the handle; z is where the hand points
        step = H @ np.array([gap[0], gap[1], gap[2] + 0.03])  # 3 cm in from the fingertips
        step *= min(1.0, 0.06 / max(np.linalg.norm(step), 1e-6))
        self.ctx.note("closed beside the handle, trying again", handle_mm=[round(float(v) * 1000) for v in gap])
        for f in np.linspace(0, 1, 21)[1:]:
            r.stream_hand(self.hand, (q + f * step, H), 0.05)
        r.close_gripper(self.hand)

    def stand(self):
        """The mop stands on the floor: the joint over its head is as high as that is, whatever it looked like."""
        p, R = self.ctx.world.pose(self.item)
        self.ctx.world.place(self.item, p + R[:, 2] * (self.mop.joint_h - p[2]) / max(R[2, 2], 0.5), R)

    def touch_floor(self, most=0.03):
        """Down until the floor holds the hand up a little, so that errors in how high the
        tool is held do not turn into pressing. Feels the hand's lag behind its command,
        as servo load would show it."""
        ang, rho, z, lean = self.at
        seeing = hasattr(self.ctx.world, "look")
        at = self.held_at()
        felt = self.ctx.memory.get("mop_state", {}).get("felt", at)
        if seeing and abs(at - felt) > 0.08:  # no hand slides that far between two touches: a stale look, and going by it would push the handle over
            self.ctx.note("doesn't believe where the hand seems to be on the handle", seems=round(at, 3), felt=round(felt, 3))
            at = felt
        z0, up = at + self.mop.joint_h, 0.05 if seeing else 0.02
        most = most + 2 * up - 0.04  # by eye it may be that much higher or lower
        self.go(ang, rho, z0 + up, 0.0, speed=0.15)
        self.r.wait(0.3)
        lag = lambda: float(self.r.tcp_pose(self.hand)[0][2] - self.r.commanded_tcp()[self.hand][2])  # noqa: E731
        for _ in range(30 if seeing else 0):  # an arm that still settles looks like one that is held up
            was = lag()
            self.r.wait(0.1)
            if abs(lag() - was) < 0.0002:
                break
        free, z = lag(), z0 + up
        was, felt = [], False
        while z > z0 - most:
            z -= 0.0015
            self.r.stream_hand(self.hand, self.pose(ang, rho, z, 0.0), 0.06)
            was.append(lag())
            # from higher up the arm's own sag changes on the way: then only a sudden lag is the floor
            if was[-1] - free > 0.0015 if not seeing else len(was) > 10 and was[-1] - was[-3] > 0.0025:  # the first 1.5 cm are the arm getting going
                felt = True
                break
        if seeing and not felt:  # not down there with the hand, where the handle would lean over
            z = z0
            self.go(ang, rho, z, 0.0, speed=0.15)
        self.on_floor(True)
        if seeing:  # the handle stands on the floor, so how high the hand is says where on the handle it is
            self.stand()
            if felt:
                self.ctx.memory["mop_state"]["felt"] = self.held_at()
            else:
                self.ctx.note("did not feel the floor", z=round(z, 3))
            self.look()
        self.dz = z - self.mop.length - self.mop.joint_h
        self.at = (ang, rho, z, 0.0)

    def arm_shapes(self, tries=60):
        """Ways to hold the carry pose (elbow up, down, ...), best first: (room left between
        the robot's own parts, and to the handle, over a whole fan of strokes, joint values). Worked out from
        the robot's own model, before anything moves."""
        import mujoco

        r, m, c = self.r, self.r.m, self.r.ctrl
        side, mop = {"right": "r", "left": "l"}[self.hand], self.mop
        d2 = mujoco.MjData(m)
        d2.qpos[:] = r.d.qpos
        adr = c.qadr[side]
        lo, hi = m.jnt_range[c.jids[side]].T
        now = np.array([r.d.ctrl[a] for a in c.aids[side]])
        first = self.pose(0.0, mop.hand_near, self.z(0, RAISE), 0.0)
        rng = np.random.default_rng(0)
        found = []
        for k in range(tries):
            q0 = now if k == 0 else np.r_[now[0], rng.uniform(lo[1:], hi[1:])]
            q, e = c._ik_once(side, first[0], False, 200, ("cmd", q0), first[1])
            if e < 0.003 and not any(np.abs(q - f).max() < 0.1 for f in found):
                found.append(q)
        out = []
        for i, q0 in enumerate(found):
            room = 1.0
            far = 0.71  # the longest reach: setting the head down a little to one side
            for ang in (mop.fan[0], mop.fan[-1], 0.28, *SWING_LIMITS):
                path = [(f * ang, mop.hand_near, self.z(0, RAISE), 0.0) for f in np.linspace(0, 1, 5)]
                if abs(ang) < 0.3:
                    path += [(ang, rho, self.z(0, RAISE), 0.0) for rho in np.linspace(mop.hand_near, far, 6)]
                    path += [(ang, rho, self.z(t), t) for rho, t in zip(np.linspace(far, mop.hand_near, 9), np.linspace(0, mop.tilt, 9))]
                else:
                    path += [(ang, mop.hand_near, self.z(t), t) for t in np.linspace(0, mop.tilt, 6)]
                if ang in mop.fan:
                    path += [(ang, rho, self.z(mop.tilt), mop.tilt) for rho in np.linspace(mop.hand_near, mop.hand_far, 8)]
                q = q0
                for a in path:
                    q1, e = c._ik_once(side, *self._split(a, q))
                    if e > 0.008 or np.abs(q1[1:] - q[1:]).max() > 0.8:
                        room = -1.0
                        break
                    q = q1
                    d2.qpos[adr] = q
                    room = min(room, r.self_room(d2)[0], self.handle_room(d2, a))
                if room < 0:
                    break
            out.append((room, i == 0, q0))
        return sorted(out, key=lambda t: -t[0] - 0.02 * t[1] - 0.005 * t[2][0])  # of equals, the arm held higher

    def handle_room(self, d2, at):
        """Smallest distance (m, at most 0.04) between the handle, held as in the pose `at`, and
        the arm that holds it, posed as in d2. The fingers and the palm do not count."""
        import mujoco

        m = self.r.m
        if not hasattr(self, "_near"):
            side, tool = {"right": "r", "left": "l"}[self.hand], m.body("wetjet").id
            self._tool_q = m.jnt_qposadr[m.body_jntadr[tool]]
            solid = lambda b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]  # noqa: E731
            self._near = [(a, b) for a in solid(tool) for k in (2, 3, 4) for b in solid(m.body(f"link_{side}{k}").id)]
        p, R = self.pose(*at)
        z, x = R[:, 0], R[:, 2]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack([x, np.cross(z, x), z]).ravel())
        d2.qpos[self._tool_q:self._tool_q + 3] = p - z * self.mop.length
        d2.qpos[self._tool_q + 3:self._tool_q + 7] = quat
        mujoco.mj_kinematics(m, d2)
        return min(mujoco.mj_geomDistance(m, d2, a, b, 0.04, None) for a, b in self._near)

    def _split(self, at, q):
        p, R = self.pose(*at)
        return p, False, 60, ("cmd", q), R

    def take_shape(self, planner):
        """Carry pose in an arm shape that a whole fan of strokes can be done in."""
        shapes = self.arm_shapes()
        room, _, q = shapes[0]
        side = {"right": "r", "left": "l"}[self.hand]
        now = np.array([self.r.d.ctrl[a] for a in self.r.ctrl.aids[side]])
        if np.abs(q[1:] - now[1:]).max() > 0.8:
            if not planner.move(side, q):
                return room, "no path to the arm shape"
        self.shape = q
        self.carry()
        return room, None

    def pull_in(self, head):
        """Draw the head in to this distance from the shoulder, the hand staying near."""
        m = self.mop
        self.go(self.at[0], m.hand_near, self.z(m.lean_at(head)), m.lean_at(head), speed=0.12)

    def lift_off(self):
        """Bring the hand over the head first, so that the head does not swing in under the
        robot when it comes off the floor."""
        m, ang = self.mop, self.head_angle()
        seeing = hasattr(self.ctx.world, "look")
        if seeing:  # as high as the hand is on the handle now: it slides while mopping, and the head must stay down until the handle is upright
            # by eye that is up to 7 cm wrong while the handle leans, and then the head would hang and swing: no more than a usual slide
            self.dz = min(self.held_at(), self.ctx.memory["mop_state"].get("felt", m.length) + 0.03) - m.length - 0.003
        self.go(ang, m.lift, self.z(0.0), 0.0, speed=0.25)
        for _ in range(3 if seeing else 0):
            if self.look() and self.upright():
                break
            ang = float(np.clip(self.head_angle(), ang - 0.2, ang + 0.2))  # it was not where it seemed: go over it again
            self.go(ang, m.lift, self.z(0.0), 0.0, speed=0.15)
        if seeing:  # the hand has slid up the handle: it has to go higher, or the wet pad would drag on the floor
            self.at = (ang, m.lift, self.z(0.0), 0.0)
            self.touch_floor()  # feel it, since what the eyes say of that is not good enough
            at = self.held_at()
            self.dz = max(at - m.length, 0.0) + 0.02  # never lower than for a hand where it should be: a dragged pad wets the floor the wheels need
        self.on_floor(False)
        self.go(ang, m.lift, self.z(0, RAISE), 0.0, speed=0.15)
        if seeing and self.look():
            hangs = self.ctx.memory.get("mop_state", {}).get("in_air", 0.0) - self.held_at()
            if hangs > 0.04:  # seen in the air that is a few cm wrong at worst, so more than that means the floor told us wrong
                self.ctx.note("the mop hangs lower than thought, lifts it higher", by_mm=round(hangs * 1000))
                self.dz += min(hangs, 0.10)
                self.go(ang, m.lift, self.z(0, RAISE), 0.0, speed=0.15)
        self.ctx.memory.setdefault("mop_state", {})["hand_up"] = self.dz  # for the next skill that carries it
        self.go(0.0, m.lift, self.z(0, RAISE), 0.0, speed=0.35)

    def stroke(self, far):
        """Out to `far` and back to the set-down distance. Turns back early, and returns False,
        when the mop gets caught."""
        m, ang = self.mop, self.at[0]
        lean = m.lean_at(far)
        near = (m.hand_near, self.z(m.lean_at(m.set_down)), m.lean_at(m.set_down))
        out = far - m.length * np.sin(lean)
        free = self.go(ang, out, self.z(lean), lean, feel=True)
        more = far
        for _ in range(2):  # the handle gives in the fingers, so the head stays behind: lean further until it is there
            self.look()
            behind = far - self.head_out()
            if not free or behind < 0.015:
                break
            more += min(behind, 0.08)
            lean = np.arcsin(np.clip((more - out) / m.length, 0, np.sin(MOST_LEAN)))
            free = self.go(ang, out, self.z(lean), lean, feel=True)
        self.go(ang, *near)
        return free


def _shoulder(r, hand):
    """Where the arm's upright first axis is, in the base frame."""
    b = r.m.body(f"link_{dict(right='r', left='l')[hand]}2")
    (x, y), (bx, by, yaw) = r.d.xanchor[b.jntadr[0]][:2], r.base_pose()
    c, s = np.cos(yaw), np.sin(yaw)
    return float(c * (x - bx) + s * (y - by)), float(-s * (x - bx) + c * (y - by))


def _elbow(r, hand):
    """How far the elbow swings out to the side, for coverage.Mop.elbow: nothing for an arm that
    bends in an upright plane, the upper arm's length and thickness for one that bends level."""
    side = {"right": "r", "left": "l"}[hand]
    m, b = r.m, r.m.body(f"link_{side}3")
    axis = r.d.xaxis[b.jntadr[0]]
    if abs(axis[2]) < 0.7:
        return 0.0, 0.70
    return float(np.linalg.norm(r.d.xanchor[b.jntadr[0]][:2] - r.d.xanchor[m.body(f"link_{side}2").jntadr[0]][:2])) + 0.06, 0.70


def _drive(ctx, route):
    """Follow a planned route with moves a differential drive can make. Returns why it
    stopped, or None."""
    r = ctx.robot
    for k, (x, y, yaw) in enumerate(route):
        why = r._drive_leg(x, y, yaw, speed=0.35, accel=0.4)
        if why:
            return why
        if find_place(ctx):  # wheels drift: put right what the look showed
            why = r._drive_leg(x, y, yaw, speed=0.1, accel=0.3, timeout=4.0)
            b = r.base_pose()
            if why and np.hypot(b[0] - x, b[1] - y) > 0.02:
                return why
    return None


def find_place(ctx, anyway=False):
    """Look where the robot stands, by the furniture round it, if it has driven some way since the last time, or anyway.
    True if it has corrected itself."""
    w = ctx.world
    if anyway and hasattr(w, "b"):
        w.b.since = max(w.b.since, 1.0)
    return bool(hasattr(w, "marks") and w.marks()(ctx.robot.ctrl))


def _narrow(ctx, on=True):
    """Fold the left arm in front of the base, or back out to its usual place. With both elbows out to the sides the robot is 98 cm wide,
    which no doorway has room for. Folded, the arm hides some of the floor ahead from the head camera. It stays folded beside a wall.
    Only for the SCARA arms, whose elbows swing out level."""
    r = ctx.robot
    if r.ctrl.pitch_arm:
        return
    room = ctx.memory["env"].props["room"]
    if not on:
        x, y, yaw = r.base_pose()
        (sx, sy), c, s = _shoulder(r, "left"), np.cos(yaw), np.sin(yaw)
        for b in room.walls():
            d, cb, sb = np.array([x + c * sx - s * sy, y + s * sx + c * sy]) - b.center[:2], np.cos(b.yaw), np.sin(b.yaw)
            if np.hypot(*np.maximum(np.abs([cb * d[0] + sb * d[1], -sb * d[0] + cb * d[1]]) - b.half[:2], 0)) < _elbow(r, "left")[0] + 0.03:
                return
    from planning import ArmPlanner  # robot/aharobot (OMPL)

    now = np.array([r.d.ctrl[a] for a in r.ctrl.aids["l"]])
    want = np.r_[now[0], FOLDED] if on else np.array(r._home("left", now[0]))
    if np.abs(want - now).max() < 0.02:
        return
    planner = ArmPlanner(r.ctrl)
    path = planner.plan("l", want)
    if path is None:
        ctx.note("the left arm stays as it is: no way to " + ("fold it" if on else "unfold it"))
        return
    planner._play("l", planner.timed(path), path[0], path[-1])


def head_up(ctx):
    """The head straight ahead, where it overlooks the floor and what the hands hold."""
    if hasattr(ctx.world, "look"):
        from vision.aim import turn_head

        turn_head(ctx.robot.ctrl, 0.0, 0.0)


def look_at(ctx, item):
    """See where the item is, if the robot goes by its eyes. The head stays as it is: it overlooks what the hands hold."""
    if hasattr(ctx.world, "look"):
        ctx.world.look([item], turn=False, size=LOOK_SIZE)


def _dry_route(ctx, planner, route):
    """The planned route, or another one if the floor on it got wet: the pad does not land
    exactly where the plan says. Real robot: it knows where its pad and its spray went."""
    wet = ctx.memory["wet_map"].wet
    if not planner.crosses(route, wet):
        return route
    other = planner.route(route[0], route[-1], wet)
    ctx.note("the planned way is wet", another_way=bool(other))
    return other or route


def _turn_go_turn(base, goal):
    """Waypoints from one base pose to another as turn, straight, turn (forwards or backwards,
    whichever turns less)."""
    d = np.subtract(goal[:2], base[:2])
    if np.hypot(*d) < 0.01:
        return [tuple(goal)]
    h = np.arctan2(d[1], d[0])
    cost = [abs(_wrap(k - base[2])) + abs(_wrap(goal[2] - k)) for k in (h, h + np.pi)]
    h = _wrap(h + np.pi * int(np.argmin(cost)))
    return [(base[0], base[1], h), (goal[0], goal[1], h), tuple(goal)]


_TALL = {}


def tall_walls(m, height=2.5):
    """A copy of the model with its room walls `height` high. The simulated ones end at 1 m so that one can look
    in, but a real wall is in the way of an arm above that too."""
    import copy

    if id(m) not in _TALL:
        t = copy.copy(m)
        for k in range(m.ngeom):
            b = m.geom_bodyid[k]
            if m.body(b).name.startswith("wall_"):
                low = m.body_pos[b][2] + m.geom_pos[k][2] - m.geom_size[k][2]
                t.geom_size[k][2] = t.geom_aabb[k][5] = (height - low) / 2
                t.geom_pos[k][2] = (height + low) / 2 - m.body_pos[b][2]
                t.geom_rbound[k] = np.linalg.norm(t.geom_size[k])
                t.geom_sameframe[k] = 0  # it is no longer at the middle of its body
        _TALL.clear()
        _TALL[id(m)] = t
    return _TALL[id(m)]


# The free arm across the front of the base: within 40 cm ahead and 28 cm to either side, where the elbow sticks out 49 cm otherwise.
FOLDED = (-1.48, -0.30, 2.0, 0.0, 0.0)


class _Button:
    """Pressing a button on the held tool with a fingertip of the other hand."""

    # (how steeply the finger comes in: 90 = straight down, more = back towards the robot;
    #  its turn from the line between this arm's shoulder and the button; roll)
    ANGLES = [(e, a, k) for e in (140, 120, 100, 80) for a in (0, 15, -15, 40, -40, 75, -75) for k in (0, 1)]
    # or as a slant from square onto the button, and which way it slants
    ANGLES += [(tilt, turn, k, "slant") for tilt in (25, 45, 65) for turn in (270, 225, 180, 315) for k in (0, 1)]

    def __init__(self, ctx, hand, item):
        import planning  # robot/aharobot (OMPL); the arm has to find its way round the other one

        self.ctx, self.r, self.hand, self.item = ctx, ctx.robot, hand, item
        f = ctx.tools.feature(item, "spray_button")
        self.pos, self.push, self.travel = np.array(f["pos"], float), np.array(f["press"], float), f["travel_m"]
        self.planner = planning.ArmPlanner(self.r.ctrl, timeout=0.5)
        self.side = {"left": "l", "right": "r"}[hand]
        self.known = {}  # angle of the pole -> the approach that worked there
        self.failed = 0
        self.button_body = "wetjet_button"
        self.last = None
        self.home = None
        self._line = []  # joint values from in front of the button onto it
        self.way = None  # the way to the button, while it is on it

    def _poses(self, choice, back):
        p, R = self.ctx.world.pose(self.item)
        push = R @ self.push
        sh = self.r.d.xpos[self.r.m.body(f"link_{self.side}2").id]
        to = p + R @ self.pos - sh
        e, y = np.radians(choice[0]), np.arctan2(to[1], to[0]) + np.radians(choice[1])
        ap = np.array([np.cos(y) * np.cos(e), np.sin(y) * np.cos(e), -np.sin(e)])
        la = np.array([np.sin(y), -np.cos(y), 0.0])
        if len(choice) > 3:
            along, (tilt, turn) = R[:, 2], np.radians(choice[:2])
            ap = np.cos(tilt) * push + np.sin(tilt) * (np.cos(turn) * along + np.sin(turn) * np.cross(push, along))
            la = np.cross(ap, along) / np.linalg.norm(np.cross(ap, along))
        if choice[2]:
            la = np.cross(ap, la)
        return p + R @ self.pos - push * back, tcp_frame(ap, la)

    def press(self, seconds, key):
        """Returns (pressed for how long, note)."""
        self.why = {}
        r, c = self.r, self.r.ctrl
        r.close_gripper(self.hand, squeeze=False)
        if self.home is None:
            self.home = np.array([r.d.ctrl[a] for a in c.aids[self.side]])
        look_at(self.ctx, self.item)
        # what worked before comes first, at this angle and then at others
        order = list(dict.fromkeys(([self.known[key]] if key in self.known else []) + list(self.known.values()) + self.ANGLES))
        blocked = pushed = 0
        for choice in order:
            if blocked >= 8 or pushed >= 4:  # plenty of ways to stand in front of the button, none to get there
                break
            line = [self._poses(choice, b) for b in (0.05, 0.03, 0.015, 0.0, -0.01)]
            goal, self.why[choice] = self._joints(line)
            if goal is None:
                continue
            path = self.planner.plan(self.side, goal)
            trouble = "no path" if path is None else "the hand would brush its own arm on the way" if self._tight(path) else \
                "the arm would come too close to a wall or furniture" if self._near_things([*path, *self._line]) else None
            if trouble:
                self.why[choice] = trouble
                blocked += 1
                continue
            self.known[key] = choice
            self.way = path
            self._play(path)
            with control.section("letting go of the spray button"):
                got = self._push(choice, seconds)
            self._play(path[::-1])  # back the way it came: the mop has not moved, so it is still clear
            self.way = None
            if got > 0:
                return got, choice
            self.why[choice] = "pushed, but the button did not go down"
            pushed += 1  # the button is not where it seems: more ways in won't help
        self.failed += 1
        why = [str(v).split(":")[0] for v in self.why.values()]
        self.ctx.note("could not press the button", angle=key, tried={v: why.count(v) for v in set(why)})
        return 0.0, None

    def _joints(self, line, tries=8):
        """Joint values for the first pose of `line` (in front of the button) from which the
        others can be reached too, all with room round the robot, or (None, why). Tries several starting shapes: from the folded arm alone the solver
        often ends in a shape that cannot get there."""
        import grasping as g
        import mujoco

        r, m, c, side = self.r, self.r.m, self.r.ctrl, self.side
        d2 = mujoco.MjData(m)
        lo, hi = m.jnt_range[c.jids[side]].T
        rng = np.random.default_rng(1)
        seeds = ([self.last] if self.last is not None else []) + [self.home] + [np.r_[self.home[0], rng.uniform(lo[1:], hi[1:])] for _ in range(tries)]
        skip = (self.button_body,)
        why = "out of reach"
        for q in seeds:
            shapes = []
            for i, (p, R) in enumerate(line):
                q, e = c._ik_once(side, p, False, 80, ("cmd", q), R)
                if e > 0.006:
                    break
                d2.qpos[:] = r.d.qpos
                d2.qpos[c.qadr[side]] = q
                mujoco.mj_forward(m, d2)
                hits = g.robot_collisions(m, d2, skip, touch_ok=g.FINGERS[side], self_collide=True)
                # the hand that holds the tool may seem to cut into it by a few mm, as far as the robot can see
                other = "r" if side == "l" else "l"
                hits = [h for h in hits if not (str(h[0]).startswith(f"link_{other}") and h[1] == self.ctx.world.body(self.item))]
                if hits or self._room(d2, 0.015) < 0.015:
                    why = f"in the way: {hits[:1]}"
                    break
                shapes.append(q)
            else:
                first = shapes[0]
                self.last, self._line = first, shapes
                return first, None
        return None, why

    def _room(self, d2, gap):
        """Room round the robot, the pressing hand's fingers against its own forearm included."""
        room = self.r.self_room(d2)[0]
        return min(room, self.r._finger_room(d2, self.side, gap)[0]) if room >= gap else room

    def _tight(self, path, gap=0.005):
        import mujoco

        r, c = self.r, self.r.ctrl
        d2 = mujoco.MjData(r.m)
        for a, b in zip(path, path[1:]):
            for u in np.linspace(0, 1, max(2, int(np.abs(np.subtract(b, a)).max() / 0.1) + 1)):
                d2.qpos[:] = r.d.qpos
                d2.qpos[c.qadr[self.side]] = np.asarray(a) + u * np.subtract(b, a)
                mujoco.mj_forward(r.m, d2)
                if r._finger_room(d2, self.side, gap)[0] < gap:
                    return True
        return False

    def _clearance(self, gap=0.02):
        """fn(joint values) -> distance (up to gap) from the pressing arm to walls and furniture."""
        import grasping as g
        import mujoco

        r, m, adr = self.r, tall_walls(self.r.m), self.r.ctrl.qadr[self.side]
        solid = (m.geom_contype | m.geom_conaffinity) > 0
        own = list(g.robot_bodies(m))
        mine = [b for b in own if m.body(b).name.startswith(f"link_{self.side}")]
        loose = own + list(g.subtree(m, self.ctx.world.body(self.item)))
        arm = np.flatnonzero(solid & np.isin(m.geom_bodyid, mine))
        rest = np.flatnonzero(solid & ~np.isin(m.geom_bodyid, loose) & (m.geom_type != mujoco.mjtGeom.mjGEOM_PLANE))
        d2 = mujoco.MjData(m)

        def room(q):
            d2.qpos[:] = r.d.qpos
            d2.qpos[adr] = q
            mujoco.mj_kinematics(m, d2)
            least = gap
            for k in arm:
                loc = np.einsum("nji,nj->ni", d2.geom_xmat[rest].reshape(-1, 3, 3), d2.geom_xpos[k] - d2.geom_xpos[rest])
                box = np.linalg.norm(np.maximum(np.abs(loc - m.geom_aabb[rest, :3]) - m.geom_aabb[rest, 3:], 0), axis=1)
                for j in rest[box < m.geom_rbound[k] + gap]:
                    least = min(least, mujoco.mj_geomDistance(m, d2, int(k), int(j), gap, None))
            return least

        return room

    def _near_things(self, path, gap=0.02):
        """Whether the pressing arm comes closer than `gap` to a wall or furniture along these joint values (or closer
        than it is now, where the base stands that near). The planner only rules out touching, and the robot's own place is 1 cm off."""
        room = self._clearance(gap)
        need = min(gap, room(self.r.d.qpos[self.r.ctrl.qadr[self.side]])) - 1e-4
        for a, b in zip(path, path[1:]):
            for u in np.linspace(0, 1, max(2, int(np.abs(np.subtract(b, a)).max() / 0.15) + 1)):
                if room(np.asarray(a) + u * np.subtract(b, a)) < need:
                    return True
        return False

    def back_off(self):
        """Ended on the way to the button or back: first back along that way, past the arm that holds the mop."""
        if self.way is not None:
            way, self.way = np.array(self.way), None
            q = np.array([self.r.d.ctrl[a] for a in self.r.ctrl.aids[self.side]])
            k = int(np.argmin(np.abs(way - q).max(axis=1)))
            self._play([q, *way[:k + 1][::-1]])

    def fold(self):
        """The free arm in over the front of the base, where it clears the sides of a doorway and a wall beside the base,
        does not hide the mop from the camera, and can go straight to the button."""
        if self.side != "l" or self.r.ctrl.pitch_arm:  # worked out for the SCARA arm on the left
            return
        now = np.array([self.r.d.ctrl[a] for a in self.r.ctrl.aids[self.side]])
        want = np.r_[now[0], FOLDED]
        path = self.planner.plan(self.side, want)
        if path is None:
            self.ctx.note("the free arm stays out at the side: no way to fold it")
            return
        self._play(path)
        self.home = want

    def _push(self, choice, seconds):
        """Forward in 1.5 mm steps until the button is down, hold, and back."""
        r = self.r
        t = 0.0
        for back in np.arange(0.035, -0.035, -0.0015):
            r.stream_hand(self.hand, self._poses(choice, back), 0.05)
            if self._room(r.d, 0.005) < 0.005:  # the arm is closing in on the robot: another way in
                break
            if self._down():
                while t < seconds:
                    r.stream_hand(self.hand, self._poses(choice, back - 0.001), 0.05)
                    t += 0.05 * self._down()
                    if not self._down():
                        back -= 0.001
                    if back < -0.05:
                        break
                break
        for b in np.linspace(back, 0.06, 6):
            r.stream_hand(self.hand, self._poses(choice, b), 0.08)
        return t

    def _down(self):
        """Whether the pump runs. Real robot: a microphone, or watching the spray."""
        w = self.ctx.world
        return bool(w.d.qpos[w.m.joint("wetjet_button").qposadr[0]] > 0.8 * self.travel)

    def _play(self, path):
        self.planner._play(self.side, self.planner.timed(path), path[0], path[-1])


def _find_item(ctx, item, tries: int = 2) -> bool:
    """Look for an item; if it isn't seen, turn to face where it should be and look again, then from other places about
    a metre away."""
    w, r, env = ctx.world, ctx.robot, ctx.memory["env"]

    def see():
        return any(w.look([item], size=(1080, 1920))[item] for _ in range(tries))

    def facing(x, y):
        p = w.pose(item)[0]
        return x, y, float(np.arctan2(p[1] - y, p[0] - x))

    x, y, a = r.base_pose()
    off = (facing(x, y)[2] - a + np.pi) % (2 * np.pi) - np.pi
    if abs(off) < 0.6 and see():
        return True
    p, room = w.pose(item)[0], env.props.get("room")
    here = np.arctan2(y - p[1], x - p[0])
    stands = [(x, y)] + [(p[0] + d * np.cos(here + t), p[1] + d * np.sin(here + t)) for d in (1.3, 1.0) for t in (0, 0.5, -0.5, 1.0, -1.0)]
    for sx, sy in stands:
        stand = facing(sx, sy)
        if room is not None and room.keep_out(*stand, margin=0.08):
            continue
        if not r.drive_to(*stand):
            ctx.note("could not turn to look", item=item, stand=[round(float(v), 2) for v in stand], why=r.last_drive)
            continue
        find_place(ctx, anyway=True)
        if see():
            return True
    return False


@skill(start="the robot stands still", success="it has seen where it stands, and each of the items",
       recovery="turn a little, or go closer, and look again", hands="none", status="candidate", tags=("look",))
def look_around(ctx, items=(), tries: int = 2):
    """Find the robot's own place by the walls and furniture, then where each of these items is. If the robot is
    told where things are (no eyes), this does nothing."""
    if not hasattr(ctx.world, "look"):
        return SkillResult(True, [])
    sure = any(find_place(ctx, anyway=True) for _ in range(tries))
    found = {i: _find_item(ctx, i, tries) for i in items}
    sure = sure or find_place(ctx, anyway=True)  # it may have turned since, and see more
    head_up(ctx)
    checks = [Check("own_place_found", sure, None, None, "robot")]
    checks += [Check(f"found_{i}", ok, None, None, "robot") for i, ok in found.items()]
    return SkillResult.from_checks(checks, "look:")


@skill(start="the robot stands where it can drive into the room, hands empty", success="every piece of furniture that matters was seen, and the map has it where it stands",
       recovery="look again from nearer; what was not found keeps its old place on the map", hands="none", status="candidate", tags=("look", "furniture"))
def look_over_room(ctx, sure_share: float = 0.75, far: float = 2.4):
    """Correct the map of the room: chairs, tables and sofas get shifted by a few centimetres. From the hall, from
    inside the doorway and from the middle of the room, the robot finds its own place by the walls (and what it has found
    already), then each piece of furniture within `far` metres that it sees well. If the robot is told where things are, this does nothing."""
    if not sees(ctx):
        return SkillResult(True, [])
    from vision.aim import turn_head
    from vision.landmarks import look as own_place

    w, r, env = ctx.world, ctx.robot, ctx.memory["env"]
    eyes, b, m, room = w.marks(), w.b, w.m, env.props["room"]
    names = [f.name for f in room.furniture]
    of = np.array([m.body(int(k)).name for k in m.geom_bodyid] + [""])
    fixed = {x.owner for x in room.walls()}
    found = ctx.memory.setdefault("furniture_seen", {})
    x, y = -room.length / 2, room.door[0]
    stops = [None] + [(x + 1.2, y, a) for a in (0.0, 0.7, -0.7)] + [(0.1, y, 0.0), (x + 1.2, y, 0.0)]
    placed = 0
    for k, stop in enumerate(stops):
        if set(names) <= set(found):
            break
        if stop:
            # blocked by furniture: the nearest free place to it, if one is close
            near = [(stop[0] + dx, stop[1] + dy, stop[2]) for dx in np.arange(-0.8, 0.81, 0.1) for dy in np.arange(-0.8, 0.81, 0.1)]
            near = [q for q in near if not room.keep_out(*q, margin=0.08)]
            if not near:
                continue
            stop = tuple(float(v) for v in min(near, key=lambda q: np.hypot(q[0] - stop[0], q[1] - stop[1])))
        if stop:
            _narrow(ctx)
        there = not stop or r.drive_to(*stop)
        _narrow(ctx, False)
        if not there:
            ctx.note("could not get to where it wanted to look", stop=[round(float(v), 2) for v in stop], why=r.last_drive)
            continue
        eyes.marks.use = np.isin(of, [*fixed, *(n for n in found if w.b.nth.get(m.body(n).id) is None)])
        takes = []
        for pan, tilt in ((0.0, 0.0), (0.9, -0.3), (-0.9, -0.3)):
            turn_head(r.ctrl, pan, tilt)
            eyes.calibrate()
            takes.append(eyes.marks.take(b.bd, eyes.camera.see(b.bd)))
        turn_head(r.ctrl, 0.0, 0.0)
        fix = own_place(b, eyes.marks, takes)
        if not (fix and fix.sure):
            continue
        placed += 1
        frame = eyes.camera.see(b.bd)
        for n in names:
            if n in found or np.hypot(*(b.bd.body(n).xpos[:2] - b.at[:2])) > far:
                continue
            loose = b.nth.get(m.body(n).id) is not None  # a chair gets turned more than a sofa
            f = eyes.marks.find_thing(b.bd, frame, n, (0.03, 0.03, np.radians(6)) if loose else (0.02, 0.02, np.radians(2)), step=np.radians(3))
            if not (f and f.sure and f.share > sure_share and f.second > 1.2):
                continue
            if not loose:
                b.believe(n, f.x, f.y, f.turn)
            else:
                p, R = w.pose(n)
                c, s = np.cos(f.turn), np.sin(f.turn)
                w.place(n, p + [f.x, f.y, 0], np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R)
                w.seen[n] = float(r.d.time)
            R = b.bd.body(n).xmat.reshape(3, 3)
            room.move(n, b.bd.body(n).xpos[:2], np.arctan2(R[1, 0], R[0, 0]))
            found[n] = [round(1e3 * f.x), round(1e3 * f.y), round(float(np.degrees(f.turn)), 1)]
    eyes.marks.use = np.isin(of, [*fixed, *(n for n in found if b.nth.get(m.body(n).id) is None)])
    ctx.note("looked over the room", shifted_mm_mm_deg=found, not_found=[n for n in names if n not in found])
    return SkillResult.from_checks([Check("own_place_found", placed > 0, placed, None, "robot"),
                                    Check("most_furniture_found", len(found) >= 0.6 * len(names), found, None, "robot")], "look:")


MOST_LEAN = np.radians(46)  # of the handle at the end of a stroke
SOFT_ROOM = 0.03  # m the pad and the spray stay away from what may be carpet, on top of what the finder and the planner allow


def _keep_dry(ctx, room):
    """_carpet, and the zones that the person drew to keep dry, if the phone app knows of any."""
    soft, drawn = _carpet(ctx, room), ctx.memory.get("keep_dry")
    if soft is None or drawn is None:
        return soft or drawn
    return lambda p: soft(p) | drawn(np.asarray(p))


def _carpet(ctx, room):
    """For FloorPlanner(soft=): which floor is carpet, or may be. By eye: everything that look_over_floor did not find to be hard.
    Told by the simulator: where the rugs are. None if there are none."""
    kinds = ctx.memory.get("floor_kind")
    if kinds is None:
        return (lambda p: room.soft(p, 0.06)) if room.coverings else None
    import cv2

    edge = ~room.free_cells(kinds.cells(), 0.20, legs=True)
    may_be = ~kinds.hard(edge, floor=room.free_cells(kinds.cells(), 0.0, legs=True)).reshape(kinds.shape)
    k = 2 * int(np.ceil(SOFT_ROOM / kinds.size)) + 1
    may_be = cv2.dilate(may_be.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    return lambda p: may_be[tuple(np.clip(((np.asarray(p) - kinds.xy0) / kinds.size).astype(int), 0, np.array(kinds.shape) - 1).T)]


@skill(start="the robot stands where it can drive into the room, hands empty, floor dry", success="nearly all of the floor was seen well enough to tell carpet from hard floor",
       recovery="look again from nearer; what was not seen counts as carpet and stays dry", hands="none", status="candidate", tags=("look", "floor", "rug"))
def look_over_floor(ctx, enough: float = 0.93, max_stops: int = 14, main_floor: str | None = None):
    """Find out which floor is hard and which is carpet, a rug or a mat, before anything wet goes on it: the robot drives about until it
    has seen `enough` of the floor from within 1.7 m. What it isn't sure of or didn't see counts as carpet, so
    seeing little costs floor mopped, not a wet rug: it only fails if it saw less than half. main_floor: "hard" if the map says that most of
    this room has a hard floor; otherwise a floor that looks like cloth stays dry altogether. If the robot is told where things are, this does nothing."""
    if not sees(ctx):
        return SkillResult(True, [])
    from vision.aim import turn_head
    from vision.floor_kind import FloorKind, bare_floor

    w, r, env = ctx.world, ctx.robot, ctx.memory["env"]
    room = env.props["room"]
    planner = coverage.FloorPlanner(room, coverage.Mop(shoulder=_shoulder(r, "right"), elbow=_elbow(r, "right")), hall=env.props["hall"], strokes=False)
    kinds = ctx.memory["floor_kind"] = FloorKind((planner.x0, planner.y0), (planner.nx, planner.ny), planner.size, main=main_floor)
    want, tried = planner.want.copy(), np.zeros(len(planner.cells), int)
    poses, pts = planner.poses[planner.reachable(r.base_pose())], planner.cells[want]
    poses = poses[poses[:, 0] > -room.length / 2][::3]
    views, why = {}, None

    def view(pose):  # which of pts show from there; worked out when first needed
        key = tuple(np.round(pose[:2], 3))
        if key not in views:
            views[key] = _in_sight(pose, pts, room.boxes())
        return views[key] & _ahead(pose, pts)

    x0 = -room.length / 2
    for stops in range(max_stops + 1):
        for pan in (0.0, 0.9, -0.9):
            turn_head(r.ctrl, pan, 0.0)
            w.calibrate()
            frame = w.see("head_cam", (1080, 1920))
            kinds.look(frame, bare_floor(w, frame, room.coverings), ask=lambda p: (p[:, 0] > x0 - 0.9) & (p[:, 0] < -x0) & (np.abs(p[:, 1]) < room.width / 2))
        turn_head(r.ctrl, 0.0, 0.0)
        here = r.base_pose()
        seen = kinds.seen()
        share = float((seen & want).sum() / want.sum())
        tried[np.flatnonzero(want)[view(here)]] += 1
        left = (want & ~seen & (tried < 2))[want]
        if share >= enough or stops == max_stops:
            break
        worth = np.array([(view(p) & left).sum() for p in poses]) - 20 * np.hypot(*(poses[:, :2] - here[:2]).T)
        way = None
        for k in np.argsort(-worth)[:5]:
            if (view(poses[k]) & left).sum() >= 20:
                way = way or planner.route(here, poses[k])
        if not way:
            break
        _narrow(ctx)
        why = _drive(ctx, way[1:])
        _narrow(ctx, False)
        if why:
            ctx.note("could not get to where it wanted to look", why=why)
            break
    hard = kinds.hard() & want
    ctx.note("looked over the floor", stops=stops + 1, seen=round(share, 3), hard=round(float(hard.sum() / want.sum()), 3))
    way = planner.route(r.base_pose(), env.props["exit_pose"])
    _narrow(ctx)
    why = _drive(ctx, way[1:]) if way else "no way back"
    _narrow(ctx, False)
    return SkillResult.from_checks([Check("floor_seen", share >= 0.5, round(share, 3), 0.5, "robot"), Check("back_at_the_door", not why, why, None, "robot")], "look:")


def _ahead(base, pts, side=np.radians(95)):
    """Which floor points are in front of a base pose or to its sides, where the head can turn to."""
    d = pts - base[:2]
    return np.abs((np.arctan2(d[:, 1], d[:, 0]) - base[2] + np.pi) % (2 * np.pi) - np.pi) < side


def _in_sight(base, pts, boxes, near=0.35, far=1.7, eye=1.75):
    """Which floor points the head camera could see from above base[:2], past the boxes, if it looked all round."""
    d = pts - base[:2]
    dist = np.hypot(*d.T)
    ok = (dist > near) & (dist < far)
    i = np.flatnonzero(ok)
    for b in boxes:
        c, s = np.cos(b.yaw), np.sin(b.yaw)
        R = np.array([[c, -s], [s, c]])
        o = np.r_[(np.asarray(base[:2]) - b.center[:2]) @ R, eye - b.center[2]]
        v = np.c_[d[i] @ R, np.full(len(i), -eye)]
        with np.errstate(divide="ignore", invalid="ignore"):
            t0, t1 = (-b.half - o) / v, (b.half - o) / v
        enter, leave = np.minimum(t0, t1).max(1), np.maximum(t0, t1).min(1)
        ok[i[(enter < leave) & (leave > 0) & (enter < 0.98)]] = False
    return ok


@skill(start="the hand holds the mop, hanging clear of the floor, and the robot stands near the way out",
       success="the pad went over the planned floor and the base stands at the way out; no wheel rolled over wet floor",
       recovery="if a spot is out of reach it is skipped and listed; move chairs away for more floor, or run another round "
                "once it is dry", hands="two", status="candidate", tags=("floor", "mop", "clean"))
def mop_floor(ctx, item: str = "swiffer_wetjet", hand: str = "right", rounds: int = 2, dry_minutes: float = 10.0,
              spray_seconds: float = 0.5, max_spots: int = 80, catch_up: bool = True):
    """Mop a room with a spray mop held in one hand, pressing its button with the other. The
    robot starts at the far end and works back to the way out: at each spot it stands still,
    sprays, and pushes the mop out and back in a fan of strokes, so its wheels never cross wet
    floor. With rounds > 1 it leaves, waits dry_minutes, and does what it had to leave, and any gaps. catch_up: one
    more such round for the gaps alone, if by its own record it got less than 95% of what it planned."""
    r = ctx.robot
    if ctx.memory.get("held", {}).get(hand) != item:
        return SkillResult(False, [Check("start_tool_in_hand", False, source="robot")], "start:no_tool")
    env = ctx.memory["env"]
    room, exit_pose = env.props["room"], env.props["exit_pose"]
    mop = coverage.Mop(shoulder=_shoulder(r, hand))
    mop.elbow = _elbow(r, hand)
    pole, button = _Pole(ctx, hand, mop, item), _Button(ctx, OTHER[hand], item)
    planner = coverage.FloorPlanner(room, mop, hall=env.props["hall"], soft=_keep_dry(ctx, room))
    if not planner.want.any() or not len(planner.st_node):
        return SkillResult(False, [Check("hard_floor_found", False, round(float(planner.soft.mean()), 2), None, "robot", "share of the floor that is, or may be, carpet")], "mop:no_hard_floor")
    other = OTHER[hand]
    if other in getattr(r, "parked", ()):  # folded in front, it takes less room than out at the side
        r.move_joint_targets({other: r._home(other, 1.0)}, 1.5)
        r.parked.discard(other)
    button.fold()
    room_left, why = pole.take_shape(button.planner)
    ctx.note("arm shape for mopping", self_room_mm=round(room_left * 1000), trouble=why)
    if room_left < 0 or why:
        return SkillResult(False, [Check("arm_can_do_the_strokes", False, round(room_left, 3), 0, "robot", why or "")], "mop:arm_shape")
    head_up(ctx)
    find_place(ctx)
    look_at(ctx, item)  # it has turned in the fingers on the way out of its holder
    plans, skipped, left_out, worst, sprays, dropped = [], [], [], 0.0, 0, None
    safe = ctx.memory.setdefault("make_safe", {})

    def out_to_the_hall():
        """If the chore is ended in the middle: the wet mop comes off the floor, and the robot drives out on dry floor, if there is a way. Then it can hang it up."""
        safe.pop("mop", None)
        if not pole.holds():
            return
        button.back_off()
        button.fold()
        pole.at, pole.shift = pole._measure(), np.zeros(2)
        if ctx.world.pose(item)[0][2] < mop.joint_h + 0.02:
            pole.lift_off()
        pole.carry()
        way = planner.route(r.base_pose(), exit_pose, ctx.memory["wet_map"].wet) or planner.route(r.base_pose(), exit_pose)
        ctx.note("ended early, goes out to the hall", trouble=_drive(ctx, way[1:]) if way else "no way out found")

    safe["mop"] = out_to_the_hall
    done = np.zeros(len(planner.cells), bool)  # what needs no more mopping
    aimed = done.copy()
    k = 0
    while k < rounds:
        # plans are made from the room map before anything moves
        plan = coverage.plan_rounds(planner, r.base_pose(), exit_pose, rounds=1, done=done, min_new=40 if k == 0 else 20, max_spots=max_spots)
        if not plan:
            break
        plan = plan[0]
        plans.append(plan)
        ctx.memory["mop_plans"] = plans
        aimed = aimed | plan.done
        ctx.note("mop plan", round=k + 1, **plan.summary())
        why = _drive(ctx, _turn_go_turn(r.base_pose(), plan.spots[0].route[0]))
        for i, spot in enumerate(plan.spots):
            why = why or _drive(ctx, _dry_route(ctx, planner, spot.route)[1:])
            if why:
                break
            spot, back = _dry_spot(ctx, planner, spot)
            if spot is None:
                left_out.append({"round": k + 1, "spot": i + 1})  # the share mopped tells whether that matters
                ctx.note("left out a spot: the floor to step in on is wet", spot=f"{i + 1}/{len(plan.spots)}")
                continue
            n, bad = _work_spot(ctx, pole, button, spot, spray_seconds, planner)
            sprays += n
            worst = max(worst, pole.error())
            ctx.note("spot done", spot=f"{i + 1}/{len(plan.spots)}", sprays=n, trouble=bad, held_at=round(pole.held_at(), 3),
                     wheels_on_wet=len(ctx.memory["floor"].rolled), self_contact=[(*v["links"], v["peak_n"]) for v in r.self_contact.values()],
                     touched=[(v["link"], v["touched"], v["peak_n"]) for v in r.other_contact.values() if "wetjet" not in v["touched"]],
                     last_wet=(ctx.memory["floor"].rolled or [None])[-1])
            if bad:
                skipped.append({"round": k + 1, "spot": i + 1, "why": bad})
            if not pole.holds():
                dropped = f"round {k + 1}, spot {i + 1}"
                break
        if why or dropped:
            break
        why = _drive(ctx, _dry_route(ctx, planner, plan.exit_route)[1:])
        if why:
            break
        mine = ctx.memory["wet_map"].mopped  # by the robot's own record of where its pad went
        aim = aimed & planner.want
        got = float((mine & aim).sum() / max(aim.sum(), 1))
        done = mine.copy()
        if catch_up and k + 1 == rounds and got < 0.95:
            rounds, catch_up = rounds + 1, False
            done = mine | ~aim  # only the gaps
            ctx.note("goes back for the gaps once the floor is dry", mopped_share=round(got, 3))
        k += 1
        if k < rounds:
            for fl in {id(f): f for f in (ctx.memory["floor"], ctx.memory["wet_map"])}.values():
                fl.dry(dry_minutes)
            ctx.note("waited for the floor to dry", minutes=dry_minutes)
    if (why or dropped) and pole.holds():  # out to the hall on a planned way, so that the mop can be hung up
        pole.carry()
        way = planner.route(r.base_pose(), exit_pose, ctx.memory["wet_map"].wet) or planner.route(r.base_pose(), exit_pose)
        out = _drive(ctx, way[1:]) if way else "no way out found"
        ctx.note("stopped early, goes out to the hall", because=why or dropped, trouble=out)
    safe.pop("mop", None)
    fl = ctx.memory["floor"]
    planned = np.any([p.done for p in plans], axis=0) & planner.want
    share = float((fl.mopped & planned).sum() / max(planned.sum(), 1))
    checks = [Check("drove_all_routes", why is None, why, None, "robot"),
              Check("mop_kept_in_hand", dropped is None, dropped, None, "robot"),
              Check("spots_worked", not skipped, {"spots": sum(len(p.spots) for p in plans), "trouble": skipped, "left out, floor wet": left_out}, None, "robot"),
              Check("sprays_fired", button.failed <= 0.1 * max(sprays + button.failed, 1), {"fired": sprays, "missed": button.failed}, "at most 1 in 10 missed", "sim_state",
                    real_robot="listen for the pump"),
              Check("planned_floor_mopped", share >= 0.9, round(share, 3), 0.9, "sim_state", real_robot="wet sheen in the head camera")]
    checks.append(Check(f"{hand}_holds_{item}", pole.holds(), source="robot", detail="a finger on it and the gripper stopped short of closed"))
    return SkillResult.from_checks(checks, "mop:", {"plans": [p.summary() for p in plans], "worst_hand_error_mm": round(worst * 1000)})


def _hold_spot(ctx, spot, most=0.015):
    """Pushing the mop pushes the base back, 1 cm a stroke: drive back up to the spot before it
    adds up. Real robot: wheel encoders."""
    r = ctx.robot
    x, y, yaw = r.base_pose()
    c, s = np.cos(yaw), np.sin(yaw)
    along = c * (spot[0] - x) + s * (spot[1] - y)
    if abs(along) > most or abs(_wrap(spot[2] - yaw)) > 0.03:
        r._drive_leg(x + along * c, y + along * s, spot[2], speed=0.06, accel=0.2, yaw_accel=0.2, timeout=2.5)


def _dry_spot(ctx, planner, spot):
    """(the spot, how far back), moved straight back until the wheels stay on dry floor while stepping in, or (None, None).
    Water lands beyond the plan by some centimetres. Real robot: it knows where its pad and its spray went."""
    import dataclasses

    wet, (x, y, yaw) = ctx.memory["wet_map"].wet, spot.base
    at = lambda f: (x + f * np.cos(yaw), y + f * np.sin(yaw), yaw)  # noqa: E731
    for back in (0.0, 0.04, 0.08, 0.12, 0.16):
        if planner.crosses([at(-back), at(planner.mop.step_in - back)], wet) or (back and planner._base_blocked(at(-back), planner.margin)):
            continue
        if back:
            ctx.note("steps in from further back: the floor there got wet", by_m=back)
        return (dataclasses.replace(spot, base=at(-back)) if back else spot), back
    return None, None


def _work_spot(ctx, pole, button, spot, spray_seconds, planner):
    """Spray where the plan has it, and mop, from where the base stands. Returns (sprays fired, trouble)."""
    m = pole.mop
    todo = sorted(spot.strokes, key=lambda q: -q.angle)
    first = min((q for q in todo if q.down), key=lambda q: abs(q.angle - 0.1))  # where the head can be set down
    why = pole.set_down(first.angle, spot.base)
    fired, trouble, off = 0, why, 0.0
    if spray_seconds > 0:
        for a in planner.sprays(spot.base, spot.strokes):
            pole.swing(a)
            got, _ = button.press(spray_seconds, round(a, 2))
            if not got:  # the other hand can't get there: a little further round to its side
                near = a + 0.2 if a < 0.3 else 0.6 * a
                if planner.may_spray(spot.base, near):  # there may be a rug there
                    pole.swing(near)
                    got, _ = button.press(spray_seconds, round(near, 2))
                button.failed -= 1  # one spray, tried twice
            fired += got > 0
    pole.swing(todo[0].angle)
    for q in todo:
        _hold_spot(ctx, spot.base)
        pole.swing(q.angle)
        if not pole.stroke(q.far):
            ctx.note("the mop got caught, stroke cut short", angle=round(q.angle, 2))
        off = max(off, pole.error())
    _hold_spot(ctx, spot.base)
    for head, a in ((0.84, todo[0].angle), (0.77, todo[-1].angle)):  # sweep the near part sideways
        pole.pull_in(head)
        pole.swing(a)
    if off > 0.06:
        trouble = trouble or f"hand {off * 100:.0f} cm off"
    pole.lift_off()
    pole.carry()
    return fired, trouble


@skill(start="the robot stands off the wet floor", success="the floor has had time to dry", hands="none",
       recovery="wait longer; open a window", status="candidate", tags=("floor", "wait"))
def let_floor_dry(ctx, minutes: float = 10.0):
    """Stay off the floor until it is dry, for a job that goes back in after mopping. In
    simulation the minutes are skipped."""
    fl = ctx.memory["floor"]
    for f in {id(f): f for f in (fl, ctx.memory["wet_map"])}.values():
        f.dry(minutes)
    ctx.note("waited for the floor to dry", minutes=minutes)
    return SkillResult.from_checks([Check("floor_dry", not fl.wet.any(), None, None, "sim_state", real_robot="wait, and look for the wet sheen")], "dry:")


def _see_it_hang(ctx, item, home, loc):
    """How far the tool's foot is from its place (m) and how far its handle leans (deg). By eye it looks up to three times. It
    swings into the holder once it is let go of, further than the finder looks from where it last was in the hand, so after
    a first look that says it does not hang, it looks for it where it should hang, which only counts if it is seen there."""
    for k in range(3 if sees(ctx) else 1):
        p, R = ctx.world.pose(item)
        if k and "rests_at" in loc:
            z = np.array(loc["rests_at"]) - [home[0], home[1], p[2]]
            z /= np.linalg.norm(z)
            x = R[:, 0] - (R[:, 0] @ z) * z
            x /= np.linalg.norm(x)
            ctx.world.place(item, np.array([home[0], home[1], p[2]]), np.column_stack([x, np.cross(z, x), z]))
        seen = ctx.world.look([item], size=(1080, 1920))[item] if sees(ctx) else True
        if k and not seen:
            ctx.world.place(item, p, R)
        p, R = ctx.world.pose(item)
        off, up = float(np.linalg.norm(p[:2] - home[:2])), float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        if seen and off < 0.05 and up < 12:
            break
        find_place(ctx, anyway=True)
    return off, up, seen


@skill(start="the hand holds the tool, hanging clear of the floor; the way to its holder is dry",
       success="the tool stands on its own foot, leaning in its holder, and the hand is empty",
       recovery="pick it up again and retry; check that the holder is where the tool list says", hands="one",
       status="candidate", tags=("tool", "place"))
def hang_up_tool(ctx, item: str = "swiffer_wetjet", hand: str = "right", run_in: float = 0.40, rho: float = 0.45):
    """Put a long-handled tool back in an open holder on the wall: come in square to the wall
    with the tool hanging, lower its foot to the floor, tip the handle into the holder, let go
    and back away."""
    r = ctx.robot
    loc = ctx.tools.get(item)["location"]
    home, yaw, lean = np.array(loc["pos"], float), np.radians(loc["yaw_deg"]), np.radians(loc.get("lean_deg", 0.0))
    mop = coverage.Mop(shoulder=_shoulder(r, hand))
    pole = _Pole(ctx, hand, mop, item)
    pole.dz = ctx.memory.get("mop_state", {}).get("hand_up", 0.0)  # the hand has slid up the handle: carry it as high as it was, or the wet pad drags
    c, s = np.cos(yaw), np.sin(yaw)

    def base_for(back):  # the base pose that puts a hand `rho` out over the tool's foot, `back` metres short of it
        lx, ly = mop.shoulder[0] + rho + back, mop.shoulder[1]
        return home[0] - c * lx + s * ly, home[1] - s * lx - c * ly, yaw

    far = float(np.hypot(*np.subtract(base_for(run_in)[:2], r.base_pose()[:2])))
    if far > 1.6:  # it goes there in a straight line, which is only sure to be free from the hall
        return SkillResult(False, [Check("near_the_holder", False, round(far, 2), 1.6, "robot")], "start:too_far_from_holder")
    pole.carry()
    why = _drive(ctx, _turn_go_turn(r.base_pose(), base_for(run_in)))
    pole.go(0.0, rho, pole.z(0, RAISE), 0.0, speed=0.2)
    why = why or _drive(ctx, [base_for(0.0)])
    if why:
        return SkillResult(False, [Check("base_arrived", False, why, None, "robot")], "base_not_arrived")
    # the handle has slipped and turned a little in the fingers while mopping: look where the
    # foot really is, and bring it over its place (real robot: head camera)
    for _ in range(4):
        r.wait(0.4)
        look_at(ctx, item)
        foot = ctx.world.pose(item)[0][:2]
        pole.shift = pole.shift + 0.6 * (home[:2] - foot)  # it swings a little, so not all at once
        pole.go(0.0, rho, pole.at[2] + 1e-4, 0.0, least=0.6)
    r.wait(0.3)
    if sees(ctx):
        pole.touch_floor()  # by eye, how far up the handle the hand is can be 2 cm wrong: feel it
    p, R = ctx.world.pose(item)
    held_at = float((r.tcp_pose(hand)[0] - p) @ R[:, 2])  # along the handle
    pole.dz = pole.dz if sees(ctx) else held_at - mop.length
    pole.go(0.0, rho, pole.z(0, 0.0) - 0.010, 0.0, speed=0.06)  # weight on the foot, so that it stays
    # tip it: the grip goes towards the wall, the foot stays
    r.wait(0.2)
    look_at(ctx, item)
    p, R = ctx.world.pose(item)
    now = r.tcp_pose(hand)[0]
    goal = p[:2] + np.array([c, s]) * held_at * np.sin(lean + 0.01)
    if sees(ctx) and "rests_at" in loc:
        # aim the handle at the holder itself, on the line from the foot to where it leans: a few cm too far and the
        # holder's back levers the foot away
        up = np.array(loc["rests_at"]) - [p[0], p[1], mop.joint_h]
        axis = p + R[:, 2] * held_at  # the handle beside the hand; it can lie against the palm
        goal = p[:2] + up[:2] / np.linalg.norm(up) * held_at + (now - axis)[:2]
    pole.shift = pole.shift + (goal - now[:2]) @ np.array([-s, c]) * np.array([-s, c])
    tip = rho + float((goal - now[:2]) @ np.array([c, s]))
    ctx.note("tipping it into the holder", foot=[round(float(v), 3) for v in p], held_at=round(held_at, 3), lean=round(lean, 3), hand=[round(float(v), 3) for v in now], tip=round(tip, 3))
    pole.go(0.0, tip, pole.z(lean) - 0.010, 0.0, speed=0.06)
    r.wait(0.3)
    look_at(ctx, item)  # the foot has stayed while the hand moved
    w = r.gripper_opening(hand)
    r.set_gripper(hand, min(r.max_opening, w + 0.05), 0.8)
    pole.go(0.0, tip - 0.16, pole.z(lean) - 0.003, 0.0, speed=0.12)
    ctx.memory.get("held", {}).pop(hand, None)
    ctx.memory.get("tool_in_hand", {}).pop(hand, None)
    pole.on_floor(False)
    why = _drive(ctx, [base_for(run_in)])
    r.wait(0.5)
    off, up, seen = _see_it_hang(ctx, item, home, loc)
    p = ctx.world.pose(item)[0]
    head_up(ctx)
    ctx.tools.mark_seen(item, p, place="home")
    return SkillResult.from_checks([
        Check("stands_in_holder", bool(seen) and off < 0.05 and up < 12, {"off_m": round(off, 3), "lean_deg": round(up, 1), "seen": bool(seen)}, "5 cm, 12 deg", "sim_state",
              real_robot="head camera"),
        Check("hand_empty", not any(r.touching(hand, "wetjet")), None, None, "robot"),
        Check("backed_away", why is None, why, None, "robot")], "hang_up:")
