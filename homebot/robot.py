"""The robot interface skills are written against, and its simulated AhaRobot version.

Skills only see `Robot`: named hands ("left", "right"), TCP poses in the world frame
(position + 3x3 rotation whose columns are the TCP x, y, z axes; z = approach, y = finger
opening), a mobile base, and per-hand grippers. Nothing in a skill names a joint, a
servo or a MuJoCo id, so the same skill can run on a different arm (the hardware is
not chosen yet) once that arm has a `Robot` implementation.

`AhaRobotSim` wraps robot/aharobot/grasping.py (owned by the dishwasher thread; this
module only calls it).
"""

from __future__ import annotations

import contextlib
import copy
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "robot" / "aharobot"))
import grasping as g  # noqa: E402
import hands  # noqa: E402
import variants  # noqa: E402
from . import meanwhile, narrow  # noqa: E402
from .meanwhile import toward  # noqa: E402
from aharobot_utils import Controller  # noqa: E402

SQUEEZE = 0.02  # how far past closed the gripper may be commanded (m per finger)
CLOSE_SPEED = 0.05  # m/s: how fast each finger closes (commanded; a hobby-servo gripper manages about this)
PROBE = "homebot_probe"  # name of the measuring box (see clearance_to_box)
PARK_SWING = 1.0  # rad: shoulder angle of an arm parked at its own side (AhaRobot's folded arm then clears the front)
BUMP_TWIST = 40.0  # N m at the wheels that count as much as AhaRobotSim.bump_force
CLEARANCE = 0.02  # m kept between the robot (and what it carries) and everything else while the base drives
SELF_ROOM = 0.012  # m a planned pose keeps between the robot's own parts (a pose that only just clears gets pushed into)
SELF_GUARD = 0.004  # m: move_hands refuses a commanded pose that leaves less than this between the robot's own parts
WHIP = 1.2  # rad: a joint turning more than this within 5 cm or 17 degrees of the hand's way throws off what lies loose on a tool
REFOLD = 0.8  # rad: a pitch arm's joint turning more than this in one short move means it changes how it is folded
NEARLY = (0.010, 0.02)  # m, rad: near enough to a waypoint to go on to the next one
TURN_COST = 0.3  # a radian of turning on the spot counts like this many metres of driving
Pose = tuple[np.ndarray, np.ndarray]  # (pos (3,), R (3, 3))


def tcp_frame(approach, opening) -> np.ndarray:
    return g.tcp_frame(approach, opening)


def rot_about(axis, angle) -> np.ndarray:
    return g.rot_about(axis, angle)


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class SelfContactRefused(RuntimeError):
    """move_hands stopped before commanding a pose that would press two of the robot's own
    parts together. The hands stay where the last accepted command put them."""


@dataclass
class Plan:
    base: tuple[float, float, float]
    joint_targets: dict  # hand -> list of per-pose targets (implementation specific)
    err: float
    travel: float | None = None
    route: list | None = None  # base waypoints found on the way to choosing it


class Robot:
    """What a skill may ask of a robot. Implementations: AhaRobotSim (below); a real
    robot driver would implement the same methods."""

    hands: tuple[str, ...] = ("left", "right")
    max_opening: float  # metres between the fingers when fully open
    keep_out = None  # (x, y, yaw) -> True where the base may not stand, if the robot knows
    # Pairs of the robot's own links that have pressed on each other so far: {(link, link):
    # {"parts", "links", "first_s", "last_s", "peak_n", "peak_s", "contact_s"}}. Empty if it never happened.
    self_contact: dict = {}
    last_drive: dict = {}  # what the last drive_to did, and why it stopped short if it did

    def tcp_pose(self, hand: str) -> Pose: ...
    def base_pose(self) -> tuple[float, float, float]: ...
    def plan(self, targets: dict[str, list[Pose]], near, ignore=(), carried=()) -> Plan | None: ...
    def path_to(self, x, y, yaw, carried=()) -> list | None: ...  # a clear route, or None
    def reachable_here(self, targets: dict[str, list[Pose]], tol=0.006, straight_in=False, start=None) -> dict | None: ...
    def reachable_from(self, base, targets: dict[str, list[Pose]], tol=0.006, straight_in=False) -> dict | None: ...
    def drive_to(self, x, y, yaw, carried=(), arms=()) -> bool: ...  # False = did not get there (see last_drive)
    def push_ahead(self, distance, speed=0.06, force=60.0, done=None) -> dict: ...  # into something, on purpose
    # smallest distance (m) from any part of the robot to a box in the world, and which part;
    # negative = inside it. With `base`, as if the base stood there (arms as they are now).
    def clearance_to_box(self, center, half, R, base=None) -> tuple[float, str | None]: ...
    def move_hands(self, targets: dict[str, Pose], seconds: float = 1.5) -> dict[str, float]: ...
    def set_gripper(self, hand: str, opening: float, seconds: float = 0.6) -> None: ...
    def close_gripper(self, hand: str) -> float: ...
    def touching(self, hand: str, body: str) -> tuple[bool, bool]: ...
    def retract(self, lift: float = 1.0, seconds: float = 2.5, keep=()) -> dict: ...  # keep: hands that stay as they are
    def park(self, hand: str) -> bool: ...  # idle arm out of the other arm's way; False = could not
    parked: set = set()  # hands whose arm is parked at its side right now
    aboard: tuple = ()  # bodies of things standing in a rack on the robot
    exact_roll = False  # True: a hand turned half round is not the same grip (what it holds would be upside down)
    guard = None  # an animals.CatGuard, asked for the allowed speed during every drive and arm move
    def base_gap(self, xy) -> float: ...  # level distance (m) from a point to the base's outline, 0 inside it
    def shoulder(self, hand) -> np.ndarray: ...  # where the arm turns from, in the base's own frame (level position)
    def arm_points(self, hands=("right", "left")) -> list: ...  # world positions of these hands and elbows
    def swing_to_pose(self, hand, pose, seconds=2.5, carried=(), joints=None, look_only=False) -> bool: ...  # joint by joint, tilts what it holds; False = way not clear, did not move
    def arm_shapes(self, hand, n=8) -> list: ...  # other arm shapes to start looking from (reachable_here's start)
    def raise_arm(self, hand, by, speed=0.2) -> float: ...  # straight up with the lift alone, as far as is clear; returns how far (m)
    def stream_hand(self, hand, pose, dt, max_rate=1.5) -> float: ...  # one tick of a continuous motion

    def can_unpark(self, hand: str, base=None) -> bool:
        """Whether a parked arm could fold back in without hitting anything, from where the
        base is now or from `base`. retract() leaves an arm parked when it could not."""
        return True

    def wrist_offset(self, hand: str) -> np.ndarray:
        """From the TCP to the hand's wrist, in the TCP's own axes. Zero x and y mean the wrist
        is straight behind the fingers; otherwise rolling the hand half a turn about its
        approach axis moves the wrist (and the arm behind it) to the other side."""
        return np.zeros(3)

    def self_room(self) -> tuple[float, tuple | None]:
        """Smallest distance (m) between two parts of the robot that could collide, as it is
        posed now, and which two parts."""
        return float("inf"), None

    def wait(self, seconds: float) -> None: ...
    def state(self) -> dict: ...
    def commanded_tcp(self) -> dict[str, np.ndarray]: ...  # diagnostics: where the commands put each TCP
    def arm_joints(self, hand) -> np.ndarray: ...  # where one arm's joints are commanded to be now
    def joint_state(self) -> tuple[np.ndarray, np.ndarray]: ...  # diagnostics: (measured, commanded)

    def joint_effort(self) -> dict[str, float]:
        """Diagnostics: how hard each arm motor is working right now, as a share of its
        limit (1.0 or -1.0 = at the limit), by a readable name such as "right wrist pitch".
        A motor at its limit explains a hand that stops short of where it was told to go. A
        real robot reads this from servo load or motor current. Empty if it cannot tell."""
        return {}


SIDE = {"right": "r", "left": "l"}


class AhaRobotSim(Robot):
    """AhaRobot in a MuJoCo scene that already contains it (see attach_aharobot)."""

    no_go = None  # (x, y, yaw) -> what is there, where the base may never be: stairs and the zones drawn in the phone app (app/zones.py)

    @property
    def keep_out(self):
        """(x, y, yaw) -> True if the base may not stand there, or None."""
        own, zones = self._keep_out, self.no_go
        if zones is None:
            return own
        return lambda *b: zones(*b) is not None or bool(own and own(*b))

    @keep_out.setter
    def keep_out(self, test):
        self._keep_out = test

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, on_step=None, keep_out=None):
        self.m, self.d = m, d
        self._user_step = on_step
        self.ctrl = Controller(m, d, on_step=self._on_step)
        self.folding_arms = self.ctrl.pitch_arm  # arms that fold up and over instead of swinging level
        self.max_opening = 2 * float(m.actuator("r_gripper").ctrlrange[1])  # wider on some variants
        self.last_unreachable = None  # why the last reachable_*, arm_line or arm_to call said no
        self.self_contact = {}
        self.other_contact = {}  # robot link against anything else but the floor (see _watch_other_contact)
        self.parked = set()  # hands whose arm is parked at its side (see park)
        self.keep_out = keep_out  # (x, y, yaw) -> True if the base may not stand there
        self.planned: dict[str, Pose] = {}  # last commanded TCP pose per hand (for planned vs actual)
        self.last_drive: dict = {}  # what the last drive_to did, and why it stopped if it did
        self.bump_force = None  # N: a drive stops when something pushes the base harder than this (on hardware: wheel motor current)
        self.dragging = False  # True: what the hand holds stands on the floor and stays there, so the hands don't go up for a drive
        self.navigator = None  # homebot.nav.Navigator(): routes for a base that can't move sideways, round clutter

    def _on_step(self, m, d):
        self._watch_self_contact(m, d)
        self._watch_other_contact(m, d)
        self.ctrl.guard = self.guard
        if self.guard is not None:
            self.guard.watch.update()  # it keeps looking while the robot stands still
        if self._user_step:
            self._user_step(m, d)

    def _watch_other_contact(self, m, d):
        """Every physics step: note what the robot touches that is not itself and not the
        floor, per robot link and thing touched: when they first and last touched, for how
        long in all, and the largest force with its time. This layer does not judge it:
        fingers on the thing being held are in here too. A scene's check decides which
        of these the robot was meant to touch (see scenes.STRAY_CONTACT_N). The real robot
        sees a push it did not plan as a jump in motor current while nothing is grasped."""
        n = d.ncon
        if n == 0:
            return
        if not hasattr(self, "_rob_geom2"):
            self._rob_geom2 = np.isin(m.geom_bodyid, list(g.robot_bodies(m)))
            self._floor_geom = (m.geom_bodyid == 0) | (m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
            self._body_name = [m.body(b).name for b in range(m.nbody)]
            self._geom_name = [m.geom(i).name for i in range(m.ngeom)]
            self._g6 = np.zeros(6)
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        r1, r2 = self._rob_geom2[g1], self._rob_geom2[g2]
        seen = set()
        for i in np.flatnonzero((r1 ^ r2) & ~(self._floor_geom[g1] | self._floor_geom[g2])):
            gr, go = (int(g1[i]), int(g2[i])) if r1[i] else (int(g2[i]), int(g1[i]))
            br, bo = int(m.geom_bodyid[gr]), int(m.geom_bodyid[go])
            key = (self._body_name[br], self._body_name[bo])
            mujoco.mj_contactForce(m, d, int(i), self._g6)
            t, f = round(float(d.time), 2), round(abs(float(self._g6[0])), 1)
            e = self.other_contact.setdefault(key, {"part": self.describe_body(br), "link": key[0], "touched": key[1],
                                                    "at": self._geom_name[go] or key[1], "first_s": t, "last_s": t,
                                                    "peak_n": 0.0, "peak_s": t, "contact_s": 0.0})
            e["last_s"] = t
            if f > e["peak_n"]:
                e["peak_n"], e["peak_s"], e["at"] = f, t, self._geom_name[go] or key[1]
            if key not in seen:  # time in contact, counted once per physics step
                seen.add(key)
                e["contact_s"] = round(e["contact_s"] + m.opt.timestep, 4)

    def _watch_self_contact(self, m, d):
        """Every physics step: note when two of the robot's own parts touch (arm against
        arm, a gripper against its own arm), per pair of links: when they first and last
        touched, for how long in all, and the largest force with its time. The two fingers
        of one gripper closing on each other do not count. The real robot gets the
        same from a self-collision check on its joint readings, and sees the force as a
        jump in motor current."""
        n = d.ncon
        if n == 0:
            return
        if not hasattr(self, "_rob_geom"):
            self._rob_geom = np.isin(m.geom_bodyid, list(g.robot_bodies(m)))
            self._f6 = np.zeros(6)
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        seen = set()
        for i in np.flatnonzero(self._rob_geom[g1] & self._rob_geom[g2]):
            b1, b2 = int(m.geom_bodyid[g1[i]]), int(m.geom_bodyid[g2[i]])
            (pa, la), (pb, lb) = sorted(((self.describe_body(b1), m.body(b1).name), (self.describe_body(b2), m.body(b2).name)))
            if pa == pb and "gripper" in pa:
                continue
            mujoco.mj_contactForce(m, d, int(i), self._f6)
            t, f = round(float(d.time), 2), round(abs(float(self._f6[0])), 1)
            e = self.self_contact.setdefault((la, lb), {"parts": [pa, pb], "links": [la, lb], "first_s": t, "last_s": t,
                                                        "peak_n": 0.0, "peak_s": t, "contact_s": 0.0})
            e["last_s"] = t
            if f > e["peak_n"]:
                e["peak_n"], e["peak_s"] = f, t
            if (la, lb) not in seen:  # time in contact, counted once per physics step
                seen.add((la, lb))
                e["contact_s"] = round(e["contact_s"] + m.opt.timestep, 4)

    @property
    def exact_roll(self):
        return Controller.EXACT_ROLL

    @exact_roll.setter
    def exact_roll(self, on):
        Controller.EXACT_ROLL = bool(on)

    def _animals(self) -> tuple:
        """Bodies the planning leaves out: an animal is not furniture. It will have moved by the
        time the robot gets there, and if not, the guard stops the robot. And what rides in a rack on
        the robot (`aboard`), which a plan for another place would otherwise leave behind and run into."""
        return tuple(b for b in (*getattr(self.guard, "bodies", ()), *self.aboard) if mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, b) >= 0)

    # ------------------------------------------------------------------ queries
    def tcp_pose(self, hand):
        return g.tcp_pose(self.m, self.d, SIDE[hand])

    def base_pose(self):
        q = lambda j: float(self.d.qpos[self.m.joint(j).qposadr[0]])  # noqa: E731
        return q("base_x"), q("base_y"), q("base_yaw")

    def touching(self, hand, body):
        return g.finger_contacts(self.m, self.d, SIDE[hand], body)

    def gripper_opening(self, hand):
        return 2 * float(self.d.qpos[self.m.joint(f"joint_{SIDE[hand]}7r").qposadr[0]])

    def commanded_tcp(self):
        """Where each TCP would be if every arm joint sat exactly at its commanded position
        (forward kinematics of the commands, base as measured). Actual minus this is the
        tracking error: servo sag, load, or something in the way. Works the same on
        hardware, from the commanded joint targets."""
        if not hasattr(self, "_fk"):
            self._fk = mujoco.MjData(self.m)
        d2, c = self._fk, self.ctrl
        d2.qpos[:] = self.d.qpos
        for s in "rl":
            for a, q in zip(c.aids[s], c.qadr[s]):
                d2.qpos[q] = self.d.ctrl[a]
        mujoco.mj_kinematics(self.m, d2)
        return {h: g.tcp_pose(self.m, d2, SIDE[h])[0].copy() for h in self.hands}

    def describe_body(self, body_id) -> str | None:
        """A plain name for a robot body ("left gripper", "right arm", "base", "head"), or
        None if the body is not part of the robot. Used in contact logs."""
        if not hasattr(self, "_parts"):
            self._parts = {}
            for b in g.robot_bodies(self.m):
                n = self.m.body(b).name
                side = {"l": "left", "r": "right"}.get(n[5:6]) if n.startswith("link_") and n[6:7].isdigit() else None
                self._parts[b] = (f"{side} gripper" if side and n[6] == "7" else f"{side} arm" if side
                                  else "head" if "head" in n else "base")
        return self._parts.get(int(body_id))

    def arm_joints(self, hand):
        return np.array([self.d.ctrl[a] for a in self.ctrl.aids[SIDE[hand]]])

    def joint_state(self):
        c = self.ctrl
        q = np.array([self.d.qpos[a] for s in "rl" for a in c.qadr[s]])
        cmd = np.array([self.d.ctrl[a] for s in "rl" for a in c.aids[s]])
        return q, cmd

    ARM_MOTORS = ("lift", "shoulder", "elbow", "wrist yaw", "wrist pitch", "wrist roll")

    def joint_effort(self):
        out = {}
        for hand in ("right", "left"):
            for name, a in zip(self.ARM_MOTORS, self.ctrl.aids[SIDE[hand]]):
                limit = float(self.m.actuator_forcerange[a][1])
                out[f"{hand} {name}"] = float(self.d.actuator_force[a]) / limit if limit > 0 else 0.0
        return out

    def state(self):
        out = {"base": [round(v, 4) for v in self.base_pose()]}
        for h in self.hands:
            p, R = self.tcp_pose(h)
            out[h] = {"tcp": p.round(4).tolist(), "approach": R[:, 2].round(3).tolist(),
                      "opening_m": round(self.gripper_opening(h), 4)}
        return out

    # ------------------------------------------------------------------ planning
    def wrist_offset(self, hand):
        if not hasattr(self, "_wrist_off"):
            d2 = mujoco.MjData(self.m)
            d2.qpos[:] = self.d.qpos
            mujoco.mj_kinematics(self.m, d2)
            self._wrist_off = {}
            for h, s in SIDE.items():
                p, R = g.tcp_pose(self.m, d2, s)
                self._wrist_off[h] = R.T @ (d2.xpos[self.m.body(f"link_{s}4").id] - p)  # links 4-6 meet at the wrist
        return self._wrist_off[hand].copy()

    def self_room(self, d=None):
        """Smallest distance between two of the robot's own parts for the joint positions in
        `d` (default: now), and which two. Measured up to 2 * CLEARANCE; further apart than
        that reads as 2 * CLEARANCE. The links of one hand (wrist and fingers) are not
        measured against each other: they sit together by design, and their joint limits
        keep them apart."""
        m = self.m
        mc, dc = self._checker()
        if not hasattr(self, "_hand_of"):
            self._hand_of = {m.body(f"link_{s}{k}").id: s for s in "rl" for k in ("4", "5", "6", "7l", "7r")}
            self._rob_set = set(int(b) for b in self._robot_ids)
        dc.qpos[:] = (self.d if d is None else d).qpos
        mujoco.mj_kinematics(mc, dc)
        mujoco.mj_collision(mc, dc)
        best, who = 2 * CLEARANCE, None
        for i in range(dc.ncon):
            con = dc.contact[i]
            if con.dist >= best:
                continue
            b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
            if b1 not in self._rob_set or b2 not in self._rob_set:
                continue
            if b1 in self._hand_of and self._hand_of[b1] == self._hand_of.get(b2):
                continue
            best, who = float(con.dist), (m.body(b1).name, m.body(b2).name)
        return best, who

    @staticmethod
    def _ik(c, side, pos, R, iters=150):
        """IK that stays on the arm's present side of its folds where it can: (q, err, jump).
        The swinging arms of the pitch robots reach most poses in several ways (elbow up or down,
        shoulder high or low), and picking the best one afresh for every few centimetres of a
        straight move makes the arm flip between them. jump = largest turn of a joint (rad)."""
        q0 = np.array([c.d.qpos[a] for a in c.qadr[side]])
        turn = lambda q: float(np.abs(np.asarray(q)[1:5] - q0[1:5]).max())  # noqa: E731
        if c.pitch_arm:
            q, err = c._ik_once(side, pos, False, iters, None, np.asarray(R, float))
            if err < 0.004 and turn(q) < REFOLD:
                return q, err, turn(q)
        q, err = c.ik_pose(side, pos, R, iters=iters)
        return q, err, turn(q) if c.pitch_arm else 0.0

    # A scene may set this: single straight moves then keep the arm in the shape it has (_ik_near) and
    # never fold it over on the way; skills use swing_to_pose for that instead.
    keep_shape = False

    _carrying = ()  # ids of the bodies that are carried on this drive
    _rolling = np.zeros(3)  # the base's commanded velocity when it goes on from one leg into the next
    pace = 1.0  # a skill may slow driving down (0.4 = 40% of the usual speed)

    # A big thing in one hand while reach is planned: (hand, name of its loose body, hand pose in the
    # item's frame). Set by skills.manipulation.room_for. The item then moves with the hand in every
    # pose checked, and the robot's other parts (anything but that hand) may not run into it.
    big_item = None

    def _item_with_hand(self, d2, goal):
        if self.big_item is None or self.big_item[0] not in goal:
            return
        hand, body, (rp, rR) = self.big_item
        pos, R = goal[hand]
        Ri = np.asarray(R, float) @ np.asarray(rR, float).T
        a = int(self.m.jnt_qposadr[self.m.body_jntadr[self.m.body(body).id]])
        d2.qpos[a:a + 3] = np.asarray(pos, float) - Ri @ np.asarray(rp, float)
        mujoco.mju_mat2Quat(d2.qpos[a + 3:a + 7], Ri.flatten())

    def _item_hit(self, d2):
        """The first robot part, other than the hand holding it, that runs into the big item."""
        if self.big_item is None:
            return None
        m, (hand, body, _) = self.m, self.big_item
        s = SIDE[hand]
        ok = {m.body(f"link_{s}{k}").id for k in ("5", "6", "7l", "7r")}
        item, rob = g.subtree(m, body), g.robot_bodies(m)
        for c in d2.contact[: d2.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for a, b in ((b1, b2), (b2, b1)):
                if a in rob and a not in ok and b in item and c.dist < 0:
                    return m.body(a).name
        return None

    @staticmethod
    def _substeps(a, b, step=0.05, turn=0.3, most=12) -> int:
        """How many pieces to cut the straight move from pose a to pose b into."""
        dist = float(np.linalg.norm(np.asarray(b[0], float) - a[0]))
        ang = float(np.arccos(np.clip((np.trace(a[1].T @ np.asarray(b[1], float)) - 1) / 2, -1, 1)))
        return int(np.clip(np.ceil(max(dist / step, ang / turn)), 1, most))

    def _room_needed(self) -> float:
        """The room a planned pose or move must keep between the robot's own parts: SELF_ROOM,
        or what the arms have right now if that is less (a pose the arms are already in is
        not refused; they just may not close in further)."""
        return min(SELF_ROOM, self.self_room()[0] - 0.001)

    def _ik_all(self, d2, c, targets, ignore, tol, fine=False, straight_in=False, need=SELF_ROOM, smooth=False):
        """IK for every hand's pose list from the base pose already in d2. Each pose must be
        reachable, free of collisions, and leave `need` metres between the robot's own parts
        (see _room_needed).

        With fine, the moves are checked too, every few centimetres along the straight line
        from pose to pose (a pose list says nothing about what the arms pass through on the
        way, and an arm can fold onto itself or onto the furniture between two good poses).
        The move to the first pose is checked only with straight_in, which says that the
        hands will go there in a straight line from where they are now, as seen from the
        base: most skills get to their first pose another way (up, over and down). With
        smooth, a pose within 0.15 rad of a joint's end is refused: from there, a base standing
        3 mm off leaves the arm only another shape. straight_in="steady": as straight_in, and no joint of any arm may whip
        round on the way, as a wrist does that comes to its end stop and has to go on from the other end: for loose loads."""
        whips = lambda h, q: fine and straight_in == "steady" and float(np.abs(q[1:] - d2.qpos[c.qadr[SIDE[h]]][1:]).max()) > WHIP  # noqa: E731
        lim = {h: self.m.jnt_range[c.jids[SIDE[h]][1:5]] for h in targets}

        def at_end(h, q):
            return smooth and bool(np.any(q[1:5] < lim[h][:, 0] + 0.15) or np.any(q[1:5] > lim[h][:, 1] - 0.15))

        qs, tot = {h: [] for h in targets}, 0.0
        ignore = tuple(ignore) + self._animals()
        n = max(len(v) for v in targets.values())
        touch = g.FINGERS["r"] + g.FINGERS["l"]
        both = len(targets) > 1
        prev = None
        if fine:
            mujoco.mj_kinematics(self.m, d2)
            prev = {h: tuple(np.array(v, float) for v in g.tcp_pose(self.m, d2, SIDE[h])) for h in targets}
        for i in range(n):
            goal = {h: lst[min(i, len(lst) - 1)] for h, lst in targets.items()}
            if fine and (i > 0 or straight_in):
                k = max(self._substeps(prev[h], goal[h]) for h in targets)
                for j in range(1, k):
                    for h in targets:
                        pos = prev[h][0] + j / k * (np.asarray(goal[h][0], float) - prev[h][0])
                        q, err, jump = self._ik(c, SIDE[h], pos, _slerp(prev[h][1], np.asarray(goal[h][1], float), j / k), iters=100)
                        if jump > REFOLD or whips(h, q):
                            return None, f"path: {h} arm would have to fold over on the way to pose {i}"
                        if err > max(0.01, 2 * tol):
                            return None, f"path: {h} hand cannot follow the line to pose {i} (ik err {err:.3f})"
                        d2.qpos[c.qadr[SIDE[h]]] = q
                    if self.big_item:
                        t = {h: (prev[h][0] + j / k * (np.asarray(goal[h][0], float) - prev[h][0]),
                                 _slerp(prev[h][1], np.asarray(goal[h][1], float), j / k)) for h in targets}
                        self._item_with_hand(d2, t)
                    mujoco.mj_forward(self.m, d2)
                    if self._item_hit(d2):
                        return None, f"path: {self._item_hit(d2)} runs into the held item on the way to pose {i}"
                    hits = g.robot_collisions(self.m, d2, ignore, touch_ok=touch, touch_tol=0.012, self_collide=both)
                    if hits:
                        return None, f"path: collision on the way to pose {i}: {hits[:2]}"
                    room, who = self.self_room(d2)
                    if room < need:
                        return None, f"path: self_room on the way to pose {i} {who} {room * 1000:.0f} mm"
            for h in targets:
                pos, R = goal[h]
                q, err, jump = self._ik(c, SIDE[h], pos, R)
                if fine and (i > 0 or straight_in) and jump > REFOLD or whips(h, q):
                    return None, f"path: {h} arm would have to fold over on the way to pose {i}"
                if err > tol:
                    return None, f"ik pose {i} {h} err {err:.3f}"
                if at_end(h, q):
                    return None, f"ik pose {i} {h} near a joint's end"
                d2.qpos[c.qadr[SIDE[h]]] = q
                qs[h].append(q)
                tot += err
            self._item_with_hand(d2, goal)
            mujoco.mj_forward(self.m, d2)
            if self._item_hit(d2):
                return None, f"held item: pose {i}: {self._item_hit(d2)} runs into it"
            hits = g.robot_collisions(self.m, d2, ignore, touch_ok=touch if i == n - 1 else touch,
                                      touch_tol=0.012, self_collide=both)
            if hits:
                return None, f"collision pose {i}: {hits[:2]}"
            room, who = self.self_room(d2)
            if room < need:  # an arm folded onto itself, or onto the other arm
                return None, f"self_room: pose {i} {who} {room * 1000:.0f} mm"
            if fine:
                prev = {h: (np.asarray(goal[h][0], float), np.asarray(goal[h][1], float)) for h in targets}
        return (qs, tot), None

    def reachable_here(self, targets, ignore=(), tol=0.006, straight_in=False, start=None):
        return self.reachable_from(self.base_pose(), targets, ignore, tol, straight_in, start=start)

    def arm_shapes(self, hand, n=8) -> list:
        """Joint values of the folded pose and `n` other shapes spread over the arm's range, to look
        from (see reachable_from's `start`) when the shape the arm has now leads nowhere."""
        lim = self.m.jnt_range[self.ctrl.jids[SIDE[hand]]]
        rng = np.random.default_rng(0)
        return [self.home_joints(hand)] + [rng.uniform(lim[:, 0], lim[:, 1])[:6] for _ in range(n)]

    def reachable_from(self, base, targets, ignore=(), tol=0.006, straight_in=False, room=None, smooth=False, start=None):
        """Joint solutions for every hand's pose list with the base at `base` (the arms
        starting as they are now), or None if a pose is out of reach or in collision, or a
        straight move between two of the poses is (see _ik_all for straight_in). `room` asks for
        another margin between the robot's own parts than SELF_ROOM: AhaRobot's wrist rolled
        past 95 degrees passes its forearm with 9 mm to spare, however the arm stands.
        `start` ({hand: joints}): look for arm shapes near these instead of near the present one."""
        d2 = mujoco.MjData(self.m)

        def as_now():
            d2.qpos[:] = self.d.qpos
            for h, q in (start or {}).items():
                d2.qpos[self.ctrl.qadr[SIDE[h]]] = q

        as_now()
        g._set_base(self.m, d2, *base)
        c = Controller(self.m, d2)
        need = self._room_needed() if room is None else min(room, self._room_needed())
        res, why = self._ik_all(d2, c, targets, ignore, tol, need=need)
        if res is not None:  # the poses are fine: now the moves between them, from where the hands are
            as_now()
            g._set_base(self.m, d2, *base)
            res, why = self._ik_all(d2, c, targets, ignore, tol, fine=True, straight_in=straight_in, need=need, smooth=smooth)
        self.last_unreachable = why  # e.g. "ik pose 2 left err 0.031" or "collision pose 1: [...]"
        return None if res is None else res[0]

    def _base_groups(self, targets, near, radii, yaw_offsets, d2, c):
        """Where the base might stand, nearest group first: groups of spots, each a list of
        (x, y, yaw, direction from the spot to `near`). Rings around `near`, except for one
        folding arm whose hand is tilted: that only reaches a tilted pose with its shoulder
        straight behind the hand, so those spots are worked out from the first pose."""
        if self.folding_arms and len(targets) == 1:
            (h, poses), = targets.items()
            rings = g._pitch_aligned_bases(self.m, d2, c, SIDE[h], poses[0])
            if rings:
                spots = [[[(float(q[0]), float(q[1]), float(yaw), float(np.arctan2(near[1] - q[1], near[0] - q[0]))) for q, yaw in ring]
                          for ring in group] for group in rings]
                return [sum(spots[:4], []), sum(spots[4:], [])]
        out = []
        for r in radii:
            spots = []
            for k in range(24):
                a = 2 * np.pi * k / 24
                bx, by = near + r * np.array([np.cos(a), np.sin(a)])
                face = float(np.arctan2(near[1] - by, near[0] - bx))
                spots.append([(bx, by, face + off, face) for off in yaw_offsets])
            out.append(spots)
        return out

    def plan(self, targets, near, ignore=(), radii=(0.30, 0.38, 0.46, 0.54, 0.62),
             yaw_offsets=(0, 0.3, -0.3, 0.6, -0.6), tol=0.006, facing=None, stats=None, nearest=True,
             carried=(), heading=None, heading_tol=0.3, straight_in=False, room=None):
        """Base pose from which every hand reaches its pose list without collisions.
        `facing` (rad) restricts candidates to those standing within 0.8 rad of that side
        of `near`; `heading` to those whose own heading is within heading_tol of it.
        nearest=True returns the feasible pose with the cheapest clear route from here
        (checked with what the robot carries, see path_to) instead of the smallest IK error.
        Such a pose is only taken if the straight moves between the poses are clear as well,
        and with straight_in the move to the first pose from where the hands are now, as
        seen from the base (see _ik_all). `room` (m) accepts less space than SELF_ROOM between
        the robot's own parts, for poses that never have more: on the tall robot a level hand
        rolled over by more than 90 degrees passes its own upper arm at 8 mm everywhere."""
        m, d = self.m, self.d
        ignore = tuple(ignore) + self._animals()
        d2 = mujoco.MjData(m)
        c = Controller(m, d2)
        best = None
        near = np.asarray(near, float)[:2]
        b0 = self.base_pose()
        pending = []  # feasible candidates whose route is not checked yet: (lower bound, base, qs, err)
        routes_checked, max_routes = 0, 16  # route checks are the slow part; the nearest spots go first
        moves_checked, max_moves = 0, 48
        need = min(self._room_needed(), SELF_ROOM if room is None else room)
        for group in self._base_groups(targets, near, radii, yaw_offsets, d2, c):
            for spot in group:
                for bx, by, yaw, face in spot:
                    if facing is not None and abs(_wrap(face - facing)) > 0.8:
                        continue
                    if heading is not None and abs(_wrap(yaw - heading)) > heading_tol:
                        continue
                    if self.keep_out is not None and self.keep_out(bx, by, yaw):
                        continue
                    d2.qpos[:] = d.qpos
                    g._set_base(m, d2, bx, by, yaw)
                    for s in "rl":
                        d2.qpos[c.qadr[s][0]] = 1.0
                    mujoco.mj_forward(m, d2)
                    if g.robot_collisions(m, d2, ignore):
                        continue
                    res, why = self._ik_all(d2, c, targets, ignore, tol, need=need)
                    if stats is not None:
                        key = why.split(":")[0] if why else "ok"
                        stats[key] = stats.get(key, 0) + 1
                    if res is None:
                        continue
                    qs, tot = res
                    if nearest:
                        low = float(np.hypot(bx - b0[0], by - b0[1]) + TURN_COST * abs(_wrap(yaw - b0[2])))
                        pending.append((low, (float(bx), float(by), float(yaw)), qs, tot))
                    elif best is None or tot < best.err:
                        best = Plan((bx, by, yaw), qs, tot)
                if best is not None and not nearest and best.err < 2 * tol * len(targets):
                    return best
            if not nearest:
                if best is not None:
                    return best
                continue
            # check routes in order of their straight-line cost, which the real route cannot beat
            pending.sort(key=lambda p: p[0])
            left = []
            for i, (low, base, qs, tot) in enumerate(pending):
                if (best is not None and low >= best.travel) or routes_checked >= max_routes or moves_checked >= max_moves:
                    left = pending[i:]
                    break
                moves_checked += 1
                d2.qpos[:] = d.qpos
                g._set_base(m, d2, *base)
                res, why = self._ik_all(d2, c, targets, ignore, tol, fine=True, straight_in=straight_in, need=need)
                if stats is not None and why:
                    stats["path"] = stats.get("path", 0) + 1
                    stats.setdefault("path_why", []).append(why)
                if res is None:
                    continue
                qs, tot = res
                routes_checked += 1
                route = self.path_to(*base, carried=carried)
                if route is None:
                    if stats is not None:
                        stats["no_route"] = stats.get("no_route", 0) + 1
                    continue
                cost = self.path_cost([b0] + route)
                if best is None or cost < best.travel:
                    best = Plan(base, qs, tot, cost, route)
            pending = left
            if best is not None and best.travel < 2.0:
                break
        if best is not None and best.route is not None:
            self._last_route = ((*b0, *best.base), best.route)
        return best

    def home_joints(self, hand):
        """Joint targets of the folded carrying pose at the arm's present height."""
        return self._home(hand, float(self.d.ctrl[self.ctrl.aids[SIDE[hand]][0]]))

    def roll_axis(self, hand):
        """Where the axis of the wrist's last motor passes, from the TCP, in the TCP's own axes
        (level part only). Not zero: roll_hand carries the TCP round a circle. 7.2 cm on
        AhaRobot's own arm, 0 on the pitch arm."""
        p, R = self.tcp_pose(hand)
        o = R.T @ (self.d.xanchor[self.ctrl.jids[SIDE[hand]][5]] - p)
        return np.array([o[0], o[1], 0.0])

    def _rolled(self, hand, p, R, angle):
        R2, off = g.rot_about(R[:, 2], angle) @ R, self.roll_axis(hand)
        return p + R @ off - R2 @ off, R2

    def roll_hand(self, hand, angle, seconds) -> None:
        """Turn the hand about its own approach axis by `angle` (rad) with the wrist's last motor
        alone; the rest of the arm holds still. For pouring and for turning knobs."""
        q = np.array([self.d.ctrl[a] for a in self.ctrl.aids[SIDE[hand]]])
        lo, hi = self.m.jnt_range[self.ctrl.jids[SIDE[hand]][5]]
        q[5] = np.clip(q[5] + angle, lo, hi)
        self._guard({hand: q})
        self.move_joint_targets({hand: q}, seconds)
        p, R = self.planned.get(hand) or self.tcp_pose(hand)
        self.planned[hand] = self._rolled(hand, p, R, angle)

    def roll_steadily(self, hand, rate, until, most):
        """roll_hand at a steady `rate` (rad/s, up to speed and down again in about 0.3 s),
        without the stop and go of repeated small moves, which shakes a liquid. Goes on until
        until() is true (asked 50 times a second) or `most` (rad) is reached. Returns the angle turned."""
        c, dt = self.ctrl, 0.02
        aid = c.aids[SIDE[hand]][5]
        done, v = 0.0, 0.0
        while abs(done) < most:
            stop = until()
            v = max(0.0, v - abs(rate) * dt / 0.15) if stop else min(abs(rate), v + abs(rate) * dt / 0.3)
            if stop and v == 0.0:
                break
            step = np.sign(rate) * min(v * dt, most - abs(done))
            q = np.array([self.d.ctrl[a] for a in c.aids[SIDE[hand]]])
            q[5] += step
            self._guard({hand: q})
            now, n = float(self.d.ctrl[aid]), max(1, int(round(dt / self.m.opt.timestep)))
            for i in range(n):
                self.d.ctrl[aid] = now + step * (i + 1) / n
                c.step(i == n - 1)
            done += step
        p, R = self.planned.get(hand) or self.tcp_pose(hand)
        self.planned[hand] = self._rolled(hand, p, R, done)
        return done

    def swing_to(self, hand, q, carried=(), level=False, slow=1.0) -> bool:
        """Move one arm to joint targets `q` (from plan or reachable_*) in joint space, by the
        first of a few ways that is clear of the room, of the robot and of the other arm,
        for the arm and what the hand carries: straight there; the lift first or last; or
        by way of the folded pose. level=True leaves out the folded pose, which would tip
        what is in the hand (on the other ways a level hand stays level). slow=2 takes twice
        as long. Returns False,
        without moving, if none is."""
        steps = self._swing_steps(hand, q, carried, level, slow)
        if steps is None:
            return False
        for w, secs in steps:
            self.move_joint_targets({hand: w}, secs)
        self.ctrl.run(0.1)
        self.parked.discard(hand)
        self.planned[hand] = self.tcp_pose(hand)
        return True

    def _swing_steps(self, hand, q, carried=(), level=False, slow=1.0, base=None):
        """[(joint targets, seconds), ...] for swing_to, as if the base stood at `base`; None if no way is clear."""
        q = np.asarray(q, float)
        cur = np.array([self.d.ctrl[a] for a in self.ctrl.aids[SIDE[hand]]])
        top = float(self.m.jnt_range[self.ctrl.jids[SIDE[hand]][0], 1])
        ways = [[q], [np.r_[q[0], cur[1:]], q], [np.r_[cur[0], q[1:]], q]]
        for up in (0.15, 0.3, 0.6, 0.9):
            z = min(max(cur[0], q[0]) + up, top)
            ways.append([np.r_[z, cur[1:]], np.r_[z, q[1:]], q])
        if not level:
            for z in (max(cur[0], q[0]), min(max(cur[0], q[0]) + 0.3, top), top):
                home = self._home(hand, z)
                ways.append([np.r_[z, cur[1:]], home, np.r_[z, q[1:]], q])
        # its own parts are where it thinks they are: if the room's clearance can't be had between them, the planner's own margin will do
        for way, own in [(w, None) for w in ways] + [(w, SELF_ROOM) for w in ways]:
            if self._arm_path_clear(hand, way, n=12, held=carried, base=base, self_gap=own):
                steps, at = [], cur
                for w in way:
                    far = max(abs(w[0] - at[0]) / 0.35, float(np.abs(w[1:] - at[1:]).max()) / 1.0)
                    if far > 0.01:
                        steps.append((w, max(0.3, far * 1.3) * slow))
                        at = w
                return steps
        return None

    # ------------------------------------------------------------------ base routes
    def _checker(self):
        """A copy of the model in which contacts are reported from CLEARANCE away, so a
        route check sees near misses and not only overlaps."""
        if not hasattr(self, "_mc"):
            self._mc = copy.copy(self.m)
            g.see_from(self._mc, np.maximum(self._mc.geom_margin, CLEARANCE))
            self._margins, self._reach = self._mc.geom_margin.copy(), CLEARANCE
            self._dc = mujoco.MjData(self._mc)
            self._robot_ids = g.robot_bodies(self.m)
            self._subtrees = {}
            self._is_plane = self.m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
            self._checked_for = None
        if self._checked_for != self._animals():
            self._checked_for = self._animals()
            off = np.isin(self.m.geom_bodyid, [self.m.body(b).id for b in self._checked_for])
            self._mc.geom_contype[:] = np.where(off, 0, self.m.geom_contype)
            self._mc.geom_conaffinity[:] = np.where(off, 0, self.m.geom_conaffinity)
        return self._mc, self._dc

    def _moving(self, carried):
        """(geom mask, free-joint qpos addresses) for the robot plus the carried bodies."""
        key = tuple(carried)
        if key not in self._subtrees:
            m = self.m
            bodies = set(self._robot_ids)
            adrs = []
            for name in key:
                bodies |= g.subtree(m, name)
                b = m.body(name).id
                if m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE:
                    adrs.append(int(m.jnt_qposadr[m.body_jntadr[b]]))
            mask = np.isin(m.geom_bodyid, list(bodies))
            self._subtrees[key] = (mask, adrs)
        return self._subtrees[key]

    def _with_base(self, dc, adrs, base):
        """In scratch data: the free bodies whose qpos start at `adrs`, moved as the base goes from where it is to `base`."""
        d, b0 = self.d, self.base_pose()
        dyaw = base[2] - b0[2]
        Rz = g.rot_about([0, 0, 1], dyaw)
        qz = np.array([np.cos(dyaw / 2), 0.0, 0.0, np.sin(dyaw / 2)])
        q = np.zeros(4)
        for a in adrs:
            dc.qpos[a:a + 3] = Rz @ (d.qpos[a:a + 3] - [b0[0], b0[1], 0.0]) + [base[0], base[1], 0.0]
            mujoco.mju_mulQuat(q, qz, d.qpos[a + 3:a + 7])
            dc.qpos[a + 3:a + 7] = q

    def near_things(self, base, carried=(), reach=CLEARANCE) -> dict:
        """{(geom, geom): distance} for every pair of (robot, or a body it carries) and
        (anything else but the ground) that would be closer than `reach` with the base
        at `base`, the arms as they are now and the carried bodies moving with the base.
        On hardware this is the planner's collision check against its map of the room."""
        d = self.d
        mc, dc = self._checker()
        if reach != self._reach:
            g.see_from(mc, np.maximum(self._margins, reach))
            self._reach = reach
        mask, adrs = self._moving(carried)
        dc.qpos[:] = d.qpos
        g._set_base(mc, dc, *base)
        self._with_base(dc, adrs, base)
        if self._folded:
            self._fold(dc, *self._folded)
        mujoco.mj_kinematics(mc, dc)
        mujoco.mj_collision(mc, dc)
        n = dc.ncon
        if n == 0:
            return {}
        g1, g2, dist = dc.contact.geom1[:n], dc.contact.geom2[:n], dc.contact.dist[:n]
        m1, m2 = mask[g1], mask[g2]
        other = np.where(m1, g2, g1)
        sel = np.flatnonzero((m1 != m2) & (dist < reach) & ~self._is_plane[other])
        out = {}
        for i in sel:
            k = (int(g1[i]), int(g2[i]))
            out[k] = min(out.get(k, 1.0), float(dist[i]))
        return out

    _folded = None  # (shapes, grips): near_things looks at the robot with its arms like that, for planning
    _way_folded = None  # the arm shapes that the last path_to needs on its way

    def _fold(self, dc, shapes, grips):
        """In scratch data: the arms at joint targets `shapes` {hand: q}, and what they hold (`grips` {name: (hand, grasp transform)}) in them."""
        m = self.m
        for h, q in shapes.items():
            dc.qpos[self.ctrl.qadr[SIDE[h]]] = q
        mujoco.mj_kinematics(m, dc)
        for n, (h, (rp, rR)) in grips.items():
            p, R = g.tcp_pose(m, dc, SIDE[h])
            a = m.jnt_qposadr[m.body_jntadr[m.body(n).id]]
            dc.qpos[a:a + 3] = p + R @ rp
            mujoco.mju_mat2Quat(dc.qpos[a + 3:a + 7], (R @ rR).ravel())

    @contextlib.contextmanager
    def folded(self, carried=()):
        """Plan as if the arms were folded in front of the robot (narrow.py): near_things sees them so, and self.navigator is one of its own
        that keeps the survey with the arms as they are. Yields None if the arms can't be folded, else .shapes, .carried and .navigator."""
        key = (round(float(self.d.time), 4), tuple(carried))
        if getattr(self, "_fold_known", (None,))[0] != key:
            shapes = narrow.shapes(self, carried)
            grips = {} if shapes is None else {n: (h, g.grasp_transform(self.m, self.d, SIDE[h], n))
                                               for h, ns in narrow.held_by(self, carried).items() for n in ns}
            self._fold_known = key, shapes, grips
        _, shapes, grips = self._fold_known
        if shapes is None:
            yield None
            return
        nav = self.navigator
        if nav is not None:
            if self._nav_folded is None:
                self._nav_folded = copy.copy(nav)
                self._nav_folded._now = self._nav_folded.door = self._nav_folded.inner = None
            for k in ("bounds", "touch", "room", "turn_cost", "reverse_cost", "origin"):
                setattr(self._nav_folded, k, getattr(nav, k))
            self.navigator = self._nav_folded
        self._folded = shapes, grips
        try:
            yield SimpleNamespace(shapes=shapes, carried=tuple(dict.fromkeys((*carried, *grips))), navigator=self.navigator)
        finally:
            self.navigator, self._folded = nav, None

    _nav_folded = None

    def _folded_way(self, goal, carried, find):
        """A route with the arms folded, when with the arms as they are they're what is in the way. None if there is none."""
        blocked = self.last_route_block
        if "link_" not in str(blocked) and not any(n in str(blocked) for n in carried):
            return None
        with self.folded(carried) as fold:
            route = find(*goal, fold.carried) if fold else None
        if route is None:
            self.last_route_block = blocked
        else:
            self._way_folded = fold.shapes
        return route

    def _fold_arms(self, shapes, carried=()) -> bool:
        """Arms to the joint targets in `shapes`, one after the other, each keeping what it holds level. False if one can't get there."""
        held = narrow.held_by(self, carried) or {h: () for h in self.hands}
        left = dict(shapes)
        for _ in range(2):  # the second arm may have to move out of the first one's way
            for h in list(left):
                if self.swing_to(h, left[h], carried=tuple(held[h]), level=bool(held[h])) or not held[h] and self._plan_arm_to(h, left[h]):
                    del left[h]
        return not left

    def fold_narrow(self) -> bool:
        """Arms in front of the robot, so that it is about as wide as its base, and out of the head camera's view: for driving by hand, where nobody
        plans the way through a door."""
        shapes = narrow.shapes(self)
        ok = shapes is None or self._fold_arms(shapes)
        held = narrow.held_by(self)
        if held is None:  # one thing in both hands
            return ok
        for h in (*self.hands, *self.hands):  # one may have to make way for the other first
            q = self.arm_joints(h)
            top = float(narrow._points(self.m, self.d, narrow._solid(self.m, g.subtree(self.m, f"link_{SIDE[h]}1")))[:, 2].max())
            if q[0] <= 0.7 or held[h]:
                continue
            for z in (0.5, 0.6, 0.7, 1.35, 1.25):  # m up the lift; at 1 m an arm can hide 40 percent of the picture, at these heights 6 or less
                if top + z - q[0] <= narrow.TOP and self._arm_path_clear(h, [np.r_[z, q[1:]]], n=20):
                    self.move_joint_targets({h: np.r_[z, q[1:]]}, 1.6 * max(abs(z - q[0]), 0.1) / 0.2)
                    break
        return ok

    def _plan_arm_to(self, hand, q) -> bool:
        from planning import ArmPlanner  # robot/aharobot (OMPL)

        ok = ArmPlanner(self.ctrl).move(SIDE[hand], np.asarray(q, float))
        if ok:
            self.parked.discard(hand)
            self.planned[hand] = self.tcp_pose(hand)
        return ok

    def arm_near(self, d, ignore=(), room=0.015):
        """(link, thing): a part of an arm or hand, fingers aside, that would be closer than `room` to something with the robot posed as in d; None if none is."""
        mc, dc = self._checker()
        if self._reach < room:
            g.see_from(mc, np.maximum(self._margins, room))
            self._reach = room
        dc.qpos[:] = d.qpos
        mujoco.mj_kinematics(mc, dc)
        mujoco.mj_collision(mc, dc)
        arm = {b for b in self._robot_ids if self.m.body(b).name.startswith("link_") and self.m.body(b).name[6] != "7"}
        skip = set().union(*(g.subtree(self.m, n) for n in ignore)) if ignore else set()
        for c in dc.contact[:dc.ncon]:
            a, b = int(self.m.geom_bodyid[c.geom1]), int(self.m.geom_bodyid[c.geom2])
            if b in arm:
                a, b = b, a
            if a in arm and b not in self._robot_ids and b not in skip and c.dist < room:
                return self.m.body(a).name, self.m.body(b).name
        return None

    def clearance_to_box(self, center, half, R, base=None, far=1.0):
        """Smallest distance from any colliding part of the robot to the box (centre and
        orientation R in the world, half sizes along its own axes), and that part's name.
        Negative when a part is inside the box; `far` when nothing is within `far`.
        Computed from joint positions alone (forward kinematics), so the real robot can
        do the same from its encoders, wheel odometry and its own model."""
        mc, dc = self._checker()
        g.see_from(mc, self._margins)
        self._reach = CLEARANCE
        gid = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_GEOM, PROBE)
        if gid < 0:
            raise RuntimeError("the model has no probe geom (build it with attach_aharobot)")
        half = np.asarray(half, float)
        mc.geom_size[gid] = half
        mc.geom_rbound[gid] = float(np.linalg.norm(half))
        mc.geom_aabb[gid] = np.r_[np.zeros(3), half]
        dc.qpos[:] = self.d.qpos
        if base is not None:
            g._set_base(mc, dc, *base)
        mujoco.mj_kinematics(mc, dc)
        dc.geom_xpos[gid] = np.asarray(center, float)
        dc.geom_xmat[gid] = np.asarray(R, float).reshape(9)
        if not hasattr(self, "_solid"):
            mask, _ = self._moving(())
            self._solid = [int(i) for i in np.flatnonzero(mask & (self.m.geom_contype != 0))]
        best, part = far, None
        for i in self._solid:
            dist = mujoco.mj_geomDistance(mc, dc, i, gid, far, None)
            if dist < best:
                best, part = float(dist), self.describe_body(self.m.geom_bodyid[i])
        return best, part

    def _legs(self, path, step=0.03, ang_step=0.06, start=None):
        """Base poses sampled along waypoint legs from the current pose (shortest turns)."""
        cur = np.array(self.base_pose() if start is None else start, float)
        for p in path:
            nxt = np.array(p, float)
            nxt[2] = cur[2] + _wrap(nxt[2] - cur[2])
            n = int(max(np.hypot(*(nxt[:2] - cur[:2])) / step, abs(nxt[2] - cur[2]) / ang_step, 1))
            for t in np.linspace(0, 1, n + 1)[1:]:
                yield cur + t * (nxt - cur)
            cur = nxt

    def route_clear(self, path, carried=(), known=None):
        """(clear, why): whether the robot's own collision shapes, the arms as they are and
        the things it carries stay CLEARANCE away from everything along the waypoint legs.
        Something already nearer than that at the start (a sheet just lifted off a bed)
        may not come more than 5 mm nearer. known: a dict that remembers legs already
        checked from this same start, for trying many routes."""
        m, known = self.m, {} if known is None else known
        cur, start = self.base_pose(), None
        for nxt in path:
            key = tuple(round(float(v), 4) for v in (*cur, *nxt))
            if key not in known:
                start = start or known.setdefault("start", self.near_things(self.base_pose(), carried))
                known[key] = None
                for pose in self._legs([nxt], start=cur):
                    hit = next(((k, v) for k, v in self.near_things(pose, carried).items() if v < start.get(k, 1.0) - 0.005), None)
                    if hit:
                        n1, n2 = (m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in hit[0])
                        known[key] = {"between": [n1, n2], "gap_m": round(hit[1], 3), "base": [round(float(v), 3) for v in pose]}
                        break
            if known[key]:
                return False, known[key]
            cur = nxt
        return True, None

    @staticmethod
    def path_cost(path_with_start) -> float:
        """Metres driven plus TURN_COST per radian turned."""
        pts = [np.array(p, float) for p in path_with_start]
        return float(sum(np.hypot(*(b[:2] - a[:2])) + TURN_COST * abs(_wrap(b[2] - a[2])) for a, b in zip(pts, pts[1:])))

    def path_to(self, x, y, yaw, carried=(), grid=0.25, reach=1.6, max_checks=60):
        """Waypoints [(x, y, yaw), ...] to a base pose, each leg either a turn on the spot
        or a straight move with the heading fixed (the simulated base can move sideways;
        AhaRobot's real base is differential drive, see docs). Candidates: turn then go,
        go then turn, either via one detour point, or straight back, along and straight in. The cheapest one is returned whose
        chassis footprint stays out of keep_out and whose full collision shapes, with
        whatever is carried, stay clear (route_clear). None if nothing clear was found.
        Not a real navigation planner.
        When the arms are what is in the way, such as in a doorway, the route may be one for folded arms: drive_to folds them first."""
        self._way_folded = None
        route = self._path_to(x, y, yaw, carried, grid, reach, max_checks)
        return route if route is not None else self._folded_way((x, y, yaw), carried, self._path_to)

    def _path_to(self, x, y, yaw, carried=(), grid=0.25, reach=1.6, max_checks=60):
        if self.navigator is not None:
            route = self.navigator(self, (x, y, yaw), carried)
            self.last_route_block = None if route is not None else dict(self.navigator.last)
            return route
        s = self.base_pose()
        g_ = (float(x), float(y), float(yaw))
        moved = np.hypot(x - s[0], y - s[1]) > 1e-4
        turned = abs(_wrap(yaw - s[2])) > 1e-4
        if not moved and not turned:
            return []
        last = getattr(self, "_last_route", None)  # planning a base pose already found the way there: take that one
        if last and np.allclose(last[0], (*s, *g_), atol=1e-3) and (self.keep_out is None or g._path_clear(last[1], s, self.keep_out)) \
                and self.route_clear(last[1], carried)[0]:
            return last[1]
        cands = [[g_]] if not (moved and turned) else [[(s[0], s[1], g_[2]), g_], [(g_[0], g_[1], s[2]), g_]]
        if moved:
            for wx in np.arange(min(s[0], x) - reach, max(s[0], x) + reach, grid):
                for wy in np.arange(min(s[1], y) - reach, max(s[1], y) + 0.5, grid):
                    for wyaw in {s[2], g_[2], float(np.arctan2(y - wy, x - wx))}:
                        cands.append([(wx, wy, s[2]), (wx, wy, wyaw), (g_[0], g_[1], wyaw), g_])
            back = lambda b, d: (b[0] - d * np.cos(b[2]), b[1] - d * np.sin(b[2]), b[2])  # noqa: E731
            for d1 in (0.3, 0.5, 0.8):  # out from between things, along, and in again
                for d2 in (0.3, 0.5, 0.8):
                    a, b = back(s, d1), back(g_, d2)
                    cands += [[a, (b[0], b[1], s[2]), b, g_], [a, (a[0], a[1], g_[2]), b, g_]]
        cands.sort(key=lambda p: self.path_cost([s] + p))
        keep = self.keep_out
        if keep is not None and keep(*s):  # it has just noticed that it stands a little too near something: it may leave
            out, never = self.keep_out, self.no_go  # but never any nearer to the stairs
            keep = lambda *b: np.hypot(b[0] - s[0], b[1] - s[1]) > 0.10 and out(*b) or never is not None and never(*b) is not None  # noqa: E731
        self.last_route_block = None
        checks, known = 0, {}
        for path in cands:
            if keep is not None and not g._path_clear(path, s, keep):
                continue
            before = len(known)
            ok, why = self.route_clear(path, carried, known)
            if ok:
                return path
            self.last_route_block = self.last_route_block or why
            checks += len(known) > before  # a route that fails on a leg already known to be blocked costs nothing
            if checks >= max_checks:
                break
        return None

    def way_in_clear(self, frm, to, qs, carried=(), n=6) -> bool:
        """Whether the robot can roll straight from base pose `frm` to `to` with its arms at the
        joint targets in `qs` ({hand: q}), keeping CLEARANCE. What is carried isn't checked."""
        m, c = self.m, self.ctrl
        mc, dc = self._checker()
        mask, _ = self._moving(carried)
        loose = {m.body(b).id for b in carried}
        for t in np.linspace(0, 1, n):
            dc.qpos[:] = self.d.qpos
            g._set_base(mc, dc, *[a + t * (b - a) for a, b in zip(frm, to)])
            for h, q in qs.items():
                dc.qpos[c.qadr[SIDE[h]]] = q
            mujoco.mj_kinematics(mc, dc)
            mujoco.mj_collision(mc, dc)
            for con in dc.contact[:dc.ncon]:
                b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
                if con.dist >= CLEARANCE or b1 in loose or b2 in loose or mask[con.geom1] == mask[con.geom2] or self._is_plane[con.geom1] or self._is_plane[con.geom2]:
                    continue
                self.last_way_in = [m.geom(int(i)).name or m.body(int(m.geom_bodyid[i])).name for i in (con.geom1, con.geom2)] + [round(float(con.dist), 3)]
                return False
        return True

    def path_length(self, x, y, yaw, carried=()):
        path = self.path_to(x, y, yaw, carried)
        return None if path is None else self.path_cost([self.base_pose()] + path)

    def _drive_leg(self, x, y, yaw, speed=0.4, accel=0.5, yaw_accel=1.5, timeout=15.0, blind=None, along=None, through=False) -> str | None:
        """Drive one leg with rate-limited velocity commands, as a real base would be (the
        same law as grasping.drive_base). Returns None on arrival, or why it stopped: it
        gives up after 0.6 s of commanding motion and getting almost none (pushing on
        something; on hardware: wheel odometry against the command, or motor current).
        blind: give up after this many seconds held up by not seeing the floor ahead.
        along: a meanwhile.Along, arm moves to play on the way. through: another leg follows, so
        go on into it without stopping once within NEARLY."""
        m, d = self.m, self.d
        names = ("base_x", "base_y", "base_yaw")
        aid = [m.actuator(j).id for j in names]
        dof = [m.joint(j).dofadr[0] for j in names]
        dt = m.opt.timestep
        speed, accel, yaw_accel = speed * self.pace, accel * self.pace, yaw_accel * self.pace
        v_prev, self._rolling = self._rolling, np.zeros(3)
        near = NEARLY if through else (0.004, 0.006)
        stalled, why = 0.0, "timeout"
        mass = float(m.body_subtreemass[m.jnt_bodyid[m.joint("base_x").id]])
        unit, turned = np.zeros(m.nv), np.zeros(m.nv)
        unit[dof[2]] = 1.0
        mujoco.mj_mulM(m, d, turned, unit)
        inertia = float(turned[dof[2]])  # of all it carries about its turning point
        pushed, self.trail = 0.0, [self.base_pose()]
        b = self.base_pose()
        creep = (np.hypot(x - b[0], y - b[1]) + 0.7 * abs(_wrap(yaw - b[2]))) / hands.lim.HANDS_OUT if hands.RULE else 0.0  # s, with a low hand out
        steps, held, allowed = int((timeout / self.pace + creep) / dt), 0.0, None
        if self.guard is not None:
            steps *= 6  # slowed down for the cat, and held up by it
        for i in range(steps):
            b = self.base_pose()
            e = np.array([x - b[0], y - b[1], _wrap(yaw - b[2])])
            dist = float(np.hypot(e[0], e[1]))
            if dist < near[0] and abs(e[2]) < near[1]:
                why = None
                break
            v = np.r_[e[:2] * toward(dist, speed, accel) / max(dist, 1e-9), np.sign(e[2]) * toward(abs(e[2]), 1.0, yaw_accel)]
            if along is not None:
                v *= along.tick(b, dt)
            v *= hands.share_now(self.ctrl, v, self._carrying)
            acc, yacc = accel, yaw_accel
            if self.guard is not None:
                if i % 25 == 0:
                    allowed = self.guard.base_speed(v[:2])
                elif i % 5 == 0 and getattr(self.guard, "pressed", None) is not None and self.guard.feels(v[:2]):
                    allowed = 0.0  # a switch is read more often than the cameras
                fast = float(np.hypot(v[0], v[1]) + 0.62 * abs(v[2]))  # its rear corner is 0.62 m from the turning point
                if fast > allowed:
                    v *= allowed / fast
                    acc, yacc = max(accel, self.guard.base_brake), max(yaw_accel, self.guard.base_brake / 0.62)
                if allowed < 0.02:
                    held += dt
                    self.guard.log["base_held_s"] += dt
                    if held > self.guard.patience:
                        why = "cat in the way"
                        break
                    if blind is not None and held > blind and self.guard.out_of_sight:
                        why = "can't see ahead"
                        break
            dv = v - v_prev
            dv[:2] *= min(1.0, acc * dt / max(float(np.hypot(dv[0], dv[1])), 1e-12))
            dv[2] = np.clip(dv[2], -yacc * dt, yacc * dt)
            v_prev = v = v_prev + dv
            for a, vv in zip(aid, v):
                d.ctrl[a] = vv
            self.ctrl.run(dt)
            if self.bump_force is not None:
                if i % 25 == 0:
                    self.trail.append(self.base_pose())
                extra = float(np.hypot(*(d.actuator_force[aid[:2]] - mass * dv[:2] / dt)))
                twist = abs(float(d.actuator_force[aid[2]]) - inertia * dv[2] / dt) * self.bump_force / BUMP_TWIST
                self.felt = max(getattr(self, "felt", 0.0), extra, twist)
                pushed = pushed + dt if max(extra, twist) > self.bump_force and (self.ctrl.link is None or self.ctrl.link.scale == 1.0) else 0.0  # braking for a pause isn't a bump
                if pushed > 0.04:
                    why = "bumped"
                    break
            got = d.qvel[dof]
            lin, ang = float(np.hypot(v[0], v[1])), abs(float(v[2]))
            if (lin > 0.05 and np.hypot(got[0], got[1]) < 0.2 * lin) or (ang > 0.15 and abs(got[2]) < 0.2 * ang):
                stalled += dt
                if stalled > 0.6:
                    why = "stalled"
                    break
            else:
                stalled = 0.0
        if through and why is None:
            self._rolling = v_prev
            return None
        for a in aid:
            d.ctrl[a] = 0.0
        if along is not None and why is None:
            along.finish()
        self.ctrl.run(0.3)
        return why

    def push_ahead(self, distance, speed=0.06, force=60.0, done=None) -> dict:
        """Drive straight ahead into something on purpose (a pedal, a door), without looking for a
        clear route: until `distance` is covered, `done()` says so, or the push takes more than `force`
        (N) for 0.3 s. The base then keeps leaning on it with that much force at most, until
        push_ahead(0) or the next drive. On hardware the force comes from the wheel motors' current."""
        m, d = self.m, self.d
        aid = [m.actuator(j).id for j in ("base_x", "base_y", "base_yaw")]
        gain = float(m.actuator_gainprm[aid[0]][0])
        x0, y0, yaw = self.base_pose()
        u = np.array([np.cos(yaw), np.sin(yaw)])
        why, over, peak = "distance", 0.0, 0.0
        v = 0.0
        dt = 0.01
        for _ in range(int(abs(distance) / speed / dt * 4) + (1 if distance else 0)):
            x, y, w = self.base_pose()
            gone = (np.array([x - x0, y - y0]) @ u) * np.sign(distance)
            if gone >= abs(distance):
                break
            if done is not None and done():
                why = "done"
                break
            f = abs(float(d.actuator_force[aid[0]] * u[0] + d.actuator_force[aid[1]] * u[1]))
            peak = max(peak, f)
            over = over + dt if f > force else 0.0
            if over > 0.3:
                why = "force"
                break
            v = min(speed, v + 0.3 * dt) if f < force else v * 0.9
            d.ctrl[aid[0]], d.ctrl[aid[1]] = v * np.sign(distance) * u * hands.share_now(self.ctrl, np.r_[v * u, 0.0])
            d.ctrl[aid[2]] = 2.0 * _wrap(yaw - w)
            self.ctrl.run(dt)
        lean = 0.7 * force / gain if distance > 0 else 0.0
        d.ctrl[aid[0]], d.ctrl[aid[1]], d.ctrl[aid[2]] = lean * u[0], lean * u[1], 0.0
        self.ctrl.run(0.2)
        x, y, w = self.base_pose()
        self._carry_plans((x0, y0, yaw), (x, y, w))
        return {"moved_m": round(float(np.array([x - x0, y - y0]) @ u), 3), "stopped": why, "peak_n": round(peak, 1)}

    def _carry_plans(self, b0, b1):
        """The base went from b0 to b1: planned hand poses (kept in the world frame) go with it."""
        T = g.rot_about([0, 0, 1], b1[2] - b0[2])
        for h, (p, R) in list(self.planned.items()):
            self.planned[h] = (T @ (p - [b0[0], b0[1], 0]) + [b1[0], b1[1], 0], T @ R)

    def drive_to(self, x, y, yaw, carried=(), arms=()) -> bool:
        """Drive the base along a route that keeps the robot and what it carries clear of
        things (path_to); planned hand poses move with it (they are kept in the world
        frame). Returns whether it arrived within 1 cm / 1 deg. It does not move at all
        when no clear route was found, and stops where it is if the base stalls;
        last_drive says which.
        arms: what the arms will do once it is there, so that they can do it on the way where there is room
        (see meanwhile.py): dicts with the arguments of swing_to (hand, q, ...) or shape_arm (hand, plan, z, ...).
        Only a head start: call swing_to or shape_arm afterwards all the same, which does what is left of it."""
        b0 = self.base_pose()
        path = self.path_to(x, y, yaw, carried)
        self.last_drive = {"goal": [round(float(v), 3) for v in (x, y, yaw)], "from": [round(v, 3) for v in b0],
                           "route": None if path is None else [[round(float(v), 3) for v in p] for p in path]}
        if path is None:
            self.last_drive.update(stopped="no clear route", blocked_by=self.last_route_block)
            return False
        folded, before = self._way_folded, None
        if folded:
            before = {h: np.array([self.d.ctrl[a] for a in self.ctrl.aids[SIDE[h]]]) for h in folded}
            self.last_drive["arms_folded"] = True
            if not self._fold_arms(folded, carried):
                self._fold_arms(before, carried)
                self.last_drive.update(stopped="no room to fold the arms", blocked_by=self.last_route_block)
                return False
        self._carrying = tuple(self.m.body(n).id for n in carried)
        lowered = self._raise_hands(path, arms)
        along = self._along(path, arms, carried)
        for i, (wx, wy, wyaw) in enumerate(path):
            why = self._drive_leg(wx, wy, wyaw, blind=3.0, along=along, through=meanwhile.ON and i < len(path) - 1)
            if why == "can't see ahead":
                why = self._facing_leg(wx, wy, wyaw, carried)
            if why:
                self.last_drive.update(stopped=why, at=[round(v, 3) for v in self.base_pose()])
                break
        self._carrying = ()
        if lowered:
            self.move_joint_targets(*lowered)
        if folded:  # out again, unless the arm goes somewhere else now anyway, or there is no room
            self._fold_arms({h: q for h, q in before.items() if h not in {a["hand"] for a in arms}}, carried)
        b1 = self.base_pose()
        self._carry_plans(b0, b1)
        arrived = bool(np.hypot(b1[0] - x, b1[1] - y) < 0.01 and abs(_wrap(b1[2] - yaw)) < 0.02)
        self.last_drive["arrived"] = arrived
        return arrived

    def _raise_hands(self, path, arms):
        """Hands, or things in them, that are low and out beyond the bumper would make this drive a creep (hands.py). If going up first,
        and down again after it, takes less time and there is room, they go up now. Returns the way back down: (joint targets, seconds), or None."""
        if not hands.RULE or not path or self.dragging:
            return None
        H, d, c = hands.of(self.m), self.d, self.ctrl
        with_it = H.held(d) | set(self._carrying)
        if H.touching(d, {int(self.m.body_rootid[b]) for b in with_it}):  # it has hold of something that stays, or is moved by the base
            return None
        pts = H.corners(d, with_it).reshape(-1, 3)
        bad = H.is_out(pts, np.array(self.base_pose()))
        if not bad.any():
            return None
        by = hands.lim.LOW + 0.01 - float(pts[bad, 2].min())
        q0 = {h: np.array([d.ctrl[a] for a in c.aids[SIDE[h]]]) for h in self.hands}
        both = H.most(d, H.held(d)) < hands.lim.HAND_OUT
        tcp = {h: self.tcp_pose(h)[0][:2] for h in self.hands}
        low = [h for h in self.hands if both or min(self.hands, key=lambda k: np.hypot(*(pts[bad][0, :2] - tcp[k]))) == h]
        up = {h: q0[h] + np.r_[by, np.zeros(5)] for h in low}
        secs = max(0.5, 1.6 * by / 0.25)
        far = self.path_cost([self.base_pose(), *path])  # m, and 0.3 m for a radian
        staying = any("plan" in a or "q" in a for a in arms)  # the arms go somewhere else on arrival anyway
        if far / hands.lim.HAND_OUT < 2 * secs + far / 0.3 or any(q[0] > self.m.jnt_range[c.jids[SIDE[h]][0], 1] for h, q in up.items()) \
                or not all(self._arm_path_clear(h, [q], held=tuple(self.m.body(b).name for b in self._carrying)) for h, q in up.items()):
            return None
        self.move_joint_targets(up, secs)
        clear, why = self.route_clear(path, tuple(self.m.body(b).name for b in self._carrying))
        if not clear:  # the route was planned with the hands where they were; up here the arm would meet something, such as a shelf
            self.move_joint_targets({h: q0[h] for h in low}, secs)
            self.last_drive["hands_stay_low"] = why
            return None
        self.last_drive["hands_raised_m"] = round(by, 2)
        return None if staying else ({h: q0[h] for h in low}, secs)

    def _along(self, path, arms, carried):
        """The arm moves to play on the way, or None: nothing to do, or no clear moment for it before the base is there."""
        if not meanwhile.ON or not path or not arms:
            return None
        moves = []
        for a in arms:
            a = dict(a)
            hand, held = a["hand"], a.get("held", a.get("carried", ()))
            if any(h == hand for h, *_ in moves):
                break
            steps = self._swing_steps(**a, base=path[-1]) if "q" in a else self._shape_steps(**a, base=path[-1])
            if not steps:
                continue
            moves.append((hand, steps, held))
        if not moves:
            return None
        along = meanwhile.Along(self, path, moves, carried, NEARLY)
        self.last_drive["arms"] = {"start_s": along.start, "long_s": round(along.long, 1), "drive_s": round(float(along.T[-1]), 1),
                                   **({} if along.start is not None else {"blocked_by": along.blocked})}
        if along.start is None:
            return None
        for h, *_ in moves:
            self.planned.pop(h, None)
            self.parked.discard(h)
        return along

    def _facing_leg(self, x, y, yaw, carried=()) -> str | None:
        """A leg sideways or backwards that stopped because the robot can't see the floor there: turn to face that way,
        go, and turn back, if there is room for that."""
        b = self.base_pose()
        to = float(np.arctan2(y - b[1], x - b[0]))
        if np.hypot(x - b[0], y - b[1]) > 0.05 and abs(_wrap(to - b[2])) > 0.35:
            for off in (0.0, 0.4, -0.4, 0.8, -0.8):  # a little to the side will do
                way = [(b[0], b[1], _wrap(to + off)), (x, y, _wrap(to + off)), (x, y, yaw)]
                if (self.keep_out is None or g._path_clear(way, b, self.keep_out)) and self.route_clear(way, carried)[0]:
                    for leg in way:
                        why = self._drive_leg(*leg)
                        if why:
                            return why
                    return None
        return self._drive_leg(x, y, yaw)

    def move_joint_targets(self, qs: dict, seconds=1.5):
        m, d, c = self.m, self.d, self.ctrl
        q0 = {h: np.array([d.ctrl[a] for a in c.aids[SIDE[h]]]) for h in qs}
        n = max(1, int(seconds / m.opt.timestep))
        if self.guard is not None:
            return self._move_guarded(qs, q0, n)
        for i in range(n):
            a = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / n)
            for h, q in qs.items():
                for aid, v in zip(c.aids[SIDE[h]], q0[h] + a * (np.asarray(q) - q0[h])):
                    d.ctrl[aid] = v
            c.step(i == n - 1)

    def glide(self, hand, qs, seconds, joint_speed=1.0, settle=0.6, close=0.012):
        """Through joint waypoints without stopping at each: an even pace, easing in and out at the
        ends only. Takes longer than `seconds` if a joint would have to turn faster than joint_speed
        (rad/s), and ends when the arm has caught up (within `close` rad, or after `settle` s)."""
        side, c = SIDE[hand], self.ctrl
        now = np.array([self.d.ctrl[a] for a in c.aids[side]])
        Q = np.array([now, *qs])
        far = np.r_[0, np.cumsum(np.abs(np.diff(Q, axis=0)).max(axis=1))]
        Q, far = Q[np.r_[True, np.diff(far) > 1e-6]], far[np.r_[True, np.diff(far) > 1e-6]]
        if len(Q) > 1:
            seconds = max(seconds, 1.25 * far[-1] / joint_speed)
            n = max(2, int(seconds / 0.05))
            for k in range(1, n + 1):
                u = k / n
                u = (u + 0.5 * (0.5 - 0.5 * np.cos(np.pi * u))) / 1.5 * far[-1]
                self._straight({hand: np.array([np.interp(u, far, Q[:, j]) for j in range(Q.shape[1])])}, seconds / n)
        adr = [self.m.jnt_qposadr[self.m.actuator_trnid[a, 0]] for a in c.aids[side]]
        was = None
        for _ in range(int(settle / 0.05)):
            q = self.d.qpos[adr].copy()
            if np.abs(q - self.d.ctrl[c.aids[side]]).max() < close or (was is not None and np.abs(q - was).max() < 0.001):
                break
            was = q
            self._straight({hand: Q[-1]}, 0.05)
        self.planned.pop(hand, None)

    def _straight(self, qs, seconds):
        """One short joint move at an even pace."""
        d, c, n = self.d, self.ctrl, max(1, int(seconds / self.m.opt.timestep))
        if self.guard is not None:
            return self.move_joint_targets(qs, seconds)
        q0 = {h: np.array([d.ctrl[a] for a in c.aids[SIDE[h]]]) for h in qs}
        for i in range(n):
            for h, q in qs.items():
                d.ctrl[c.aids[SIDE[h]]] = q0[h] + (i + 1) / n * (np.asarray(q) - q0[h])
            c.step(i == n - 1)

    def _move_guarded(self, qs, q0, n):
        """The same move, with its clock slowed or stopped as the guard says. The fastest a hand
        goes on the way is taken from its joint path (forward kinematics), at the move's middle."""
        m, d, c, G = self.m, self.d, self.ctrl, self.guard
        d2 = mujoco.MjData(m)
        d2.qpos[:] = d.qpos
        top = 0.0  # m/s of the fastest hand at full speed
        pts = {}
        for a in np.linspace(0, 1, 9):
            for h, q in qs.items():
                d2.qpos[c.qadr[SIDE[h]]] = q0[h] + a * (np.asarray(q) - q0[h])
            mujoco.mj_kinematics(m, d2)
            for h in qs:
                p = g.tcp_pose(m, d2, SIDE[h])[0].copy()
                if h in pts:
                    top = max(top, float(np.linalg.norm(p - pts[h])) * 8 * (np.pi / 2) / (n * m.opt.timestep))
                pts[h] = p
        i, k, held, rate, want = 0.0, 0, 0.0, 0.0, 0.0
        dt = m.opt.timestep
        moving = tuple(h for h, q in qs.items() if np.abs(np.asarray(q) - q0[h]).max() > 1e-4) or tuple(qs)
        while i < n:
            if k % 25 == 0:
                want = min(1.0, G.arm_speed(moving) / max(top, 1e-3))
            k += 1
            rate += np.clip(want - rate, -dt / 0.1, dt / 0.1)  # full stop and full start within 0.1 s
            held = held + dt if want < 0.02 else 0.0
            if want < 0.02:
                G.log["arms_held_s"] += dt
            if held > G.patience:
                from .animals import CatInTheWay
                raise CatInTheWay(f"the cat has been at the arms for {G.patience:.0f} s")
            i = min(n, i + rate)
            a = 0.5 - 0.5 * np.cos(np.pi * i / n)
            for h, q in qs.items():
                for aid, v in zip(c.aids[SIDE[h]], q0[h] + a * (np.asarray(q) - q0[h])):
                    d.ctrl[aid] = v
            c.step(i >= n)

    def base_gap(self, xy):
        x, y, yaw = self.base_pose()
        c, s = np.cos(yaw), np.sin(yaw)
        dx, dy = float(xy[0]) - x, float(xy[1]) - y
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        (x0, x1), (_, y1) = variants.base_extent()
        return float(np.hypot(max(x0 - lx, 0.0, lx - x1), max(abs(ly) - y1, 0.0)))

    def shoulder(self, hand):
        """Where the arm's shoulder is in the base's own frame. An arm that only swings up and
        down, once turned at the shoulder, reaches just the points straight in front of it, so
        a hand pose is only possible with its heading along the line from here."""
        x, y, yaw = self.base_pose()
        p = self.d.xpos[self.m.body(f"link_{SIDE[hand]}2").id] - [x, y, 0.0]
        return g.rot_about([0, 0, 1], -yaw) @ p

    def arm_points(self, hands=("right", "left")):
        return [p for s in (SIDE[h] for h in hands) for p in (g.tcp_pose(self.m, self.d, s)[0], self.d.xpos[self.m.body(f"link_{s}4").id].copy())]

    def stream_hand(self, hand, pose, dt, max_rate=1.5):
        """One tick of a continuous motion: IK for `pose` from where the arm is commanded now (no
        jump to another arm shape), no joint faster than max_rate (rad/s; the lift 0.25 m/s),
        then `dt` seconds of time. Returns how far the commanded hand is from the pose (m) after it."""
        c, d, side = self.ctrl, self.d, SIDE[hand]
        now = np.array([d.ctrl[a] for a in c.aids[side]])
        q, err = c._ik_once(side, np.asarray(pose[0], float), False, 25, ("cmd", now), np.asarray(pose[1], float))
        step = np.clip(q - now, -max_rate * dt, max_rate * dt)
        step[0] = np.clip(q[0] - now[0], -0.25 * dt, 0.25 * dt)
        if self.guard is not None:
            fast = float(np.linalg.norm(np.asarray(pose[0], float) - self.commanded_tcp()[hand])) / dt
            step *= min(1.0, self.guard.arm_speed((hand,)) / max(fast, 1e-6))
        n = max(1, int(round(dt / self.m.opt.timestep)))
        for i in range(n):
            for aid, v in zip(c.aids[side], now + step * (i + 1) / n):
                d.ctrl[aid] = v
            c.step(i == n - 1)
        self.planned[hand] = (np.asarray(pose[0], float), np.asarray(pose[1], float))
        self.parked.discard(hand)
        return float(err)

    def _finger_room(self, d2, side, far) -> tuple:
        """Smallest distance (m, at most `far`) from a hand's fingers, as open as they are in d2, to its own forearm."""
        m = self.m
        near, who = far, None
        solid = lambda b: [i for i in range(m.ngeom) if m.geom_bodyid[i] == m.body(b).id and (m.geom_contype[i] or m.geom_conaffinity[i])]  # noqa: E731
        if not hasattr(self, "_fingers"):
            self._fingers = {s: (solid(f"link_{s}4"), {f: solid(f) for f in (f"link_{s}7l", f"link_{s}7r")}) for s in "rl"}
        arm, fingers = self._fingers[side]
        for f, geoms in fingers.items():
            for a in arm:
                for b in geoms:
                    x = mujoco.mj_geomDistance(m, d2, a, b, far, None)
                    if x < near:
                        near, who = x, (f"link_{side}4", f)
        return near, who

    def arm_line(self, hand, poses, base=None, seed=None, ignore=(), step=0.02, tol=0.004, tries=24, joint_step=0.35, self_gap=None, accept=None, parked=()):
        """Joint waypoints that take the hand in straight lines through `poses` without the arm
        ever changing its shape on the way: each step's IK starts from the step before. (Solving
        each pose by itself can jump to another arm shape, and the sweep between the two goes
        through whatever stands nearby.) base: work it out for the base there instead of here.
        seed: start from these joint values only; otherwise several shapes are tried. The whole
        line is checked for collisions (fingertips may touch). Returns a list of joint arrays per
        pose, or None. self_gap (m): the least room between the robot's own
        parts on the way. joint_step (rad per `step`): lower keeps away from shapes where a small move of the
        hand takes a big turn of a joint, and where a real arm trails off the line. accept: asked with the joint
        values at the end of a line; False goes on to the next arm shape. parked: hands to take as parked by then."""
        d2 = mujoco.MjData(self.m)
        d2.qpos[:] = self.d.qpos
        c = Controller(self.m, d2)
        for h in parked:
            out = self._home(h, 1.0)
            out[1] = -PARK_SWING if h == "right" else PARK_SWING
            d2.qpos[c.qadr[SIDE[h]]] = out
        if base is not None:
            g._set_base(self.m, d2, *base)
        side = SIDE[hand]
        poses = [(np.asarray(p, float), np.asarray(R, float)) for p, R in poses]
        touch, ignore = g.FINGERS["r"] + g.FINGERS["l"], tuple(ignore) + self._animals()

        def fits(q):
            d2.qpos[c.qadr[side]] = q
            mujoco.mj_forward(self.m, d2)
            hits = g.robot_collisions(self.m, d2, ignore, touch_ok=touch, touch_tol=0.012)
            self.last_unreachable = f"arm line: {hits[:2]}" if hits else None
            if not hits and self_gap is not None:
                room, who = self.self_room(d2)
                if room >= self_gap:  # self_room leaves out a hand against its own forearm: an open finger can reach it
                    room, who = self._finger_room(d2, side, self_gap)
                if room < self_gap:
                    self.last_unreachable = f"arm line: {who} {room * 1000:.0f} mm"
                    return False
            return not hits

        def follow(q):
            out = [[q]]
            for (p0, R0), (p1, R1) in zip(poses, poses[1:]):
                turn = np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1))
                n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / step)), int(np.ceil(turn / 0.15)))
                leg = []
                for j in range(1, n + 1):
                    q2, err = c._ik_once(side, p0 + j / n * (p1 - p0), False, 60, ("cmd", q), _slerp(R0, R1, j / n))
                    if err > tol or np.abs(q2 - q)[1:].max() > joint_step:
                        self.last_unreachable = f"arm line: ik err {err:.3f}, joint step {np.abs(q2 - q)[1:].max():.2f}"
                        return None
                    if not fits(q2):
                        return None
                    leg.append(q2)
                    q = q2
                out.append(leg)
            return out

        rng = np.random.default_rng(0)
        p0, R0 = poses[0]
        starts = [("cmd", np.asarray(seed, float))] if seed is not None else [None] * tries
        for k, st in enumerate(starts):
            if st is not None:
                q, err = c._ik_once(side, p0, False, 150, st, R0)
            elif k == 0:
                q, err = c.ik_pose(side, p0, R0, iters=150)
            else:
                lim = self.m.jnt_range[c.jids[side]]
                q, err = c._ik_once(side, p0, False, 150, ("cmd", rng.uniform(lim[:, 0], lim[:, 1])), R0)
            if err > tol:
                self.last_unreachable = f"arm line: first pose out of reach (ik err {err:.3f})"
            elif fits(q):
                line = follow(q)
                if line is not None and (accept is None or accept(line[-1][-1])):
                    return line
        return None

    def arm_room(self, hand, qs, bodies, most=0.05) -> float:
        """The least room (m, up to `most`) between an arm, fingers included, and some bodies, over a list of joint values. For what a
        line of arm_line passes: that only makes sure that nothing touches, and an arm that presses on something bends a little."""
        m, d2, side = self.m, mujoco.MjData(self.m), SIDE[hand]
        d2.qpos[:] = self.d.qpos
        solid = (m.geom_contype | m.geom_conaffinity) > 0
        arm = [k for k in range(m.ngeom) if solid[k] and m.body(m.geom_bodyid[k]).name.startswith(f"link_{side}")]
        them = [k for k in range(m.ngeom) if solid[k] and m.body(m.geom_bodyid[k]).name in set(bodies)]
        for q in qs:
            d2.qpos[self.ctrl.qadr[side]] = q
            mujoco.mj_kinematics(m, d2)
            for a in arm:
                for b in them:
                    if np.linalg.norm(d2.geom_xpos[a] - d2.geom_xpos[b]) < m.geom_rbound[a] + m.geom_rbound[b] + most:
                        most = min(most, mujoco.mj_geomDistance(m, d2, a, b, most, None))
        return float(most)

    def clear_of_stick(self, hand, low, high, base, room=0.05) -> bool:
        """Whether the robot, standing at `base` with its arms as they are now but without the arm of `hand`, keeps `room` (m)
        from an upright stick between the points low and high."""
        d2 = mujoco.MjData(self.m)
        d2.qpos[:] = self.d.qpos
        g._set_base(self.m, d2, *base)
        mujoco.mj_kinematics(self.m, d2)
        arm = f"_{SIDE[hand]}"
        mine = [b for b in g.subtree(self.m, "base_link") if arm not in self.m.body(b).name]
        flags = np.isin(self.m.geom_bodyid, mine) & ((self.m.geom_contype | self.m.geom_conaffinity) > 0)
        low, high = np.asarray(low, float), np.asarray(high, float)
        for k in np.nonzero(flags)[0]:
            if np.linalg.norm(d2.geom_xpos[k][:2] - low[:2]) > self.m.geom_rbound[k] + room:
                continue
            for q in [(0.0, 0.0)] + [(f * room * np.cos(a), f * room * np.sin(a)) for f in (0.5, 1.0) for a in np.arange(0, 2 * np.pi, np.pi / 6)]:
                at, up = low + [*q, 0], np.array([0, 0, 1.0])
                if self.m.geom_type[k] == mujoco.mjtGeom.mjGEOM_MESH:
                    hit = mujoco.mj_rayMesh(self.m, d2, int(k), at, up, None)
                else:
                    hit = mujoco.mju_rayGeom(d2.geom_xpos[k], d2.geom_xmat[k], self.m.geom_size[k], at, up, int(self.m.geom_type[k]), None)
                if 0 <= hit <= high[2] - low[2]:
                    return False
        return True

    def follow_line(self, hand, qs, seconds, pose=None, correct=2):
        """Joint waypoints from arm_line, at an even pace; then nudge the measured hand onto `pose`,
        still without changing the arm's shape."""
        for q in qs:
            self.move_joint_targets({hand: q}, seconds / len(qs))
        if pose is None:
            return 0.0
        aim, side = np.asarray(pose[0], float).copy(), SIDE[hand]
        for _ in range(correct):
            self.ctrl.run(0.15)
            e = np.asarray(pose[0]) - self.tcp_pose(hand)[0]
            if np.linalg.norm(e) < 0.0015:
                break
            aim += np.clip(e, -0.03, 0.03)
            now = np.array([self.d.ctrl[a] for a in self.ctrl.aids[side]])
            q, _ = self.ctrl._ik_once(side, aim, False, 60, ("cmd", now), np.asarray(pose[1]))
            self.move_joint_targets({hand: q}, 0.3)
        self.planned[hand] = (np.asarray(pose[0], float), np.asarray(pose[1], float))
        return float(np.linalg.norm(np.asarray(pose[0]) - self.tcp_pose(hand)[0]))

    def move_hands(self, targets, seconds=1.5, steps=1, correct=2, fold=True, joints=None):
        """Move hands to TCP poses together. steps > 1 interpolates in Cartesian space
        (straight-line TCP paths, needed when the hands hold one rigid object).
        correct > 0 re-aims that many times at the end, offsetting the IK target by the
        measured TCP error (the position servos sag under gravity and load), as a real
        robot would with joint encoders or a wrist camera. fold=False: a folding arm keeps to
        the straight line even where it runs into a joint limit, instead of folding over on
        the way (for a hand that is in the middle of something). joints: the joint angles
        planned for each pose (from reachable_here). A pitch arm reaches most poses in many
        ways, so without them it may take another than the one that was checked against its
        surroundings. Returns the final measured position error per hand (m)."""
        errs, first = {}, {}
        starts = {h: self.planned.get(h) or self.tcp_pose(h) for h in targets}
        if fold and not self.keep_shape and joints is None and self.ctrl.pitch_arm and len(targets) == 1:
            (h, (pos, R)), = targets.items()
            if not self._line_ok(h, starts[h], (np.asarray(pos, float), np.asarray(R, float)), steps):
                # it has to fold over on the way: up, fold, turn, unfold above the goal, down
                q = self.ctrl.ik_pose(SIDE[h], pos, R)[0]
                self._guard({h: q})
                self._fold_over(h, q, max(2.5, seconds))
                steps = 0
        for k in range(1, steps + 1):
            t = k / steps
            qs = {}
            for h, (pos, R) in targets.items():
                p0, R0 = starts[h]
                p = p0 + t * (np.asarray(pos) - p0)
                Rk = _slerp(R0, np.asarray(R), t)
                if joints is None:
                    q, err = self._ik_near(h, p, Rk) if self.keep_shape else self._ik(self.ctrl, SIDE[h], p, Rk)[:2]
                else:
                    if k == 1:
                        first[h] = np.array([self.d.ctrl[a] for a in self.ctrl.aids[SIDE[h]]])
                    q = first[h] + t * (np.asarray(joints[h]) - first[h])
                    near = mujoco.MjData(self.m)
                    near.qpos[:] = self.d.qpos
                    c2 = Controller(self.m, near)
                    near.qpos[c2.qadr[SIDE[h]]] = q
                    q2, err, jump = self._ik(c2, SIDE[h], p, Rk)
                    q = q2 if err < 0.01 and (jump < 0.4 or not self.ctrl.pitch_arm) else q
                qs[h] = q
                errs[h] = max(errs.get(h, 0.0), float(err))
            self._guard(qs)
            self.move_joint_targets(qs, seconds / steps)
        aim = {h: np.asarray(pos, float).copy() for h, (pos, R) in targets.items()}
        for _ in range(correct):
            self.ctrl.run(0.15)
            for _ in range(20):  # a long way down the lift trails behind: correcting then would overshoot
                before = {h: self.tcp_pose(h)[0] for h in targets}
                if all(np.linalg.norm(np.asarray(targets[h][0]) - before[h]) < 0.0015 for h in targets):
                    break
                self.ctrl.run(0.1)
                if all(np.linalg.norm(self.tcp_pose(h)[0] - before[h]) < 0.002 for h in targets):
                    break
            qs = {}
            for h, (pos, R) in targets.items():
                e = np.asarray(pos) - self.tcp_pose(h)[0]
                if np.linalg.norm(e) < 0.0015:
                    continue
                aim[h] = aim[h] + np.clip(e, -0.03, 0.03)
                q, _, jump = (*self._ik_near(h, aim[h], np.asarray(R))[:2], 0.0) if self.keep_shape else self._ik(self.ctrl, SIDE[h], aim[h], np.asarray(R))
                if jump < 0.4:  # near a joint's end a few mm can ask for another arm shape: folding over there swept a full decanter into the counter
                    qs[h] = q
            if not qs:
                break
            self._guard(qs)
            self.move_joint_targets(qs, 0.3)
        for h, pose in targets.items():
            self.planned[h] = (np.asarray(pose[0], float), np.asarray(pose[1], float))
            self.parked.discard(h)  # it works again, so it is not at its side any more
        return {h: float(np.linalg.norm(np.asarray(targets[h][0]) - self.tcp_pose(h)[0])) for h in targets}

    def swing_to_pose(self, hand, pose, seconds=2.5, carried=(), joints=None, look_only=False) -> bool:
        """Bring a hand that is empty (or holds bodies `carried` that may tilt) to a pose joint by joint instead of in a straight line: lift up, turn the
        arm into the shape it needs, lift down. For when the straight line leads through the robot
        itself. `joints`: the arm shape for that pose, if known (from reachable_here); then `pose` may be None. look_only: say whether it could, do not move. Returns False,
        without moving, if that way is not clear either."""
        c = self.ctrl
        q0 = np.array([self.d.ctrl[a] for a in c.aids[SIDE[hand]]])
        q1, err = (np.asarray(joints, float), 0.0) if joints is not None else c.ik_pose(SIDE[hand], pose[0], np.asarray(pose[1], float), iters=150)
        if err > 0.01:
            return False
        top = float(self.m.jnt_range[c.jids[SIDE[hand]][0]][1])
        ways = [[np.r_[high, q0[1:]], np.r_[high, q1[1:]], q1]
                for high in dict.fromkeys((max(q0[0], q1[0]), min(top, max(q0[0], q1[0]) + 0.15), min(top, max(q0[0], q1[0]) + 0.3)))]
        rng = np.random.default_rng(0)  # then by way of some arm shape in between
        lo, hi = np.minimum(q0, q1), np.maximum(q0, q1)
        spread = np.array([0.35, 0.7, 0.9, 0.9, 0.9, 0.6])
        rng_lo, rng_hi = (np.array([self.m.jnt_range[j][k] for j in c.jids[SIDE[hand]][:6]]) for k in (0, 1))
        ways += [[np.clip(rng.uniform(lo - spread, hi + spread), rng_lo, rng_hi), q1] for _ in range(100)]
        for way in ways:
            if self._arm_path_clear(hand, way, n=12, held=carried, self_gap=SELF_ROOM):
                if look_only:
                    return True
                far = [float(np.abs(b - a).max()) + 0.2 for a, b in zip([q0] + way, way)]
                for q, share in zip(way, far):
                    # no joint faster than about 1.2 rad/s: a quick arm trails off the way that was checked
                    self.move_joint_targets({hand: q}, max(seconds * share / sum(far) * max(1.0, sum(far) / 3.0), (share - 0.2) / 1.2))
                self.planned.pop(hand, None)
                if pose is not None:
                    self.planned[hand] = (np.asarray(pose[0], float), np.asarray(pose[1], float))
                self.parked.discard(hand)
                return True
        return False

    def raise_arm(self, hand, by, speed=0.2) -> float:
        """Straight up with the arm's own lift and nothing else, so its shape stays as it is. Goes as far
        as is clear, at most `by`. Returns how far (m)."""
        q = self.arm_joints(hand)
        top = float(self.m.jnt_range[self.ctrl.jids[SIDE[hand]][0]][1])
        for share in (1.0, 0.8, 0.6, 0.4, 0.2):
            up = min(by * share, top - q[0])
            to = np.r_[q[0] + up, q[1:]]
            if up > 0 and self._arm_path_clear(hand, [to], n=10, self_gap=SELF_ROOM):
                self.move_joint_targets({hand: to}, max(0.4, 1.5 * up / speed))
                if hand in self.planned:
                    p, R = self.planned[hand]
                    self.planned[hand] = (p + [0, 0, up], R)
                return float(up)
        return 0.0

    def _ik_near(self, hand, p, R):
        """IK that keeps the arm in the shape it has now if it can. Both arms reach many poses
        with the elbow either way, and going from one to the other between two points of a
        straight line swings the hand away from it by up to half a metre."""
        c, side = self.ctrl, SIDE[hand]
        now = np.array([self.d.ctrl[a] for a in c.aids[side]])
        q, err = c._ik_once(side, np.asarray(p, float), False, 150, ("cmd", now), np.asarray(R, float))
        if err < 0.008:
            return q, err
        q2, err2 = c.ik_pose(side, p, R, iters=150)
        # another shape has to be clearly better: a jump costs far more than a few millimetres
        return (q, err) if err < 0.02 and err2 > 0.5 * err else (q2, err2)

    def _fold_over(self, hand, goal, seconds, above=0.3):
        """Take a folding arm from one pose to another far away: up, fold, turn, unfold `above` the
        goal, down. Folding and turning go in the order, and past the arm's own side if need be,
        that keeps the arm off the robot's column, head and other arm, and off the room."""
        c, s = self.ctrl, SIDE[hand]
        q0 = np.array([self.d.ctrl[a] for a in c.aids[s]])
        goal = np.asarray(goal, float)
        top = float(self.m.jnt_range[c.jids[s][0], 1])
        stow = self._home(hand)[2:5]
        side = -PARK_SWING if hand == "right" else PARK_SWING
        ways = []
        # at the height of the goal first: high up, the head is in the way
        for up in dict.fromkeys((min(goal[0] + above, top), min(max(q0[0], goal[0]) + above, top))):
            fold = lambda yaw, roll, lift=up: np.r_[lift, yaw, stow, roll]  # noqa: E731
            high, last = np.r_[up, q0[1:]], np.r_[up, goal[1:]]
            ways += [[high, fold(q0[1], q0[5]), fold(goal[1], goal[5]), last]]
            for out in (side, 1.6 * side):
                ways += [[high, fold(q0[1], q0[5]), fold(out, q0[5]), fold(goal[1], goal[5]), last],
                         [high, np.r_[up, out, q0[2:]], fold(out, q0[5]), fold(goal[1], goal[5]), last],
                         [high, np.r_[up, out, q0[2:]], fold(out, q0[5]), np.r_[up, out, goal[2:]], last]]
        way = next((w for w in ways if self._arm_path_clear(hand, w)), None)
        if way is None and above:
            return c.move_joints(s, goal, seconds)
        for q in (way or ways[0]) + [goal]:
            turn = float(np.abs(q[1:] - np.array([self.d.ctrl[a] for a in c.aids[s]])[1:]).max())
            rise = abs(float(q[0] - self.d.ctrl[c.aids[s][0]]))
            if turn > 0.01 or rise > 0.005:
                self.move_joint_targets({hand: q}, max(0.4, turn / 2.0, rise / 0.35))
        for _ in range(20):  # the lift is slow: wait until the arm is there
            if np.abs(self.d.qpos[c.qadr[s]] - goal).max() < 0.01:
                break
            c.run(0.1)

    def _line_ok(self, hand, a, b, steps) -> bool:
        """Whether a pitch arm can take its hand straight from pose a to pose b in `steps` steps
        without folding over and without coming too close to the robot's own parts."""
        d2 = mujoco.MjData(self.m)
        d2.qpos[:] = self.d.qpos
        c = Controller(self.m, d2)
        for k in range(1, steps + 1):
            q, _, jump = self._ik(c, SIDE[hand], a[0] + k / steps * (b[0] - a[0]), _slerp(a[1], b[1], k / steps))
            d2.qpos[c.qadr[SIDE[hand]]] = q
            if jump > REFOLD or self.self_room(d2)[0] < SELF_GUARD:
                return False
        return True

    def _guard(self, qs):
        """The last line of defence against the robot pressing on itself: refuse arm joint
        targets that would leave less than SELF_GUARD between two of its own parts (unless
        they are already that close and the targets bring them no closer). Planning keeps
        SELF_ROOM, so this only trips when a move was not planned, or not as it is being
        made. A real robot would run the same check on every commanded pose."""
        if not hasattr(self, "_fk"):
            self._fk = mujoco.MjData(self.m)
        d2, c = self._fk, self.ctrl
        d2.qpos[:] = self.d.qpos
        for s in "rl":
            for a, q in zip(c.aids[s], c.qadr[s]):
                d2.qpos[q] = self.d.ctrl[a]
        now = self.self_room(d2)[0]
        for h, q in qs.items():
            d2.qpos[c.qadr[SIDE[h]]] = q
        room, who = self.self_room(d2)
        if room < SELF_GUARD and room < now - 0.0005:
            self.refused = {"between": list(who), "room_mm": round(room * 1000, 1), "at_s": round(float(self.d.time), 2)}
            raise SelfContactRefused(f"{who[0]} and {who[1]} would be {room * 1000:.1f} mm apart")

    # ------------------------------------------------------------------ straight down and up
    def plan_down(self, hand, options, ignore=(), carried=(), stats=None, floor_points=None, avoid=()):
        """Where to stand to reach straight down (see reach.plan_down)."""
        from .reach import plan_down

        return plan_down(self, hand, options, ignore, carried, stats=stats, floor_points=floor_points, avoid=avoid)

    def back_out(self, legs: int = 2) -> bool:
        """Undo the last legs of the last drive: the way in was clear, so it is a way out when
        the planner finds none from here. False if there is none, or the base stalled."""
        last = self.last_drive or {}
        if not last.get("arrived") or not last.get("route"):
            return False
        poses = [last["from"], *last["route"]]
        if np.hypot(*(np.array(self.base_pose()[:2]) - poses[-1][:2])) > 0.03:
            return False
        way, here = poses[-2::-1][:legs], tuple(self.base_pose())
        start, prev = self.near_things(here), here
        for q in way:  # something may have been set down in it since
            for t in np.linspace(0, 1, 9)[1:]:
                p = (prev[0] + t * (q[0] - prev[0]), prev[1] + t * (q[1] - prev[1]), prev[2] + t * _wrap(q[2] - prev[2]))
                if any(dist < min(0.003, start.get(k, 1.0) - 0.002) for k, dist in self.near_things(p).items()):
                    return False
            prev = q
        self.last_drive = None
        self.planned = {}
        return all(self._drive_leg(*q) is None for q in way)

    def arm_way(self, hand, plan, z, base=None, held=(), room=CLEARANCE, along=()):
        """Joint waypoints to the planned shape with the TCP at height z: up first, then across,
        then down, whichever clear way is lowest; None if none is clear. With `base`, as if
        the base stood there."""
        c, s = self.ctrl, SIDE[hand]
        cur = np.array([self.d.ctrl[a] for a in c.aids[s]])
        end = np.r_[z - plan["z0"], plan["q"]]
        top = float(self.m.jnt_range[c.jids[s][0]][1]) - 0.005
        end[0] = min(end[0], top)
        low = max(cur[0], end[0])
        for up in dict.fromkeys(min(u, top) for u in (low, low + 0.15, low + 0.35, top)):
            way = [np.r_[up, cur[1:]], np.r_[up, end[1:]], end]
            if self._arm_path_clear(hand, way, n=14, base=base, held=held, room=room, along=along):
                return way
        return None

    def shape_arm(self, hand, plan, z, seconds=1.6, held=()) -> bool:
        """Take the arm to the planned shape with the TCP at height z (see arm_way). False,
        without moving, if there is no clear way."""
        steps = self._shape_steps(hand, plan, z, seconds, held)
        if steps is None:
            return False
        for q, secs in steps:
            self.move_joint_targets({hand: q}, secs)
        self.ctrl.run(0.15)
        self.planned.pop(hand, None)
        self.parked.discard(hand)
        return True

    def _shape_steps(self, hand, plan, z, seconds=1.6, held=(), base=None):
        """[(joint targets, seconds), ...] for shape_arm, as if the base stood at `base`; None if no way is clear."""
        way = self.arm_way(hand, plan, z, base=base, held=held)
        if way is None:  # things never end up quite where they were planned: accept a closer pass
            way = self.arm_way(hand, plan, z, base=base, held=held, room=0.005)
        if way is None:
            return None
        here, steps = np.array([self.d.ctrl[a] for a in self.ctrl.aids[SIDE[hand]]]), []
        for q, w in zip(way, (0.25, 0.5, 0.25)):
            if np.abs(q - here).max() > 1e-3:
                steps.append((q, max(abs(q[0] - here[0]) / 0.25, np.abs(q[1:] - here[1:]).max() / 1.2, w * seconds)))
                here = q
        return steps

    def raise_hand(self, hand, by: float) -> bool:
        """Straight up on the lift alone, arm shape kept. False, without moving, if there is
        no travel left or something is in the way."""
        c, s = self.ctrl, SIDE[hand]
        q = np.array([self.d.ctrl[a] for a in c.aids[s]])
        top = float(self.m.jnt_range[c.jids[s][0]][1]) - 0.005
        if q[0] + by > top + 1e-6 or not self._arm_path_clear(hand, [np.r_[q[0] + by, q[1:]]]):
            return False
        q[0] += by
        self.move_joint_targets({hand: q}, by / 0.2)
        self.ctrl.run(0.15)
        self.planned.pop(hand, None)
        return True

    def highest(self, hand, plan, z, base_z=None):
        """The greatest TCP height up to z that the arm in the planned shape can rise to on its
        lift from where it is, within the lift's travel and SELF_ROOM off the robot's own parts."""
        s, d2 = SIDE[hand], mujoco.MjData(self.m)
        lo, hi = self.m.jnt_range[self.ctrl.jids[s][0]]
        now = float(self.d.ctrl[self.ctrl.aids[s][0]])
        top, best = min(z - plan["z0"], hi - 0.005), now
        for lift in np.arange(now, top + 0.02, 0.02):
            d2.qpos[:] = self.d.qpos
            d2.qpos[self.ctrl.qadr[s]] = np.r_[min(lift, top), plan["q"]]
            if self.self_room(d2)[0] < SELF_ROOM:
                break
            best = min(lift, top)
        return best + plan["z0"]

    def fold_arm(self, hand, seconds=1.6) -> bool:
        """An empty arm back to its ready pose, if there is a clear way (False, not moved, if not)."""
        q = self._home(hand, max(1.0, float(self.d.ctrl[self.ctrl.aids[SIDE[hand]][0]])))
        return self.shape_arm(hand, {"z0": 0.0, "q": q[1:]}, q[0], seconds)

    def carry_shape(self, hand, held_radius=0.12):
        """An arm shape with the hand straight down and drawn in close to the base, for driving
        with something in it (a plan for shape_arm). See reach.carry_shape."""
        from .reach import carry_shape

        return carry_shape(self, hand, held_radius)

    def move_down_up(self, hand, plan, z, seconds=1.0, settle=0.15, goal=None):
        """Bring the hand to TCP height z with the arm in the planned shape (see plan_down):
        only the lift moves if the arm is in it already. With `goal` (x, y), re-aim once
        there. Returns the position error (m), or None without a goal."""
        q = np.r_[z - plan["z0"], plan["q"]]
        self._guard({hand: q})
        self.move_joint_targets({hand: q}, seconds)
        self.ctrl.run(settle)
        self.planned.pop(hand, None)
        if goal is None:
            return None
        want = np.array([goal[0], goal[1], z])
        cols = [self.m.joint(f"joint_{SIDE[hand]}{k}").dofadr[0] for k in "123456"]
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(4):  # small steps along the arm's own Jacobian, keeping the hand's direction
            p, R = self.tcp_pose(hand)
            e = want - p
            if np.linalg.norm(e) < 0.002:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.m.site(f"{SIDE[hand]}_tcp").id)
            tip = np.cross(R[:, 2], [0, 0, -1.0])
            J = np.vstack([jp[:, cols], 0.2 * jr[:, cols]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.r_[np.clip(e, -0.03, 0.03), 0.2 * tip])
            now = np.array([self.d.ctrl[a] for a in self.ctrl.aids[SIDE[hand]]])
            # all joints slowed alike: with each one cut off by itself, a folded elbow sent the hand 25 cm off instead of 1 cm nearer
            cmd = now + dq * min(1.0, 0.15 / max(1e-9, float(np.abs(dq).max())))
            lo, hi = self.m.jnt_range[self.ctrl.jids[SIDE[hand]]].T
            cmd = np.clip(cmd, lo, hi)
            try:
                self._guard({hand: cmd})
            except SelfContactRefused:
                break  # near enough: aiming better would press the arm on the robot itself
            self.move_joint_targets({hand: cmd}, 0.25)
            self.ctrl.run(0.1)
            if np.linalg.norm(want - self.tcp_pose(hand)[0]) > np.linalg.norm(e) + 0.002:  # worse than before: back
                self.move_joint_targets({hand: now}, 0.25)
                self.ctrl.run(0.1)
                break
        return float(np.linalg.norm(want - self.tcp_pose(hand)[0]))

    def _home(self, hand, lift=1.0):
        q = variants.HOME["pitch" if self.ctrl.pitch_arm else "scara"]
        return np.array([lift] + [q.get(f"{SIDE[hand]}{k}", 0.0) for k in "23456"])

    def retract(self, lift: float = 1.0, seconds: float = 2.5, keep=()) -> dict:
        """Raise both hands straight up (lift joints only), then fold the arms to the carry
        pose. Done in joint space, so it cannot fail on IK. An arm that was parked at its
        side swings back in after the other one has folded, unless something is in its way:
        then it stays parked. Hands in `keep` stay as they
        are. Returns joint error per hand."""
        hands = [h for h in self.hands if h not in keep]
        c, d, m = self.ctrl, self.d, self.m
        cur = {h: np.array([d.ctrl[a] for a in c.aids[SIDE[h]]]) for h in hands}
        up = {h: np.r_[max(lift, q[0]) if lift is None else lift, q[1:]] for h, q in cur.items()}
        self.move_joint_targets(up, seconds * 0.4)
        home = {h: self._home(h, lift) for h in hands}
        parked = [h for h in hands if h in self.parked]
        first = {h: q for h, q in home.items() if h not in parked}
        if first and self.folding_arms:
            for h, q in first.items():
                self._fold_over(h, q, seconds, above=0.0)
        elif first:
            self.move_joint_targets(first, seconds * 0.6)
        back = {h: home[h] for h in parked if self._arm_path_clear(h, [home[h]])}
        if back:
            self.move_joint_targets(back, seconds * 0.5)
        self.parked -= set(back)  # an arm with something in its way stays parked (see can_unpark)
        self.ctrl.run(0.3)
        self.planned = {h: p for h, p in self.planned.items() if h in keep}
        return {h: float(np.abs(np.array([d.qpos[a] for a in c.qadr[SIDE[h]]]) - home[h]).max()) for h in hands}

    def arm_to(self, hand, q, slow=1.0, timeout=4.0) -> bool:
        """A big arm move to joint values q that keeps clear of the robot itself, of what stands
        around, and of what the hand holds (robot/aharobot/planning.py). Animals are not planned
        round, as they move: the guard watches them on the way. False, without moving, if no way was found."""
        from planning import ArmPlanner

        if not hasattr(self, "_arm_planner"):
            self._arm_planner = ArmPlanner(self.ctrl)
            for b in self._animals():
                self._arm_planner.solid &= ~np.isin(self.m.geom_bodyid, list(g.subtree(self.m, b)))
        P, side = self._arm_planner, SIDE[hand]
        P.timeout = timeout
        now = np.array([self.d.ctrl[a] for a in self.ctrl.aids[side]])
        path = P.plan(side, np.asarray(q, float), q_start=now)
        if path is None:
            self.last_unreachable = f"arm_to: {P.last['why']}"
            return False
        share = P.HELD_SPEED if P.last.get("held") else 1.0
        for a, b in zip(path, path[1:]):
            secs = float(np.max(np.abs(b - a) / P.V_MAX)) * (np.pi / 2) / share * slow
            if secs > 1e-3:
                self.move_joint_targets({hand: b}, max(0.1, secs))
        self.planned.pop(hand, None)
        return True

    def _arm_path_clear(self, hand, waypoints, n=8, base=None, held=(), room=CLEARANCE, self_gap=None, along=()):
        """Whether one arm can move through joint waypoints (straight lines between them,
        base and the other arm still) without coming within CLEARANCE of anything,
        itself and the other arm included. With `base`, as if the base stood there. `held`:
        the bodies the hand holds, which move with it and are checked too (not against
        that hand). `along`: what the other hand holds, which goes with the base."""
        m = self.m
        mc, dc = self._checker()
        with_base = self._moving(tuple(along))[1] if along and base is not None else []
        if not held and self.big_item is not None and self.big_item[0] == hand:
            held = (self.big_item[1],)
        mask, _ = self._moving(())
        held = tuple(n for n in held if n)
        mine, adrs = self._moving(held) if held else (mask, [])
        site = m.site(f"{SIDE[hand]}_tcp").id
        T0 = self.d.site_xpos[site].copy(), self.d.site_xmat[site].reshape(3, 3).copy()
        hand_bodies = {m.body(f"link_{SIDE[hand]}{k}").id for k in ("5", "6", "7l", "7r")}
        held_geom = mine & ~mask
        adr = self.ctrl.qadr[SIDE[hand]]
        q = np.array([self.d.ctrl[a] for a in self.ctrl.aids[SIDE[hand]]])

        def near(qa):
            dc.qpos[:] = self.d.qpos
            dc.qpos[adr] = qa
            if base is not None:
                g._set_base(mc, dc, *base)
                self._with_base(dc, with_base, base)
            mujoco.mj_kinematics(mc, dc)
            if adrs:
                Rm = dc.site_xmat[site].reshape(3, 3) @ T0[1].T
                qm, q0 = np.zeros(4), np.zeros(4)
                mujoco.mju_mat2Quat(qm, Rm.reshape(9))
                for a in adrs:
                    dc.qpos[a:a + 3] = dc.site_xpos[site] + Rm @ (self.d.qpos[a:a + 3] - T0[0])
                    mujoco.mju_mulQuat(q0, qm, self.d.qpos[a + 3:a + 7])
                    dc.qpos[a + 3:a + 7] = q0
                mujoco.mj_kinematics(mc, dc)
            mujoco.mj_collision(mc, dc)
            out = {}
            for i in range(dc.ncon):
                con = dc.contact[i]
                own = mask[con.geom1] and mask[con.geom2] and self_gap is not None
                if con.dist >= (self_gap if own else room) or not (mine[con.geom1] or mine[con.geom2]):
                    continue
                h1, h2 = held_geom[con.geom1], held_geom[con.geom2]
                if (h1 and h2) or (h1 and m.geom_bodyid[con.geom2] in hand_bodies) or (h2 and m.geom_bodyid[con.geom1] in hand_bodies):
                    continue
                if self._is_plane[con.geom1] or self._is_plane[con.geom2]:
                    continue
                b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
                p1, p2 = self.describe_body(b1), self.describe_body(b2)
                if p1 == p2 and p1 is not None and "gripper" in p1:
                    continue  # the two fingers of one gripper
                k = (int(con.geom1), int(con.geom2))
                out[k] = min(out.get(k, 1.0), float(con.dist))
            return out

        start = near(q)
        for i, target in enumerate(waypoints):
            # close enough together that nothing slips through between two of them
            steps = max(n, int(np.ceil(np.abs(np.asarray(target) - q)[1:].max() / 0.07)))
            for t in np.linspace(0, 1, steps + 1)[1:]:
                for k, dist in near(q + t * (np.asarray(target) - q)).items():
                    own = mask[k[0]] and mask[k[1]]  # the arm lags its commands: no closer to the robot itself
                    if dist < start.get(k, 1.0) - (0.001 if own else 0.005):
                        self.arm_block = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in k] + [round(dist, 3)]
                        return False
            q = np.asarray(target, float)
        return True

    def level_swing(self, hand, q, rel_R, base, most=25.0) -> bool:
        """Whether turning all joints at once to q keeps what the hand holds within `most` degrees of
        level (rel_R: the hand's turn in the held thing's frame) and clear of everything, with the base at `base`."""
        d2, side = mujoco.MjData(self.m), SIDE[hand]
        d2.qpos[:] = self.d.qpos
        g._set_base(self.m, d2, *base)
        q0 = np.array([self.d.ctrl[a] for a in self.ctrl.aids[side]])
        for t in np.linspace(0, 1, 13):
            d2.qpos[self.ctrl.qadr[side]] = q0 + t * (np.asarray(q) - q0)
            mujoco.mj_kinematics(self.m, d2)
            up = (g.tcp_pose(self.m, d2, side)[1] @ np.asarray(rel_R).T)[2, 2]
            if up < np.cos(np.radians(most)):
                return False
        return self._arm_path_clear(hand, [np.asarray(q, float)], n=16, base=base)

    def can_unpark(self, hand, base=None) -> bool:
        if hand not in self.parked:
            return True
        return self._arm_path_clear(hand, [self._home(hand)], base=base)

    def park(self, hand, seconds=1.5) -> bool:
        """Fold an idle arm as for carrying and swing it out to its own side, so that its
        hand no longer hangs in front of the robot where the other arm works (folded in
        front, the hand sits a few cm above the other arm's links when that arm works
        lower down, and gets hit when it comes up). Returns False, without moving, if the
        way there is not clear. retract() brings it back."""
        if hand in self.parked:
            return True
        c = self.ctrl
        cur = np.array([self.d.ctrl[a] for a in c.aids[SIDE[hand]]])
        lift = max(float(cur[0]), 1.0)
        up, home = np.r_[lift, cur[1:]], self._home(hand, lift)
        side = home.copy()
        side[1] = -PARK_SWING if hand == "right" else PARK_SWING
        if not self._arm_path_clear(hand, [up, home, side]):
            if not self.swing_to_pose(hand, None, seconds * 1.5, joints=side):  # another way there, over some other arm shape
                return False
            self.parked.add(hand)
            return True
        self.move_joint_targets({hand: up}, seconds * 0.3)
        self.move_joint_targets({hand: home}, seconds * 0.4)
        self.move_joint_targets({hand: side}, seconds * 0.6)
        self.ctrl.run(0.2)
        self.planned.pop(hand, None)
        self.parked.add(hand)
        return True

    def set_gripper(self, hand, opening, seconds=0.6):
        g.set_gripper(self.ctrl, SIDE[hand], opening / 2, seconds)

    def close_gripper(self, hand, squeeze=True, speed=CLOSE_SPEED):
        """Close on whatever is between the fingers, each finger at no more than `speed`
        m/s. squeeze=True goes on past closed, so that the grip force reaches the
        actuator's limit even on thin objects.

        The speed limit matters in simulation and on hardware: commanded shut in one step,
        the simulated fingers arrive fast enough to end up inside a 1 mm steel tab, and the
        contact forces that push them out again (over 1 kN) shove the whole robot back."""
        name = f"{SIDE[hand]}_gripper"
        a = self.m.actuator(name).id
        start, goal = float(self.d.ctrl[a]), (-SQUEEZE if squeeze else 0.0)
        chunk = 0.02
        n = max(1, int(np.ceil(abs(start - goal) / (speed * chunk))))
        for cmd in np.linspace(start, goal, n + 1)[1:]:
            self.ctrl.set(name, float(cmd))
            self.ctrl.run(chunk)
        self.ctrl.run(0.3)
        return self.gripper_opening(hand)

    def wait(self, seconds):
        self.ctrl.run(seconds)


def slerp(R0, R1, t):
    """The rotation a fraction t of the way from R0 to R1."""
    return _slerp(R0, R1, t)


def _slerp(R0, R1, t):
    """Rotation interpolation via axis-angle of R0^T R1."""
    Rd = R0.T @ R1
    ang = np.arccos(np.clip((np.trace(Rd) - 1) / 2, -1, 1))
    ax = np.array([Rd[2, 1] - Rd[1, 2], Rd[0, 2] - Rd[2, 0], Rd[1, 0] - Rd[0, 1]])
    # A pose reached by many small turns is off by rounding: its trace can then tell of a tiny angle where
    # there is no axis to turn about, and dividing by that gave commands that were not numbers.
    if ang < 1e-6 or np.linalg.norm(ax) < 1e-9:
        return R1 if t >= 1 else R0
    return R0 @ g.rot_about(ax, t * ang)


def attach_aharobot(scene_xml: str, wrist_limit: float | None = 0.875 * np.pi, probe: bool = True,
                    robot: str = "stock", robot_parts=()) -> mujoco.MjModel:
    """Scene + robot (a name from robot/aharobot/variants.py). wrist_limit widens joint 6 of
    the stock arms to what AhaRobot's own arm controller allows (+-157.5 deg; the URDF says
    +-90). probe adds the measuring box that clearance_to_box needs (it takes no part in the
    physics). robot_parts: functions that take the robot's MjSpec and bolt something onto it."""
    child = variants.make_spec(robot, wrist_limit=wrist_limit)
    for add in robot_parts:
        add(child)
    # Let the gripper be commanded past closed, so it squeezes thin things (a 1 mm sheet)
    # with up to its force limit instead of the ~2 N a 1 mm position error gives. The real
    # servo would do the same with its target set past the contact point.
    for a in ("r_gripper", "l_gripper"):
        child.actuator(a).ctrlrange = [-SQUEEZE, child.actuator(a).ctrlrange[1]]
    parent = mujoco.MjSpec.from_string(scene_xml)
    parent.worldbody.add_frame().attach_body(child.body("base_link"), "", "")
    variants.draw_near(parent)
    # A box that touches nothing and is not drawn, added last so that no other body or geom
    # changes its number. clearance_to_box resizes and places it to measure distances.
    if probe:
        body = parent.worldbody.add_body(name=PROBE, pos=[0, 0, -5])
        body.add_geom(name=PROBE, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.01, 0.01], contype=0, conaffinity=0,
                      rgba=[0, 0, 0, 0], group=4, mass=0)
    return parent.compile()


def set_home(m, d, base, robot: str = "stock"):
    """Arms in the ready pose, base at (x, y, yaw)."""
    variants.set_home(m, d, robot, base)
