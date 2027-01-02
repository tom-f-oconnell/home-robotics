"""The simulated model of our own robot, written from plain shapes: no meshes, and nothing of AhaRobot's.

    python robot/own/model.py            # weights, outsides, and how often its own parts are in each other's way
    python robot/own/model.py --picture robot.png

Places, ranges and weights come from sizes.toml, the base's shapes from robot/cad/mast/sizes.py. robot/aharobot/variants.py knows this robot
as "own", with the same names of joints, actuators, cameras and bodies as the others, so that every chore takes it.

Each part is drawn twice: what collides (group 3, simple and a little too big) and what is seen (group 2).
Lengths here are in metres unless a name ends in _mm.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[1:1] = [str(p) for p in (HERE, HERE.parent) if str(p) not in sys.path]
import sizes as Z  # noqa: E402
from cad.mast import sizes as B  # noqa: E402
from cad.mast import tipping  # noqa: E402

G = mujoco.mjtGeom
MM = 0.001
# what things look like
PRINT, METAL, DARK, RUBBER, WOOD, BOUGHT = (0.90, 0.91, 0.93, 1), (0.72, 0.74, 0.77, 1), (0.13, 0.14, 0.16, 1), (0.08, 0.08, 0.09, 1), (0.80, 0.66, 0.46, 1), (0.35, 0.38, 0.43, 1)
ORANGE = (0.93, 0.55, 0.20, 1)

# --- how the motors are simulated. Position gains, damping and the rotors' inertia are estimates
LIFT = dict(kp=20000.0, damping=400.0, armature=0.0)
TWO = dict(kp=150.0, damping=3.0, armature=0.04)  # two servos on one joint
ONE = dict(kp=80.0, damping=1.0, armature=0.02)
HEAD = dict(kp=20.0, damping=0.3, armature=0.02)
FINGER = dict(kp=2000.0, damping=20.0, armature=0.0)
SERVO_NM = 2.94

# --- collision
ARM_FRICTION, FINGER_FRICTION = (0.8, 0.02, 0.001), (1.5, 0.02, 0.001)
FLOOR_GAP = 0.03  # nothing of the base collides below this: the simulated base slides on a plane, and its wheels roll over what is lower


def frame(x, y, z):
    """Quaternion of the frame with these three axes."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).astype(float).ravel())
    return q


def along(v):
    """Quaternion that turns z along v."""
    q = np.zeros(4)
    mujoco.mju_quatZ2Vec(q, np.asarray(v, float) / np.linalg.norm(v))
    return q


class Part:
    """Adds shapes to one body. Boxes by their two corners, rods by their ends; mm in, metres out."""

    def __init__(self, body, name, friction=ARM_FRICTION):
        self.b, self.name, self.friction, self.n = body, name, friction, 0
        self.solid = []

    def _add(self, kind, size, pos, quat, colour, hit, seen, name, mesh=None):
        made = []
        if seen:
            made.append((None, 2, 0))
        if hit:
            made.append((name or f"{self.name}_{self.n}", 3, 1))
            self.n += not name
        for nm, group, c in made:
            g = self.b.add_geom()
            g.type, g.pos, g.quat, g.group, g.contype, g.conaffinity, g.mass = kind, pos, quat, group, c, c, 0.0
            if mesh:
                g.meshname = mesh
            else:
                g.size = [*size, *[0] * (3 - len(size))]
            g.rgba = colour if group == 2 else (0.3, 0.6, 0.9, 0.4)
            if nm:
                g.name, g.friction = nm, self.friction
                self.solid.append(g)
        return self

    def box(self, lo, hi, colour=PRINT, hit=True, seen=True, name=None):
        lo, hi = np.array(lo, float) * MM, np.array(hi, float) * MM
        return self._add(G.mjGEOM_BOX, abs(hi - lo) / 2, (lo + hi) / 2, [1, 0, 0, 0], colour, hit, seen, name)

    def rod(self, a, b, r, colour=METAL, hit=True, seen=True, name=None, round_ends=False):
        a, b = np.array(a, float) * MM, np.array(b, float) * MM
        kind = G.mjGEOM_CAPSULE if round_ends else G.mjGEOM_CYLINDER
        return self._add(kind, [r * MM, np.linalg.norm(b - a) / 2], (a + b) / 2, along(b - a), colour, hit, seen, name)

    def bar(self, a, b, w, colour=METAL, hit=True, seen=True, name=None):
        """A square bar between two points."""
        a, b = np.array(a, float) * MM, np.array(b, float) * MM
        return self._add(G.mjGEOM_BOX, [w * MM / 2, w * MM / 2, np.linalg.norm(b - a) / 2], (a + b) / 2, along(b - a), colour, hit, seen, name)

    def hull(self, spec, points, colour=PRINT, hit=True, seen=True, name=None):
        """A convex block by its corners. Drawn with sharp edges."""
        mesh = spec.add_mesh()
        mesh.name = f"{name or self.name + '_' + str(self.n)}_shape"
        mesh.uservert = (np.array(points, float) * MM).ravel().tolist()
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX
        return self._add(G.mjGEOM_MESH, [], [0, 0, 0], [1, 0, 0, 0], colour, hit, seen, name, mesh.name)

    def weigh(self, kg):
        """Shares the weight over the collision shapes by their volume (meshes: by their outside box)."""
        vol = []
        for g in self.solid:
            s = np.array(g.size)
            if g.type == G.mjGEOM_BOX:
                vol.append(8 * s.prod())
            elif g.type == G.mjGEOM_MESH:
                v = np.array(self.b_mesh(g)).reshape(-1, 3)
                vol.append(np.ptp(v, axis=0).prod() * 0.8)
            else:
                vol.append(np.pi * s[0] ** 2 * 2 * s[1])
        for g, v in zip(self.solid, vol):
            g.mass = kg * v / sum(vol)

    def b_mesh(self, g):
        return self.spec.mesh(g.meshname).uservert


def hinge(body, name, rng, how, torque, axis=(0, 0, 1)):
    j = body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis, range=np.radians(rng), limited=True)
    j.damping, j.armature, j.frictionloss = [how["damping"], 0, 0], how["armature"], 0.02
    j.actfrclimited, j.actfrcrange = True, [-torque, torque]


def slide(body, name, rng, how, force):
    j = body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], range=rng, limited=True)
    j.damping, j.armature, j.frictionloss = [how["damping"], 0, 0], how["armature"], 0.02
    j.actfrclimited, j.actfrcrange = True, [-force, force]


def servo(spec, name, joint, rng, kp, force):
    a = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.set_to_position(kp=kp)
    a.ctrlrange, a.ctrllimited, a.forcerange, a.forcelimited = rng, True, [-force, force], True


# ---------------------------------------------------------------------- base and mast
def clipped_wheel(r, y0, y1, n=28):
    """Corners (mm) of a wheel without what is below FLOOR_GAP."""
    low = FLOOR_GAP / MM
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    line = [(r * np.cos(t), max(r + r * np.sin(t), low)) for t in a]
    w = np.sqrt(r ** 2 - (r - low) ** 2)
    line = [p for p in line if p[1] > low] + [(w, low), (-w, low)]
    return [(x, y, z) for x, z in line for y in (y0, y1)]


def _base(spec):
    b = spec.worldbody.add_body(name="base_link")
    for n, axis, kind in (("base_x", (1, 0, 0), "SLIDE"), ("base_y", (0, 1, 0), "SLIDE"), ("base_yaw", (0, 0, 1), "HINGE")):
        b.add_joint(name=n, type=getattr(mujoco.mjtJoint, f"mjJNT_{kind}"), axis=axis)
    p = Part(b, "base")
    half, rail, z0, z1 = B.TUBE / 2, B.RAIL_Y, B.RAIL_Z0, B.RAIL_Z1
    # the frame, drawn bar by bar; what collides is one block with the battery and the boards on it
    for s in (1, -1):
        p.box((B.RAIL_X0, s * rail - 15, z0), (B.RAIL_X1, s * rail + 15, z1), METAL, hit=False)
        p.rod((0, s * (B.WHEEL_Y - B.WHEEL_W / 2), B.WHEEL_R), (0, s * (B.WHEEL_Y + B.WHEEL_W / 2), B.WHEEL_R), B.WHEEL_R, RUBBER, hit=False)
        p.rod((0, s * (B.WHEEL_Y + B.WHEEL_W / 2 - 1), B.WHEEL_R), (0, s * (B.WHEEL_Y + B.WHEEL_W / 2 + 0.5), B.WHEEL_R), 55, METAL, hit=False)
        p.hull(spec, clipped_wheel(B.WHEEL_R, *sorted((s * 210.0, s * (B.WHEEL_Y + B.WHEEL_W / 2)))), seen=False, name=f"base_wheel_{'l' if s > 0 else 'r'}")
        x, y = B.AXIS_X - 35, s * B.CASTER_Y
        p.rod((x, y - 16, 62.5), (x, y + 16, 62.5), 62.5, RUBBER, hit=False)
        p.box((B.AXIS_X - 32, y - 24, 62), (B.AXIS_X + 32, y + 24, 150), DARK, hit=False)
        p.bar(np.array(B.STRUT_TOP) * (1, s, 1), np.array(B.STRUT_FOOT) * (1, s, 1), 20, METAL, name=f"base_strut_{'l' if s > 0 else 'r'}")
        p.box((-B.RAIL_W / 2, s * half, B.MRAIL_Z0), (B.RAIL_W / 2, s * (half + B.RAIL_H), B.MRAIL_Z1), METAL, hit=False)
        p.rod((-half - T_ - B.MOTOR_L, s * B.MOTOR_Y, B.MOTOR_Z), (-half - T_, s * B.MOTOR_Y, B.MOTOR_Z), B.MOTOR / 2, DARK, hit=False)
    for x in B.CROSS_X:
        p.box((x - 15, -B.CROSS_L / 2, z0), (x + 15, B.CROSS_L / 2, z1), METAL, hit=False)
    bw, bx0, bx1, bt = B.BATTERY[1] / 2, B.BATTERY_X1 - B.BATTERY[0], B.BATTERY_X1, B.BATTERY_Z0 + B.BATTERY[2]
    p.box((bx0, -bw, B.BATTERY_Z0), (bx1, bw, bt), BOUGHT, hit=False)
    boards = B.ELECTRONICS["boards"]
    for x0, x1, y0, y1 in boards.values():
        p.box((x0, y0, z1), (x1, y1, z1 + 9), WOOD, hit=False)
    tall = 0.0
    for board, x, y, size in B.ELECTRONICS["things"].values():
        p.box((x - size[0] / 2, y - size[1] / 2, z1 + 9), (x + size[0] / 2, y + size[1] / 2, z1 + 9 + size[2]), DARK, hit=False)
        tall = max(tall, z1 + 9 + size[2])
    p.box((B.RAIL_X0, -rail - 15, B.FOOT_Z0), (half + T_ + 14, rail + 15, z1), seen=False, name="base_chassis")
    p.box((B.RAIL_X0, -rail - 15, z1), (-76, rail + 15, tall), seen=False, name="base_rear_deck")
    p.box((bx0, -bw, tall), (bx1, bw, bt), seen=False, name="base_battery")
    # the pivoting axle, and room for its casters as they trail
    p.box((B.AXIS_X - 30, -228, 156), (B.AXIS_X + 30, 228, 186), METAL, hit=False)
    p.box((B.AXIS_X - 98, -228, FLOOR_GAP / MM), (B.RAIL_X0, 228, 186), seen=False, name="base_axle")
    p.rod((B.AXIS_X - 30, 0, B.SHAFT_Z), (B.AXIS_X + 170, 0, B.SHAFT_Z), 10, METAL, hit=False)
    # mast, with both rails
    p.box((-half, -half, B.TUBE_Z0), (half, half, B.TUBE_Z1), METAL, name="base_column")
    p.box((-B.BLOCK_W / 2, -half - B.RAIL_H, z1), (B.BLOCK_W / 2, half + B.RAIL_H, B.MRAIL_Z1), seen=False, name="base_rails")
    p.box((-half - T_, -B.FOOT_W / 2, B.FOOT_Z0), (-half, B.FOOT_W / 2, B.FOOT_STEP), METAL, hit=False)
    p.box((half, -B.FRONT_W / 2, B.FOOT_Z0), (half + T_, B.FRONT_W / 2, B.FOOT_STEP), METAL, hit=False)
    top0, top1 = 1742.0, 1862.0  # the two plates that carry the belts' idlers
    for x in (-half - T_, half):
        p.box((x, -B.FRONT_W / 2, B.TUBE_Z1), (x + T_, B.FRONT_W / 2, top1), METAL, hit=False)
        p.box((x, -half, top0), (x + T_, half, B.TUBE_Z1), METAL, hit=False)
    p.box((-half - T_ - 8, -B.FRONT_W / 2, B.TUBE_Z1), (half + T_ + 8, B.FRONT_W / 2, top1 + 2), seen=False, name="base_head_mount")
    b.add_camera(name="base_cam", pos=[0.087, 0, 0.17], xyaxes=[0, -1, 0, 0.169182, 0, 0.985585], fovy=60)
    b.add_site(name="base_center", pos=[-0.25, 0, 0.02], size=[0.01] * 3, group=4)
    parts = {k: v for k, v in tipping.parts().items() if k != "cover"}  # the cover brings its own weight
    kg, com = tipping.total(list(parts.values()))
    b.explicitinertial, b.mass, b.ipos = True, kg, com
    at = [(k, np.array(c) - com) for k, c in parts.values()]
    b.inertia = [max(sum(k * (c @ c - c[i] ** 2) for k, c in at) + add, 0.01) for i, add in enumerate((1.2, 1.5, 1.2))]  # est.: the parts' own size
    return b


T_ = B.T


# ---------------------------------------------------------------------- arms
def _servo(p, at, axis, length, hit=False):
    """An STS3215 by its output axis: at: middle of its body along `axis` (0, 1, 2), length: the way the long side goes from the axis, +-(axis)."""
    lo, hi = np.array(at, float), np.array(at, float)
    lo[axis] -= B.SERVO[2] / 2
    hi[axis] += B.SERVO[2] / 2
    way, sgn = length
    lo[way] += min(-sgn * B.SERVO_AXIS, sgn * (B.SERVO[0] - B.SERVO_AXIS))
    hi[way] += max(-sgn * B.SERVO_AXIS, sgn * (B.SERVO[0] - B.SERVO_AXIS))
    k = 3 - axis - way
    lo[k] -= B.SERVO[1] / 2
    hi[k] += B.SERVO[1] / 2
    p.box(lo, hi, DARK, hit=hit)


def _arm(spec, base, s, hand):
    """One arm. In each link's own axes: 1: x outwards, z up. 2 and 3: x along the arm, z up. 4: x ahead, z down, from the wrist's middle.
    5: z along the axis it bends about, x down. 6: z out of the hand, x down."""
    w, out = Z.side(s), np.array([0, Z.side(s), 0])
    arm, hb, m = Z.arm, Z.base, Z.mass
    up = np.array([0, 0, 1])
    face, _ = Z.arm_face(s), None
    x0, _, z = Z.shoulder(s)
    l1 = base.add_body(name=f"link_{s}1", pos=np.array([x0, face, z]) * MM, quat=frame(out, np.cross(up, out), up))
    top = hb.lift_travel * MM
    slide(l1, f"joint_{s}1", [0, top], LIFT, hb.lift_force)
    p = Part(l1, f"link_{s}1")
    down = -Z.post(s) - arm.plane_dz  # the carriage's middle, from the arm's
    plate_out = -(arm.sensor_out + (arm.post_thick if s == "l" else 0))  # the carriage's face
    cw, ch, ct = hb.carriage_plate
    p.box((plate_out - ct, -cw / 2, down - ch / 2), (plate_out, cw / 2, down + ch / 2), METAL)
    for k in (-1, 1):  # the two blocks on the mast's rail
        z_ = down + k * (B.BLOCK_GAP + B.BLOCK_L) / 2
        p.box((plate_out - ct - B.BLOCK_H + 4, -B.BLOCK_W / 2, z_ - B.BLOCK_L / 2), (plate_out - ct, B.BLOCK_W / 2, z_ + B.BLOCK_L / 2), DARK, hit=False)
    p.box((plate_out, -53, down - 86), (plate_out + arm.sensor_out, 53, down + 86), ORANGE, name=f"{s}_sensor_mount")
    if s == "l":
        for k, name in ((1, "l_riser"), (-1, "l_riser_2")):
            p.box((-arm.post_thick, k * 30 - 12.7, down - 85), (0, k * 30 + 12.7, 75), METAL, name=name)
    p.box((0, -40, -55), (6, 40, 55), PRINT)
    for k in (-1, 1):  # the fork that holds the shoulder's axis
        p.box((6, -22, k * 51 - 4), (arm.shoulder_out, 22, k * 51 + 4), PRINT)
        p.rod((arm.shoulder_out, 0, k * 51 - 4), (arm.shoulder_out, 0, k * 51 + 4), 22, PRINT)
    p.weigh(m.carriage + m.sensor_mount + (m.post if s == "l" else 0) + 0.15)

    a = np.radians(arm.upper_zero)  # the right arm turns to the left, the left one to the right
    l2 = l1.add_body(name=f"link_{s}2", pos=[arm.shoulder_out * MM, 0, 0], quat=[np.cos(a / 2), 0, 0, -w * np.sin(a / 2)])
    hinge(l2, f"joint_{s}2", arm.range_2, TWO, arm.torque_2)
    p = Part(l2, f"link_{s}2")
    L = arm.upper
    p.rod((0, 0, -46), (0, 0, 46), 24, PRINT)
    _servo(p, (0, 0, 24), 2, (0, 1))
    _servo(p, (0, 0, -24), 2, (0, 1))
    p.box((0, -16, -44), (62, 16, 44), PRINT)
    p.box((36, -10, -20), (L - 36, 10, 20), METAL)
    p.box((L - 62, -16, -44), (L - 30, 16, 44), PRINT)
    for k in (-1, 1):
        p.box((L - 62, -16, k * 48 - 4), (L, 16, k * 48 + 4), PRINT)
        p.rod((L, 0, k * 48 - 4), (L, 0, k * 48 + 4), 18, PRINT)
    p.weigh(m.upper_arm - 0.15)

    a = np.radians(arm.fore_zero)
    l3 = l2.add_body(name=f"link_{s}3", pos=[L * MM, 0, 0], quat=[np.cos(a / 2), 0, 0, -w * np.sin(a / 2)])
    hinge(l3, f"joint_{s}3", arm.range_3, TWO, arm.torque_3)
    p = Part(l3, f"link_{s}3")
    L = arm.fore
    p.rod((0, 0, -43), (0, 0, 43), 22, PRINT)
    p.box((0, -15, -40), (56, 15, 40), PRINT)
    _servo(p, (0, 0, 21), 2, (0, 1))
    _servo(p, (0, 0, -21), 2, (0, 1))
    p.box((40, -10, -20), (L - 24, 10, 20), METAL)
    p.box((L - 48, -17, -26), (L + 16, 17, 26), PRINT)
    _servo(p, (L, 0, -3), 2, (0, -1))
    p.weigh(m.forearm)

    drop = arm.wrist_drop
    l4 = l3.add_body(name=f"link_{s}4", pos=[L * MM, 0, -drop * MM], quat=frame((1, 0, 0), (0, -1, 0), (0, 0, -1)))
    hinge(l4, f"joint_{s}4", arm.range_4, ONE, arm.torque_456)
    p = Part(l4, f"link_{s}4")
    roof = -drop + 30  # z (down) of the fork's upper side, below the forearm
    p.rod((0, 0, roof), (0, 0, roof + 8), 20, PRINT)
    p.box((-16, -46, roof + 4), (16, 46, roof + 10), PRINT)
    p.box((-15, 26, roof + 4), (15, 31, 15), PRINT)  # the leg with the bend servo on its outside, which lies to the back
    p.box((-15, -46, roof + 4), (15, -41, 15), PRINT)
    p.box((w * 36, 31, -13), (-w * 12, 66, 13), DARK)
    p.weigh(m.wrist_4)

    l5 = l4.add_body(name=f"link_{s}5", quat=frame((0, 0, 1), (-1, 0, 0), (0, -1, 0)))
    hinge(l5, f"joint_{s}5", arm.range_5, ONE, arm.torque_456)
    p = Part(l5, f"link_{s}5")
    f = Z.wrist.face_z
    p.box((-15, w * (f - 1), -23), (15, -w * 8, 38), PRINT)  # holds the roll servo: its axis points to the hand, its body lies along the bend axis
    _servo(p, (0, w * (f - 4.5 - B.SERVO[2] / 2), 0), 1, (2, 1))
    p.weigh(m.wrist_5)

    l6 = l5.add_body(name=f"link_{s}6", quat=_to6(w))
    hinge(l6, f"joint_{s}6", arm.range_6, ONE, arm.torque_456)
    hand(spec, l6, s)


def _to6(w):
    """Link 6 in link 5's axes: x stays down; the right hand's z points ahead, the left one's back (its zero is turned half round)."""
    R5 = np.column_stack([(0, 0, -1), (-1, 0, 0), (0, 1, 0)]).astype(float)
    R6 = np.column_stack([(0, 0, -1), (0, -w, 0), (-w, 0, 0)]).astype(float)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (R5.T @ R6).ravel())
    return q


# ---------------------------------------------------------------------- hands
FINGER_AT = (0.078, 0.0, 0.195)  # the finger bodies' own zero in link 6, where the older hands have it, so that pads and hooks fit any of them


def plain_hand(spec, body, s):
    """A stand-in until the drawn hand is ready: a box with two straight fingers, its rails across, the wrist camera above."""
    h, m = Z.hand, Z.mass
    f = Z.wrist.face_z
    w, t, long = Z.room.hand_body
    p = Part(body, f"link_{s}6")
    p.box((-22, -22, f), (50, 22, f + 8), PRINT)
    p.box((46, -w / 2, f + 4), (46 + t - 12, w / 2, f + 52), PRINT)
    p.box((40, -30, f + 4), (46 + t - 12, 30, f + long - 10), PRINT)
    p.box((h.camera_x - 26, -19, h.camera_z - 44), (h.camera_x + 4, 19, h.camera_z - 6), DARK)
    p.weigh(m.hand - 2 * m.finger)
    tip = h.tcp_z + 15
    for k, sgn in (("r", 1), ("l", -1)):
        b = body.add_body(name=f"link_{s}7{k}", pos=FINGER_AT, quat=frame((0, 0, 1), (-1, 0, 0), (0, -1, 0)))
        slide(b, f"joint_{s}7{k}", [0, h.open_each * MM] if sgn > 0 else [-h.open_each * MM, 0], FINGER, 40.0)
        q = Part(b, f"link_{s}7{k}", FINGER_FRICTION)
        o = FINGER_AT[2] / MM  # finger axes: x out of the hand, y up (away from the roll axis is down), z the way this pair opens
        mid = (FINGER_AT[0] / MM) - h.tcp_x  # y of the fingers' middle
        root = f + 60 - o
        for name, x0, x1, t0, t1 in (("root", root, root + 40, 14, 14), ("blade", root + 40, tip - o - 12, 14, 8), ("tip", tip - o - 12, tip - o, 8, 3)):
            pts = [(x, mid + e * 10, sgn * z_) for x, th in ((x0, t0), (x1, t1)) for e in (-1, 1) for z_ in (0, th)]
            q.hull(spec, pts, (0.25, 0.27, 0.30, 1), name=f"link_{s}7{k}_{name}")
        q.spec = spec
        for g in q.solid:
            g.condim, g.priority, g.solref, g.solimp = 4, 1, [0.004, 1], [0.95, 0.99, 0.001, 0.5, 2]
        q.weigh(m.finger)


def _hand_common(spec, body, s):
    h = Z.hand
    body.add_site(name=f"{s}_tcp", pos=[h.tcp_x * MM, 0, h.tcp_z * MM], quat=frame((-1, 0, 0), (0, -1, 0), (0, 0, 1)), size=[0.008] * 3, group=4, rgba=[1, 0.2, 0.2, 1])
    t = np.radians(h.camera_tilt)
    body.add_camera(name=f"{s}_wrist_cam", pos=[h.camera_x * MM, 0, h.camera_z * MM], xyaxes=[0, -1, 0, -np.cos(t), 0, np.sin(t)], fovy=75)


# ---------------------------------------------------------------------- head
def _head(base):
    h = Z.head
    pan = base.add_body(name="link_head_pan", pos=[h.pan_x * MM, 0, h.tilt_z * MM], quat=frame((1, 0, 0), (0, -1, 0), (0, 0, -1)))
    hinge(pan, "joint_head_pan", h.pan_range, HEAD, SERVO_NM)
    p = Part(pan, "link_head_pan")
    x = h.tilt_x - h.pan_x
    p.rod((0, 0, 26), (0, 0, h.tilt_z - 1809), 17, PRINT, hit=False)
    p.box((x + B.SERVO_AXIS - B.SERVO[0] - 6, -21, -13), (x + B.SERVO_AXIS, 21, 13), DARK)
    p.box((-15, -21, 13), (68, 21, 24), PRINT)
    p.weigh(Z.mass.head * 0.5)
    lo, hi = h.tilt_range
    tilt = pan.add_body(name="link_head_tilt", pos=[x * MM, 0, 0], quat=frame((1, 0, 0), (0, 0, 1), (0, -1, 0)))
    zero = np.radians(h.tilt_down)
    j = np.radians(-np.array([hi, lo])) - zero  # positive is down
    hinge(tilt, "joint_head_tilt", np.degrees(j), HEAD, SERVO_NM)
    ahead, above = np.array([np.cos(zero), np.sin(zero), 0]), np.array([np.sin(zero), -np.cos(zero), 0])  # with the joint at 0
    d, w, t = h.camera
    lens = h.lens_ahead
    p = Part(tilt, "link_head_tilt")
    side = np.array([0, 0, 1.0])
    q = frame(ahead, np.cross(side, ahead), side)
    for a0, a1, across, tall, colour in ((lens - d, lens, w, t, DARK), (-8, lens - d, 52, 26, PRINT)):
        p._add(G.mjGEOM_BOX, [(a1 - a0) / 2 * MM, tall / 2 * MM, across / 2 * MM], ahead * (a0 + a1) / 2 * MM, q, colour, True, True, None)
    p.weigh(Z.mass.head * 0.5)
    tilt.add_camera(name="head_cam", pos=ahead * (lens + 1) * MM, xyaxes=[0, 0, -1, *above], fovy=70)


# ---------------------------------------------------------------------- everything
def spec(hand=plain_hand) -> mujoco.MjSpec:
    """The robot, standing where its base's joints put it. hand(spec, body, side) draws one hand on link 6."""
    s = mujoco.MjSpec()
    s.modelname = "own"
    s.compiler.degree = False
    s.compiler.autolimits = True
    s.option.integrator, s.option.cone, s.option.impratio = mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtCone.mjCONE_ELLIPTIC, 10
    base = _base(s)

    def both(sp, body, side):
        hand(sp, body, side)
        _hand_common(sp, body, side)

    for side in "rl":
        _arm(s, base, side, both)
    _head(base)
    for side in "rl":
        e = s.add_equality(name=f"{side}_gripper_mimic", type=mujoco.mjtEq.mjEQ_JOINT, name1=f"joint_{side}7l", name2=f"joint_{side}7r", objtype=mujoco.mjtObj.mjOBJ_JOINT)
        e.data[:5], e.solref = [0, -1, 0, 0, 0], [0.005, 1]
    for n, kv, c, f in (("base_x", 3000, 0.6, 2000), ("base_y", 3000, 0.6, 2000), ("base_yaw", 1000, 1.5, 1000)):
        a = s.add_actuator(name=n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_velocity(kv=kv)
        a.ctrlrange, a.ctrllimited, a.forcerange, a.forcelimited = [-c, c], True, [-f, f], True
    for side in "rl":
        servo(s, f"{side}1", f"joint_{side}1", [0, Z.base.lift_travel * MM], LIFT["kp"], Z.base.lift_force)
        for k, how, nm in ((2, TWO, Z.arm.torque_2), (3, TWO, Z.arm.torque_3), (4, ONE, Z.arm.torque_456), (5, ONE, Z.arm.torque_456), (6, ONE, Z.arm.torque_456)):
            servo(s, f"{side}{k}", f"joint_{side}{k}", np.radians(getattr(Z.arm, f"range_{k}")), how["kp"], nm)
        servo(s, f"{side}_gripper", f"joint_{side}7r", s.joint(f"joint_{side}7r").range, FINGER["kp"], 40.0)
    for n in ("head_pan", "head_tilt"):
        servo(s, n, f"joint_{n}", s.joint(f"joint_{n}").range, HEAD["kp"], SERVO_NM)
    for side in "rl":
        for kind, o in (("pos", mujoco.mjtSensor.mjSENS_FRAMEPOS), ("quat", mujoco.mjtSensor.mjSENS_FRAMEQUAT)):
            s.add_sensor(name=f"{side}_tcp_{kind}", type=o, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{side}_tcp")
    return s


def extent():
    """((x0, x1), (y0, y1)) of the base on the floor, m."""
    return ((B.AXIS_X - 98) * MM, B.WHEEL_R * MM), (-(B.WHEEL_Y + B.WHEEL_W / 2) * MM, (B.WHEEL_Y + B.WHEEL_W / 2) * MM)


# the cover of robot/cad/mast, for variants.py: left half of its outline from front to back; where its roof starts, its eaves and its ridge
COVER = tuple((x * MM, y * MM) for x, y in B.OUTLINE)
CONTACTS = tuple((x * MM, s * y * MM) for x, y in ((0, B.WHEEL_Y), (B.AXIS_X - 35, B.CASTER_Y)) for s in (1, -1))  # driven wheels, casters trailing
SHOULDER = tuple(c * MM for c in Z.shoulder('r')[:2])
ROOF = (B.ROOF_FRONT * MM, B.EAVES * MM, B.RIDGE * MM)


def in_the_way(n=3000, seed=0):
    """{pair of links: share of random arm poses, each arm alone, in which they overlap}."""
    m = spec().compile()
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    j = [m.joint(f"joint_{s}{k}") for s in "rl" for k in range(1, 7)]
    out = {}
    for _ in range(n):
        for q in j:
            d.qpos[q.qposadr[0]] = rng.uniform(*q.range)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_collision(m, d)
        for pair in {tuple(sorted(m.body(m.geom_bodyid[g]).name for g in c.geom)) for c in d.contact[:d.ncon] if c.dist < 0}:
            out[pair] = out.get(pair, 0) + 1 / n
    return dict(sorted(out.items(), key=lambda e: -e[1]))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picture")
    a = ap.parse_args()
    m = spec().compile()
    print(f"{m.nbody - 1} bodies, {sum(m.geom_contype > 0)} collision shapes, {m.body_subtreemass[1]:.1f} kg")
    for s in "rl":
        print(f"  on the {s} lift: {m.body_subtreemass[m.body(f'link_{s}1').id]:.2f} kg")
    print("overlaps in random poses:", {" ".join(k): f"{100 * v:.1f}%" for k, v in in_the_way().items()})
