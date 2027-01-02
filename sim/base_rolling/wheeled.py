"""A robot standing on its real wheels, to see what it can roll over.

Everywhere else the simulated base slides on a plane. Here it gets a free body, two driven
front wheels and two free-turning casters, plus the battery, computer and power station the
other models leave out. Works with every robot in robot/aharobot/variants.py.

Geometry measured in the upstream CAD (base_link.STL): front wheels 139 mm, casters 125 mm,
frame underside 147 mm up, lowest fixed part (the front forks) 48 mm up.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot" / "aharobot"))
import variants  # noqa: E402

FRONT_R, FRONT_W, FRONT_Y = 0.0695, 0.045, 0.218  # m; tread width is an estimate
AXLE_STOP = np.radians(4)  # the pivoting axle hits rubber stops here


@dataclass(frozen=True)
class Base:
    """The rear end. x is the swivel axis, measured back from the front axle (m)."""
    caster_r: float
    caster_w: float
    trail: float
    x: float
    pivot: bool = False
    k: float = 150e3  # N/m, how stiff each caster and its tyre is (estimate)
    front_r: float = FRONT_R
    y: float = 0.2125  # m, swivel axis to the middle
    torque: float = 7.0  # N·m, most each front motor gives (published for a similar 5.5 in one)
    front_y: float = FRONT_Y


# The pivoting axle is as designed in robot/cad/rear_axle. With 6 in casters it needs the robot's
# front raised 39 mm, or they hit the frame; that extra height isn't modelled.
BASES = {
    "stock": Base(0.0625, 0.033, 0.035, -0.4725),
    "casters": Base(0.0762, 0.032, 0.041, -0.571),               # 6 in rubber, beam bolted solid
    "axle": Base(0.0625, 0.033, 0.035, -0.571, pivot=True, y=0.1765),  # stock casters on a pivoting beam
    "both": Base(0.0762, 0.032, 0.041, -0.571, pivot=True, y=0.1765),
    "both_8in": Base(0.1016, 0.051, 0.067, -0.571, pivot=True, y=0.1765, k=50e3),  # 8 in air-filled
    # not asked for, for comparison: 6.5 in (170 mm) hub motors in front, stock casters
    "front_170": Base(0.0625, 0.033, 0.035, -0.4725, front_r=0.085, torque=18.0),
    "front_170_both": Base(0.0762, 0.032, 0.041, -0.571, pivot=True, y=0.1765, front_r=0.085, torque=18.0),
    # our own base, robot/cad/mast: 6.5 in hoverboard motors. The robot "own" weighs what it should; under tall_onepost's arms use it with cargo="own"
    "own": Base(0.0625, 0.033, 0.035, -0.54835, pivot=True, y=0.1765, front_r=0.084, torque=10.0, front_y=0.25),
}

# What the arm-only models leave out (kg), at 25 cm behind the front axle and 30 cm up.
# "full" brings the stock robot, with wheels, to the paper's 51 kg (1 kWh power station, PC, battery).
# "light" is a guess at a robot with only the 24 V battery and a small computer.
CARGO = {"full": 22.5, "light": 6.0, "own": 32.5}  # own: brings tall_onepost to our own base's 69 kg
CARGO_POS = (-0.25, 0.0, 0.30)
TALL_EXTRA = (4.0, (-0.015, 0.0, 1.0))  # estimate: longer lift modules 2 kg, column braces 2 kg


def build(robot: str, base: str, terrain=(), cargo="full", mu=0.7, torque=None, lift=0.0, crr=0.015, sink=0.0,
          reverse=False, lock_swivel=False, cargo_x=None, start=0.0, yaw=0.0):
    """Model and data, at rest. `terrain` is a list of (profile, y range): a profile is a
    convex outline [(x, z), ...] stretched sideways. `crr` is rolling resistance. `sink` (m) is how deep the wheels press into
    a carpet: it adds the drag of a carpet that never springs back, 0.75 sqrt(sink / diameter),
    which is an upper bound."""
    b = BASES[base]
    torque = torque or b.torque
    s = variants.make_spec(robot)
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.timestep = 0.001
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    for a in list(s.actuators):
        if a.name.startswith("base"):
            s.delete(a)
    for n in ("base_x", "base_y", "base_yaw"):
        s.delete(s.joint(n))
    for g in s.geoms:
        g.contype = g.conaffinity = 0
    body = s.body("base_link")
    body.add_freejoint(name="base")

    own = variants.ROBOTS[robot].own
    if own:
        body.mass -= 11.4  # its wheels, casters and axle, which are added below
    extra = [] if own else [(CARGO[cargo], ((CARGO_POS[0] if cargo_x is None else cargo_x),) + CARGO_POS[1:], 0.15)]
    if variants.ROBOTS[robot].lift_extra:
        extra.append((*TALL_EXTRA, 0.15))
    for i, (mass, pos, size) in enumerate(extra):
        c = body.add_body(name=f"cargo{i}", pos=pos)  # own body: base_link has a fixed mass
        c.add_geom(name=f"cargo{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[size / 2, 0, 0],
                      mass=mass, contype=0, conaffinity=0, rgba=[.4, .4, .4, .4])

    side = [np.sqrt(.5), np.sqrt(.5), 0, 0]  # cylinder axis along y
    solref, solimp = [0.004, 1], [0.95, 0.99, 0.001, 0.5, 2]
    act = lambda n, j: s.add_actuator(  # noqa: E731
        name=n, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
        biastype=mujoco.mjtBias.mjBIAS_AFFINE, gainprm=[60.0] + [0] * 9, biasprm=[0, 0, -60.0] + [0] * 7,
        forcelimited=True, forcerange=[-torque, torque])

    def tyre(parent, name, pos, r, w, mass, k):
        """A wheel on a very stiff vertical spring (the give of the tyre and frame)."""
        t = parent.add_body(name=f"{name}_tyre", pos=pos)
        load = load_on(base)[parent is not body]
        t.add_joint(name=f"{name}_give", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], stiffness=k,
                    damping=2 * 0.2 * np.sqrt(k * 12), frictionloss=0, armature=0, springref=-load / k)
        t.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], mass=0.2, contype=0, conaffinity=0)
        wh = t.add_body(name=name)
        wh.add_joint(name=f"{name}_roll", axis=[0, 1, 0], frictionloss=(crr + 0.75 * np.sqrt(sink / 2 / r)) * load * r,
                     damping=0, armature=0.002)
        wh.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, w / 2, 0], quat=side, mass=mass,
                    friction=[mu, 0.002, 0.0001], condim=4, solref=solref, solimp=solimp, rgba=[.1, .1, .1, 1])

    up = b.front_r  # height of the front axle; the body frame has its floor at z = 0
    for n, y in (("fr", -b.front_y), ("fl", b.front_y)):
        tyre(body, n, [0, y, b.front_r if own else FRONT_R], b.front_r, FRONT_W, 2.7 if own else 2.0, 200e3)
        act(f"{n}_motor", f"{n}_roll")
    rear = body
    if b.pivot:
        rear = body.add_body(name="rear_axle", pos=[b.x, 0, 0.211])
        rear.add_joint(name="axle_pivot", axis=[1, 0, 0], range=[-AXLE_STOP, AXLE_STOP], limited=True,
                       damping=1.0, frictionloss=0.3, armature=0, solref_limit=[0.02, 1])
        rear.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.03, .26, .015], mass=2.5, contype=0, conaffinity=0)
    drop = 0.0 if own else up - FRONT_R  # bigger front wheels lift the front only
    off = np.array([b.x, 0, 0.211]) if b.pivot else np.zeros(3)
    for n, y in (("rr", -b.y), ("rl", b.y)):
        fork = rear.add_body(name=f"{n}_fork", pos=np.array([b.x, y, b.caster_r]) - off)
        fork.add_joint(name=f"{n}_swivel", axis=[0, 0, 1], damping=0.02,
                       frictionloss=500 if lock_swivel else 0.05, armature=0)
        fork.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0], mass=0.4, contype=0, conaffinity=0)
        tyre(fork, n, [-b.trail, 0, 0], b.caster_r, b.caster_w, 0.5, b.k)

    world = s.worldbody
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], friction=[mu, 0.002, 0.0001],
                   solref=solref, solimp=solimp)
    for i, (prof, (y0, y1)) in enumerate(terrain):
        me = s.add_mesh(name=f"bump{i}")
        me.uservert = [c for y in (y0, y1) for x, z in prof for c in (x, y, z)]
        world.add_geom(name=f"bump{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"bump{i}",
                       friction=[mu, 0.002, 0.0001], solref=solref, solimp=solimp, rgba=[.7, .5, .3, 1])
    m = s.compile()
    d = mujoco.MjData(m)
    for j, v in variants.home(robot, lift).items():
        d.qpos[m.joint(j).qposadr[0]] = v
    for a in range(m.nu):
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and not m.actuator(a).name.endswith("_motor"):
            d.ctrl[a] = d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
    if reverse:
        for n in ("rr", "rl"):
            d.qpos[m.joint(f"{n}_swivel").qposadr[0]] = np.pi
    q = m.joint("base").qposadr[0]
    d.qpos[q:q + 7] = [start * np.cos(yaw), start * np.sin(yaw), drop + 0.001, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(m, d)
    mujoco.mj_step(m, d, 1000)  # settle
    return m, d


def wheel_loads(m, d) -> dict[str, float]:
    """Upward force from the ground on each wheel, N."""
    out = dict.fromkeys(("fr", "fl", "rr", "rl"), 0.0)
    f = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        for g, sign in ((c.geom1, -1), (c.geom2, 1)):
            n = m.geom(g).name
            if n in out:
                mujoco.mj_contactForce(m, d, i, f)
                out[n] += sign * (c.frame.reshape(3, 3).T @ f[:3])[2]
    return out


def load_on(base):
    """What one front wheel and one caster carry, N."""
    return (218, 97) if base == "own" else (9.81 * 51 * 0.33, 9.81 * 51 * 0.17)


def drag(sink=0.0, crr=0.015, base="stock"):
    """By hand: the torque each front motor needs to keep rolling, N·m. Checks the model."""
    b, (front, rear) = BASES[base], load_on(base)
    per = lambda r: crr + 0.75 * np.sqrt(sink / 2 / r)  # noqa: E731
    return b.front_r * (front * per(b.front_r) + rear * per(b.caster_r))


def com(m, d):
    return d.subtree_com[m.body("base_link").id].copy()
