"""Slip-on covers for the robot's two fingers, and the rack they live in, as MJCF text.

Each cover is a pocket for one finger (silicone skin on a printed shell) with a springy tongue inside that holds it on, and a flange
on its two narrow sides, where it doesn't keep the fingers from closing. In the rack the flanges of both covers sit one behind the other in
one channel: a rail below carries them, a rail above holds them down. To put the covers on, the hand pushes its fingers down into the pockets and
slides out of the channel. To take them off it slides in and lifts: the rails keep the covers. Only the covers' outsides get dirty, and
they never touch the fingers. HYPOTHETICAL: nothing here is made.

Hand frame (TCP): z out of the fingers, y the way they open, x towards the palm's motor. Rack frame: z up, x along the channel to its closed end; the
hand comes in with y along the rack's x. Cover frame: x as the hand's, z up."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

from .shapes import v

sys.path.append(str(Path(__file__).resolve().parents[2] / "robot" / "aharobot"))
import variants  # noqa: E402  (which hand the robot has)

OPEN = 0.064  # m between the fingers while they change covers
T = 0.0015  # wall
X0, X1, Y0, Y1 = -0.0180, 0.0062, -0.0016, 0.0306  # inside of the pocket in the hand's frame, y measured from the closed position
TIP, MOUTH = 0.0165, -0.050  # z of the pocket's floor and mouth in the hand's frame
REST, TONGUE, FACE = 0.002, 0.010, ((-0.006, 0.0150, -0.0225), (0.010, 0.0145, 0.0375))  # where the finger's side is when it lies against the pocket's other wall; half the tongue's length; middle and half sizes of the plain box it presses on
FLANGE_Z, FLANGE_T, FLANGE_W = -0.038, 0.003, 0.011  # middle, thickness, how far it stands out
FLANGE_Y = Y1 + T  # how far the flange goes outwards, from the same place. A short one tilts and jams in the channel
SLOPE = ((-0.034, 0.0302), (-0.020, 0.0272), (-0.010, 0.0235), (0.0, 0.0190), (0.0160, 0.0105))  # (z, y) of the pocket's outer side, 1.5 to 2 mm off the finger
if variants.OWN_HAND:  # the blade of robot/cad/belt_hand: 31 mm wide, 12 mm thick at its root, 5 at its tip
    X0, X1, Y0, Y1 = -0.0170, 0.0182, -0.0016, 0.0147
    FLANGE_Y = 0.0321
    MOUTH = -0.048  # clear of the other finger's root when the hand is shut
    SLOPE = ((-0.034, 0.0136), (0.0, 0.0106), (0.0160, 0.0090))  # 0.5 mm less and the finger wedges, 0.9 more and the covers fall off
    REST, TONGUE, FACE = 0.0140, 0.0035, ((0.0005, 0.0062, -0.0225), (0.0155, 0.0075, 0.0375))
SPRING_N, SPRING_K = 12.0, 4000.0  # N the tongue presses with, N/m. ASSUMED
PLAY_Z, PLAY_Y = 0.0012, 0.0022  # m between flange and channel
RAIL_T, RAIL_W = 0.004, 0.0080
OUT = 0.162  # m the hand slides to be clear of the channel
HEIGHT = 0.075  # m: the flange's middle above the counter when the cover sits in the rack


def _cover(name, side, pos, rgba, yaw=0.0):
    """side +1: the finger on +y of the hand pointing down with its palm towards +x. Body origin: the point between the closed fingers, moved out with the finger."""
    # hand pointing down, rack frame: x_rack = palm * x_hand for palm=+1, y_rack = y, z_rack = -z_hand
    soft = f'rgba="{rgba}" solref="0.005 1"'
    inner = f'{soft} friction="0.5 0.005 0.0001" priority="2" mass="0.002"'
    outer = f'{soft} friction="1.5 0.02 0.0005" priority="1" mass="0.002"'
    ya, yb = (Y0, Y1) if side > 0 else (-Y1, -Y0)
    zt, zb = -MOUTH, -TIP
    xm, ym, zm, hx, hy, hz = (X0 + X1) / 2, (ya + yb) / 2, (zt + zb) / 2, (X1 - X0) / 2, (yb - ya) / 2, (zt - zb) / 2
    g = [f'<geom name="{name}_floor" type="box" size="{v(hx, hy, T / 2)}" pos="{v(xm, ym, zb - T / 2)}" {outer}/>']
    yin, yout = (ya, yb) if side > 0 else (yb, ya)
    g += [f'<geom type="box" size="{v(hx, T / 4, hz)}" pos="{v(xm, yin - side * T / 4, zm)}" {inner}/>',
          f'<geom name="{name}_pad" type="box" size="{v(hx, T / 4, hz)}" pos="{v(xm, yin - side * 3 * T / 4, zm)}" {outer}/>',
          f'<geom type="box" size="{v(hx, T / 2, hz)}" pos="{v(xm, yout + side * T / 2, zm)}" {inner}/>',
          f'<geom type="box" size="{v(T / 2, hy, hz)}" pos="{v(X0 - T / 2, ym, zm)}" {inner}/>',
          f'<geom type="box" size="{v(T / 2, hy, hz)}" pos="{v(X1 + T / 2, ym, zm)}" {inner}/>']
    for (za, oa), (zc, oc) in zip(SLOPE[:-1], SLOPE[1:]):  # the outer side follows the finger, which narrows towards its tip
        ang = np.arctan2(oa - oc, zc - za) * side  # lean of this piece about x
        half = 0.5 * np.hypot(oa - oc, zc - za)
        n_ = np.array([np.cos(ang) * side, np.sin(ang) * side])  # outwards, in (y, z)
        cy, cz = side * (oa + oc) / 2 + n_[0] * 0.002, -(za + zc) / 2 - abs(n_[1]) * 0.002
        g.append(f'<geom type="box" size="{v(hx, 0.002, half)}" pos="{v(xm, cy, cz)}" quat="{np.cos(ang / 2):.6f} {-np.sin(ang / 2):.6f} 0 0" {inner}/>')
    f = f'{soft} friction="0.3 0.005 0.0001" priority="2" mass="0.0015"'
    fy, fh = side * (FLANGE_Y + Y0 - T) / 2, (FLANGE_Y - Y0 + T) / 2
    for s, x in ((-1, X0), (1, X1)):
        g.append(f'<geom name="{name}_flange{s}" type="box" size="{v(FLANGE_W / 2, fh, FLANGE_T / 2)}" pos="{v(x + s * (T + FLANGE_W / 2), fy, -FLANGE_Z)}" {f}/>')
    for dx, dy, px, py in ((1, 0, X1, ym), (-1, 0, X0, ym), (0, side, xm, yout)):  # flared mouth, but not between the fingers: it would keep them apart
        a = np.radians(30) * (dx if dx else -dy)
        q = f"{np.cos(a / 2):.6f} {np.sin(a / 2) if dy else 0:.6f} {np.sin(a / 2) if dx else 0:.6f} 0"
        size = v(T / 2, hy, 0.005) if dx else v(hx, T / 2, 0.005)
        g.append(f'<geom type="box" size="{size}" pos="{v(px + dx * (T / 2 + .0024), py + dy * (T / 2 + .0024), zt + .0040)}" quat="{q}" {inner}/>')
    r0 = 0.0035  # the tongue: a round bar across the pocket, pushed towards the finger by a spring
    rest = REST - SPRING_N / SPRING_K  # where its face would be without a finger
    tongue = (f'<body name="{name}_tongue" pos="{v(rest + r0, ym, 0.020)}"><joint name="{name}_tongue" type="slide" axis="1 0 0" range="-0.0005 0.0095" limited="true" stiffness="{SPRING_K}" damping="3" armature="0.002"/>'
              f'<geom type="capsule" size="{r0}" fromto="0 {v(-TONGUE)} 0 0 {v(TONGUE)} 0" mass="0.001" rgba="0.9 0.5 0.2 1" friction="0.9 0.005 0.0001" priority="3" solref="0.005 1" contype="0" conaffinity="8"/>'
              # a ramp that leads the fingertip past it
              f'<geom type="box" size="0.004 {TONGUE} 0.012" pos="{v(0.0049, 0, 0.0121)}" euler="0 20 0" mass="0.0005" rgba="0.9 0.5 0.2 1" friction="0.25 0.005 0.0001" priority="3" solref="0.005 1" contype="0" conaffinity="8"/></body>')
    return f'<body name="{name}" pos="{v(pos)}" quat="{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}"><freejoint/>{"".join(g)}{tongue}</body>'


def _turn(yaw, x, y):
    return np.array([x * np.cos(yaw) - y * np.sin(yaw), x * np.sin(yaw) + y * np.cos(yaw), 0])


def cover_place(rack, side, yaw=0.0):
    """Where a cover's origin is when it sits in the rack. Its own turn is the rack's plus 90 degrees."""
    return np.array(rack, float) + _turn(yaw, -side * OPEN / 2, 0) + [0, 0, HEIGHT + FLANGE_Z]


def covers(names=("cover_left", "cover_right"), rack=(0, 0, 0), rgba="0.95 0.55 0.15 1", yaw=0.0):
    """Both covers, in the rack. Their own walls and springs don't collide with each other."""
    return "".join(_cover(n, s, cover_place(rack, s, yaw), rgba, yaw + np.pi / 2) for n, s in zip(names, (1, -1)))


def add_faces(child):
    """One plain box inside each finger for the tongues to press on. The fingers' collision shape is eight slices, and a tongue
    that slides along them catches on the seams. Pass to SimpleEnv as robot_parts=[add_faces]."""
    m = child.copy().compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    for s in "rl":
        k = m.site(f"{s}_tcp").id
        S, p = d.site_xmat[k].reshape(3, 3), d.site_xpos[k]
        for f in "rl":
            b = m.body(f"link_{s}7{f}").id
            X, q = d.xmat[b].reshape(3, 3), d.xpos[b]
            inner = float(((d.xipos[b] - p) @ S)[1])
            y = np.sign(inner) * FACE[0][1]  # as wide as the tongue, or the tongue gets beside it and wedges the finger. The fingers are shut in this pose
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (X.T @ S).ravel())
            child.body(f"link_{s}7{f}").add_geom(name=f"{s}7{f}_face", type=mujoco.mjtGeom.mjGEOM_BOX, size=FACE[1],
                                                 pos=X.T @ (p + S @ [FACE[0][0], y, FACE[0][2]] - q), quat=quat, contype=8, conaffinity=0, mass=0, group=4, rgba=[0, 0, 0, 0])


def exclude(names=("cover_left", "cover_right"), rack="cover_rack"):
    return "".join(f'<exclude body1="{n}" body2="{n}_tongue"/><exclude body1="{rack}" body2="{n}_tongue"/>' for n in names)


GREEN = "0.10 0.62 0.25"
TRAY = (-0.150, 0.085, 0.060)  # from x, to x, half width


def find_tray(world, rack="cover_rack"):
    """Look for the rack by its green tray: the covers and the dark channel stand in front of some of it, so edges alone mislead."""
    from homebot.eyes import ColourFinder

    a, b, c = TRAY
    x, y = np.meshgrid(np.linspace(a, b, 48), np.linspace(-c, c, 25) + (X0 + X1) / 2)
    top = np.c_[x.ravel(), y.ravel(), np.full(x.size, 0.004)]

    m, d = world.m, world.d
    body = m.body(rack).id
    d_ = mujoco.MjData(m)

    def seen(f, p, R):
        """The tray's top without what the channel hides, by rays from the camera. Covers stand out of the channel by 1 cm only."""
        d_.qpos[:] = d.qpos
        mujoco.mj_kinematics(m, d_)
        P, Q = d_.xpos[body], d_.xmat[body].reshape(3, 3)  # where the rack stands in its map; the camera is moved to fit
        eye = P + Q @ (R.T @ (np.asarray(f.pos) - p))
        way = P + top @ Q.T - eye
        far = np.linalg.norm(way, axis=1)
        geom, dist = np.full(len(top), -1, np.int32), np.zeros(len(top))
        was = m.geom_group.copy()
        m.geom_group[:] = np.where(m.geom_bodyid == body, 0, 5)
        try:
            mujoco.mj_multiRay(m, d_, eye, (way / far[:, None]).ravel(), np.array([1, 0, 0, 0, 0, 0], np.uint8), 1, -1, geom, dist, None, len(top), 10.0)
        finally:
            m.geom_group[:] = was
        return top[(geom < 0) | (dist > far - 0.003)]

    green = lambda c: (c[..., 1] > 1.5 * c[..., 0]) & (c[..., 1] > 1.35 * c[..., 2]) & (c[..., 1] > 35)  # noqa: E731
    return ColourFinder(world, rack, green, seen)


def rack(name="cover_rack", pos=(0, 0, 0), yaw=0.0):
    """Fixed to the counter or a wall. One channel, open at -x."""
    w = 'rgba="0.3 0.32 0.36 1" friction="0.3 0.005 0.0001" priority="1" solref="0.005 1"'
    g = []
    end = OPEN / 2 + FLANGE_Y + 0.0008
    x0, x1 = -end - 0.003, end
    lip, top = 0.018, HEIGHT + 0.0075  # flared lead-in at the open end
    for out, edge in ((-1, X0 - T), (1, X1 + T)):  # the two sides; the channel's back wall is FLANGE_W + PLAY_Y from the pocket's wall
        yw = edge + out * (FLANGE_W + PLAY_Y)
        ym = yw - out * RAIL_W / 2
        for up in (1, -1):
            z = HEIGHT + up * (FLANGE_T / 2 + PLAY_Z + RAIL_T / 2)
            g.append(f'<geom type="box" size="{v((x1 - x0) / 2, RAIL_W / 2, RAIL_T / 2)}" pos="{v((x0 + x1) / 2, ym, z)}" {w}/>')
            # the lead-in opens upwards or downwards by 18 degrees, and sideways by 25, so that a pocket that comes in off-centre slides over
            a, b = np.radians(18) * up, np.radians(-25) * out
            turn = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]]) @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, turn.ravel())
            at = np.array([x0, yw - out * RAIL_W, z]) + turn @ [-lip / 2, out * RAIL_W / 2, 0]
            g.append(f'<geom type="box" size="{v(lip / 2, RAIL_W / 2, RAIL_T / 2)}" pos="{v(at)}" quat="{v(quat)}" {w}/>')
        g.append(f'<geom type="box" size="{v((x1 - x0) / 2, 0.0015, top / 2)}" pos="{v((x0 + x1) / 2, yw + out * .0015, top / 2)}" {w}/>')  # back wall down to the counter
        a = np.radians(15) * -out
        g.append(f'<geom type="box" size="{v(lip / 2, 0.0015, 0.008)}" pos="{v(x0 - lip / 2 * .966, yw + out * (.0015 + lip / 2 * .259), HEIGHT)}" quat="{np.cos(a / 2):.6f} 0 0 {np.sin(a / 2):.6f}" {w}/>')
    g.append(f'<geom type="box" size="{v(0.002, (X1 - X0) / 2 + FLANGE_W, 0.008)}" pos="{v(x1 + .002, (X0 + X1) / 2, HEIGHT)}" {w}/>')  # the stop
    a, b, c = TRAY  # a green drip tray, which is also what the robot looks for
    g.append(f'<geom name="{name}_foot" type="box" size="{v((b - a) / 2, c, .002)}" pos="{v((a + b) / 2, (X0 + X1) / 2, .002)}" {w.replace("0.3 0.32 0.36", GREEN, 1)}/>')
    return f'<body name="{name}" pos="{v(pos)}" quat="{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}">{"".join(g)}</body>'


def items(name="cover_rack", pos=(0, 0, 0), names=("cover_left", "cover_right"), yaw=0.0):
    return [dict(id=name, name="rack with the finger covers for dirty jobs", kind="fixture", sim_body=name, covers=list(names), size_m=[2 * (OPEN / 2 + Y1), 0.045, HEIGHT],
                 location=dict(place="counter", pos=list(pos), yaw_deg=float(np.degrees(yaw)), known=True), uses=["put finger covers on or take them off: litter, trash, toilet"],
                 limits=["The covers' outsides are dirty. A person washes them, in the dishwasher's top rack or a sink."])]


def hand_at(rack_pos, R, height=0.0, along=0.0):
    """The hand's TCP when its fingers are in the covers in the rack; `height` above that, `along` the channel (negative = out)."""
    return np.asarray(rack_pos, float) + np.asarray(R, float) @ [along, 0, HEIGHT + FLANGE_Z + height]
