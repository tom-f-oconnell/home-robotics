"""A kitchen trash can with a hinged lid and a foot pedal, for any scene.

    can = pedal_can.pedal_can("trash_can", pos=(1.2, -0.4), yaw=0)       # pedal towards its own -y
    xml = ...{can.body}...</worldbody>{can.extra}

The pedal and the lid are linked: pressing the pedal's end down by TRAVEL opens the lid fully. Its size and
the pedal force are ASSUMED (no published figure found): about 40 x 30 x 62 cm, 4 kg, and `pedal_n` at the
end of the pedal to open it. It stands loose on the floor, so a push can shove it; `wall` puts something
behind it. riser=True tapes a 3 cm block on the pedal, so that a robot's low nose reaches it (see nose()).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

HX, HY, H = 0.20, 0.15, 0.62  # half width, half depth, height (m)
PEDAL_Z, PEDAL_OUT, PEDAL_HX = 0.040, 0.055, 0.07  # top of the pedal, how far it sticks out, half width
LEVER = 0.13  # m from the pedal's pivot to its end
TRAVEL = 0.028  # m the pedal's end goes down
OPEN = math.radians(80)
RISER = 0.030


@dataclass
class PedalCan:
    name: str
    pos: tuple
    yaw: float
    body: str
    extra: str
    item: dict  # its entry for the house tool list

    @property
    def lid_joint(self):
        return f"{self.name}_lid"

    @property
    def pedal_joint(self):
        return f"{self.name}_pedal"


def pedal_can(name="trash_can", pos=(0.0, 0.0), yaw=0.0, pedal_n=35.0, riser=True, wall=True, mass=4.0) -> PedalCan:
    t = 0.004
    w = 'rgba="0.72 0.74 0.76 1" friction="0.5 0.005 0.0001"'
    q = f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"
    g = [f'<geom name="{name}_bottom" type="box" size="{HX} {HY - .03} 0.004" pos="0 0.03 0.06" mass="{mass * .3}" {w}/>',
         f'<geom type="box" size="{HX} {HY - .035} 0.027" pos="0 0.035 0.028" mass="{mass * .2}" {w}/>']
    for sx in (-1, 1):
        g.append(f'<geom type="box" size="{t} {HY} {(H - .06) / 2}" pos="{sx * (HX - t)} 0 {(H + .06) / 2}" mass="{mass * .12}" {w}/>')
    for sy in (-1, 1):
        g.append(f'<geom type="box" size="{HX} {t} {(H - .06) / 2}" pos="0 {sy * (HY - t)} {(H + .06) / 2}" mass="{mass * .13}" {w}/>')
    ang = TRAVEL / LEVER  # rad the pedal turns
    py = -(HY + PEDAL_OUT) + LEVER  # the pivot, inside the can's base
    c = 'rgba="0.2 0.2 0.22 1" friction="0.5 0.005 0.0001"'
    pedal = (f'<body name="{name}_pedal" pos="0 {py:.4f} {PEDAL_Z - .004:.4f}">'
             f'<joint name="{name}_pedal" type="hinge" axis="1 0 0" range="0 {math.degrees(ang):.3f}" damping="0.6" armature="0.004" '
             f'stiffness="{0.35 * pedal_n * LEVER / ang:.3f}" springref="{-math.degrees(ang * .5):.3f}"/>'
             f'<geom name="{name}_pedal" type="box" size="{PEDAL_HX} {LEVER / 2} 0.004" pos="0 {-LEVER / 2} 0" mass="0.15" {c}/>')
    if riser:
        # a block with its front edge cut off, so that the nose slides up onto it
        yb = -LEVER + PEDAL_OUT / 2
        pedal += (f'<geom name="{name}_riser" type="box" size="{PEDAL_HX * .8} {PEDAL_OUT / 2 - .012} {RISER / 2}" pos="0 {yb + .004:.4f} {.004 + RISER / 2:.4f}" mass="0.05" rgba="0.95 0.6 0.2 1" friction="0.3 0.005 0.0001"/>')
    pedal += "</body>"
    # the lid weighs on the pedal through the link; its share of pedal_n
    lid_mass = 0.35 * pedal_n * TRAVEL / (9.81 * HY * OPEN * 0.8)
    lid = (f'<body name="{name}_lid" pos="0 {HY - .005} {H + .006}"><joint name="{name}_lid" type="hinge" axis="-1 0 0" '
           f'range="0 {math.degrees(OPEN) + 4:.1f}" damping="0.08" armature="0.003"/>'
           f'<geom name="{name}_lid" type="box" size="{HX + .004} {HY + .002} 0.005" pos="0 {-HY + .005} 0" mass="{lid_mass:.3f}" rgba="0.8 0.82 0.84 1"/></body>')
    body = (f'<body name="{name}" pos="{pos[0]:.4f} {pos[1]:.4f} 0.0005" quat="{q}"><freejoint/>{"".join(g)}{pedal}{lid}</body>')
    if wall:  # what it stands against
        c0, s0 = math.cos(yaw), math.sin(yaw)
        wx, wy = pos[0] - s0 * (HY + .024), pos[1] + c0 * (HY + .024)
        body += f'<body name="{name}_wall" pos="{wx:.4f} {wy:.4f} 0.30" quat="{q}"><geom type="box" size="0.35 0.01 0.30" rgba="0.93 0.92 0.88 1"/></body>'
    extra = (f'<equality><joint name="{name}_link" joint1="{name}_lid" joint2="{name}_pedal" polycoef="0 {OPEN / ang:.4f} 0 0 0" solref="0.01 1"/></equality>'
             f'<contact><exclude body1="{name}" body2="{name}_pedal"/><exclude body1="{name}" body2="{name}_lid"/></contact>')
    item = dict(id=name, name="Kitchen trash can with a foot pedal", kind="container",
                location={"room": "kitchen", "place": "against the wall", "frame": "world", "pos": [pos[0], pos[1], 0.0],
                          "yaw_deg": math.degrees(yaw), "known": True},
                uses=["throw things away"], sim_body=name, size_m=[2 * HX, 2 * HY, H], opening={"center": [0.0, 0.0, H], "half_size": [HX - .01, HY - .01]},
                pedal={"end": [0.0, -(HY + PEDAL_OUT), PEDAL_Z + (RISER if riser else 0)], "out": [0, -1, 0], "travel_m": TRAVEL,
                       "force_n": pedal_n},
                limits=["The lid swings up through the space above the can's back half: come over the opening only when it is open.",
                        "It slides if pushed; it must stand against a wall."])
    return PedalCan(name, tuple(pos), yaw, body, extra, item)


def outline(pos, yaw):
    """((x, y), (half x, half y), yaw) of the can on the floor, without the pedal."""
    return tuple(pos), (HX, HY), yaw


# ------------------------------------------------------------------ the robot's side
NOSE = dict(out=0.060, z_front=0.075, z_back=0.032, half_width=0.04)


def add_nose(spec, base_body="base_link", front=None):
    """HYPOTHETICAL part on the robot: a wedge on the front of the base, its underside sloping from 7.5 cm above
    the floor at its tip to 3.2 cm at the base, which itself clears the floor by 3 cm. So it costs no ground
    clearance. Driving onto a pedal pushes it down. `spec` is the robot's MjSpec."""
    import mujoco
    import variants

    front = variants.CHASSIS[0][1] if front is None else front
    n = NOSE
    dz, out = n["z_front"] - n["z_back"], n["out"]
    a = math.atan2(dz, out)
    ln = math.hypot(dz, out)
    g = spec.body(base_body).add_geom()
    g.name, g.type = "base_nose", mujoco.mjtGeom.mjGEOM_BOX
    g.size = [ln / 2, n["half_width"], 0.003]
    g.pos = [front + out / 2 - 0.003 * math.sin(a), 0, (n["z_front"] + n["z_back"]) / 2 + 0.003 * math.cos(a)]
    g.quat = [math.cos(a / 2), 0, -math.sin(a / 2), 0]
    g.friction, g.rgba, g.mass = [0.3, 0.005, 0.0001], [0.95, 0.6, 0.2, 1], 0.1
    g.contype, g.conaffinity = 1, 1
    return g
