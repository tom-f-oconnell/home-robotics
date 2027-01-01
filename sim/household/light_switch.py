"""Wall switches for MuJoCo scenes: toggle, rocker, slide dimmer and push button, and two things that look like them from afar.

    sw = Switch("door_switch", "rocker", (x, y, z), yaw)     # on a wall's face; yaw: the way out of the wall, into the room
    xml = sw.mjcf()                                          # goes into <worldbody>
    env.hooks.append(sw.step)                                # its snap, every physics step
    sw.level(d)                                              # 0 off to 1 on, for a lamp (lighting.SWITCHES)

Sizes: the usual US wall plate, 70 x 114 mm; toggle lever, and the 33 x 67 mm opening of a "decorator" rocker, are standard. How hard they are to move
is a guess (4 N / 0.9 lbf at a toggle's tip, 6 N / 1.3 lbf at a rocker's edge, 2 N / 0.4 lbf for the slider, 3 N / 0.7 lbf for the button); the US
accessibility rules allow 22 N (5 lbf) at most.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

KINDS = ("toggle", "rocker", "dimmer", "button")
NOT_SWITCHES = ("outlet", "thermostat")
PLATE = (0.035, 0.057, 0.003)  # half width, half height, half thickness (m)
LEVER, TILT = 0.014, math.radians(20)  # how far a toggle sticks out of its plate, and how far it leans each way
ROCK = math.radians(4.5)
ROCKER = (0.0165, 0.0333)  # half width, half height
SLIDE = 0.022  # m either way
PUSH = 0.004  # m
FORCE = {"toggle": 4.0, "rocker": 6.0, "dimmer": 2.0, "button": 3.0}


@dataclass
class Switch:
    name: str
    kind: str
    pos: tuple  # middle of the plate's back, on the wall
    yaw: float
    on: bool = False  # at the start
    rgb: tuple = (0.93, 0.92, 0.88)
    state: float = field(default=0.0)
    _pressed: bool = field(default=False, repr=False)

    def __post_init__(self):
        self.state = float(self.on)

    @property
    def out(self):
        return np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])

    def frame(self):
        """Its axes as columns: out of the wall, to the left seen from the wall, up."""
        o = self.out
        return np.c_[o, np.cross([0, 0, 1.0], o), [0, 0, 1.0]]

    def mjcf(self) -> str:
        """Plate and moving part touch the robot but not each other. In its own frame x points out of the wall and z up. For a file whose angles are in degrees, MuJoCo's default."""
        w, h, t = PLATE
        c = " ".join(f"{v:.3f}" for v in self.rgb)
        dark = " ".join(f"{0.82 * v:.3f}" for v in self.rgb)
        out = [f'<geom name="{self.name}_plate" contype="0" conaffinity="1" type="box" size="{t} {w} {h}" pos="{t} 0 0" rgba="{c} 1"/>']
        face = 2 * t
        joint = f'name="{self.name}" damping="{{}}" frictionloss="{{}}" armature="{{}}" solreflimit="0.006 1"'
        if self.kind == "toggle":  # up is on
            out.append(f'<geom type="box" size="0.0006 0.006 0.0125" pos="{face} 0 0" rgba="{dark} 1" contype="0" conaffinity="0"/>')
            out.append(f'''<body name="{self.name}_part" pos="{face - 0.004} 0 0"><joint {joint.format(0.002, 0.002, "1e-5")} type="hinge" axis="0 -1 0" range="{-math.degrees(TILT)} {math.degrees(TILT)}"/>
<geom name="{self.name}_part" contype="0" conaffinity="1" type="box" size="{(LEVER + 0.004) / 2} 0.0045 0.0035" pos="{(LEVER + 0.004) / 2} 0 0" mass="0.004" rgba="{c} 1" friction="0.4"/></body>''')
        elif self.kind in ("rocker", "dimmer"):
            a, b = ROCKER
            edge = 0.0009  # the dark gap round the insert
            for y, z, hy, hz in ((a, 0, edge, b), (-a, 0, edge, b), (0, b, a, edge), (0, -b, a, edge)):
                out.append(f'<geom type="box" size="0.0004 {hy} {hz}" pos="{face} {y} {z}" rgba="0.35 0.35 0.34 1" contype="0" conaffinity="0"/>')
            if self.kind == "rocker":  # the top pressed in is on
                out.append(f'''<body name="{self.name}_part" pos="{face} 0 0"><joint {joint.format(0.01, 0.005, "1e-5")} type="hinge" axis="0 -1 0" range="{-math.degrees(ROCK)} {math.degrees(ROCK)}"/>
<geom name="{self.name}_part" contype="0" conaffinity="1" type="box" size="0.0035 {a - 0.001} {b - 0.001}" pos="0.0015 0 0" mass="0.02" rgba="{c} 1" friction="0.5"/></body>''')
            else:
                out.append(f'<geom type="box" size="0.0005 0.002 {SLIDE + 0.006}" pos="{face} 0 0" rgba="0.25 0.25 0.25 1" contype="0" conaffinity="0"/>')
                out.append(f'''<body name="{self.name}_part" pos="{face} 0 0"><joint {joint.format(4.0, FORCE["dimmer"], 0.05)} type="slide" axis="0 0 1" range="{-SLIDE} {SLIDE}"/>
<geom name="{self.name}_part" contype="0" conaffinity="1" type="box" size="0.006 0.009 0.005" pos="0.007 0 0" mass="0.005" rgba="{c} 1" friction="0.4"/></body>''')
        elif self.kind == "button":  # each press changes it over
            k = FORCE["button"] / (1.25 * PUSH)
            out.append(f'''<body name="{self.name}_part" pos="{face} 0 0"><joint {joint.format(2.0, 0.0, "1e-5")} type="slide" axis="-1 0 0" range="0 {PUSH}" stiffness="{k:.0f}" springref="{-PUSH / 4}"/>
<geom name="{self.name}_part" contype="0" conaffinity="1" type="cylinder" size="0.016 0.004" quat="0.70711 0 0.70711 0" pos="0.004 0 0" mass="0.01" rgba="{dark} 1" friction="0.5"/></body>''')
        elif self.kind == "outlet":
            for z in (0.0195, -0.0195):
                out.append(f'<geom type="cylinder" size="0.0165 0.0006" quat="0.70711 0 0.70711 0" pos="{face} 0 {z}" rgba="{dark} 1" contype="0" conaffinity="0"/>')
                for y, hz in ((0.0063, 0.0045), (-0.0063, 0.0035)):
                    out.append(f'<geom type="box" size="0.0008 0.0011 {hz}" pos="{face} {y} {z + 0.003}" rgba="0.1 0.1 0.1 1" contype="0" conaffinity="0"/>')
                out.append(f'<geom type="cylinder" size="0.0024 0.0008" quat="0.70711 0 0.70711 0" pos="{face} 0 {z - 0.008}" rgba="0.1 0.1 0.1 1" contype="0" conaffinity="0"/>')
        elif self.kind == "thermostat":
            out = [f'<geom name="{self.name}_plate" contype="0" conaffinity="1" type="box" size="0.012 0.055 0.042" pos="0.012 0 0" rgba="{c} 1"/>',
                   '<geom type="box" size="0.0005 0.03 0.015" pos="0.024 0 0.012" rgba="0.3 0.36 0.3 1" contype="0" conaffinity="0"/>']
        else:
            raise ValueError(self.kind)
        x, y, z = self.pos
        return (f'<body name="{self.name}" pos="{x:.5f} {y:.5f} {z:.5f}" quat="{math.cos(self.yaw / 2):.6f} 0 0 {math.sin(self.yaw / 2):.6f}">' + "".join(out) + "</body>")

    # ------------------------------------------------------------------ what it does
    def set(self, m, d, on=None):
        """Put it where it starts."""
        if self.kind in NOT_SWITCHES:
            return
        if on is not None:
            self.state = float(on)
        q = {"toggle": TILT, "rocker": ROCK, "dimmer": SLIDE}.get(self.kind)
        if q:
            d.qpos[m.joint(self.name).qposadr[0]] = q * (2 * self.state - 1)

    def step(self, m, d):
        """A hook for SimpleEnv: the snap from one side to the other."""
        if self.kind in NOT_SWITCHES:
            return
        q, v = d.qpos[m.joint(self.name).qposadr[0]], m.joint(self.name).dofadr[0]
        if self.kind in ("toggle", "rocker"):
            # torque towards the nearer end: nothing in the very middle, most just off it, and half of that left at the ends
            end, arm = (TILT, LEVER) if self.kind == "toggle" else (ROCK, 0.8 * ROCKER[1])
            x = q / end
            d.qfrc_applied[v] = FORCE[self.kind] * arm * np.sign(x) * min(abs(x) / 0.25, 1.0) * (1.0 - 0.5 * max(abs(x) - 0.25, 0) / 0.75)
            self.state = float(q > 0)
        elif self.kind == "dimmer":
            self.state = float(np.clip((q + SLIDE) / (2 * SLIDE), 0, 1))
        else:
            if q > 0.75 * PUSH and not self._pressed:
                self.state, self._pressed = 1.0 - self.state, True
            elif q < 0.35 * PUSH:
                self._pressed = False

    def level(self, d=None) -> float:
        return self.state if self.state > 0.03 else 0.0
