"""A counter-top dry food dispenser with a knob, the cup that stands under it, and the
kibble, as MJCF text.

Modelled on the Zevro / Honey-Can-Do SmartSpace counter-top dispenser: 16.5 x 16.5 x 43 cm,
about 1 oz (28 g) per twist. ASSUMED: heights of spout and knob, the knob's shape, that a
twist is half a turn, 0.15 N m to turn it. The paddle wheel inside is not simulated: kibble
appears at the spout as the knob turns."""

from __future__ import annotations

import numpy as np

from .shapes import cup_geoms, v

SPOUT_Z, KNOB_Z, KNOB_Y, HALF = 0.165, 0.235, -0.105, 0.0825
G_PER_TWIST, TWIST = 28.35, np.pi
CUP_R, CUP_H, CUP_MASS = 0.0375, 0.115, 0.08
KIBBLE_R, KIBBLE_G = 0.0065, 0.8  # a sphere of 1.15 ml; with the gaps about 0.42 g/ml in the cup
# ASSUMED: friction 0.45 between pieces and with cup and bowl (0.6 to 0.8 let seven pieces wedge across the cup)


def dispenser(name: str, pos) -> str:
    """Stands on `pos`, its knob facing -y."""
    dark, clear = 'rgba="0.2 0.2 0.22 1"', 'rgba="0.8 0.85 0.9 0.35"'
    return f"""<body name="{name}" pos="{v(pos)}">
<geom name="{name}_foot" type="box" size="{HALF} {HALF} 0.004" pos="0 0 0.004" {dark}/>
<geom name="{name}_back" type="box" size="0.03 0.012 0.10" pos="0 0.07 0.108" {dark}/>
<geom name="{name}_wheel" type="box" size="0.045 0.05 0.035" pos="0 0.0 {SPOUT_Z + 0.045}" {dark}/>
<geom name="{name}_link" type="box" size="0.03 0.02 0.02" pos="0 0.055 {SPOUT_Z + 0.03}" {dark}/>
<geom name="{name}_hopper" type="cylinder" size="0.055 0.09" pos="0 0 0.34" {clear}/>
<body name="{name}_knob" pos="0 {KNOB_Y} {KNOB_Z - 0.02}">
<joint name="{name}_knob" type="hinge" axis="0 1 0" frictionloss="0.15" damping="0.02" armature="0.0005"/>
<geom name="{name}_knob" type="box" size="0.007 0.018 0.026" mass="0.03" friction="1 0.01 0.001" rgba="0.85 0.85 0.87 1"/>
<geom name="{name}_axle" type="cylinder" size="0.006 0.02" pos="0 0.036 0" euler="90 0 0" mass="0.01" contype="0" conaffinity="0" {dark}/>
</body></body>"""


def food_cup(name: str, pos) -> str:
    return f'<body name="{name}" pos="{v(pos)}"><freejoint/>\n{cup_geoms(name, CUP_R, CUP_H, 0.0025, 0.010, mass=CUP_MASS, rgba="0.9 0.75 0.4 0.7", friction="0.8 0.01 0.001")}\n</body>'


def kibble(n: int, pos) -> str:
    """n pieces waiting out of the way inside the hopper (they collide with nothing until dispensed)."""
    x, y, z = pos
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        a, r, h = rng.uniform(0, 2 * np.pi), 0.048 * np.sqrt(rng.uniform()), rng.uniform(0.26, 0.38)
        out.append(f'<body name="kibble{i}" pos="{v(x + r * np.cos(a), y + r * np.sin(a), z + h)}" gravcomp="1"><freejoint/>'
                   f'<geom name="kibble{i}" type="sphere" size="{KIBBLE_R}" mass="{KIBBLE_G / 1000}" rgba="0.55 0.33 0.15 1" contype="0" conaffinity="0" '
                   f'condim="6" priority="1" solref="0.005 1" friction="0.45 0.005 0.002"/></body>')
    return "\n".join(out)


class Dispenser:
    """Per-step hook: lets out kibble at the spout as the knob turns (either way)."""

    def __init__(self, env, name: str, pos, n: int):
        m = env.model
        self.m, self.d, self.n, self.out, self.next = m, env.data, n, 0, 0.0
        self.adr = int(m.joint(f"{name}_knob").qposadr[0])
        self.last, self.turned = float(env.data.qpos[self.adr]), 0.0
        self.body = m.body(name).id
        self.jnt = [m.body_jntadr[m.body(f"kibble{i}").id] for i in range(n)]
        self.rng = np.random.default_rng(env.seed)
        env.hooks.append(self.step)

    def step(self, m, d):
        q = float(d.qpos[self.adr])
        play = np.radians(8)  # the first 8 degrees after a change of direction let nothing out
        if abs(q - self.last) > play:
            self.turned += abs(q - self.last) - play
            self.last = q - play * np.sign(q - self.last)
        due = min(self.n, int(self.turned / TWIST * G_PER_TWIST / KIBBLE_G))
        if self.out < due and d.time > self.next:  # one at a time, or they appear inside each other
            self.next = d.time + 0.03
            i = self.out
            b, g = m.body(f"kibble{i}").id, m.geom(f"kibble{i}").id
            a, v_ = m.jnt_qposadr[self.jnt[i]], m.jnt_dofadr[self.jnt[i]]
            d.qpos[a:a + 3] = d.xpos[self.body] + [0, 0, SPOUT_Z] + np.r_[self.rng.uniform(-0.012, 0.012, 2), -0.01]
            d.qvel[v_:v_ + 6] = [0, 0, -0.6, 0, 0, 0]
            m.geom_contype[g] = m.geom_conaffinity[g] = 1
            m.body_contype[b] = m.body_conaffinity[b] = 1  # MuJoCo filters by body first
            m.body_gravcomp[b] = 0
            self.out += 1

    def grams(self) -> float:
        return self.out * KIBBLE_G


def items(disp: str, disp_pos, cup: str, cup_pos) -> list[dict]:
    return [dict(id=disp, name="dry food dispenser", kind="device", sim_body=disp, location=dict(place="counter", pos=list(map(float, disp_pos)), known=True), size_m=[2 * HALF, 2 * HALF, 0.43],
                 grams_per_twist=G_PER_TWIST, twist_deg=180, knob=f"{disp}_knob", uses=["let out a measured portion of dry cat food"]),
            dict(id=f"{disp}_knob", name="dispenser knob", kind="knob", sim_body=f"{disp}_knob", sim_joint=f"{disp}_knob", part_of=disp, size_m=[0.014, 0.036, 0.052],
                 grasp_points=dict(front=dict(pos=[0, -0.004, 0], approach=[0, 1, 0], opening=[1, 0, 0])), hinge=dict(axis=[0, 1, 0]),
                 location=dict(place="dispenser", pos=[float(disp_pos[0]), float(disp_pos[1]) + KNOB_Y, float(disp_pos[2]) + KNOB_Z - 0.02], known=True)),
            dict(id=cup, name="dry food cup", kind="tool", sim_body=cup, location=dict(place="under the dispenser", pos=list(map(float, cup_pos)), known=True, on=disp, from_it=[float(a - b) for a, b in zip(cup_pos, disp_pos)]),
                 size_m=[2 * CUP_R, 2 * CUP_R, CUP_H], mass_kg=CUP_MASS, profile=[[0.0, CUP_R], [CUP_H, CUP_R]], mouth=dict(pos=[0, 0, CUP_H], radius=CUP_R - 0.0025),
                 opening=dict(center=[0, 0, CUP_H], half_size=[CUP_R, CUP_R]),
                 grasp_points=dict(side=dict(pos=[0, 0, 0.062], approach=[0, 1, 0], opening=[1, 0, 0])), uses=["carry dry cat food"])]
