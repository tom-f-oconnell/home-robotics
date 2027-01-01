"""A 1 litre straight-sided water decanter that the robot holds round the waist.

From the listed size of the Cambro Camliter WW1000 (24.8 cm tall, 7.0 cm mouth, 9.5 cm
base). ASSUMED: the waist (7.8 cm across) and 0.19 kg empty (the listed shipping weight).
The water in it is worked out by water.py, not by the physics engine."""

from __future__ import annotations

import numpy as np

from .shapes import v

HEIGHT, MASS, WALL = 0.248, 0.19, 0.002
SECTIONS = ((0.0, 0.03, 0.0475), (0.03, 0.17, 0.039), (0.17, 0.248, 0.035))  # z from, z to, outer radius
GRIP_Z = 0.11


def decanter(name: str, pos) -> str:
    gs = []
    for i, (a, b, r) in enumerate(SECTIONS):
        gs.append(f'<geom name="{name}_{i}" type="cylinder" size="{r} {(b - a) / 2:.4f}" pos="0 0 {(a + b) / 2:.4f}" mass="{MASS * (b - a) / HEIGHT:.4f}" '
                  f'rgba="0.75 0.88 0.95 0.35" friction="0.8 0.01 0.001"/>')
        gs.append(f'<geom name="{name}_water{i}" type="cylinder" size="{r - WALL} 0.0005" pos="0 0 {a + 0.003:.4f}" rgba="0.2 0.5 0.9 0" contype="0" conaffinity="0" mass="0"/>')
    return f'<body name="{name}" pos="{v(pos)}"><freejoint/>\n' + "\n".join(gs) + "\n</body>"


def inside_points(n: int = 6000, seed: int = 0):
    """(points inside the decanter, its volume in ml), for water.py."""
    rng = np.random.default_rng(seed)
    p = np.c_[rng.uniform(-0.048, 0.048, (n * 3, 2)), rng.uniform(WALL, HEIGHT, n * 3)]
    r = np.zeros(len(p))
    for a, b, ro in SECTIONS:
        r[(p[:, 2] >= a) & (p[:, 2] < b)] = ro - WALL
    ok = np.hypot(p[:, 0], p[:, 1]) < r
    return p[ok], float(ok.mean() * 0.096 ** 2 * (HEIGHT - WALL) * 1e6)


def item(name: str, pos) -> dict:
    r = 2 * SECTIONS[1][2]
    return dict(id=name, name="1 litre water decanter", kind="tool", sim_body=name, location=dict(place="counter by the sink", pos=list(map(float, pos)), known=True),
                size_m=[r, r, HEIGHT], mass_kg=MASS, profile=[[z, ro] for a, b, ro in SECTIONS for z in (a, b)],
                inside=[[max(a, WALL), ro - WALL] for a, _, ro in SECTIONS], clear=True, mouth=dict(pos=[0, 0, HEIGHT], radius=SECTIONS[2][2] - WALL),
                grasp_points=dict(side=dict(pos=[0, 0, GRIP_Z], approach=[0, 1, 0], opening=[1, 0, 0])), uses=["carry and pour water"])
