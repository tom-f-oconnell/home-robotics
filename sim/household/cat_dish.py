"""A low dish for wet cat food: a round plate with a low, nearly upright wall that a two-finger hand can pinch."""

from __future__ import annotations

import math

R, WALL_H, T = 0.085, 0.026, 0.005  # 17 cm across: on a 14 cm one the food lay in the inner finger's way


def cat_dish(name="cat_dish", pos=(0, 0, 0), yaw=0.0, mass=0.26, facets=24, rgba="0.95 0.93 0.86 1") -> str:
    """Body with a free joint; origin at the middle of its underside."""
    f = f'friction="0.7 0.01 0.0005" solref="0.004 1" rgba="{rgba}"'
    q = f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"
    # A round wall out of flat pieces: with their ends just meeting, a finger that grips over a joint gets caught on the end of
    # one and lifts the dish after letting go. So each reaches 4 mm past the joint, and its stiffer contact wins over the fingers'
    w = f'friction="1.5 0.01 0.0005" solref="0.004 1" solimp="0.97 0.99 0.0005" priority="1" rgba="{rgba}"'
    g = [f'<geom name="{name}_floor" type="cylinder" size="{R - T / 2} 0.002" pos="0 0 0.002" mass="{mass * .6}" {f}/>']
    for i in range(facets):
        a = 2 * math.pi * i / facets
        g.append(f'<geom type="box" size="{T / 2} {R * math.tan(math.pi / facets) + 0.004:.5f} {WALL_H / 2}" pos="{(R - T / 2) * math.cos(a):.5f} '
                 f'{(R - T / 2) * math.sin(a):.5f} {WALL_H / 2}" quat="{math.cos(a / 2):.6f} 0 0 {math.sin(a / 2):.6f}" mass="{mass * .4 / facets:.5f}" {w}/>')
    return f'<body name="{name}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" quat="{q}"><freejoint/>{"".join(g)}</body>'


def rim_grasp(angle: float, depth=0.012):
    """TCP position in the dish's frame, approach and opening, for pinching the wall at `angle` from above."""
    c, s = math.cos(angle), math.sin(angle)
    r = R - T / 2
    return [r * c, r * s, WALL_H - depth], [0, 0, -1], [c, s, 0]


def item(name, pos, label="clean dish for wet cat food") -> dict:
    pts = {}
    for k in range(8):
        # The simulated finger is made of blocks, with a joint 5 mm up from the grip point. A rim that reaches it gets wedged there and the dish hangs on the finger.
        p, a, o = rim_grasp(k * math.pi / 4, depth=0.003)
        pts[f"rim{k}"] = dict(pos=p, approach=a, opening=o)
    return dict(id=name, name=label, kind="container", sim_body=name, size_m=[2 * R, 2 * R, WALL_H], pinch_m=T,
                location=dict(place="counter", pos=list(pos), known=True), grasp_points=pts,
                opening=dict(center=[0, 0, WALL_H], half_size=[R - T, R - T]), uses=["feed the cat wet food"])
