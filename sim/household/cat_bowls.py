"""Water and dry food bowls for the floor, as MJCF text. Sizes are for a 3 cup (710 ml)
non-skid steel bowl, a common size; Tom's own bowls are unknown."""

from __future__ import annotations

from .shapes import cup_geoms, v

R_OUT, HEIGHT, WALL, FLOOR, MASS = 0.076, 0.050, 0.003, 0.008, 0.25


def bowl(name: str, xy, z: float = 0.0, rgba="0.75 0.77 0.8 1") -> str:
    """A free-standing round bowl with a rubber foot."""
    return f"""<body name="{name}" pos="{v(xy[0], xy[1], z)}"><freejoint/>
{cup_geoms(name, R_OUT, HEIGHT, WALL, FLOOR, mass=MASS, rgba=rgba)}
<geom name="{name}_water" type="cylinder" size="{R_OUT - WALL:.4f} 0.0005" pos="0 0 {FLOOR + 0.0005}" rgba="0.2 0.5 0.9 0" contype="0" conaffinity="0" mass="0"/>
</body>"""


def mat(name: str, xy, half=(0.24, 0.15)) -> str:
    """A thin feeding mat: only a picture, 1 mm thick, nothing collides with it."""
    return f'<geom name="{name}" type="box" size="{half[0]} {half[1]} 0.0005" pos="{v(xy[0], xy[1], 0.0005)}" rgba="0.35 0.45 0.4 1" contype="0" conaffinity="0"/>'


def item(name: str, label: str, xy) -> dict:
    """Its entry for the house tool list."""
    r = R_OUT - WALL
    return dict(id=name, name=label, kind="container", sim_body=name, location=dict(place="feeding mat", pos=[xy[0], xy[1], 0.0], known=True),
                size_m=[2 * R_OUT, 2 * R_OUT, HEIGHT], mass_kg=MASS, opening=dict(center=[0, 0, HEIGHT], half_size=[r, r]), radius=r,
                floor=FLOOR, profile=[[0.0, R_OUT], [HEIGHT, R_OUT]], inside=[[FLOOR, r]], uses=["cat food and water"])
