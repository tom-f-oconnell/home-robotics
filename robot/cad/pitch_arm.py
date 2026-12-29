"""Concept CAD of the swinging ("pitch") arm, as solids for pictures and the simulated look.

Every part is given in the frame of the simulated link it moves with (mm; x along the arm,
y along the pitch axes, z up). They have no part in the physics: masses, joints and contact
shapes are in robot/aharobot/build_pitch_arm.py.

    python -m robot.cad.pitch_arm        # writes robot/aharobot/meshes/pitch/*.stl
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

from build123d import Compound, Pos, Rot
from cad_build import checks
from cad_build.geom import box, cyl_x, cyl_y, cyl_z, prism_xz
from cad_build.params import ParamSet

HERE = Path(__file__).resolve().parent
AHAROBOT = HERE.parent / "aharobot"
OUT = AHAROBOT / "meshes" / "pitch"
sys.path.insert(0, str(AHAROBOT))
from build_pitch_arm import CARRIAGE_TO_YAW, L_FORE, L_UPPER, ROLL_OFFSET, SHOULDER_DZ  # noqa: E402


@dataclass
class Motors:
    j4340_d: float = 57.0
    j4340_h: float = 53.3
    j4310_d: float = 57.0
    j4310_h: float = 46.0
    servo_l: float = 45.0
    servo_w: float = 25.0
    servo_h: float = 35.0


@dataclass
class Belt:
    big_teeth: int = 40
    small_teeth: int = 20
    pitch: float = 5.0
    width: float = 15.0
    centre: float = 85.0


@dataclass
class Arm:
    plate: float = 5.0
    fork_drop: float = 60.0
    profile_h: float = 40.0
    profile_w: float = 20.0


@dataclass
class Params(ParamSet):
    motors: Motors = field(default_factory=Motors)
    belt: Belt = field(default_factory=Belt)
    arm: Arm = field(default_factory=Arm)


def slab(x0, x1, r, y0, y1):
    """An upright plate with round ends of radius r, centred on x0 and x1."""
    return box(x0, x1, y0, y1, -r, r) + cyl_y(r, y0, y1, x0) + cyl_y(r, y0, y1, x1)


def motor_y(d, y0, y1, x=0.0):
    """A joint motor on its side: body, and the thinner output flange at y1."""
    return cyl_y(d / 2, y0, y1 - 3, x) + cyl_y(d / 2 - 6, y1 - 3, y1, x)


def profile_x(x0, x1, a: Arm):
    """2040 aluminium profile along x, upright, with its slots."""
    w, h = a.profile_w / 2, a.profile_h / 2
    p = box(x0, x1, -w, w, -h, h)
    for z in (-h / 2, h / 2):
        for s in (-1, 1):
            p -= box(x0 - 1, x1 + 1, min(s * (w - 5), s * (w + 1)), max(s * (w - 5), s * (w + 1)), z - 3, z + 3)
    for s in (-1, 1):
        p -= box(x0 - 1, x1 + 1, -3, 3, min(s * (h - 5), s * (h + 1)), max(s * (h - 5), s * (h + 1)))
    return p


def belt_loop(r0, r1, c, t, y0, y1):
    """A belt of thickness t round pulleys of radius r0 (at x = 0) and r1 (at x = c)."""

    def outline(a, b):
        k = math.degrees(math.acos((a - b) / c))  # where the straight runs touch
        pts = [(a * math.cos(math.radians(q)), a * math.sin(math.radians(q))) for q in _span(k, 360 - k)]
        pts += [(c + b * math.cos(math.radians(q)), b * math.sin(math.radians(q))) for q in _span(-k, k)]
        return prism_xz(pts, y0, y1)

    return outline(r0 + t, r1 + t) - outline(r0, r1)


def _span(a, b, n=24):
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def parts(p: Params) -> dict[str, dict[str, object]]:
    """{link: {finish: solid}}; finishes are the MuJoCo materials printed, aluminium, motor, rubber."""
    m, b, a = p.motors, p.belt, p.arm
    t = a.plate
    upper, fore, roll = L_UPPER * 1000, L_FORE * 1000, ROLL_OFFSET * 1000
    yaw_x, yaw_z = CARRIAGE_TO_YAW * 1000, SHOULDER_DZ * 1000  # the yaw axis and shoulder, in link 1's frame
    r = m.j4340_d / 2
    out: dict[str, dict[str, object]] = {}

    # link 1, the lift carriage: slide plate, and a shelf that clamps the yaw motor
    top = yaw_z - a.fork_drop - t
    ry = m.j4310_d / 2
    zc = top - m.j4310_h / 2
    clamp = box(15, yaw_x, -ry - 6, ry + 6, zc - 14, zc + 14) + cyl_z(ry + 6, zc - 14, zc + 14, yaw_x)
    plate = box(-4, 16, -37.5, 37.5, zc - 25, 50)
    out["link_1"] = {
        "printed": (plate + clamp) - cyl_z(ry, zc - 30, zc + 30, yaw_x),
        "motor": cyl_z(ry, top - m.j4310_h, top - 3, yaw_x) + cyl_z(ry - 6, top - 3, top, yaw_x),
    }

    # link 2, turned by the yaw motor: a fork that holds the shoulder shaft and the fixed big pulley
    big, small = (n * b.pitch / (2 * math.pi) for n in (b.big_teeth, b.small_teeth))
    by0, by1 = 22.0, 22.0 + b.width + 1
    fy = by1 + 2  # inside face of the pulley-side plate
    fork = cyl_z(38, -a.fork_drop - t, -a.fork_drop)
    for y0, y1 in ((fy, fy + t), (-fy - t, -fy)):
        fork += box(-18, 18, y0, y1, -a.fork_drop - t, 0) + cyl_y(18, y0, y1)
    out["link_2"] = {
        "printed": fork,
        "aluminium": cyl_y(big, by0, by1) + cyl_y(6, -fy - t, fy + t),
    }

    # link 3, upper arm: the shoulder motor rides in it and walks round the fixed pulley
    my1 = by0 - 2
    my0 = my1 - m.j4340_h
    c = b.centre
    cheeks = slab(0, c + 40, 22, my1 - 5, my1) + slab(0, c + 40, 22, my0 - 4, my0 + 1)
    cheeks += box(c + 34, c + 60, my0 - 4, my1, -22, 22)
    cheeks -= cyl_y(6.5, -99, 99) + cyl_y(r - 5, my1 - 9, my1 + 1, c)
    ring = cyl_y(r + 6, -15, 11, upper) + box(upper - r - 30, upper - r + 4, -15, 11, -24, 24)
    ring -= cyl_y(r, -99, 99, upper)
    e0, e1 = -m.j4340_h / 2, m.j4340_h / 2
    out["link_3"] = {
        "printed": Compound(children=[cheeks, ring]),
        "aluminium": Compound(children=[profile_x(c + 60, upper - r - 10, a), cyl_y(small, by0, by1, c)]),
        "motor": Compound(children=[motor_y(m.j4340_d, my0 + 1, my1 - 1, c), motor_y(m.j4340_d, e0, e1, upper)]),
        "rubber": belt_loop(big + 0.2, small + 0.2, c, 2.0, by0 + 0.5, by1 - 0.5),
    }

    # link 4, forearm: a fork on the elbow motor, profile, and a clamp for the wrist motor
    def fork_on_motor(reach, h):
        f = slab(0, reach, h, e1 + 0.5, e1 + 0.5 + t) + slab(0, reach, h, e0 - 0.5 - t, e0 - 0.5)
        return f

    elbow = fork_on_motor(50, 20) + box(r + 9, 70, e0 - 0.5 - t, e1 + 0.5 + t, -20, 20)
    ring = cyl_y(r + 6, -15, 11, fore) + box(fore - r - 24, fore - r + 4, -15, 11, -24, 24) - cyl_y(r, -99, 99, fore)
    out["link_4"] = {
        "printed": Compound(children=[elbow, ring]),
        "aluminium": profile_x(70, fore - r - 10, a),
        "motor": motor_y(m.j4340_d, e0, e1, fore),
    }

    # link 5: a fork on the wrist motor, with a face for the roll servo's horn
    x_face = r + 9
    out["link_5"] = {
        "printed": fork_on_motor(x_face - 10, 15) + box(x_face - 8, x_face, e0 - 0.5 - t, e1 + 0.5 + t, -15, 15),
    }

    # link 5r, rolling: the roll servo, and a bracket up to the stock gripper's mounting disc
    x0 = x_face - roll  # this frame sits ROLL_OFFSET along the approach axis
    w = m.servo_w / 2
    servo = box(x0 + 3, x0 + 3 + m.servo_h, -w, w, -w, m.servo_l - w) + cyl_x(10, x0, x0 + 3)
    out["link_5r"] = {
        "motor": servo,
        "printed": box(x0 + 3, x0 + 9, -17, 17, m.servo_l - w, 72) + cyl_x(17, x0 + 3, x0 + 9, 0, 72)
        + box(x0 + 3, x0 + 3 + m.servo_h, -17, 17, m.servo_l - w, m.servo_l - w + 4),
    }
    return out


def main():
    p = Params.load(HERE / "params.toml", sys.argv[1:])
    OUT.mkdir(parents=True, exist_ok=True)
    for link, finishes in parts(p).items():
        for finish, solid in finishes.items():
            v, t = checks.print_mesh(solid, 0.15, 0.3)
            checks.write_stl(OUT / f"{link}_{finish}.stl", v / 1000, t, "metres")
            print(f"{link:8} {finish:10} {len(t):6} triangles")


if __name__ == "__main__":
    main()
