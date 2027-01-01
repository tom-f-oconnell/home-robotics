"""Brackets for the optional pivoting rear axle, for the stock 5 in casters.

    python -m robot.cad.rear_axle.build               # cutting files, STEP and the checks, 20 s
    python -m robot.cad.rear_axle.build --pictures    # also docs/img/rear_axle_*.png

Frame: the robot's base (mm; x forward, y left, z up, origin on the floor between the driven
wheels). Everything is the same for both robot designs, because they share the base.

How it works: a beam of 3060 profile lying flat behind the frame carries both casters. Two
plates clamp it to a 20 mm shaft, which turns in two pillow blocks on top of the frame. Two
sleeved screws on the frame sit in oversized holes of the front plate and stop the swing.

Nothing here has been built or load-tested.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from types import SimpleNamespace as NS

from build123d import Compound, Cone, ExportDXF, Pos, Rot, Unit, export_step, export_stl
from cad_build import checks
from cad_build.flat import Flat
from cad_build.geom import box, cyl_x, cyl_z, reframe

HERE = Path(__file__).resolve().parent
OUT = HERE / "cut"
IMG = HERE.parents[2] / "docs" / "img"

# --- the frame, measured in AhaRobot's CAD (astra_description/meshes/base_link.STL) ------
FRAME_Z = (147.0, 177.0)
CROSS_X = (-525.0, -495.0)      # rear cross-member, 3030, over the full 500 mm
BRACE_X = -403.6                # nearest point of the column's diagonal brace at the shaft's height
CASTER_Y = 176.5                # AhaRobot has them at 212.5; further in, a caster turned sideways stays within the front wheels' width
CASTER_HOLES = (22.5, 37.5)     # half spacing across and along the beam (the plate is turned 90 degrees)
CASTER_PLATE = (32.5, 47.5)     # half size
CASTER_H, CASTER_R, CASTER_TRAIL, CASTER_W = 150.0, 62.5, 35.0, 33.0

# --- bought parts ------------------------------------------------------------------------
SHAFT_D, SHAFT_L = 20.0, 200.0
KP_H, KP_L, KP_E, KP_FOOT, KP_RING, KP_TOP = 28.0, 100.0, 80.0, 20.0, 21.0, 55.0   # KP004 pillow block; the foot's width is an estimate
SHF_W, SHF_L, SHF_T, SHF_F, SHF_B = 60.0, 20.0, 8.0, 37.0, 48.0                   # SHF20 clamp

# --- choices -----------------------------------------------------------------------------
T, BAR = 6.35, 101.6            # all plates are straight pieces of 1/4 x 4 in 6061 aluminium bar
GAP = 10.0                      # frame to front plate: room for screw heads
SWING = 4.0                     # degrees each way
STOP_Y, SLEEVE_R, SLEEVE_L = 90.0, 10.0, 14.0
BEAM_L = 456.0
M8, M6 = 9.0, 6.6               # clearance holes

ADAPTER_Z = CASTER_H
BEAM_Z = (ADAPTER_Z + T, ADAPTER_Z + T + 30)
PLATE_X = CROSS_X[0] - GAP      # front face of the front plate
BEAM_X = (PLATE_X - T - 60, PLATE_X - T)
AXIS_X = sum(BEAM_X) / 2        # where the casters swivel
SHAFT_Z = FRAME_Z[1] + T + KP_H
PILLOWS = ((CROSS_X[0] + CROSS_X[1]) / 2, -425.0)
SHAFT_X = (-610.0, -610.0 + SHAFT_L)
STOP_Z = sum(FRAME_Z) / 2       # the slot in the back of the cross-member
STOP_MOVE = math.hypot(STOP_Y, SHAFT_Z - STOP_Z) * math.radians(SWING)
STOP_HOLE = 2 * (SLEEVE_R + STOP_MOVE)
BEAM_MID = sum(BEAM_Z) / 2


def plates():
    """The five plates, drawn flat: (Flat, countersinks). Front and rear are seen from the
    front of the robot's own axes (y, z); the others from above (x, y)."""
    z0 = math.floor(STOP_Z - STOP_HOLE / 2 - 8)
    rear_top = BEAM_Z[0] + 77
    half = math.ceil(STOP_Y + STOP_HOLE / 2 + 11)
    shaft = [(0.0, SHAFT_Z, SHAFT_D + 1)] + [(s * SHF_B / 2, SHAFT_Z, M6) for s in (-1, 1)]
    front = Flat("front_plate", -half, half, z0, z0 + BAR, T, holes=shaft + [(s * y, BEAM_MID, M8) for y in (35, 62) for s in (-1, 1)]
                 + [(s * STOP_Y, STOP_Z, round(STOP_HOLE, 1)) for s in (-1, 1)])
    rear = Flat("rear_plate", -BAR / 2, BAR / 2, BEAM_Z[0], rear_top, T, holes=shaft + [(s * y, BEAM_MID, M8) for y in (16, 40) for s in (-1, 1)])
    bearing = Flat("bearing_plate", CROSS_X[0] + 1, -410, -BAR / 2, BAR / 2, T, z=FRAME_Z[1],
                   holes=[(x, s * KP_E / 2, M8) for x in PILLOWS for s in (-1, 1)] + [(-467.0, s * 15.0, M8) for s in (-1, 1)])
    a = Flat("caster_plate", AXIS_X - 35, AXIS_X + 35, CASTER_Y - BAR / 2, CASTER_Y + BAR / 2, T, z=ADAPTER_Z)
    a.holes = [(AXIS_X + i * CASTER_HOLES[0], CASTER_Y + j * CASTER_HOLES[1], M8) for i in (-1, 1) for j in (-1, 1)]
    a.holes += [(AXIS_X + i * 15, CASTER_Y + j * 12, M8) for i in (-1, 1) for j in (-1, 1)]
    return {"front_plate": front, "rear_plate": rear, "bearing_plate": bearing, "caster_plate": a}


def profile_y(x0, x1, y0, y1, z0, z1):
    """30 series profile along y with its 8 mm slots."""
    p = box(x0, x1, y0, y1, z0, z1)
    for k in range(round((x1 - x0) / 30)):
        x = x0 + 15 + 30 * k
        p -= box(x - 4.1, x + 4.1, y0 - 1, y1 + 1, z1 - 9, z1 + 1) + box(x - 4.1, x + 4.1, y0 - 1, y1 + 1, z0 - 1, z0 + 9)
    z = (z0 + z1) / 2
    return p - box(x1 - 9, x1 + 1, y0 - 1, y1 + 1, z - 4.1, z + 4.1) - box(x0 - 1, x0 + 9, y0 - 1, y1 + 1, z - 4.1, z + 4.1)


def sleeve():
    """Rubbery sleeve over the stop screw, its head sunk in. Along +x from 0 (the frame's side)."""
    return cyl_x(SLEEVE_R, 0, SLEEVE_L) - cyl_x(4.3, -1, SLEEVE_L + 1) - cyl_x(7.5, SLEEVE_L - 5, SLEEVE_L + 1)


def countersunk():
    """The caster plate with its countersinks: the casters' holes from above, the beam's from below."""
    f = plates()["caster_plate"]
    b = f.solid()
    for k, (x, y, d) in enumerate(f.holes):
        from_top = k < 4
        cone = Pos(0, 0, 2.3) * Cone(M8 / 2, 9.3, 4.6 + 0.2)
        b -= Pos(x, y, f.z + T - 4.6) * cone if from_top else Pos(x, y, f.z + 4.6) * Rot(180, 0, 0) * cone
    return b


def screw(at, axis, length, head_d, head_h, d=8.0, nut=0.0):
    """Screw with its head's underside at `at`, pointing along `axis` ("x", "-x", "z", "-z");
    `nut`: the grip up to a hex nut, drawn round."""
    c = cyl_z(d / 2 - 0.05, 0, length) + cyl_z(head_d / 2, -head_h, 0)
    if nut:
        c += cyl_z(0.58 * 1.625 * d, nut, nut + 0.95 * d)
    turn = {"z": Rot(0, 0, 0), "-z": Rot(180, 0, 0), "x": Rot(0, 90, 0), "-x": Rot(0, -90, 0)}[axis]
    return Pos(*at) * turn * c


def screws():
    """{"fixed": {...}, "axle": {...}}: the screws whose heads or nuts could get in the way."""
    p, top = plates(), FRAME_Z[1] + T
    fixed, axle = {}, {}
    for s in (-1, 1):
        n = "left" if s > 0 else "right"
        fixed[f"rear pillow screw {n}"] = screw((PILLOWS[0], s * KP_E / 2, top + 9), "-z", 24, 13, 8)
        fixed[f"front pillow screw {n}"] = screw((PILLOWS[1], s * KP_E / 2, top + 9), "-z", 30, 13, 8, nut=9 + T)
        fixed[f"rail screw {n}"] = screw((-467.0, s * 15, top), "-z", 15, 14, 4.4)
        fixed[f"stop screw {n}"] = screw((CROSS_X[0] - SLEEVE_L + 5, s * STOP_Y, STOP_Z), "x", 17.5, 14, 4.4)
        for x, ax, where in ((PLATE_X, "-x", "front"), (BEAM_X[0] - T, "x", "rear")):
            axle[f"clamp screw {where} {n}"] = screw((x, s * SHF_B / 2, SHAFT_Z), ax, 25, 10, 6, d=6, nut=T + SHF_T)
    for y, _, d in [(y, z, d) for y, z, d in p["front_plate"].holes if d == M8]:
        axle[f"front beam screw {y:g}"] = screw((PLATE_X, y, BEAM_MID), "-x", 15, 14, 4.4)
    for y, _, d in [(y, z, d) for y, z, d in p["rear_plate"].holes if d == M8]:
        axle[f"rear beam screw {y:g}"] = screw((BEAM_X[0] - T, y, BEAM_MID), "x", 15, 14, 4.4)
    return {"fixed": fixed, "axle": axle}


def caster(angle=0.0, side=1):
    """Simplified stock caster; angle 0 trails behind the robot."""
    c = box(-CASTER_PLATE[0], CASTER_PLATE[0], -CASTER_PLATE[1], CASTER_PLATE[1], CASTER_H - 3, CASTER_H)
    for i in (-1, 1):
        for j in (-1, 1):
            c -= cyl_z(5, CASTER_H - 4, CASTER_H + 1, i * CASTER_HOLES[0], j * CASTER_HOLES[1])
    wheel = Rot(90, 0, 0) * cyl_z(CASTER_R, -CASTER_W / 2, CASTER_W / 2)
    swivel = cyl_z(28, 128, CASTER_H - 3) + Pos(-CASTER_TRAIL, 0, CASTER_R) * wheel
    for s in (-1, 1):
        swivel += box(-CASTER_TRAIL - 15, 20, min(s * 19, s * 22), max(s * 19, s * 22), 50, 130)
    return Pos(AXIS_X, side * CASTER_Y, 0) * Compound(children=[c, Rot(0, 0, angle) * swivel])


def pillow(x):
    z = FRAME_Z[1] + T
    b = box(x - KP_FOOT / 2, x + KP_FOOT / 2, -KP_L / 2, KP_L / 2, z, z + 9) + cyl_x(KP_TOP - KP_H, x - 7, x + 7, 0, SHAFT_Z)
    b += cyl_x(14, x - KP_RING / 2, x + KP_RING / 2, 0, SHAFT_Z)
    b -= cyl_x(SHAFT_D / 2, x - 50, x + 50, 0, SHAFT_Z)
    for s in (-1, 1):
        b -= cyl_z(4.5, z - 1, z + 10, x, s * KP_E / 2)
    return b


def clamp(x0, away):
    """SHF20 with its flange against the plate at x0, body towards `away` (+1 or -1)."""
    f = lambda a, b: (min(x0 + away * a, x0 + away * b), max(x0 + away * a, x0 + away * b))  # noqa: E731
    c = box(*f(0, SHF_T), -SHF_W / 2, SHF_W / 2, SHAFT_Z - 10, SHAFT_Z + 10) + box(*f(0, SHF_L), -17, 17, SHAFT_Z - SHF_F / 2, SHAFT_Z + SHF_F / 2)
    c -= cyl_x(SHAFT_D / 2, x0 - 50, x0 + 50, 0, SHAFT_Z)
    for s in (-1, 1):
        c -= cyl_x(M6 / 2, x0 - 50, x0 + 50, s * SHF_B / 2, SHAFT_Z)
    return c


def parts(swivel=(0.0, 0.0)):
    """{"fixed": [...], "axle": [...]}, each a list of NS(name, shape, kind)."""
    p = plates()
    up = lambda f, x: Pos(x, 0, 0) * reframe(f.solid(), (0, 1, 0), (1, 0, 0))  # noqa: E731
    frame = [
        ("rear cross-member", profile_y(*CROSS_X, -250, 250, *FRAME_Z)),
        ("centre rail", box(CROSS_X[1], 5, -30, 30, *FRAME_Z) - box(CROSS_X[1] - 1, 6, 10.9, 19.1, 168, 178) - box(CROSS_X[1] - 1, 6, -19.1, -10.9, 168, 178)),
        ("left rail", box(CROSS_X[1], 5, 220, 250, *FRAME_Z)),
        ("right rail", box(CROSS_X[1], 5, -250, -220, *FRAME_Z)),
        ("column brace", box(BRACE_X, -360, -30, 30, FRAME_Z[1], 240)),
    ]
    fixed = [NS(name=n, shape=s, kind="frame") for n, s in frame]
    fixed.append(NS(name="bearing_plate", shape=p["bearing_plate"].solid(), kind="plate"))
    fixed += [NS(name=f"pillow block {i + 1}", shape=pillow(x), kind="bought") for i, x in enumerate(PILLOWS)]
    fixed += [NS(name=f"stop sleeve {'left' if s > 0 else 'right'}", kind="sleeve",
                 shape=Pos(CROSS_X[0], s * STOP_Y, STOP_Z) * Rot(0, 0, 180) * sleeve()) for s in (1, -1)]
    axle = [
        NS(name="front_plate", shape=up(p["front_plate"], PLATE_X - T), kind="plate"),
        NS(name="rear_plate", shape=up(p["rear_plate"], BEAM_X[0] - T), kind="plate"),
        NS(name="beam", shape=profile_y(*BEAM_X, -BEAM_L / 2, BEAM_L / 2, *BEAM_Z), kind="beam"),
        NS(name="shaft", shape=cyl_x(SHAFT_D / 2, *SHAFT_X, 0, SHAFT_Z), kind="bought"),
        NS(name="clamp front", shape=clamp(BEAM_X[1], -1), kind="bought"),
        NS(name="clamp rear", shape=clamp(BEAM_X[0], 1), kind="bought"),
    ]
    for s, name in ((1, "left"), (-1, "right")):
        cp = Pos(0, 0 if s > 0 else -2 * CASTER_Y, 0) * countersunk()
        axle.append(NS(name=f"caster_plate {name}", shape=cp, kind="plate"))
        axle.append(NS(name=f"caster {name}", shape=caster(swivel[0 if s > 0 else 1], s), kind="caster"))
    more = screws()
    fixed += [NS(name=n, shape=s, kind="screw") for n, s in more["fixed"].items()]
    axle += [NS(name=n, shape=s, kind="screw") for n, s in more["axle"].items()]
    return {"fixed": fixed, "axle": axle}


def tilted(items, degrees):
    turn = Pos(0, 0, SHAFT_Z) * Rot(degrees, 0, 0) * Pos(0, 0, -SHAFT_Z)
    return [NS(name=i.name, shape=turn * i.shape, kind=i.kind) for i in items]


def check():
    """Nothing runs into anything, level or tilted, with the casters pointing any way."""
    for f in plates().values():
        assert not f.problems(web=3.0), (f.name, f.problems(web=3.0))
    a = parts()
    for group in a.values():
        bad = checks.interferences(group, tolerance=1.0)
        assert not bad, bad
    for swivel in (0, 45, 90, 135, 180, 225, 270, 315):
        axle = parts((swivel, swivel))["axle"]
        for deg in (-SWING + 0.1, 0, SWING - 0.1):
            hit = checks.cross_interferences(a["fixed"], tilted(axle, deg), tolerance=1.0)
            assert not hit, (swivel, deg, hit)
    # the stop really stops it, both ways
    plate = [i for i in a["axle"] if i.name == "front_plate"]
    sleeves = [i for i in a["fixed"] if i.kind == "sleeve"]
    for deg in (-SWING - 0.4, SWING + 0.4):
        assert checks.cross_interferences(sleeves, tilted(plate, deg), tolerance=0.1), f"no stop at {deg}"
    print("fit: clear at every swivel angle tried, from -4 to +4 degrees; stops touch just past 4")


def strength(kg=63.0, share=0.45, bump=3.0, push=300.0):
    """Hand calculation. Load case: `bump` times the weight on the casters, and at the same time
    one caster shoved backwards with `push` N at the floor. Both are guesses."""
    w = kg * 9.81 * share * bump
    arm = PILLOWS[0] - (AXIS_X - CASTER_TRAIL)
    pitch, yaw = w * arm + push * SHAFT_Z, push * CASTER_Y
    m = math.hypot(pitch, yaw)
    bolt = 31.0  # mm^3, M8 at its thread root
    rows = [
        ("Shaft, 20 mm, bending at the rear bearing", m / (math.pi * SHAFT_D ** 3 / 32), 370.0, "MPa", "1045 steel's yield; hardened is more"),
        ("Pillow block, load on the rear one", m / abs(PILLOWS[0] - PILLOWS[1]) + w, 5050.0, "N", "KP004 static rating"),
        ("Beam, bending at the middle", w / 2 * CASTER_Y / 5000.0, 160.0, "MPa", "6063 yield; section modulus 5,000 mm3 is an estimate"),
        ("Stop screw M8, bending", w / 2 * CASTER_Y / STOP_Y * 12 / bolt, 640.0, "MPa", "class 8.8 yield; all the load on one caster's side"),
        ("Front and rear plates, bending", push * (SHAFT_Z - BEAM_MID) / 4 / (140 * T ** 2 / 6), 240.0, "MPa", "6061-T6 yield"),
    ]
    return NS(weight=w, pitch=pitch / 1000, yaw=yaw / 1000, rows=rows)


def write():
    OUT.mkdir(exist_ok=True)
    for name, f in plates().items():
        flat = Pos(-f.x0, -f.y0, -f.z) * f.solid()
        dxf = ExportDXF(unit=Unit.MM)
        dxf.add_shape(flat.faces().sort_by(lambda s: s.center().Z)[0])
        dxf.write(str(OUT / f"{name}.dxf"))
    s = Rot(0, -90, 0) * sleeve()
    export_stl(Pos(0, 0, -s.bounding_box().min.Z) * s, str(OUT / "stop_sleeve.stl"), 0.02, 0.2)
    a = parts()
    export_step(Compound(children=[Compound(children=i.shape.solids(), label=i.name) for g in a.values() for i in g]), str(HERE / "rear_axle.step"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pictures", action="store_true")
    a = ap.parse_args()
    for f in plates().values():
        w, h = f.size
        print(f"{f.name:14} {w:6.1f} x {h:5.1f} x {T} mm, {f.solid().volume * 2.7e-6:.2f} kg")
    print(f"casters swivel {-AXIS_X:.1f} mm behind the front axle, shaft {SHAFT_Z:.1f} mm up, stop holes {STOP_HOLE:.1f} mm")
    check()
    s = strength()
    print(f"load case: {s.weight:.0f} N up, moments {s.pitch:.0f} and {s.yaw:.0f} N m")
    for n, v, lim, u, why in s.rows:
        print(f"{n:45} {v:6.0f} of {lim:.0f} {u}: {lim / v:.1f}x ({why})")
    write()
    if a.pictures:
        from . import pictures
        pictures.main()


if __name__ == "__main__":
    main()
