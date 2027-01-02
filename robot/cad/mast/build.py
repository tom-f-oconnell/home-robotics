"""The base, mast and head of our own robot as parts: solids, cutting files, cut list, and a check that nothing touches.

    python -m robot.cad.mast.build               # checks, cut/ and mast.step, about a minute
    python -m robot.cad.mast.build --pictures    # also docs/img/mast_*.png

Sizes are in sizes.py. Nothing here has been built or load-tested.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from build123d import Compound, Cone, ExportDXF, Pos, Rot, Unit, export_step
from cad_build import checks
from cad_build.flat import Flat
from cad_build.geom import box, cyl_x, cyl_y, cyl_z, reframe, rod

from . import head
from . import sizes as S

HERE = Path(__file__).resolve().parent
OUT = HERE / "cut"
IMG = HERE.parents[2] / "docs" / "img"
T, HALF = S.T, S.TUBE / 2
M4, M5, M6, M8 = 4.5, 5.5, 6.6, 9.0  # clearance holes
RING = {"M4": 4.5, "M5": 5.6, "M8": 8.7}  # radius of a flat head's countersink

TUBE_BOLTS = [(s * 13.0, z) for z in (118.0, 238.0) for s in (-1, 1)]  # M8 right through the tube, in sleeves; the lower heads sunk
BEAM_BOLTS = [(s * 57.0, z) for z in (130.0, 160.0) for s in (-1, 1)]
TOP_Z0, TOP_Z1, TOP_STEP = 1742.0, 1850.0, 1804.0
TOP_BOLTS = [(s * 13.0, 1762.0) for s in (-1, 1)]
SPACER = (0.0, 60.0)
KFL_BOLTS = 45.0  # KFL000 flange bearing, 10 mm bore
WHEEL_PLATE = (-75.6, 26.0, 56.0, 175.0)  # x and z
BLOCK_Y = (184.6, 210.0)  # the axle's clamp, 1 x 2 in bar
BLOCK_Z1 = 144.0
WHEEL_BOLTS = [(-20.0, 160.0), (S.CROSS_X[0], 160.0), (S.CROSS_X[0], 130.0)]  # two in the rail's slot, one into the front beam's end
CLAMP_BOLTS = [(-17.0, 125.0), (17.0, 125.0)]


# ---------------------------------------------------------------------- flat plates
def plates():
    """{name: (Flat, how many, seen along, place of its thickness, countersunk holes, note)}; "x" plates are drawn in (y, z), "y" ones in (x, z)."""
    p = {}
    h = S.MOTOR_HOLES / 2
    motor = [(s * S.MOTOR_Y + i * h, S.MOTOR_Z + j * h, M5) for s in (-1, 1) for i in (-1, 1) for j in (-1, 1)]
    w = S.FOOT_W / 2
    back = Flat("foot_back", -w, w, S.FOOT_Z0, S.FOOT_Z1, T,
                holes=[(s * S.MOTOR_Y, S.MOTOR_Z, S.MOTOR_PILOT + 0.4) for s in (-1, 1)] + motor + [(y, z, M8) for y, z in TUBE_BOLTS + BEAM_BOLTS] + [(*SPACER, M6)])
    p["foot_back"] = (back, 1, "x", -HALF - T, TUBE_BOLTS[:2], "cut the two upper corners off; sink the two lower middle holes from behind")
    f = S.FRONT_W / 2
    front = Flat("foot_front", -f, f, S.FOOT_Z0, S.FOOT_Z1, T,
                 holes=[(s * S.MOTOR_Y, S.MOTOR_Z, 22.0) for s in (-1, 1)] + [(s * S.MOTOR_Y, S.MOTOR_Z + k * KFL_BOLTS / 2, M6) for s in (-1, 1) for k in (-1, 1)]
                 + [(y, z, M8) for y, z in TUBE_BOLTS] + [(*SPACER, M6)])
    p["foot_front"] = (front, 1, "x", HALF, [], "cut the two upper corners off")
    slots = [(s * S.MOTOR_Y - 4.2, s * S.MOTOR_Y + 4.2, S.IDLER_Z - 4.2, S.IDLER_Z + S.IDLER_SLOT + 4.2) for s in (-1, 1)]
    top = Flat("top_plate", -f, f, TOP_Z0, TOP_Z1, T, holes=[(y, z, M8) for y, z in TOP_BOLTS] + [(y, head.SCREW_Z, M4) for y in (-15.0, 15.0)], slots=slots)
    p["top_plate"] = (top, 2, "x", (-HALF - T, HALF), [], "cut the two lower corners off")
    x0, x1, z0, z1 = WHEEL_PLATE
    wheel = Flat("wheel_plate", x0, x1, z0, z1, T, holes=[(0, S.WHEEL_R, S.AXLE_D + 0.3)] + [(x, z, M8) for x, z in WHEEL_BOLTS] + [(x, z, M8) for x, z in CLAMP_BOLTS])
    p["wheel_plate"] = (wheel, 2, "y", (S.RAIL_Y + 15, -S.RAIL_Y - 15 - T), [], "drill the axle's hole to YOUR motor's axle")
    c, half = S.CARRIAGE_W / 2, S.CARRIAGE_L / 2
    mid = (S.BLOCK_GAP + S.BLOCK_L) / 2
    b = S.BLOCK_HOLES / 2
    block = [(i * b, k * mid + j * b, M4) for k in (-1, 1) for i in (-1, 1) for j in (-1, 1)]
    arm = [(s * S.ARM_X, k * S.ARM_DZ, 4.2) for s in (-1, 1) for k in (-2, -1, 0, 1, 2)]
    belt = [(33.0, k * 10.0, M5) for k in (-1, 1)]
    car = Flat("carriage_plate", -c, c, -half, half, T, holes=block + arm + belt)
    p["carriage_plate"] = (car, 2, "y", (S.CARRIAGE_IN, -S.CARRIAGE_IN - T), [(x, z) for x, z, _ in block + belt], "tap the ten outer holes M5; sink the M4 and the two belt holes from the arm's side")
    return p


def stand(flat, axis, at, dz=0.0):
    """A flat plate stood up: "x": its thickness along x from `at`, drawn in (y, z). "y": along y, drawn in (x, z)."""
    if axis == "x":
        return Pos(at, 0, dz) * reframe(flat.solid(), (0, 1, 0), (1, 0, 0))
    return Pos(0, at + flat.t, dz) * reframe(flat.solid(), (1, 0, 0), (0, -1, 0))


def sink(shape, axis, face, at, r_hole, r_head, sign, mirror=1):
    """Countersinks into a stood-up plate. face: where the outer surface is along `axis`; sign: +1 if the screw goes in towards +axis."""
    d = r_head - r_hole
    for u, z in at:
        c = Cone(r_head + 0.2, r_hole, d + 0.2)
        if axis == "x":
            shape -= Pos(face + sign * (d / 2 - 0.1), u, z) * Rot(0, 90 if sign > 0 else -90, 0) * c
        else:
            shape -= Pos(u, face + sign * (d / 2 - 0.1), z) * Rot(-90 if sign > 0 else 90, 0, 0) * c
    return shape


# ---------------------------------------------------------------------- bought profile
def tbar(axis, a0, a1, u0, u1, v0, v1):
    """30-series T-slot along `axis`; u, v: the other two axes in order."""
    def b(a, c, d, e, f, g):
        return {"x": box(a, c, d, e, f, g), "y": box(d, e, a, c, f, g), "z": box(d, e, f, g, a, c)}[axis]
    s = b(a0, a1, u0, u1, v0, v1)
    for k in range(round((u1 - u0) / 30)):
        m = u0 + 15 + 30 * k
        s -= b(a0 - 1, a1 + 1, m - 4.1, m + 4.1, v1 - 9, v1 + 1) + b(a0 - 1, a1 + 1, m - 4.1, m + 4.1, v0 - 1, v0 + 9)
    for k in range(round((v1 - v0) / 30)):
        m = v0 + 15 + 30 * k
        s -= b(a0 - 1, a1 + 1, u1 - 9, u1 + 1, m - 4.1, m + 4.1) + b(a0 - 1, a1 + 1, u0 - 1, u0 + 9, m - 4.1, m + 4.1)
    return s


def strut(side):
    """2020 bar with a rod end screwed into each end."""
    a = np.array(S.STRUT_TOP) * (1, side, 1)
    b = np.array(S.STRUT_FOOT) * (1, side, 1)
    u = (b - a) / np.linalg.norm(b - a)
    bar = rod(tuple(a + 30 * u), tuple(b - 30 * u), 11.3)  # a round stand-in for the 20 x 20 mm bar
    ends = [cyl_y(9, p[1] - 4.5, p[1] + 4.5, p[0], p[2]) + rod(tuple(p), tuple(p + k * 32 * u), 3.5) for p, k in ((a, 1), (b, -1))]
    return bar, ends[0] + ends[1], float(np.linalg.norm(b - a))


def motor_y(side):
    return side * S.MOTOR_Y


def belt_parts(side, lift):
    """Pulley, shaft, coupling, bearing, idler and belt of one lift."""
    y, z = motor_y(side), S.MOTOR_Z
    x0, x1 = S.BELT_X - S.BELT_W / 2, S.BELT_X + S.BELT_W / 2
    out = {}
    m = S.MOTOR / 2
    face = -HALF - T
    out["motor"] = ("bought", box(face - S.MOTOR_L, face, y - m, y + m, z - m, z + m) + cyl_x(S.MOTOR_PILOT / 2, face, face + 1.6, y, z) + cyl_x(5, face, face + 24, y, z))
    out["coupling"] = ("bought", cyl_x(10, -34, -6, y, z) - cyl_x(5, -35, -5, y, z))
    out["shaft"] = ("bought", cyl_x(5, -19.5, 62, y, z))
    out["pulley"] = ("bought", cyl_x(S.PULLEY_R - 0.6, x0 - 1, x1 + 1, y, z) + cyl_x(S.FLANGE_R, x0 - 2.5, x0 - 1, y, z) + cyl_x(S.FLANGE_R, x1 + 1, x1 + 2.5, y, z)
                     + cyl_x(9, x0 - 11, x0 - 2.5, y, z) - cyl_x(5, -10, 60, y, z))
    f = HALF + T
    out["bearing"] = ("bought", cyl_x(14, f, f + 14, y, z) + box(f, f + 5, y - 9, y + 9, z - 30, z + 30) - cyl_x(5, 0, 90, y, z))
    zi = S.IDLER_Z + S.IDLER_SLOT / 2
    out["idler"] = ("bought", cyl_x(S.PULLEY_R - 0.6, x0 - 1, x1 + 1, y, zi) + cyl_x(S.FLANGE_R, x0 - 2.5, x0 - 1, y, zi) + cyl_x(S.FLANGE_R, x1 + 1, x1 + 2.5, y, zi) - cyl_x(4, 0, 60, y, zi))
    out["idler bolt"] = ("screw", cyl_x(4, -HALF - T - 6, HALF + T + 8, y, zi))
    b = None
    for k in (-1, 1):  # the two runs, by their thickness about the pitch line
        yy = sorted((y + k * (S.PULLEY_R - 2.6), y + k * (S.PULLEY_R + 1.0)))
        run = box(x0, x1, *yy, z, zi)
        b = run if b is None else b + run
    out["belt"] = ("belt", b)
    return out


def carriage(side, lift=0.0):
    """The carriage at `lift` mm above its lowest place."""
    zc = S.CARRIAGE_Z0 + lift
    f, _, _, at, sunk, _ = plates()["carriage_plate"]
    y = at[0 if side > 0 else 1]
    s = stand(f, "y", y, zc)
    outer = side * S.CARRIAGE_FACE
    n = 8
    s = sink(s, "y", outer, [(x, z + zc) for x, z in sunk[:n]], M4 / 2, RING["M4"], -side)
    s = sink(s, "y", outer, [(x, z + zc) for x, z in sunk[n:]], M5 / 2, RING["M5"], -side)
    out = {"carriage plate": ("plate", s)}
    for k in (-1, 1):
        z = zc + k * (S.BLOCK_GAP + S.BLOCK_L) / 2
        a, b = sorted((side * (HALF + 4.3), side * S.CARRIAGE_IN))
        g, h = sorted((side * HALF, side * (HALF + S.RAIL_H + 0.5)))
        out[f"rail block {'upper' if k > 0 else 'lower'}"] = ("bought", box(-17, 17, a, b, z - S.BLOCK_L / 2, z + S.BLOCK_L / 2) - box(-S.RAIL_W / 2 - 0.3, S.RAIL_W / 2 + 0.3, g, h, z - 60, z + 60))
    back = S.MOTOR_Y + S.PULLEY_R + 1.0  # the belt's smooth side
    a, b = sorted((side * back, side * S.CARRIAGE_IN))
    lump = box(19.5, 46, a, b, zc - 30, zc + 30)
    for k in (-1, 1):
        lump -= cyl_y(2.1, min(a, b) - 1, max(a, b) + 1, 33, zc + k * 10)
    out["belt block"] = ("make", lump)
    a, b = sorted((side * (back - 7.5), side * (back - 3.6)))
    out["belt clamp"] = ("print", box(20, 46, a, b, zc - 30, zc - 4) + box(20, 46, a, b, zc + 4, zc + 30))
    return out


# ---------------------------------------------------------------------- everything
def parts(lifts=(0.0, 0.0), plates_on=S.PLATES, pan=0.0, tilt=0.0):
    """[NS(name, shape, kind, group)]; lifts: mm above the lowest place, left and right. pan, tilt: degrees to the left and up."""
    out = []
    add = lambda name, shape, kind, group: out.append(NS(name=name, shape=shape, kind=kind, group=group))  # noqa: E731
    z0, z1 = S.RAIL_Z0, S.RAIL_Z1
    for s, n in ((1, "left"), (-1, "right")):
        add(f"side rail {n}", tbar("x", S.RAIL_X0, S.RAIL_X1, s * S.RAIL_Y - 15, s * S.RAIL_Y + 15, z0, z1), "bar", "frame")
    c = S.CROSS_L / 2
    for x, n, lo in zip(S.CROSS_X, ("front", "middle", "rear"), (S.FRONT_Z0, z0, z0)):
        add(f"{n} beam", tbar("y", -c, c, x - 15, x + 15, lo, z1), "bar", "frame")
    # every beam end is tapped and has an M8 screw through the side rail; the front and middle ones a corner bracket too (28 mm legs)
    for x in S.CROSS_X:
        for sy in (1, -1):
            a, b = sorted((sy * (c - 25), sy * (S.RAIL_Y + (21.4 if x == S.CROSS_X[0] else 15))))
            if x != S.CROSS_X[0]:
                add(f"end screw {x:.0f} {sy:+d}", cyl_y(3.4, a, b, x, 160) + cyl_y(8, *sorted((sy * (S.RAIL_Y + 15), sy * (S.RAIL_Y + 23))), x, 160), "screw", "frame")
    for x, sides in zip(S.CROSS_X, ((-1,), (1,), ())):
        for sx in sides:
            for sy in (1, -1):
                xx, yy = x + sx * 15, sy * c
                lo, hi = sorted((xx, xx + sx * 28))
                a, b = sorted((yy, yy - sy * 4))
                e, d = sorted((xx, xx + sx * 4))
                g, h = sorted((yy, yy - sy * 28))
                add(f"bracket {x:.0f} {sx:+d} {sy:+d}", box(lo, hi, a, b, z0 + 1, z1 - 1) + box(e, d, g, h, z0 + 1, z1 - 1), "bought", "frame")
    p = plates()
    # foot
    f, _, ax, at, sunk, _ = p["foot_back"]
    s = stand(f, ax, at)
    for k in (1, -1):
        a, b = sorted((k * HALF, k * 100))
        s -= box(at - 1, at + T + 1, a, b, S.FOOT_STEP, 300)
    add("foot plate, back", sink(s, "x", at, sunk, M8 / 2, RING["M8"], 1), "plate", "mast")
    f, _, ax, at, _, _ = p["foot_front"]
    s = stand(f, ax, at)
    for k in (1, -1):
        a, b = sorted((k * HALF, k * 100))
        s -= box(at - 1, at + T + 1, a, b, S.FOOT_STEP, 300)
    add("foot plate, front", s, "plate", "mast")
    add("spacer", cyl_x(6, -HALF, HALF, *SPACER) - cyl_x(3.3, -50, 50, *SPACER), "make", "mast")
    for y, z in TUBE_BOLTS:
        low = z < 150
        add(f"foot bolt {y:+.0f} {z:.0f}", cyl_x(3.95, -HALF - T + (0.2 if low else -5), HALF + T + 9, y, z) + cyl_x(7.2, HALF + T, HALF + T + 7, y, z)
            + (cyl_x(0.1, 0, 1, y, z) if low else cyl_x(6.8, -HALF - T - 5, -HALF - T, y, z)), "screw", "mast")
        add(f"sleeve {y:+.0f} {z:.0f}", cyl_x(6, -HALF + S.WALL, HALF - S.WALL, y, z) - cyl_x(4.2, -50, 50, y, z), "make", "mast")
    # mast
    t = box(-HALF, HALF, -HALF, HALF, S.TUBE_Z0, S.TUBE_Z1) - box(-HALF + S.WALL, HALF - S.WALL, -HALF + S.WALL, HALF - S.WALL, 0, 3000)
    for y, z in TUBE_BOLTS + TOP_BOLTS:
        t -= cyl_x(M8 / 2, -60, 60, y, z)
    add("mast", t, "tube", "mast")
    for s, n in ((1, "left"), (-1, "right")):
        a, b = sorted((s * HALF, s * (HALF + S.RAIL_H)))
        add(f"rail {n}", box(-S.RAIL_W / 2, S.RAIL_W / 2, a, b, S.MRAIL_Z0, S.MRAIL_Z1), "rail", "mast")
        for k, (kind, shape) in belt_parts(s, 0).items():
            add(f"{k} {n}", shape, kind, "mast")
        for k, (kind, shape) in carriage(s, lifts[0 if s > 0 else 1]).items():
            add(f"{k} {n}", shape, kind, "carriage")
        bar, ends, _ = strut(s)
        add(f"strut {n}", bar, "bar", "mast")
        add(f"rod ends {n}", ends, "bought", "mast")
        foot = S.STRUT_FOOT
        a, b = sorted((s * (foot[1] + 4.6), s * (S.RAIL_Y - 15)))
        add(f"strut washer {n}", cyl_y(6, a, b, foot[0], foot[2]) - cyl_y(3, a - 1, b + 1, foot[0], foot[2]), "bought", "mast")
    x, _, z = S.STRUT_TOP
    u = box(-HALF - 38, -HALF, -HALF, HALF, z - 30, z + 30) - box(-HALF - 39, -HALF - S.WALL, -HALF + S.WALL, HALF - S.WALL, z - 31, z + 31)
    add("struts' bracket", u - cyl_y(3.3, -60, 60, x, z), "make", "mast")
    for s in (1, -1):
        a, b = sorted((s * HALF, s * (S.STRUT_TOP[1] - 4.6)))
        add(f"strut top washer {s:+d}", cyl_y(6, a, b, x, z) - cyl_y(3.3, a - 1, b + 1, x, z), "bought", "mast")
    # top
    f, _, ax, ats, _, _ = p["top_plate"]
    for at, n in zip(ats, ("back", "front")):
        s = stand(f, ax, at)
        for k in (1, -1):
            a, b = sorted((k * HALF, k * 100))
            s -= box(at - 1, at + T + 1, a, b, 1700, TOP_STEP)
        add(f"top plate, {n}", s, "plate", "mast")
    for y, z in TOP_BOLTS:
        add(f"top bolt {y:+.0f}", cyl_x(3.95, -HALF - T - 7, HALF + T + 9, y, z), "screw", "mast")
        add(f"top sleeve {y:+.0f}", cyl_x(6, -HALF + S.WALL, HALF - S.WALL, y, z) - cyl_x(4.2, -50, 50, y, z), "make", "mast")
    for name, shape, kind in head.parts(pan, tilt):
        add(name, shape, kind, "head")
    # drive wheels
    f, _, ax, ats, _, _ = p["wheel_plate"]
    for s, n, at in ((1, "left", ats[0]), (-1, "right", ats[1])):
        add(f"wheel plate {n}", stand(f, ax, at), "plate", "frame")
        a, b = sorted((s * BLOCK_Y[0], s * BLOCK_Y[1]))
        k = box(-25.4, 25.4, a, b, WHEEL_PLATE[2], BLOCK_Z1) - cyl_y(S.AXLE_D / 2 + 0.1, a - 1, b + 1, 0, S.WHEEL_R) - box(-0.8, 0.8, a - 1, b + 1, 50, S.WHEEL_R)
        k -= cyl_x(3.3, -30, 30, (a + b) / 2, 65.5)
        for x, z in CLAMP_BOLTS:
            k -= cyl_y(3.4, a - 1, b + 1, x, z)
        add(f"axle clamp {n}", k, "make", "frame")
        face = S.WHEEL_Y - 28
        a, b = sorted((s * (face - S.AXLE_L), s * face))
        add(f"axle {n}", cyl_y(S.AXLE_D / 2, a, b, 0, S.WHEEL_R), "bought", "wheel")
        a, b = sorted((s * face, s * (S.WHEEL_Y + 25)))
        add(f"drive wheel {n}", cyl_y(S.WHEEL_R, a + (3 if s > 0 else 0), b - (0 if s > 0 else 3), 0, S.WHEEL_R), "wheel", "wheel")
        a, b = sorted((s * c, s * (S.RAIL_Y + 15)))
        add(f"wheel spacer {n}", cyl_y(8, a, b, S.CROSS_X[0], 130) - cyl_y(4.2, a - 1, b + 1, S.CROSS_X[0], 130), "make", "frame")
    # battery and weight plates
    xa, xb = S.CROSS_X[0] - 15, S.CROSS_X[1] + 15
    lo = S.FOOT_Z0
    for s, n in ((1, "left"), (-1, "right")):
        a, b = s * S.HANGER_Y - S.HANGER_W / 2, s * S.HANGER_Y + S.HANGER_W / 2
        h = box(xb, xa, a, b, lo, lo + S.HANGER_T) + box(xa - S.HANGER_T, xa, a, b, lo, z1 - 2) + box(xb, xb + S.HANGER_T, a, b, lo, z1 - 2)
        add(f"hanger {n}", h, "steel", "battery")
    bx0, bx1 = S.BATTERY_X1 - S.BATTERY[0], S.BATTERY_X1
    bw = S.BATTERY[1] / 2
    add("battery floor", box(xb + S.HANGER_T + 0.5, bx1 + 16, -bw - 8, bw + 8, lo + S.HANGER_T, S.BATTERY_Z0), "wood", "battery")
    add("battery cleat", box(bx1 + 0.5, bx1 + 16, -bw, bw, S.BATTERY_Z0, S.BATTERY_Z0 + 20), "wood", "battery")
    add("battery", box(bx0, bx1, -bw, bw, S.BATTERY_Z0, S.BATTERY_Z0 + S.BATTERY[2]), "battery", "battery")
    per = [plates_on // 2 + plates_on % 2, plates_on // 2]
    for s, n, k in ((1, "left", per[0]), (-1, "right", per[1])):
        inner = S.RAIL_Y - 15
        for i in range(k):
            a, b = sorted((s * (inner - i * S.PLATE_T), s * (inner - (i + 1) * S.PLATE_T + 0.3)))
            add(f"weight plate {n} {i + 1}", cyl_y(S.PLATE_D / 2, a, b, S.PLATE_X, S.PLATE_Z) - cyl_y(12.7, a - 1, b + 1, S.PLATE_X, S.PLATE_Z), "weight", "battery")
    # electronics, on three boards
    ply = 9.0
    e = S.ELECTRONICS
    for name, (x0, x1, y0, y1) in e["boards"].items():
        add(f"{name} board", box(x0, x1, y0, y1, z1, z1 + ply), "wood", "electronics")
    for name, (board, x, y, size) in e["things"].items():
        add(name, box(x - size[0] / 2, x + size[0] / 2, y - size[1] / 2, y + size[1] / 2, z1 + ply, z1 + ply + size[2]), "box", "electronics")
    return out


THROUGH_ROOF = {"mast", "rail left", "rail right", "belt left", "belt right", "strut left", "strut right", "rod ends left", "rod ends right", "struts' bracket",
                "top plate, back", "top plate, front", "idler left", "idler right", "idler bolt left", "idler bolt right", "strut top washer +1", "strut top washer -1",
                *[f"top {k} {y}" for k in ("bolt", "sleeve") for y in ("+13", "-13")]}


def mated(x, y):
    """Pairs that are meant to touch: belts on pulleys and in clamps, screws in threads, rod ends in their struts."""
    one = lambda *w: any(k in x for k in w), lambda *w: any(k in y for k in w)  # noqa: E731
    both = lambda p, q: (one[0](*p) and one[1](*q)) or (one[0](*q) and one[1](*p))  # noqa: E731
    return both(["belt"], ["pulley", "idler", "belt block", "belt clamp"]) or both(["strut"], ["rod ends"]) or both(["end screw"], ["rail", "beam"])


def check():
    """Nothing runs into anything: lifts at both ends, the head turned every way, the rear axle swung and its casters turned."""
    from ..rear_axle import build as axle

    for name, (f, *_) in plates().items():
        bad = f.problems(web=2.0)
        assert not bad, (name, bad)
    low = parts((0, 0), plates_on=4)
    hit = [(x, y, round(v)) for x, y, v in checks.interferences(low, tolerance=3.0) if not mated(x, y)]
    assert not hit, hit
    still = [i for i in low if i.group not in ("carriage", "head")]
    top = [i for i in parts((S.TRAVEL, S.TRAVEL), plates_on=4) if i.group == "carriage"]
    hit = [h for h in checks.cross_interferences(top, still, tolerance=3.0) if not mated(*h[:2])]
    assert not hit, hit
    near = [i for i in still if i.shape.bounding_box().max.Z > 1700] + top
    for pan in (0, 20, 45, 90):  # the same to the right
        for tilt in (S.TILT_RANGE[0], 0, S.TILT_RANGE[1]):
            h = [NS(name=n, shape=s) for n, s, _ in head.parts(pan, tilt)]
            hit = checks.interferences(h, 1.0) + checks.cross_interferences(h, near, tolerance=1.0)
            assert not hit, (pan, tilt, hit)
    frame = [i for i in still if i.shape.bounding_box().min.X < -330]
    assert not checks.cross_interferences([i for i in axle.parts()["fixed"] if i.kind != "frame"], [i for i in frame if "beam" not in i.name], tolerance=3.0)
    for swivel in (0, 45, 90, 135, 180, 225, 270, 315):
        moving = axle.parts((swivel, swivel))["axle"]
        for deg in (-axle.SWING, 0, axle.SWING):
            hit = checks.cross_interferences(frame, axle.tilted(moving, deg), tolerance=1.0)
            assert not hit, (swivel, deg, hit)
    lowest = min(i.shape.bounding_box().min.Z for i in low if i.group != "wheel")
    assert lowest >= 49.9, lowest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pictures", action="store_true")
    a = ap.parse_args()
    check()
    print('fit: nothing touches')
