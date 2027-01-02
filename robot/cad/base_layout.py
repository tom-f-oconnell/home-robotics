"""What sits in the robot's base and how it is held: battery, weight plates, electronics.

    python -m robot.cad.base_layout       # fit checks and the cut list, 30 s

Frame as in rear_axle/build.py: the base, mm; x forward, y left, z up, origin on the floor between
the driven wheels. The layout is for the robot with the pivoting rear axle: the stock casters, 10 cm
further forward, would touch the battery when they turn inwards.

The frame has an open bay on each side of its centre rail. Four equal U-shaped hangers, bent from
flat steel bar and screwed to the inside of the rails, carry a plywood floor in each bay: the battery
stands in the left one, the weight plates lie in the right one. Nothing here has been built.

Sizes marked (est.) are not from a data sheet.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

from cad_build import checks
from cad_build.geom import box, cyl_y, cyl_z

from .rear_axle import old_frame as axle

RAIL_Z = axle.FRAME_Z
BAY_Y = (30.0, 220.0)            # between the centre rail and a side rail
CLEAR = 50.0                     # floor to the lowest point; the front wheels' forks are at 48

# --- bought parts -----------------------------------------------------------------------
BATTERY = (260.0, 168.0, 210.0)  # Power Queen 24 V 50 Ah, 9.6 kg
PLATE_D, PLATE_T, PLATES = 158.8, 20.3, 4  # 5 lb weight plates, 1 in hole
DRIVER = (118.0, 75.5, 34.0)     # DM542T stepper driver
COMPUTER = (130.0, 130.0, 50.0)  # small PC (est.)
MOTOR_BOARD = (140.0, 52.0, 30.0)  # two-motor ODrive copy (est.)
CONVERTER = (105.0, 90.0, 45.0)  # 24 to 12 V, 30 A (est.)
FUSES = (85.0, 48.0, 38.0)       # fuse block (est.)

# --- the hangers ------------------------------------------------------------------------
BAR_W, BAR_T = 38.1, 3.2         # 1/8 x 1-1/2 in flat steel bar
PLY = 9.0
SCREW_X, SCREW_Z = 10.0, sum(RAIL_Z) / 2  # two M6 per leg, in the rail's side slot
FLOOR_Z = CLEAR + BAR_T + PLY    # where the battery and the plates stand
BATTERY_X = (-385.0, -125.0)
HANGERS = {"battery": (-345.0, -165.0), "weights": (-400.0, -165.0)}  # middles of the bars
WEIGHTS_X = (-205.0, -370.0)     # the first set of plates, and room for a second one


def bay(side):
    """(y0, y1) of the bay; side 1 is left."""
    return (BAY_Y[0], BAY_Y[1]) if side > 0 else (-BAY_Y[1], -BAY_Y[0])


def hanger(x, side):
    y0, y1 = bay(side)
    a, b, top = x - BAR_W / 2, x + BAR_W / 2, RAIL_Z[1] - 2
    u = box(a, b, y0, y1, CLEAR, CLEAR + BAR_T) + box(a, b, y0, y0 + BAR_T, CLEAR, top) + box(a, b, y1 - BAR_T, y1, CLEAR, top)
    for s in (-1, 1):
        u -= cyl_y(3.3, y0 - 1, y1 + 1, x + s * SCREW_X, SCREW_Z)
    return u


def hanger_screws(x, side):
    """Button heads, M6: 11 mm across, 3.3 mm high."""
    y0, y1 = bay(side)
    out = None
    for s in (-1, 1):
        for a, b in ((y0 + BAR_T, y0 + BAR_T + 3.3), (y1 - BAR_T - 3.3, y1 - BAR_T)):
            c = cyl_y(5.5, a, b, x + s * SCREW_X, SCREW_Z)
            out = c if out is None else out + c
    return out


def on_board(size, x, y, z):
    """A box of `size` standing at z with its middle at (x, y)."""
    return box(x - size[0] / 2, x + size[0] / 2, y - size[1] / 2, y + size[1] / 2, z, z + size[2])


def battery_centre():
    """m"""
    return sum(BATTERY_X) / 2000, sum(BAY_Y) / 2000, (FLOOR_Z + BATTERY[2] / 2) / 1000


def weights_centre(n=PLATES, k=0):
    return WEIGHTS_X[k] / 1000, -sum(BAY_Y) / 2000, (FLOOR_Z + n * PLATE_T / 2) / 1000


def parts(sets=1):
    """[NS(name, shape, kind)]; sets: 0 to 2 sets of weight plates."""
    out = []
    add = lambda name, shape, kind: out.append(NS(name=name, shape=shape, kind=kind))  # noqa: E731
    for what, side in (("battery", 1), ("weights", -1)):
        for i, x in enumerate(HANGERS[what]):
            add(f"{what} hanger {i + 1}", hanger(x, side), "hanger")
            add(f"{what} hanger screws {i + 1}", hanger_screws(x, side), "screw")
    # left bay: the battery
    y0, y1 = bay(1)
    mid = sum(bay(1)) / 2
    x0, x1 = BATTERY_X
    lo, hi = y0 + BAR_T + 0.5, y1 - BAR_T - 0.5
    under = CLEAR + BAR_T
    add("battery cleat", box(x0 - 14, x0 - 1, mid - 70, mid + 70, FLOOR_Z, FLOOR_Z + 20), "wood")
    add("battery front cleat", box(x1 + 0.5, x1 + 5, mid - 70, mid + 70, FLOOR_Z, FLOOR_Z + 20), "wood")
    w = BATTERY[1] / 2
    top = FLOOR_Z + BATTERY[2]
    add("battery", box(x0, x1, mid - w, mid + w, FLOOR_Z, top), "battery")
    c = (x0 + x1) / 2
    w2 = w + 2
    floor = box(x0 - 14, x1 + 5, lo, hi, under, FLOOR_Z)
    for a, b in ((mid - w2 - 1, mid - w), (mid + w, mid + w2 + 1)):  # slots for the strap
        floor -= box(c - 27, c + 27, a, b, under - 1, FLOOR_Z + 1)
    add("battery floor", floor, "wood")
    strap = box(c - 20, c + 20, mid - w2, mid + w2, under - 2, top + 2) - box(c - 21, c + 21, mid - w, mid + w, under, top)
    add("battery strap", strap, "strap")
    for s, kind in ((-1, "plus"), (1, "minus")):
        add(f"battery terminal {kind}", cyl_z(8, top, top + 10, x0 + 30, mid + s * 50), kind)
    # right bay: the weight plates
    y0, y1 = bay(-1)
    mid = (y0 + y1) / 2
    floor = box(-452, -118, y0 + BAR_T + 0.5, y1 - BAR_T - 0.5, under, FLOOR_Z)
    for x in WEIGHTS_X:
        floor -= cyl_z(5.5, under - 1, FLOOR_Z + 1, x, mid)
    add("weights floor", floor, "wood")
    for k in range(sets):
        stack = None
        for i in range(PLATES):
            p = cyl_z(PLATE_D / 2, FLOOR_Z + i * PLATE_T + 0.4, FLOOR_Z + (i + 1) * PLATE_T, WEIGHTS_X[k], mid) - cyl_z(12.7, 0, 400, WEIGHTS_X[k], mid)
            stack = p if stack is None else stack + p
        add(f"weight plates {k + 1}", stack, "weight")
        t = FLOOR_Z + PLATES * PLATE_T
        add(f"weight bolt {k + 1}", cyl_z(5, under, t + 12, WEIGHTS_X[k], mid) + cyl_z(20, t, t + 2.5, WEIGHTS_X[k], mid) + cyl_z(8.5, t + 2.5, t + 10.5, WEIGHTS_X[k], mid), "screw")
    # on top of the frame
    z = RAIL_Z[1]
    add("electronics board", box(-400, -120, -235, -35, z, z + PLY), "wood")
    z += PLY
    add("computer", on_board(COMPUTER, -190, -165, z + 4), "computer")
    add("motor board", on_board(MOTOR_BOARD, -328, -75, z + 4), "circuit")
    add("fuse block", on_board(FUSES, -330, -165, z), "fuse")
    z = RAIL_Z[1]
    add("driver board", box(-523, -405, 56, 235, z, z + PLY), "wood")
    for i, y in enumerate((97, 185)):
        add(f"lift driver {i + 1}", on_board((DRIVER[0] - 2, *DRIVER[1:]), -464, y, z + PLY), "driver")
    add("converter board", box(-523, -405, -235, -56, z, z + PLY), "wood")
    add("12 V converter", on_board(CONVERTER, -464, -108, z + PLY), "converter")
    add("main switch", cyl_z(24, z + PLY, z + PLY + 40, -464, -192), "switch")
    return out


def frame_parts():
    """What the base had before, as simple shapes for the checks."""
    keep = axle.parts()["fixed"]
    bits = [NS(name="lift motors", shape=box(-111, -15, 30, 86, 121, 177) + box(-111, -15, -86, -30, 121, 177), kind="frame"),
            NS(name="hub wheels", shape=box(-70, 70, 160, 276, 0, 147) + box(-70, 70, -276, -160, 0, 147), kind="frame"),
            NS(name="column brace, whole", shape=box(-405, -101, -30, 30, 181, 485), kind="frame")]
    return keep + bits


def check():
    """Nothing touches, with the rear axle swung either way and its casters turned anywhere."""
    mine = parts(sets=2)
    bad = checks.interferences(mine, tolerance=30.0)
    assert not bad, bad
    hit = checks.cross_interferences(mine, frame_parts(), tolerance=30.0)
    assert not hit, hit
    for swivel in (0, 45, 90, 135, 180, 225, 270, 315):
        moving = axle.parts((swivel, swivel))["axle"]
        for deg in (-axle.SWING, 0, axle.SWING):
            hit = checks.cross_interferences(mine, axle.tilted(moving, deg), tolerance=1.0)
            assert not hit, (swivel, deg, hit)
    low = min(p.shape.bounding_box().min.Z for p in mine)
    assert low >= 48, low


def hanger_stress(kg, jolt=3.0):
    """Bending of the bar's bottom, MPa; kg on two hangers, `jolt` times its weight in the middle half."""
    span = BAY_Y[1] - BAY_Y[0]
    return kg * 9.81 * jolt / 2 * span / 8 / (BAR_W * BAR_T ** 2 / 6)


def cut_list():
    leg = RAIL_Z[1] - 2 - CLEAR
    bar = BAY_Y[1] - BAY_Y[0] + 2 * leg - 2 * 2 * BAR_T  # neutral line, tight bends
    return [f"4 hangers: {bar:.0f} mm of 1/8 x 1-1/2 in steel bar each, bent to a U {BAY_Y[1] - BAY_Y[0]:.0f} mm wide and {leg:.0f} mm high outside",
            "plywood 9 mm: battery floor 279 x 183, weights floor 334 x 183, electronics board 280 x 200, two rear boards 118 x 179 mm",
            "32 parts for the rails: 16 M6 x 10 button head screws and 16 T-nuts"]


def main():
    check()
    print("fit: clear, also with the axle swung 4 degrees either way and the casters turned any way")
    for kg, what in ((9.6, "battery"), (2 * PLATES * 2.268, "two sets of weight plates")):
        print(f"hangers under the {what}: {hanger_stress(kg):.0f} MPa at 3 times the weight; mild steel yields at about 250")
    print(*cut_list(), sep="\n")
    print("battery centre (m):", battery_centre(), " weights:", weights_centre())


if __name__ == "__main__":
    main()
