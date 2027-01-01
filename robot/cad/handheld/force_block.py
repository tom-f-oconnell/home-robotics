"""A block that measures force with a bar load cell: squeezed by the gripper, or pulled by two cords.

    python -m robot.cad.handheld.force_block                     # print file, strength
    python -m robot.cad.handheld.force_block --hand Astra.STEP   # also the fit in the gripper, and the picture

Two of the same printed plate go on each cell, one on each side, screwed to opposite ends. So a push or pull on the middle of the
plates bends the cell the way it is made to be bent. Millimetres: x through the block, y across the cell, z along it, 0 in the middle.
"""
import argparse

from build123d import Pos, Rot, export_stl

from .build import HERE, OUT, box, rod

CELL = (12.7, 12.7, 80.0)       # x, y, z
HOLES = (20.0, 35.0)            # the screws, from the cell's middle: 20 and 5 mm from its end. Measure the cell that arrives
SLOT = 12.5                     # half the length of the cell's weak middle
PLATE, FOOT, WIDE, LONG = 8.0, 3.0, 30.0, 84.0
HEAD, CORD, CORD_Y = (10.5, 5.2), 4.0, 10.5
THICK = CELL[0] + 2 * (PLATE + FOOT)
SKIN = 0.3                      # closes the screw holes for printing: push the screw through


def plate(skin=False):
    """Its outer face at x = 0, the foot inwards at the +z end."""
    p = box((0, PLATE), (-WIDE / 2, WIDE / 2), (-LONG / 2, LONG / 2))
    p += box((PLATE, PLATE + FOOT), (-CELL[1] / 2, CELL[1] / 2), (SLOT + 1.5, LONG / 2))
    for z in HOLES:
        p -= rod(5.5, "x", (HEAD[1] + (SKIN if skin else 0), 0, z), 9) + rod(HEAD[0], "x", (-1, 0, z), 1 + HEAD[1])
    for y in (-CORD_Y, CORD_Y):
        p -= rod(CORD, "x", (-1, y, 0), PLATE + 2)
    return p


def block():
    """{name: solid}, centred."""
    one = Pos(-THICK / 2, 0, 0) * plate()
    c = box((-CELL[0] / 2, CELL[0] / 2), (-CELL[1] / 2, CELL[1] / 2), (-CELL[2] / 2, CELL[2] / 2))
    return {"plate 1": one, "plate 2": Rot(0, 180, 0) * one, "cell": c}


def strength():
    for what, f in (("squeezed at 40 N", 40), ("gripper's servo at full power", 109), ("cell's rating", 196)):
        m = f * (SLOT + 1.5)                    # N mm, at the foot's edge
        mid = m / ((WIDE - 2 * CORD) * PLATE ** 2 / 6)
        foot = f * HOLES[0] / (WIDE * PLATE ** 2 / 6 - HEAD[0] * PLATE ** 2 / 6)
        print(f"  {what}: {f} N, {f / 196:.0%} of the cell's rating, plate at most {max(mid, foot):.0f} MPa")


def check(path):
    from .check import load_hand, overlap
    from .pads import OFFSET, PAD_Y, PAD_Z, other, parts, rubber
    made, (hand, _) = parts(), load_hand(path)
    at = Pos(0, sum(PAD_Y) / 2, sum(PAD_Z) / 2)
    bad = []
    d = THICK / 2 - OFFSET["near"]
    for n, s in block().items():
        s = at * s
        for side, sgn in (("l", 1), ("r", -1)):
            pad = rubber("near") if side == "l" else other(rubber("near"))
            for m, q in ((f"pad_base_{side}", made[f"pad_base_{side}"]), (f"pad_tip_near_{side}", made[f"pad_tip_near_{side}"]), ("rubber", pad)):
                if overlap(s, Pos(sgn * d, 0, 0) * q) > .5:
                    bad.append((n, m))
        for m, q in hand.items():
            if "Finger" not in m and overlap(s, Pos({"7L": d, "7R": -d}.get(m[:2], 0), 0, 0) * q) > .5:
                bad.append((n, m))
    b = block()
    bad += [("plate 1", "plate 2")] if overlap(b["plate 1"], b["plate 2"]) > .5 else []
    bad += [(n, "cell") for n in ("plate 1", "plate 2") if overlap(b[n], b["cell"]) > .5]
    print("overlaps:", bad or "none")
    return bad


def picture():
    import cad_render as cr
    import numpy as np

    from .check import IMG
    from .pads import PAD_Y, PAD_Z, other, parts, rubber
    turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    orange, blue, green, metal, dark = (.93, .55, .2), (.2, .5, .9), (.35, .65, .42), (.8, .82, .86), (.12, .12, .13)
    made = parts()

    def mesh(s, c):
        return cr.mesh_of(s, color=c).moved((0, 0, 0), turn)

    def at(*p):
        return tuple(turn @ np.array(p, float))
    mid, d = Pos(0, sum(PAD_Y) / 2, sum(PAD_Z) / 2), THICK / 2
    ms = [mesh(mid * s, metal if n == "cell" else green) for n, s in block().items()]
    for side, sgn in (("l", 1), ("r", -1)):
        pad = rubber("near") if side == "l" else other(rubber("near"))
        ms += [mesh(Pos(sgn * d, 0, 0) * q, c) for q, c in ((made[f"pad_base_{side}"], blue), (made[f"pad_tip_near_{side}"], orange), (pad, dark))]
    a = cr.Shot([ms], view_dir=(-.3, .65, .7), size=(900, 700)).draw(ms, "Squeezed", "How hard the fingers really press", [
        ("load cell", at(0, PAD_Y[0], 195)), ("printed plate, one each side", at(-d + 3, -27, 190)), ("finger", at(d + 15, -27, 110))])
    b = block()
    ms = [mesh(s, metal if n == "cell" else green) for n, s in b.items()]
    for s in (-1, 1):
        x = s * (THICK / 2 - PLATE - 1.2)
        ms += [mesh(rod(2, "x", (x, y, 0), s * 30), (.75, .2, .2)) for y in (-CORD_Y, CORD_Y)] + [mesh(rod(2, "y", (x, -CORD_Y, 0), 2 * CORD_Y), (.75, .2, .2))]
    c = cr.Shot([ms], view_dir=(-.5, .6, .6), size=(900, 700)).draw(ms, "Pulled", "How hard a bowl can be pulled before it slips out of the pads", [
        ("cord to the bowl", at(-THICK / 2 - 15, -CORD_Y, 0)), ("cord to pull on", at(THICK / 2 + 12, CORD_Y, 0)), ("load cell", at(0, -6.3, -38))])
    cr.save(cr.contact_sheet([a, c], columns=2), str(IMG / "force_block.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand", help="AhaRobot's Astra.STEP (github.com/hilookas/astra_hardwares)")
    a = ap.parse_args()
    flat = Rot(0, -90, 0) * plate(skin=True)
    b = flat.bounding_box()
    assert len(flat.solids()) == 1
    export_stl(Pos(-b.center().X, -b.center().Y, -b.min.Z) * flat, str(OUT / "force_plate.stl"), 0.05, 0.3)
    print(f"force_plate {[round(v) for v in b.size]} mm on the bed, {flat.volume / 1000:.0f} cm3; block {THICK:.1f} mm thick")
    strength()
    if a.hand:
        check(a.hand)
        picture()


if __name__ == "__main__":
    main()
