"""Swappable flat pads for the gripper, for the bowl test in bowl_test.md. They use the stock rails, servo, racks and gear.

    python -m robot.cad.handheld.pads                                  # print files, a few seconds
    python -m robot.cad.handheld.pads --hand Astra.STEP                # also the fit check, 1 min
    python -m robot.cad.handheld.pads --hand Astra.STEP --pictures

Each finger is a base, which stays on the rails, and a tip that bolts to it with five M3 screws.
The near tips close fully and open to 12 cm, like the stock fingers. The far tips sit 3 cm
further out, so they go from 6 to 18 cm: enough to try the wider hand's grip without its longer rails.
The grooved tips are near tips with a groove across, for pulling a dishwasher's round handle if flat pads slip.
The palm is a larger pad on a tab: the gripper holds one by the tab, and a person holds the other, to
squeeze a bowl from two sides as two robot hands would. Frame and units as in build.py.
"""
import argparse

from build123d import (Compound, Cylinder, Plane, Polygon, Pos, RegularPolygon, Rot, export_step,
                       export_stl, extrude, mirror)

from .build import CLEAR2, CLEAR3, HERE, OUT, box, rod

TRAVEL = 60.0                   # of each finger, as on the stock hand
RUBBER = 3.2                    # silicone sheet, 1/8 in
PAD_Y, PAD_Z = (-27.0, 3.0), (132.0, 182.0)     # where the simulated wide_flat_pads hand has them
OFFSET = {"near": 0.0, "far": 30.0, "groove": 0.0}
GROOVE_Z, GROOVE, GROOVE_DEEP = 139.5, 5.5, 3.0  # for a 14 mm bar: middle, half its width at the pad's face, depth; sides at 45 degrees
FRONT = PAD_Y[0]
BAR_X, BAR_TOP = (5.0, 29.0), 93.0
CARRIAGE_Z = (4.5, 16.5, 77.5, 89.5)
RACK_Z = {"l": 28.0, "r": 66.0}
BAND_Z = {"l": (58.0, 70.0), "r": (24.0, 36.0)}  # where the other finger's rack passes behind
BOLTS = [(10, 40), (24, 40), (10, 54), (24, 54), (17, 72)]      # M3x16, (x, z)
FOOT_Z = 32.0


def up(points, y):
    """Outline of (x, z) points, extruded between two y."""
    return Pos(0, max(y), 0) * extrude(Plane.XZ * Polygon(*points, align=None), max(y) - min(y), dir=(0, -1, 0))


def base(side):
    b = box(BAR_X, (-16, -8), (-1, BAR_TOP))
    b -= box((0, 40), (-9, -7), BAND_Z[side])
    for z in (*CARRIAGE_Z, RACK_Z[side]):
        for x in (13, 21):
            b -= rod(CLEAR2, "y", (x, -17, z), 10)
            b -= rod(4.2, "y", (x, -17, z), 3)
    for x, z in BOLTS:
        b -= rod(CLEAR3, "y", (x, -17, z), 10)
        b -= Pos(x, -10.7, z) * Rot(-90, 0, 0) * extrude(RegularPolygon(5.8 / 3 ** .5, 6), 5)
    return b


def tip(kind):
    o = OFFSET[kind]
    back = o + RUBBER                                           # face that the silicone is glued to
    t = box(BAR_X, (FRONT, -16), (FOOT_Z, BAR_TOP + 1))
    # lips either side of the bar take the twist, so the screws only clamp
    t += box((29.15, 33), (FRONT, -8.5), (FOOT_Z, 52)) + box((28, 33), (FRONT, -16), (FOOT_Z, 52))
    t += box((1.2, 4.85), (FRONT, -8.5), (80, BAR_TOP + 1)) + box((1.2, 6), (FRONT, -16), (80, BAR_TOP + 1))
    z0 = BAR_TOP + 0.4
    if kind in ("near", "groove"):
        outline = [(1.2, z0), (back, 128), (back, PAD_Z[1]), (back + 5, PAD_Z[1]), (13, 142), (19, 114), (29, 100), (29, z0)]
    else:
        t += up([(28, 62), (28, z0 + .6), (42, z0 + .6), (42, 78)], (FRONT, -16))
        outline = [(14, z0), (back, 116), (back, PAD_Z[1]), (back + 5, PAD_Z[1]), (44, 142), (48, 114), (42, z0)]
    t += up(outline, (FRONT, -8))
    t += box((back, back + 5), PAD_Y, PAD_Z)
    if kind == "groove":
        t += box((back, back + 9), PAD_Y, (GROOVE_Z - 7.5, GROOVE_Z + 9))
        w = GROOVE + RUBBER * 0.4142                            # the silicone follows the sides, so the plastic's groove is wider
        t -= up([(back - 1, GROOVE_Z - w - 1), (back + GROOVE_DEEP, GROOVE_Z - w + GROOVE_DEEP), (back + GROOVE_DEEP, GROOVE_Z + w - GROOVE_DEEP),
                 (back - 1, GROOVE_Z + w + 1)], (PAD_Y[0] - 1, PAD_Y[1] + 1))
    for x, z in BOLTS:
        t -= rod(CLEAR3, "y", (x, FRONT - 1, z), 13)
        t -= rod(6.2, "y", (x, FRONT - 1, z), 4.1)
    return t


def rubber(kind):
    o, pad = OFFSET[kind], box((OFFSET[kind], OFFSET[kind] + RUBBER), PAD_Y, PAD_Z)
    if kind == "groove":
        pad -= box((-1, 9), (-90, 90), (GROOVE_Z - GROOVE - RUBBER * 0.4142, GROOVE_Z + GROOVE + RUBBER * 0.4142))
        for s in (-1, 1):                                       # a strip on each side; the bottom stays bare
            face = [(0, GROOVE), (GROOVE_DEEP, GROOVE - GROOVE_DEEP), (GROOVE_DEEP + RUBBER, GROOVE - GROOVE_DEEP + RUBBER * .4142), (RUBBER, GROOVE + RUBBER * .4142)]
            pad += up([(o + x, GROOVE_Z + s * z) for x, z in face], PAD_Y)
    return pad


PALM, TAB = 60.0, 12.0          # square pad; thickness of the tab that the fingers close on


def palm():
    """Held in the near tips, its plate resting on their ends."""
    y = sum(PAD_Y) / 2
    p = box((-PALM / 2, PALM / 2), (y - PALM / 2, y + PALM / 2), (PAD_Z[1] + .2, PAD_Z[1] + 6.2))
    return p + box((-TAB / 2, TAB / 2), PAD_Y, (PAD_Z[0] + 2, PAD_Z[1] + 1))


def other(shape):               # the right finger is the left one's mirror image
    return mirror(shape, Plane.YZ)


def parts():
    return {"pad_base_l": base("l"), "pad_base_r": other(base("r")), "palm": palm(),
            **{f"pad_tip_{k}_{s}": tip(k) if s == "l" else other(tip(k)) for k in OFFSET for s in "lr"}}


def bowl(radius):
    """A disc of the bowl's width as deep into the hand as it goes: 2 mm off the base's end."""
    return Pos(0, -12, BAR_TOP + 3 + radius) * Rot(90, 0, 0) * Cylinder(radius, 28)


def check(made, path):
    from .check import load_hand, overlap
    hand, _ = load_hand(path)
    hand = {n: s for n, s in hand.items() if "Finger" not in n}
    fixed = {n: s for n, s in hand.items() if n[0] == "6"}
    bad = []

    def test(a, p, b, q):
        v = overlap(p, q)
        if v > 0.5:
            bad.append((a, b, round(v, 1)))
    for kind in OFFSET:
        for d in (0, 15, 30, 45, TRAVEL):
            sides = {}
            for s, sgn in (("l", 1), ("r", -1)):
                own = [(n, made[n]) for n in (f"pad_base_{s}", f"pad_tip_{kind}_{s}")]
                own += [(n, q) for n, q in hand.items() if n.startswith("7" + s.upper())]
                own.append((f"rubber_{s}", rubber(kind) if s == "l" else other(rubber(kind))))
                if d == 0:
                    for i, (n, p) in enumerate(own):
                        for m, q in own[i + 1:]:
                            if not (n[0] == m[0] == "7"):
                                test(n, p, m, q)
                sides[s] = [(n, Pos(sgn * d, 0, 0) * q) for n, q in own]
                for n, p in sides[s]:
                    for m, q in fixed.items():
                        if n[0] != "7":
                            test(f"{n} at {d}", p, m, q)
            for n, p in sides["l"]:
                for m, q in sides["r"]:
                    if not (n[0] == m[0] == "7"):
                        test(f"{n} at {d}", p, m, q)
    for s, sgn in (("l", 1), ("r", -1)):
        test("palm", made["palm"], f"tip_{s}", Pos(sgn * TAB / 2, 0, 0) * made[f"pad_tip_near_{s}"])
    gap = 2 * (7.0 * 2 ** .5 - GROOVE) if GROOVE < 7.0 * 2 ** .5 else 0.0     # between the pads' faces when a 14 mm bar rests on the sides
    for s, sgn in (("l", 1), ("r", -1)):
        pad = rubber("groove") if s == "l" else other(rubber("groove"))
        test("bar", bar(6.95), f"rubber_{s}", Pos(sgn * gap / 2, 0, 0) * pad)
        test("bar", bar(6.95), f"tip_{s}", Pos(sgn * gap / 2, 0, 0) * made[f"pad_tip_groove_{s}"])
    print(f"  14 mm bar: rests in both grooves with the pads {gap:.1f} mm apart")
    for dia in (120, 140, 150, 160, 170):
        disc = bowl(dia / 2)
        d = dia / 2 - OFFSET["far"]
        for n in ("pad_base_l", "pad_tip_far_l"):
            test(f"{dia} mm bowl", disc, n, Pos(d, 0, 0) * made[n])
        for n, q in hand.items():
            test(f"{dia} mm bowl", disc, n, Pos({"7L": d, "7R": -d}.get(n[:2], 0), 0, 0) * q)
        past = BAR_TOP + 3 + dia / 2 - PAD_Z[1]
        print(f"  {dia} mm bowl: widest point {abs(past):.0f} mm {'past' if past > 0 else 'inside'} the pads' end")
    print("overlaps:", bad or "none")
    return bad


def bar(radius=7.0):
    """The dishwasher's handle, resting in both grooves."""
    return rod(2 * radius, "y", (0, -60, GROOVE_Z), 120)


def carriage_share(force=40.0, pull=45.0, z=GROOVE_Z):
    """How much of its rated twist (2.84 N m, static) the worse carriage gets, gripping at z and pulling a bar with `pull` N in all."""
    lever = 13 + 4                                              # mm, from the pad's face to the carriage's middle
    return {s: (force * (z - r) + pull / 2 * lever) / 2 / 2840 for s, r in RACK_Z.items()}


def strength(force=40.0, E=3000.0):
    """Hand calculation: N, mm, MPa. force: one finger's push at the middle of the pad."""
    z = sum(PAD_Z) / 2
    out = {}
    for kind, (at, deep) in {"near": (114, 16.4), "far": (116, 14.5)}.items():
        m = force * (z - at)
        out[f"{kind} tip, bending at z = {at}"] = m / (19 * deep ** 2 / 6)
    out["base, bending between the rails"] = force * (z - 72) / (8 * 24 ** 2 / 6)
    out["lips, pressure"] = force * (z - 60) / 45 / (7.5 * 14)
    for k, v in out.items():
        print(f"  {k}: {v:.1f} MPa")
    print("  gear and rack teeth, bending:", f"{force / (6 * 1.5 * 0.30):.1f} MPa")    # Lewis: 6 mm wide, module 1.5, one tooth carries all
    for where, pull in ((z, 0), (z, 45), (GROOVE_Z, 45)):
        print(f"  carriages at {where:g} mm, pulling {pull} N:", {k: f"{v:.0%}" for k, v in carriage_share(force, pull, where).items()})
    for s, r in RACK_Z.items():
        print(f"  {s}: twist on each carriage {force * (z - r + 0) / 2 / 1000:.1f} N*m")
    return out


def pictures(made, path):
    import cad_render as cr
    import numpy as np

    from .check import IMG, load_hand
    hand, _ = load_hand(path)
    turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    orange, blue, dark, grey = (.93, .55, .2), (.2, .5, .9), (.12, .12, .13), (.6, .62, .66)

    def mesh(s, c, x=0.0, **k):
        return cr.mesh_of(Pos(x, 0, 0) * s, color=c, **k).moved((0, 0, 0), turn)

    def at(*p):
        return tuple(turn @ np.array(p, float))
    ims = []
    for kind, d, title, sub in (("near", 20, "Flat pads", "Close fully, open to 12 cm: rim and foot"),
                                ("palm", TAB / 2, "Palm", "Held by its tab; a second one is held by hand"),
                                ("far", 45, "Far tips", "6 to 18 cm: across the bowl, as the wider hand would")):
        k = "far" if kind == "far" else "near"
        ms = [mesh(s, grey, {"7L": d, "7R": -d}.get(n[:2], 0)) for n, s in hand.items() if "Finger" not in n]
        for s, sgn in (("l", 1), ("r", -1)):
            ms += [mesh(made[f"pad_base_{s}"], blue, sgn * d), mesh(made[f"pad_tip_{k}_{s}"], orange, sgn * d),
                   mesh(rubber(k) if s == "l" else other(rubber(k)), dark, sgn * d)]
        notes = [("base, stays on the rails", at(d + 17, -16, 8)), ("tip, five screws", at(d + 17, FRONT, 84))]
        y = sum(PAD_Y) / 2
        if kind == "near":
            notes.append(("silicone pad", at(-d, -20, 175)))
        elif kind == "palm":
            ms += [mesh(made["palm"], orange), mesh(box((-30, 30), (y - 30, y + 30), (PAD_Z[1] + 6.2, PAD_Z[1] + 9.4)), dark)]
            notes.append(("palm with silicone", at(-28, y - 30, 190)))
        else:
            ms.append(mesh(bowl(75), (.55, .75, .9)))
            notes.append(("15 cm bowl", at(0, -26, 190)))
        ims.append(cr.Shot([ms], view_dir=(-.3, .65, .7), size=(900, 620)).draw(ms, title, sub, notes))
    cr.save(cr.contact_sheet(ims, columns=3), str(IMG / "handheld_pads.png"))
    d, ims = 7.0 * 2 ** .5 - GROOVE, []
    ms = [mesh(bar(), (.75, .77, .8))]
    for s, sgn in (("l", 1), ("r", -1)):
        ms += [mesh(made[f"pad_base_{s}"], blue, sgn * d), mesh(made[f"pad_tip_groove_{s}"], orange, sgn * d),
               mesh(rubber("groove") if s == "l" else other(rubber("groove")), dark, sgn * d)]
    for way, title, sub in (((0, .3, 1), "Grooved tips on a 14 mm bar", "The bar rests on the grooves' sloping sides"),):
        ims.append(cr.Shot([ms], view_dir=way, size=(900, 620)).draw(ms, title, sub, [("dishwasher's handle", at(0, -60, GROOVE_Z)), ("silicone pad", at(d, PAD_Y[0], 170))]))
    cr.save(ims[0], str(IMG / "handheld_groove.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand", help="AhaRobot's Astra.STEP (github.com/hilookas/astra_hardwares)")
    ap.add_argument("--pictures", action="store_true", help="with --hand: draw docs/img/handheld_pads.png instead of checking")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    made = parts()
    for name, s in made.items():
        assert len(s.solids()) == 1 and s.is_valid, f"{name}: {len(s.solids())} solids"
        # the front (-y) face down; the palm lies on its pad side
        flat = (Rot(180, 0, 0) if name == "palm" else Rot(90, 0, 0)) * s
        bb = flat.bounding_box()
        export_stl(Pos(-bb.center().X, -bb.center().Y, -bb.min.Z) * flat, str(OUT / f"{name}.stl"), 0.05, 0.3)
        print(f"{name:18s} {bb.size.X:4.0f} x {bb.size.Y:3.0f} x {bb.size.Z:3.0f} mm on the bed, {s.volume / 1000:5.1f} cm3")
    export_step(Compound(children=[Compound(s.wrapped, label=n) for n, s in made.items()]), str(HERE / "pads.step"))
    strength()
    if a.hand:
        (pictures if a.pictures else check)(made, a.hand)


if __name__ == "__main__":
    main()
