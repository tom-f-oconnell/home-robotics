"""Touch sensor mounts between each arm and its lift carriage, and the left arm's post.

    python -m robot.cad.arm_sensor                       # fit check, templates and print files, 1 min
    python -m robot.cad.arm_sensor --hand Astra.STEP     # also against AhaRobot's carriage and shoulder, and the picture

Each arm hangs on two bar load cells, lying front to back, one above and one below the carriage. Each is screwed at one end to an
angle on the carriage and at the other to an angle on the arm, so everything the arm weighs or touches goes through the cells. Four
bolts pass loosely through both angles: they stop the movement before a cell is overloaded, and hold the arm if a cell breaks.

Millimetres. Origin in the middle of the carriage's outer face: x outwards, y up, z front to back.
"""
import argparse
from pathlib import Path

from build123d import Compound, Location, Pos, Rot, export_step, export_stl, import_step, mirror, Plane

from .handheld.build import box, rod

HERE = Path(__file__).parent
OUT = HERE / "arm_sensor"
IMG = HERE.parents[1] / "docs" / "img"
LEG, T, LONG = 19.05, 3.175, 106.0              # the angle: 3/4 x 3/4 x 1/8 in, cut to LONG
SHELF = 52.5                                    # top of the upper carriage angle
WASHER, CELL = 0.8, (12.7, 12.7, 80.0)
ARM = SHELF + 2 * WASHER + CELL[1]              # underside of the upper arm angle
OUTWARD = 19.9                                  # the arm's face, from the carriage's
CX = 9.5                                        # the cells' middle
CARRIAGE_HOLES = [(40.0, z) for z in (-30.0, 30.0)]             # AhaRobot's own (M5)
ARM_Y, ARM_Z = 78.5, {"right": 14.0, "left": 30.0}
CELL_M4, CELL_M5 = (-35.0, -20.0), (20.0, 35.0)
STOP_Z, STOP_GAP, STOP_HOLE = 45.5, 0.3, 5.5
TUBE, WALL, POST = 25.4, 3.05, (-85.0, 525.0)   # two 1 in square tubes, 24 in long
RAISED = 450.0


def carriage_angle():
    """The upper one. The lower one is its mirror image: same template, folded the other way."""
    half = LONG / 2
    a = box((0, T), (SHELF - LEG, SHELF), (-half, half)) + box((0, LEG), (SHELF - T, SHELF), (-half, half))
    for y, z in CARRIAGE_HOLES:
        a -= rod(5.5, "x", (-1, y, z), 8)
    for z in CELL_M4:
        a -= rod(4.5, "y", (CX, SHELF - 8, z), 12)
    for z in (-STOP_Z, STOP_Z):
        a -= rod(5.2, "y", (CX, SHELF - 8, z), 12)
    return a


def arm_angle(side):
    half = LONG / 2
    a = box((OUTWARD - T, OUTWARD), (ARM, ARM + LEG), (-half, half)) + box((OUTWARD - LEG, OUTWARD), (ARM, ARM + T), (-half, half))
    for z in (-ARM_Z[side], ARM_Z[side]):
        a -= rod(5.5, "x", (OUTWARD - 8, ARM_Y, z), 12)
    for z in CELL_M5:
        a -= rod(5.5, "y", (CX, ARM - 4, z), 12)
    for z in (-STOP_Z, STOP_Z):
        a -= rod(STOP_HOLE, "y", (CX, ARM - 4, z), 12)
    return a


def cell():
    y = SHELF + WASHER
    c = box((CX - CELL[0] / 2, CX + CELL[0] / 2), (y, y + CELL[1]), (-CELL[2] / 2, CELL[2] / 2))
    c -= box((0, 30), (y + 1.6, y + CELL[1] - 1.6), (-12.5, 12.5))
    for z in (*CELL_M5, *CELL_M4):
        c -= rod(4.0 if z < 0 else 5.0, "y", (CX, y - 1, z), 20)
    return c


def hardware(side):
    """{name: solid} of the upper unit's screws and nuts: heads and nuts at their widest."""
    out = {}
    for z in CELL_M4:
        out[f"cell M4 {z:.0f}"] = rod(7, "y", (CX, SHELF - T, z), -4) + rod(4, "y", (CX, SHELF - T, z), 12)
    for z in CELL_M5:                           # button heads: a socket head would meet the post's nuts
        out[f"cell M5 {z:.0f}"] = rod(9.5, "y", (CX, ARM + T, z), 2.75) + rod(5, "y", (CX, ARM + T, z), -12)
    for z in (-STOP_Z, STOP_Z):
        s = rod(8.5, "y", (CX, SHELF - T, z), -5) + rod(5, "y", (CX, SHELF - T, z), 30)
        s += rod(9.2, "y", (CX, SHELF, z), 4) + rod(9.2, "y", (CX, ARM - STOP_GAP, z), -5) + rod(9.2, "y", (CX, ARM + T + STOP_GAP, z), 5)
        out[f"stop {z:.0f}"] = s
    for y, z in CARRIAGE_HOLES:
        out[f"carriage M5 {z:.0f}"] = rod(8.5, "x", (T, y, z), 5) + rod(5, "x", (T, y, z), -12)
    for z in (-ARM_Z[side], ARM_Z[side]):
        long = 12 if side == "right" else TUBE
        out[f"arm M5 {z:.0f}"] = rod(9.0, "x", (OUTWARD - T, ARM_Y, z), -5) + rod(5, "x", (OUTWARD - T - 5, ARM_Y, z), T + 5 + long)
    return out


def post():
    """Two square tubes, each with holes straight through: two for the sensor mount, three for the shoulder."""
    out = []
    for z in (-ARM_Z["left"], ARM_Z["left"]):
        h = TUBE / 2
        t = box((OUTWARD, OUTWARD + TUBE), POST, (z - h, z + h))
        t -= box((OUTWARD + WALL, OUTWARD + TUBE - WALL), (POST[0] - 1, POST[1] + 1), (z - h + WALL, z + h - WALL))
        for y in post_holes():
            t -= rod(5.5, "x", (OUTWARD - 1, y, z), TUBE + 2)
        out.append(t)
    return out


def post_holes():
    return (-ARM_Y, ARM_Y, RAISED - 40, RAISED, RAISED + 40)


def tray():
    """Printed: holds both cells' amplifier boards between the angles, on the carriage's two middle screws."""
    t = box((0, 2.4), (-27, 27), (-37, 37))
    for z in (-30, 30):
        t -= rod(5.5, "x", (-1, 0, z), 5)
    for y in (-14.5, 14.5):                     # a lip round each board, up to 36 x 23 mm, and slots for a cable tie
        t += box((2.4, 5), (y - 12.5, y + 12.5), (-20, 20)) - box((2.4, 6), (y - 11.7, y + 11.7), (-18.4, 18.4))
        t -= box((2.4, 6), (y - 6, y + 6), (-21, 21))
        for z in (-22.5, 22.5):
            t -= box((-1, 3), (y - 3, y + 3), (z - 1, z + 1))
    return t


def below(shape):
    return mirror(shape, Plane.XZ)


def mount(side):
    """{name: solid} of everything between the carriage and the arm."""
    up = {"carriage angle": carriage_angle(), "arm angle": arm_angle(side), "cell": cell(), **hardware(side)}
    out = {f"upper {n}": s for n, s in up.items()} | {f"lower {n}": below(s) for n, s in up.items()}
    out["tray"] = tray()
    if side == "left":
        out |= {f"post {k}": p for k, p in enumerate(post())}
    return out


def overlap(p, q):
    a, c = p.bounding_box(), q.bounding_box()
    if any(getattr(a.max, k) < getattr(c.min, k) or getattr(c.max, k) < getattr(a.min, k) for k in "XYZ"):
        return 0.0
    r = p & q
    return 0.0 if r is None else sum(s.volume for s in r.solids())


SCREWED = [("cell M5", "cell"), ("cell M4", "cell"), ("carriage M5", "slider")]     # threads: meant to overlap


def check(side, robot=None):
    """Names of parts that run into each other. robot: {name: solid} of AhaRobot's, where this arm has them."""
    parts = mount(side)
    allowed = lambda a, b: any((p in a and q in b) or (p in b and q in a) for p, q in SCREWED)  # noqa: E731
    names, bad = list(parts), []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if not allowed(a, b) and overlap(parts[a], parts[b]) > 0.5:
                bad.append((a, b))
        for b, s in (robot or {}).items():
            if not allowed(a, b) and not ("arm M5" in a and "shoulder" in b) and overlap(parts[a], s) > 0.5:
                bad.append((a, b))
    return bad


def robot_parts(path, side):
    """AhaRobot's carriage, and its shoulder moved to where this mount puts it."""
    link = next(c for c in import_step(path).children if c.label.split("^")[0] == "Link1")
    to = Location((-130.0, -110.8, 145.0))
    out = {}
    for i, c in enumerate(link.children):
        s = Compound(c.wrapped).moved(to)
        if "FASTENER" in c.label:
            continue
        if "Slider" in c.label:
            out["slider"] = s
        else:
            move = Pos(OUTWARD, 0, 0) if side == "right" else Pos(OUTWARD + TUBE, RAISED, 0)
            kind = "shoulder" if "Mount" in c.label else "servo"
            s = move * s
            if kind == "shoulder" and side == "right":
                for y in (-ARM_Y, ARM_Y):       # drilled, and countersunk on the inside
                    for z in (-ARM_Z["right"], ARM_Z["right"]):
                        s -= rod(5.5, "x", (OUTWARD - 1, y, z), 14) + rod(10.5, "x", (OUTWARD + 9, y, z), 3.01)
            out[f"{kind} {i}"] = s
    return out


def templates():
    """Full-size paper templates, to fold round or tape on the pieces."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    half = LONG / 2
    pieces = [
        ("Carriage angle: make 2, and 2 folded the other way", "against the carriage", [(y, z, 5.5) for y, z in ((SHELF - 40, -30), (SHELF - 40, 30))],
         "shelf", [(CX, z, 4.5) for z in CELL_M4] + [(CX, z, 5.2) for z in (-STOP_Z, STOP_Z)]),
        *[(f"Arm angle, {s} arm: make 1, and 1 folded the other way", "against the arm" if s == "right" else "against the post",
           [(ARM_Y - ARM, z, 5.5) for z in (-ARM_Z[s], ARM_Z[s])], "shelf",
           [(OUTWARD - CX, z, 5.5) for z in CELL_M5] + [(OUTWARD - CX, z, STOP_HOLE) for z in (-STOP_Z, STOP_Z)]) for s in ("right", "left")]]
    with PdfPages(OUT / "templates.pdf") as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 215.9)
        ax.set_ylim(0, 279.4)
        ax.axis("off")
        ax.text(20, 265, "Arm sensor mount: drilling templates, full size", fontsize=14)
        ax.text(20, 257, "Print at 100 percent. Fold along the dashed line, over the angle's outside corner, and tape. Circles show the drill, in mm.\n"
                "The lower pieces are mirror images: fold the paper the other way, with the print inside, and drill through the crosses.", fontsize=8)
        top = 240
        for title, leg, a, shelf, b in pieces:
            ax.text(20, top, title, fontsize=11)
            y0, x0 = top - 6 - LEG, 20 + half
            for name, holes, sgn in ((leg, a, 1), (shelf, b, -1)):
                ax.plot([x0 - half, x0 - half, x0 + half, x0 + half], [y0, y0 + sgn * LEG, y0 + sgn * LEG, y0], "k", lw=.6)
                ax.text(x0 + half + 4, y0 + sgn * LEG / 2, name, fontsize=8, va="center")
                for d, z, dia in holes:
                    x, y = x0 + z, y0 + sgn * d
                    ax.add_patch(plt.Circle((x, y), dia / 2, fill=False, lw=.6))
                    ax.plot([x - 4, x + 4], [y, y], "k", lw=.3)
                    ax.plot([x, x], [y - 4, y + 4], "k", lw=.3)
                    ax.text(x + 3.2, y + 2.2, f"{dia:g}", fontsize=6)
            ax.plot([x0 - half, x0 + half], [y0, y0], "k--", lw=.5)
            top -= 2 * LEG + 18
        ax.text(20, top, "Shoulder, right arm: the printed mount's end, seen from the inside. Once at each end", fontsize=11)
        y0, x0 = top - 50, 20 + half
        for z in (-30, 30):
            ax.add_patch(plt.Circle((x0 + z, y0), 2.65, fill=False, lw=.6, ls=":"))
            ax.text(x0 + z + 4, y0 - 1, "already there", fontsize=7)
        for z in (-ARM_Z["right"], ARM_Z["right"]):
            y = y0 + ARM_Y - 40
            ax.add_patch(plt.Circle((x0 + z, y), 2.75, fill=False, lw=.6))
            ax.plot([x0 + z - 4, x0 + z + 4], [y, y], "k", lw=.3)
            ax.plot([x0 + z, x0 + z], [y - 4, y + 4], "k", lw=.3)
            ax.text(x0 + z + 4, y + 2, "5.5, countersink", fontsize=6)
        ax.plot([20, 120], [14, 14], "k", lw=1)
        for x in (20, 120):
            ax.plot([x, x], [12, 16], "k", lw=1)
        ax.text(20, 18, "This line must measure 100 mm", fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)


def picture(path):
    import cad_render as cr
    import numpy as np
    turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    blue, orange, metal, steel = (.25, .5, .85), (.93, .55, .2), (.8, .82, .86), (.35, .36, .4)
    at = lambda *p: tuple(turn @ np.array(p, float))  # noqa: E731
    ims = []
    for side, size in (("right", (1100, 800)), ("left", (1100, 800))):
        ms = []
        for n, s in mount(side).items():
            c = blue if "carriage angle" in n else orange if "arm angle" in n else metal if n.endswith("cell") else (.3, .62, .4) if n == "tray" else (
                .85, .7, .45) if "post" in n else steel
            ms.append(cr.mesh_of(s, color=c).moved((0, 0, 0), turn))
        for n, s in robot_parts(path, side).items():
            m = cr.mesh_of(s, color=(.6, .62, .66))
            if n != "slider":
                m.alpha = 0.25 if side == "right" else 1.0
            ms.append(m.moved((0, 0, 0), turn))
        if side == "right":
            notes = [("lift carriage", at(-12, -20, -37)), ("carriage angle", at(10, SHELF, -50)), ("load cell", at(CX, SHELF + 7, -38)),
                     ("arm angle", at(OUTWARD - 2, ARM + 15, -50)), ("stop bolt, one of four", at(CX, ARM + 9, -STOP_Z)),
                     ("shoulder (see-through)", at(OUTWARD + 40, 20, -12)), ("amplifier tray", at(3, -20, -36))]
            ims.append(cr.Shot([ms], view_dir=(-.45, -.35, .85), size=size).draw(ms, "Right arm", "Everything the arm carries goes through two load cells", notes))
        else:
            notes = [("two 1 in square tubes", at(OUTWARD + 20, 250, -36)), ("the same sensor mount", at(OUTWARD - 2, ARM + 15, -50)),
                     ("shoulder, 45 cm higher", at(OUTWARD + 60, 450, -36))]
            ims.append(cr.Shot([ms], view_dir=(-.6, -.25, .75), size=size).draw(ms, "Left arm", "The post stands on the same mount", notes))
    cr.save(cr.contact_sheet(ims, columns=2), str(IMG / "arm_sensor.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand", help="AhaRobot's Astra.STEP (github.com/hilookas/astra_hardwares)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    flat = Rot(0, -90, 0) * tray()
    export_stl(Pos(0, 0, -flat.bounding_box().min.Z) * flat, str(OUT / "tray.stl"), 0.05, 0.3)
    templates()
    for side in ("right", "left"):
        export_step(Compound(children=[s for n, s in mount(side).items()]), str(OUT / f"{side}.step"))
    for side in ("right", "left"):
        print(f"{side}: overlaps", check(side, robot_parts(a.hand, side) if a.hand else None) or "none")
    if a.hand:
        picture(a.hand)


if __name__ == "__main__":
    main()
