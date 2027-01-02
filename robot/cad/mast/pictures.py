"""docs/img/mast_*.png and the dimensioned plate drawing. Run through build.py --pictures, 1 min."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import cad_render as cr
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402
from PIL import Image  # noqa: E402

from ...own import sizes as own  # noqa: E402
from ..rear_axle import build as axle  # noqa: E402
from . import build as b  # noqa: E402
from . import cover, head, view  # noqa: E402
from . import sizes as S  # noqa: E402

COLOUR = {"bar": (.72, .74, .78), "plate": (.95, .60, .22), "make": (.96, .76, .36), "bought": (.35, .55, .75), "screw": (.30, .30, .32), "tube": (.82, .84, .88),
          "rail": (.45, .47, .52), "belt": (.15, .15, .17), "wheel": (.22, .22, .24), "steel": (.50, .52, .55), "wood": (.85, .72, .50), "battery": (.20, .45, .70),
          "weight": (.34, .34, .37), "box": (.35, .65, .45), "print": (.40, .70, .50), "stop": (.85, .12, .10), "camera": (.20, .20, .24)}
AXLE = {"beam": COLOUR["bar"], "plate": COLOUR["plate"], "bought": COLOUR["bought"], "sleeve": COLOUR["belt"], "caster": COLOUR["weight"], "screw": COLOUR["screw"]}
ARM, GLASS = (.62, .66, .78), (.55, .70, .85)
ISO, BACK = (-1, .8, -.42), (1, -.75, -.55)


def trim(im, head=95, pad=25):
    """Without the empty rows under the titles and at the bottom."""
    ink = np.nonzero((np.asarray(im.convert("L"))[head:] < 250).any(axis=1))[0]
    a, c = max(head, head + ink[0] - pad), min(im.height, head + ink[-1] + pad)
    out = Image.new("RGB", (im.width, head + c - a), "white")
    out.paste(im.crop((0, 0, im.width, head)), (0, 0))
    out.paste(im.crop((0, a, im.width, c)), (0, head))
    return out


def cut(shape, crop):
    """The part of it inside crop, or None."""
    a, c = shape.bounding_box(), crop.bounding_box()
    if any(getattr(a.max, k) <= getattr(c.min, k) or getattr(a.min, k) >= getattr(c.max, k) for k in "XYZ"):
        return None
    q = shape & crop
    return q if q is not None and getattr(q, "volume", 0) > 1 else None


def tint(p):
    return COLOUR["wheel"] if "motor" in p.name and p.kind == "bought" else COLOUR[p.kind]


def meshes(parts, crop):
    got = [(cut(p.shape, crop), tint(p)) for p in parts]
    return [cr.mesh_of(q, colour) for q, colour in got if q is not None]


def base_axle():
    a = axle.parts((0, 0))
    return [cr.mesh_of(i.shape, AXLE[i.kind]) for g in a.values() for i in g if i.kind != "frame"]


def arms(lifts, hands):
    """Plain sticks where the shared sizes put the arms. Their own drawing is the arms' task."""
    out = []
    for s, lift, hand in zip("lr", lifts, hands):
        pts = view.arm(s, lift, hand)
        for p, q in zip(pts[:-1], pts[1:]):
            d = q - p
            if np.linalg.norm(d) > 1:
                out.append(cr.mesh_of(b.rod(tuple(p), tuple(q), 22), ARM))
    return out


def skins():
    out = []
    for corners in cover.panels().values():
        v = np.array(corners, float)
        fan = [(0, i, i + 1) for i in range(1, len(v) - 1)]
        out.append(cr.Mesh(v, np.array(fan + [(x, z, y) for x, y, z in fan]), GLASS, 0.20))
    return out


def whole():
    lifts = (900.0, 350.0)
    hands = ((430, 230, 0), (420, -260, 0))
    solid = [cr.mesh_of(p.shape, tint(p)) for p in b.parts(lifts)] + base_axle() + arms(lifts, [h[:2] for h in hands])
    shot = cr.Shot([solid], view_dir=ISO, size=(1500, 2000), top=90, side=200, bottom=20)
    c = own.base.carriage_z0
    return shot.draw(solid + skins(), "Our own base, lifts and head", "Arms only as sticks. Cover see-through. Nothing is built", [
        ("camera on two servos", (S.TILT_X + 20, 0, S.TILT_Z)), ("one square tube\ncarries both lifts", (38, 0, 1500)), ("left lift, with the\narm's 45 cm post", tuple((view.arm("l", lifts[0], hands[0][:2])[0] + view.arm("l", lifts[0], hands[0][:2])[1]) / 2)),
        ("right lift", (0, -75, c + lifts[1])), ("struts", (-250, 110, 430)), ("drive wheels\nwith motors inside", (30, 262, 90)), ("pivoting rear axle", (S.AXIS_X, -200, 186))])


def base(look, title, sub, marks):
    low = meshes(b.parts(), b.box(-720, 200, -400, 400, 0, 520))
    body = low + base_axle()
    return cr.Shot([body], view_dir=look, size=(1300, 900), top=90, side=190).draw(body, title, sub, marks)


def near(test, look, title, sub, marks, size=(1000, 800), lifts=(0, 0), crop=None, **kw):
    ps = [p for p in b.parts(lifts, **kw) if test(p)]
    body = meshes(ps, crop)
    return cr.Shot([body], view_dir=look, size=size, top=90, side=180).draw(body, title, sub, marks)


def drawing():
    todo = list(b.plates())
    fig, axes = plt.subplots(2, 3, figsize=(17, 13))
    for ax, name in zip(axes.flat, todo):
        f, n, *_, note = b.plates()[name]
        w, h = f.size
        flat = b.cut_shape(name).faces().sort_by(lambda s: s.center().Z)[0]
        ring = [(v.X, v.Y) for v in flat.outer_wire().order_edges().vertices()]
        ctr = np.mean(ring, axis=0)
        ring.sort(key=lambda q: np.arctan2(q[1] - ctr[1], q[0] - ctr[0]))
        if len(ring) > 4:  # an L-shaped corner needs its true order
            ring = [(e.start_point().X, e.start_point().Y) for e in flat.outer_wire().order_edges()]
        ax.add_patch(Polygon(ring, fc="#f3d3a8", ec="black", lw=1.4))
        for x, y, d in f.holes:
            x, y = x - f.x0, y - f.y0
            ax.add_patch(Circle((x, y), d / 2, fc="white", ec="black"))
            for dx, dy in ((2, 0), (0, 2)):
                ax.plot([x - dx, x + dx], [y - dy, y + dy], "k", lw=.5)
        for x0, x1, y0, y1 in f.slots:
            ax.add_patch(Polygon([(x - f.x0, y - f.y0) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], fc="white", ec="black"))
        xs = sorted({round(x - f.x0, 1) for x, *_ in f.holes} | {round(x - f.x0, 1) for q in f.slots for x in q[:2]} | {round(x, 1) for x, _ in ring})
        ys = sorted({round(y - f.y0, 1) for _, y, _ in f.holes} | {round(y - f.y0, 1) for q in f.slots for y in q[2:]} | {round(y, 1) for _, y in ring})
        gap = 0.030 * max(w, h)
        for vals, along in ((xs, True), (ys, False)):
            last = -1e9
            for v in vals:
                at = max(v, last + gap)  # labels keep clear of each other
                last = at
                if along:
                    ax.plot([v, v, at], [-2, -6, -10], color="#1a4f8b", lw=.7)
                    ax.text(at, -11, f"{v:g}", color="#1a4f8b", ha="center", va="top", fontsize=9, rotation=90)
                else:
                    ax.plot([-2, -6, -10], [v, v, at], color="#1a4f8b", lw=.7)
                    ax.text(-11, at, f"{v:g}", color="#1a4f8b", ha="right", va="center", fontsize=9)
        count = {d: sum(q[2] == d for q in f.holes) for d in sorted({d for *_, d in f.holes})}
        ax.set_title(f"{name.replace('_', ' ').upper()}, cut {n}: {w:g} x {h:g} mm\nholes: " + ", ".join(f"{k} x {d:g} mm" for d, k in count.items()) + (f", {len(f.slots)} slots {f.slots[0][1] - f.slots[0][0]:.1f} x {f.slots[0][3] - f.slots[0][2]:.1f}" if f.slots else "") + (f"\n{wrap(note)}" if note else ""), loc="left", fontsize=9)
        ax.set_xlim(-30, max(w, 110) + 6)
        ax.set_ylim(-36, h + 4)
        ax.set_aspect("equal")
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Plates of the mast and base: 1/4 in 6061 aluminium. Edges and hole centres in mm from the lower left corner", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(b.IMG / "mast_plates.png", dpi=100)
    fig.savefig(b.OUT / "plates.pdf", metadata={"CreationDate": None})


def wrap(text, n=62):
    import textwrap
    return "\n".join(textwrap.wrap(text, n))


def behind():
    cr.save(trim(base(BACK, "The base from behind, cover off", "Orange: parts to make. Blue: bought", [
        ("battery", (-340, 0, 272)), ("mast", (-38, 0, 420)), ("rear axle", (S.AXIS_X - 30, -120, 186)), ("weight plates", (S.PLATE_X, 180, 235)), ("drive wheel", (-20, 277, 120)), ("strut", (-300, 120, 360)), ("computer", (-190, 180, 220)), ("main switch", (-113, 0, 340)), ("lift drivers\nand relays", (-470, 110, 215))])), b.IMG / "mast_base.png")


def front():
    cr.save(trim(base((-1, .7, -.5), "From the front", "The two lift motors sit behind the mast's foot", [
        ("foot plate", (45, 0, 170)), ("front beam", (S.CROSS_X[0] + 15, -125, 150)), ("computer", (-130, 150, 235)),
        ("wheel plate\nand axle clamp", (25, 190, 110))])), b.IMG / "mast_base_front.png")


def foot():
    cr.save(trim(near(lambda p: p.group == "mast" or "beam" in p.name and "front" in p.name, (1, -.8, -.5), "The lifts' drive, from behind", "Each motor turns its belt; half of each belt runs inside the tube", [
        ("lift motors", (-120, -36, 100)), ("belt", (26, 47, 330)), ("foot plate", (-45, 0, 235))], crop=b.box(-250, 120, -250, 250, 30, 400))), b.IMG / "mast_foot.png")


def carriage():
    c = S.CARRIAGE_Z0 + 600
    cr.save(trim(near(lambda p: p.group == "carriage" and p.name.endswith("right") or p.name in ("mast", "rail right", "belt right"), (-1, .9, -.4), "A carriage", "The arm is screwed to its ten M5 threads", [
        ("carriage plate", (20, -79, c + 50)), ("rail", (0, -50, c - 130)), ("belt", (26, -45, c + 140))], lifts=(0, 600), crop=b.box(-120, 120, -120, 60, c - 170, c + 170))), b.IMG / "mast_carriage.png")


def the_head():
    cr.save(trim(near(lambda p: p.group == "head" or p.name.startswith("top plate") or p.name in ("mast", "idler left", "idler right", "idler bolt left", "idler bolt right", "rail left", "rail right", "light and buzzer"),
                 (-1, .8, -.35), "The head", "Green: printed. The camera turns in front of the mast, so it can look straight down it", [
        ("camera (OAK-D)", (S.TILT_X + 50, 40, S.TILT_Z)), ("tilt servo", (S.TILT_X - 12, 0, S.TILT_Z + 18)), ("pan servo below,\ninside the mast", (S.PAN_X, 0, 1878)), ("belt idler", (26, -42, S.IDLER_Z + 8)), ("top plate", (45, 0, 1790))],
                 tilt=-35, crop=b.box(-200, 250, -150, 150, 1680, 2000))), b.IMG / "mast_head.png")


def robot():
    cr.save(trim(whole()), b.IMG / "mast_robot.png")


def job(name):
    globals()[name]()


def main():
    with ProcessPoolExecutor(4, multiprocessing.get_context("spawn")) as pool:  # a fork of build.py can hang: it already has threads
        list(pool.map(job, ("robot", "behind", "front", "foot", "carriage", "the_head", "drawing")))


if __name__ == "__main__":
    main()
