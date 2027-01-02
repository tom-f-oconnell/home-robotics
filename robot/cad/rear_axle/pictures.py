"""docs/img/rear_axle_*.png and the dimensioned plate drawing. Run through build.py --pictures."""

from __future__ import annotations

import cad_render as cr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from build123d import Pos  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from . import build as b  # noqa: E402

COLOUR = {"frame": (0.72, 0.74, 0.78), "beam": (0.55, 0.62, 0.72), "plate": (0.95, 0.60, 0.22), "bought": (0.35, 0.55, 0.75),
          "sleeve": (0.25, 0.25, 0.27), "caster": (0.40, 0.40, 0.43), "screw": (0.30, 0.30, 0.32)}


def meshes(groups, move=None):
    out = []
    for i in groups:
        d = (move or {}).get(i.name, (0, 0, 0))
        shape = i.shape
        if i.kind == "frame":  # only the back of it
            shape = shape & b.box(-530, -330, -260, 260, 140, 260)
        out.append(cr.mesh_of(Pos(*d) * shape, COLOUR[i.kind]))
    return out


def assembly():
    a = b.parts((0, 0))
    poses = [meshes(a["fixed"] + b.tilted(a["axle"], t)) for t in (0, b.SWING - 0.1)]
    shot = cr.Shot(poses, view_dir=(1.0, -0.75, -0.62), size=(1300, 850))
    img = shot.draw(poses[0], "Pivoting rear axle, seen from behind", "Orange: the five plates to cut. Blue: bought parts", [
        ("front plate", (b.PLATE_X, 120, 225)), ("rear plate", (b.BEAM_X[0] - b.T, -40, 190)), ("bearing plate", (sum(b.PILLOWS) / 2, 47, 183)),
        ("caster plate", (b.AXIS_X - 30, -b.CASTER_Y - 50, 153)), ("shaft in two pillow blocks", (b.PILLOWS[1], 0, 235)), ("60 x 30 beam", (b.AXIS_X, 200, 186))])
    cr.save(img, b.IMG / "rear_axle.png")
    back = cr.Shot(poses, view_dir=(1, 0, 0), size=(1300, 520))
    img = back.draw(poses[1], "Tilted to its stop, 4 degrees, straight from behind", "The casters' heights then differ by 30 mm", [])
    cr.save(img, b.IMG / "rear_axle_tilted.png")


def drawing():
    p = b.plates()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), width_ratios=[312, 190], height_ratios=[1, 1])
    what = {"front_plate": "FRONT PLATE, cut 1", "rear_plate": "REAR PLATE, cut 1", "bearing_plate": "BEARING PLATE, cut 1",
            "caster_plate": "CASTER PLATE, cut 2"}
    for ax, (name, f) in zip(axes.flat, p.items()):
        w, h = f.size
        ax.add_patch(Rectangle((0, 0), w, h, fc="#f3d3a8", ec="black", lw=1.4))
        xs, ys = set(), set()
        for k, (x, y, d) in enumerate(f.holes):
            x, y = x - f.x0, y - f.y0
            xs.add(round(x, 1))
            ys.add(round(y, 1))
            ax.add_patch(Circle((x, y), d / 2, fc="white", ec="black"))
            if name == "caster_plate":
                ax.add_patch(Circle((x, y), 9.3, fill=False, ec="black", ls="-" if k < 4 else ":", lw=1))
            ax.plot([x - 2, x + 2], [y, y], "k", lw=.5)
            ax.plot([x, x], [y - 2, y + 2], "k", lw=.5)
        for i, x in enumerate(sorted(xs)):
            ax.plot([x, x], [-3, -9], color="#1a4f8b", lw=.7)
            ax.text(x, -11, f"{x:g}", color="#1a4f8b", ha="center", va="top", fontsize=9, rotation=90)
        for y in sorted(ys):
            ax.plot([-3, -9], [y, y], color="#1a4f8b", lw=.7)
            ax.text(-11, y, f"{y:g}", color="#1a4f8b", ha="right", va="center", fontsize=9)
        sizes = sorted({d for *_, d in f.holes})
        n = {d: sum(q[2] == d for q in f.holes) for d in sizes}
        note = "holes: " + ", ".join(f"{n[d]} x {d:g} mm" for d in sizes)
        if name == "caster_plate":
            note += "\nall countersunk 90° until an M8 flat head sits flush:\nouter four from the top, inner four (dotted) from underneath"
        ax.set_title(f"{what[name]}: {w:g} x {h:g} mm\n{note}", loc="left", fontsize=10)
        ax.set_xlim(-28, max(w, 114) + 8)
        ax.set_ylim(-34, h + 6)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle("Rear axle plates: cut from 1/4 x 4 in 6061 aluminium bar (6.35 x 101.6 mm). Hole centres are in mm from the lower left corner", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(b.IMG / "rear_axle_plates.png", dpi=110)
    fig.savefig(b.OUT / "plates.pdf")


def main():
    assembly()
    drawing()
