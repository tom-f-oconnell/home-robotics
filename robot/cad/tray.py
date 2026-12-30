"""The carrying tray as parts to make: solids, cut list, weight, and a drawing (docs/img/tray_drawing.png).

    python -m robot.cad.tray                 # checks the parts against each other and the simulated tray, writes the drawing
    python -m robot.cad.tray --step tray.step

Sizes that the simulation uses too come from robot/aharobot/variants.py. Frame: the robot's base (mm; x forward, y left,
z up, origin on the floor between the driven wheels). Nothing here has been built or load-tested.

How it goes on: the deck is one U-shaped piece. Its slot lets it slide in from behind around the column's diagonal brace.
It rests on four posts of the frame's own 30 x 30 mm profile, each held to the frame by two corner brackets and to the deck by
one countersunk M6 screw into the post's tapped end. Four screws take the tray off.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from build123d import Compound, export_step
from cad_build.geom import box, cyl_z

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "aharobot"))
import variants as v  # noqa: E402

BACK, FRONT, COLUMN, SIDE, IN, STOP, TOP = (1000 * k for k in (v.TRAY_BACK, v.TRAY_FRONT, v.TRAY_COLUMN, v.TRAY_SIDE, v.TRAY_IN, v.TRAY_STOP, v.TRAY_Z))
RIM = 1000 * v.TRAY_RIM
DECK_T, RIM_T = 9.0, 6.0
SLOT_BACK, SLOT_W = -290.0, 76.0  # the brace is 60 wide and crosses the deck's height at x -278 to -235
FRAME_TOP = 177.0  # measured in the AhaRobot model, as are the next two
RAIL_Y, FRAME_X = 235.0, (-525.0, 35.0)
POSTS = [(-510.0, RAIL_Y), (-510.0, -RAIL_Y), (20.0, RAIL_Y), (20.0, -RAIL_Y)]
ELECTRONICS_TOP = 297.0
CUP_HOLES = [(-30.0, -210.0), (-110.0, -210.0)]
CUP_D, BLOCK_T = 70.0, 12.0  # low, so that the fingertips clear it
PLY, PINE, PROFILE = 6.8e-7, 5.0e-7, 0.00083  # kg/mm^3 birch plywood, pine; kg/mm of light 3030 profile (est.)


def parts():
    z0, z1 = TOP - DECK_T, TOP
    deck = (box(BACK, FRONT, -SIDE, SIDE, z0, z1) - box(COLUMN, FRONT + 1, -IN, IN, z0 - 1, z1 + 1)
            - box(SLOT_BACK, COLUMN + 1, -SLOT_W / 2, SLOT_W / 2, z0 - 1, z1 + 1))
    for x, y in POSTS:
        deck -= cyl_z(3.3, z0 - 1, z1 + 1, x, y)
    out = {"deck": deck}
    u = (z1, z1 + RIM)
    t = RIM_T
    half = SLOT_W / 2
    for n, x0, x1, y0, y1 in [
        ("rim back", BACK, BACK + t, -SIDE, SIDE), ("rim right", BACK + t, FRONT, -SIDE, -SIDE + t), ("rim left", BACK + t, STOP, SIDE - t, SIDE),
        ("rim right wing, inner", COLUMN, FRONT - t, -IN - t, -IN), ("rim right wing, front", FRONT - t, FRONT, -SIDE + t, -IN),
        ("rim column, right", COLUMN - t, COLUMN, -IN, -half - t), ("rim column, left", COLUMN - t, COLUMN, half + t, IN),
        ("rim slot, right", SLOT_BACK, COLUMN, -half - t, -half), ("rim slot, left", SLOT_BACK, COLUMN, half, half + t),
        ("rim slot, back", SLOT_BACK - t, SLOT_BACK, -half - t, half + t),
        ("guide left wing", STOP + t, FRONT, IN, IN + t), ("stop left wing", STOP, STOP + t, IN, SIDE)]:
        out[n] = box(x0, x1, y0, y1, *u)
    block = box(-158, FRONT - t - 2, -SIDE + t + 1, -IN - t - 1, z1, z1 + BLOCK_T)
    for x, y in CUP_HOLES:
        block -= cyl_z(CUP_D / 2, z1 - 1, z1 + BLOCK_T + 1, x, y)
    out["cup block"] = block - cyl_z(7, z1 - 1, z1 + BLOCK_T + 1, *POSTS[3])  # to reach the post's screw
    for k, (x, y) in enumerate(POSTS):
        out[f"post {k + 1}"] = box(x - 15, x + 15, y - 15, y + 15, FRAME_TOP, z0) - cyl_z(3.4, FRAME_TOP - 1, z0 + 1, x, y)
    return out


def kg(name, solid):
    if name.startswith("post"):
        return PROFILE * (TOP - DECK_T - FRAME_TOP)
    return solid.volume * (PLY if name in ("deck", "cup block") else PINE)


def check(p):
    names = list(p)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = p[a] & p[b]
            vol = common.volume if common is not None and hasattr(common, "volume") else 0
            assert vol < 1, f"{a} runs into {b} ({vol:.0f} mm^3)"
    assert TOP - DECK_T - ELECTRONICS_TOP >= 20, "no air over the electronics box"
    for x, y in POSTS:
        assert FRAME_X[0] <= x - 15 and x + 15 <= FRAME_X[1], "post is not on the frame"
    for x, y in CUP_HOLES:
        assert -SIDE + RIM_T < y - CUP_D / 2 and y + CUP_D / 2 < -IN - RIM_T


def drawing(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 11.4), height_ratios=[2.6, 1])
    wood, edge, metal = "#ecd9b4", "#8a6d3b", "#b9bec6"
    h = SLOT_W / 2
    ax.add_patch(Polygon([(BACK, -SIDE), (FRONT, -SIDE), (FRONT, -IN), (COLUMN, -IN), (COLUMN, -h), (SLOT_BACK, -h), (SLOT_BACK, h), (COLUMN, h),
                          (COLUMN, IN), (FRONT, IN), (FRONT, SIDE), (BACK, SIDE)], fc=wood, ec=edge, lw=1.5))
    for n, s in parts().items():
        b = s.bounding_box()
        if n.startswith(("rim", "guide", "stop")):
            ax.add_patch(Rectangle((b.min.X, b.min.Y), b.size.X, b.size.Y, fc=edge, ec="none"))
        if n == "cup block":
            ax.add_patch(Rectangle((b.min.X, b.min.Y), b.size.X, b.size.Y, fc="#d9bd85", ec=edge))
        if n.startswith("post"):
            ax.add_patch(Rectangle((b.min.X, b.min.Y), 30, 30, fill=False, ec="#555", ls="--"))
            ax.add_patch(Circle(tuple(b.center())[:2], 3.3, fc="#333"))
            if b.center().Y > 0:
                bx.add_patch(Rectangle((b.min.X, FRAME_TOP), 30, TOP - DECK_T - FRAME_TOP, fc=metal, ec="#555"))
    for x, y in CUP_HOLES:
        ax.add_patch(Circle((x, y), CUP_D / 2, fc="white", ec=edge))

    def dim(a, p, q, text, off=(0, 0), rot=0):
        a.annotate("", p, q, arrowprops=dict(arrowstyle="<->", color="#1a4f8b", lw=1))
        a.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, color="#1a4f8b", ha="center", va="center", rotation=rot, fontsize=10,
               bbox=dict(fc="white", ec="none", pad=1))

    f = lambda k: f"{abs(k):.0f}"  # noqa: E731
    dim(ax, (BACK, SIDE + 35), (FRONT, SIDE + 35), f(FRONT - BACK))
    dim(ax, (COLUMN, 60), (FRONT, 60), f(FRONT - COLUMN))
    dim(ax, (SLOT_BACK, 0), (COLUMN, 0), f(COLUMN - SLOT_BACK))
    dim(ax, (BACK - 35, -SIDE), (BACK - 35, SIDE), f(2 * SIDE), rot=90)
    dim(ax, (FRONT + 30, IN), (FRONT + 30, SIDE), f(SIDE - IN), rot=90)
    dim(ax, (FRONT + 30, -IN), (FRONT + 30, IN), f(2 * IN), rot=90)
    dim(ax, (FRONT + 30, -SIDE), (FRONT + 30, -IN), f(SIDE - IN), rot=90)
    dim(ax, (SLOT_BACK - 25, -h), (SLOT_BACK - 25, h), f(SLOT_W), rot=90)
    dim(ax, (-510, -170), (20, -170), "posts 530 apart", (-120, 0))
    dim(ax, (-540, -RAIL_Y), (-540, RAIL_Y), "470", rot=90)
    ax.text(-400, 110, "main deck", fontsize=11, ha="center")
    ax.text(-75, 210, "left wing: open side,\ntakes a jug too", fontsize=9, ha="center", va="center")
    ax.text(-70, -330, f"two cup holes, {f(CUP_D)} across", fontsize=9, ha="center")
    ax.text(20, 18, "lift\ncolumn\nhere", fontsize=8, ha="center", va="top", color="#777")
    ax.set_title("Carrying tray from above, robot's front to the right (mm)", loc="left")
    bx.add_patch(Rectangle((FRAME_X[0], FRAME_TOP - 30), FRAME_X[1] - FRAME_X[0], 30, fc=metal, ec="#555"))
    bx.add_patch(Rectangle((BACK, FRAME_TOP - 30), 150, ELECTRONICS_TOP - FRAME_TOP + 30, fc="#e6e6e6", ec="#999", zorder=0))
    bx.add_patch(Rectangle((BACK, TOP - DECK_T), FRONT - BACK, DECK_T, fc=wood, ec=edge))
    bx.add_patch(Rectangle((BACK, TOP), STOP - BACK, RIM, fc="#d9bd85", ec=edge))
    for x, _ in POSTS:
        for s in (-1, 1):
            bx.add_patch(Polygon([(x + 15 * s, FRAME_TOP), (x + 43 * s, FRAME_TOP), (x + 15 * s, FRAME_TOP + 28)], fc="#7d858f", ec="#555"))
    dim(bx, (-250, FRAME_TOP), (-250, TOP - DECK_T), f"posts {f(TOP - DECK_T - FRAME_TOP)}", (62, 0))
    dim(bx, (FRONT + 30, 0), (FRONT + 30, TOP), f"{f(TOP)} to the floor", rot=90)
    dim(bx, (-190, TOP), (-190, TOP + RIM), f"edge {f(RIM)}", (55, 0))
    bx.axhline(0, color="#777")
    bx.text(-508, 225, "electronics", fontsize=8, ha="center", color="#555", rotation=90, va="center")
    bx.text(-250, FRAME_TOP - 15, "robot's frame", fontsize=9, ha="center", va="center")
    bx.set_title("From the left", loc="left")
    for a, yl in ((ax, (-350, 340)), (bx, (-15, 400))):
        a.set_aspect("equal")
        a.set_xlim(BACK - 70, FRONT + 60)
        a.set_ylim(*yl)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step")
    a = ap.parse_args()
    p = parts()
    check(p)
    total = 0.0
    for n, s in p.items():
        size = sorted(round(k, 1) for k in tuple(s.bounding_box().size))[::-1]
        total += (w := kg(n, s))
        print(f"{n:24s} {size[0]:6g} x {size[1]:6g} x {size[2]:5g} mm   {1000 * w:5.0f} g")
    total += 0.25  # brackets, screws
    print(f"with brackets and screws {total:.1f} kg (the simulation uses {v.TRAY_KG})")
    drawing(HERE.parents[1] / "docs" / "img" / "tray_drawing.png")
    if a.step:
        export_step(Compound(children=list(p.values())), a.step)


if __name__ == "__main__":
    main()
