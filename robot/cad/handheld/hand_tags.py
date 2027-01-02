"""Printed holders for the five AprilTags on each of the robot's hands, by which it calibrates its arms (robot/vision/README_arms.md).

    python -m robot.cad.handheld.hand_tags                      # print files, the sheet of tags, where each one sits
    python -m robot.cad.handheld.hand_tags --hand Astra.STEP    # also the fit on the hand, and a picture

One holder on each side of the gripper's body, screwed to its thick floor. Both hands are the same, apart from the tags' numbers.
The robot's model carries them too, as TAG_HOLDER in robot/aharobot/variants.py: change both together.
Frame and units as in build.py: x the way the fingers open, y towards the wrist camera, z along the fingers.
"""
import argparse

import numpy as np
from build123d import Plane, Polyline, Pos, Rot, export_stl, extrude, make_face, mirror

from .build import OUT, box, rod

TAG, CARD = 24.0, 30.0
TCP = np.array([0, -12.0, 162.0])       # the hand's TCP in this frame; its x, y, z point along y, -x, z here
SIDE = 18.2                             # the body's side face, and 0.2 to slide past it
LOW, HIGH = 18.5, 49.5                  # the cards are 30 mm high, and the face 31
FRONT, BACK, OUT_X = 1.2, 39.5, 60.0
WALL = 2.4
FLOOR = 10.0                            # top of the body's floor
SCREWS = ((16.0, 5.0), (46.0, 5.0))     # (y, z)
MID = (LOW + HIGH) / 2
# (middle, facing) of the cards on the right-hand side holder; the other has the first two, mirrored
CARDS = (((36.0, BACK, MID), (0, 1, 0)), ((OUT_X, 16.5, MID), (1, 0, 0)), ((44.8, FRONT, MID), (0, -1, 0)))


def profile(grow=0.0):
    """Outline of the part that carries the cards, as a flat face in x and y."""
    g = grow
    return make_face(Polyline((SIDE + 1, FRONT - g), (OUT_X + g, FRONT - g), (OUT_X + g, 31.8 + g / 2), (51.3 + g / 2, BACK + g), (SIDE + 1, BACK + g), close=True))


def holder(side):
    """side: 1 at +x, -1 at -x."""
    h = Pos(0, 0, LOW) * extrude(profile(), amount=HIGH - LOW)
    h -= Pos(0, 0, LOW - 1) * extrude(profile(-WALL), amount=HIGH - LOW + 2)
    h += box((SIDE, SIDE + 3), (FRONT, BACK), (LOW, HIGH)) + box((SIDE, SIDE + 3), (-1.2, 58), (2, LOW + 1))
    h += box((15, SIDE + 1), (-1.2, -.1), (2, 6))                           # stops against the body's front
    lug = make_face(Plane.XZ * Polyline((13, FLOOR + .1), (SIDE + 1, FLOOR + .1), (SIDE + 1, FLOOR + 9), (13, FLOOR + 3), close=True))
    h += Pos(0, 58, 0) * extrude(lug, amount=10)                            # rests on its floor
    for y, z in SCREWS:
        h -= rod(3.4, "x", (SIDE - 1, y, z), 6)
    return h if side > 0 else mirror(h, Plane.YZ)


def cards():
    """[(middle, facing)] of a hand's five cards, in this frame, in the order of FACES in robot/vision/arm_calibration.py."""
    left = [((-c[0], *c[1:]), (-n[0], *n[1:])) for c, n in CARDS[:2]]
    return [CARDS[0], left[0], CARDS[2], left[1], CARDS[1]]


def faces():
    """The same in the TCP's frame, in metres: what FACES has to say."""
    turn = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
    return [(tuple((turn @ (np.array(c) - TCP) / 1000 + 0.0).round(4).tolist()), tuple((turn @ np.array(n)).round().astype(int).tolist())) for c, n in cards()]


def card_solids():
    out = []
    for c, n in cards():
        half = [CARD / 2 if k == 0 else .25 for k in n]
        m = np.array(c) + np.array(n) * .25
        out.append(box(*((m[i] - half[i], m[i] + half[i]) for i in range(3))))
    return out


def outside_model(parts):
    """How far (mm) the parts stick out of the robot model's collision shapes: of its marker holders or the gripper's body, whichever is nearer."""
    import sys

    import mujoco
    from scipy.spatial import ConvexHull

    from .build import HERE
    sys.path.insert(0, str(HERE.parents[1] / "aharobot"))
    import variants
    m = variants.make_spec("tall_onepost", hand_tags=True).compile()
    b, site, Q = m.body("link_r6").id, m.site("r_tcp"), np.zeros(9)
    mujoco.mju_quat2Mat(Q, site.quat)
    pts = np.array([tuple(p) for s in parts for p in s.tessellate(.2, .3)[0]])
    best = np.full(len(pts), np.inf)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b or not m.geom_contype[g] or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        k, R = m.geom_dataid[g], np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ R.reshape(3, 3).T + m.geom_pos[g]
        t = (v - site.pos) @ Q.reshape(3, 3) * 1000                         # in the TCP's axes
        hull = ConvexHull(np.c_[-t[:, 1], t[:, 0], t[:, 2]] + TCP)
        best = np.minimum(best, (pts @ hull.equations[:, :3].T + hull.equations[:, 3]).max(1))
    print("furthest out at", pts[best.argmax()].round(1))
    return float(best.max())


def check(path):
    from .check import load_hand, overlap
    from .pads import parts as pads
    hand, _ = load_hand(path)
    mine = {"holder +x": holder(1), "holder -x": holder(-1)} | {f"card {i}": c for i, c in enumerate(card_solids())}
    bad = []
    for n, s in mine.items():
        for d in (0, 15, 30, 45, 60):
            for m, q in hand.items():
                sgn = {"7L": 1, "7R": -1}.get(m[:2], 0)
                if (sgn or d == 0) and overlap(s, Pos(sgn * d, 0, 0) * q) > .3:
                    bad.append((n, m, d))
            for m, q in pads().items():
                sgn = 1 if m.endswith("_l") else -1 if m.endswith("_r") else None
                if sgn and overlap(s, Pos(sgn * d, 0, 0) * q) > .3:
                    bad.append((n, m, d))
    print("overlaps:", bad or "none")
    return bad


def sheet():
    """Ten tags at true size, each with a thin line to cut along: numbers 0 to 4 for the right hand, 5 to 9 for the left."""
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    dpi = 600
    px = lambda mm: round(mm * dpi / 25.4)  # noqa: E731
    page = Image.new("L", (px(215.9), px(279.4)), 255)
    d, font = ImageDraw.Draw(page), ImageFont.load_default(px(2.8))
    book = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    d.text((px(15), px(14)), "Print at 100 percent on matte paper. Each black square must measure 24.0 mm. Cut along the thin lines. Top of each tag towards the fingertips.", fill=0, font=font)
    place = ("a, camera side", "b, camera side", "a, finger side", "b, outside", "a, outside")
    for i in range(10):
        x, y = 15 + 37 * (i % 5), 35 + 55 * (i // 5)
        n = px(TAG)
        tag = Image.fromarray(cv2.resize(cv2.aruco.generateImageMarker(book, i, 800), (n, n), interpolation=cv2.INTER_NEAREST))
        page.paste(tag, (px(x + 3), px(y + 3)))
        d.rectangle((px(x), px(y), px(x + CARD), px(y + CARD)), outline=170, width=2)
        d.text((px(x), px(y + 31)), f"{'right' if i < 5 else 'left'} hand, {i}", fill=0, font=font)
        d.text((px(x), px(y + 35)), place[i % 5], fill=0, font=ImageFont.load_default(px(2.8)))
    page.save(OUT / "hand_tags.pdf", resolution=dpi)


def picture(path):
    import cad_render as cr

    from .check import IMG, load_hand
    hand, _ = load_hand(path)
    turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)

    def mesh(s, c):
        return cr.mesh_of(s, color=c).moved((0, 0, 0), turn)
    ms = [mesh(Pos({"7L": 25, "7R": -25}.get(n[:2], 0), 0, 0) * s, (.72, .74, .78)) for n, s in hand.items()]
    ms += [mesh(holder(s), (.93, .55, .2)) for s in (1, -1)]
    import cv2
    book = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for i, (c, n) in enumerate(cards()):
        ms.append(mesh(card_solids()[i], (1, 1, 1)))
        bits = cv2.aruco.generateImageMarker(book, i, 8)
        n, up = np.array(n, float), np.array([0, 0, 1.0])
        right, cell, dark = np.cross(up, n), TAG / 8, None
        for r, k in zip(*np.nonzero(bits == 0)):
            p = np.array(c) + n * .6 + right * (k - 3.5) * cell + up * (3.5 - r) * cell
            half = np.abs(right) * cell / 2 + np.abs(up) * cell / 2 + np.abs(n) * .15
            b = box(*((p[j] - half[j], p[j] + half[j]) for j in range(3)))
            dark = b if dark is None else dark + b
        ms.append(mesh(dark, (.05, .05, .05)))
    ims = [cr.Shot([ms], view_dir=v, size=(1000, 800)).draw(ms, t, s) for v, t, s in (
        ((-.6, .55, -.6), "Markers on the hand", "From the wrist camera's side"), ((-.6, -.55, .6), "From the fingers' side", "One marker looks out past the fingers"))]
    cr.save(cr.contact_sheet(ims, columns=2), str(IMG / "hand_tags.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand", help="AhaRobot's Astra.STEP (github.com/hilookas/astra_hardwares)")
    a = ap.parse_args()
    for s, name in ((1, "hand_tags_a"), (-1, "hand_tags_b")):
        h = holder(s)
        assert len(h.solids()) == 1 and h.is_valid, name
        flat = Rot(180, 0, 0) * h
        b = flat.bounding_box()
        export_stl(Pos(-b.center().X, -b.center().Y, -b.min.Z) * flat, str(OUT / f"{name}.stl"), 0.05, 0.3)
        print(name, [round(v) for v in b.size], f"{h.volume / 1000:.0f} cm3")
    sheet()
    print("FACES =", tuple(faces()))
    print(f"out of the model's shapes by {outside_model([holder(1), holder(-1), *card_solids()]):.1f} mm")
    if a.hand:
        check(a.hand)
        picture(a.hand)


if __name__ == "__main__":
    main()
