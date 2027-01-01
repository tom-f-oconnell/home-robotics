"""A printed stand that holds a bowl on edge over the lower dishwasher rack, so that the robot can pinch its free rim.

    python -m robot.cad.handheld.bowl_stand                         # print files and the checks
    python -m robot.cad.handheld.bowl_stand --pitch 30 --rows 120   # for another rack: measure the tines first (see --help)
    python -m robot.cad.handheld.bowl_stand --picture

Shape from sim/bowl_placement/placements.py (stand_rods): the rim leans on a V, its lowest part lies in a cradle with a stop behind.
Three pieces, all printed flat: one V, two sides. The sides slip over the tips of four tines; two M3 screws hold the V.

Millimetres, in the rack: x along a row of tines, y from the front of the rack to the back, z up from the rack's wires. x = 0 is midway
between two tines and y = 0 is where the bowl's rim rests.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from build123d import Axis, Plane, Polyline, Pos, Rot, export_stl, extrude, make_face

from .build import box, rod

HERE = Path(__file__).parent
TILT = 122.0                    # degrees from straight up that the bowl's mouth faces
REST = 72.0                     # height of the rim's lowest point
# the rack: the one in the simulation
PITCH, FRONT, BACK, TIP, LEAN, TINE = 28.6, -51.0, 73.0, 59.0, 26.0, 2.0
APART = 3                       # tines from one side to the other
DEEP, LOOSE = 20.0, 0.8         # the sockets
SIDE, V_T = 8.0, 5.0            # thickness of the sides and of the V
FIT = 0.2
_T = np.radians(TILT)
N, U = np.array([-np.sin(_T), np.cos(_T)]), np.array([np.cos(_T), np.sin(_T)])    # (y, z): out of the mouth, and up along the rim
V_AT = (3.5, 8.5)               # the V, in front of the rim
SCREW_U = 42.0


def at(n, u):
    """(y, z) of a point n in front of the rim's plane and u up along it."""
    return tuple(np.array([0, REST]) + n * N + u * U)


def slab(points, thick):
    """Flat piece with this outline in (y, z), its middle at x = 0."""
    face = make_face(Plane.YZ * Polyline(*points, close=True))
    return extrude(face, amount=thick / 2, both=True)


class Rack:
    def __init__(self, pitch=PITCH, rows=BACK - FRONT, front=FRONT, tip=TIP, lean=LEAN, tine=TINE, apart=APART):
        self.pitch, self.front, self.back, self.tip, self.lean, self.tine, self.apart = pitch, front, front + rows, tip, lean, tine, apart
        self.x = pitch * apart / 2              # the sides are at +-x
        a = np.radians(lean)
        self.along = np.array([np.sin(a), np.cos(a)])           # (y, z) up a tine


def side(r):
    """One side, at x = 0. Both are the same piece."""
    across = np.array([r.along[1], -r.along[0]])
    low = r.tip + 1.0
    s = slab([(r.front - 6, low), (r.back + 6, low), (r.back + 6, low + 9), (r.front - 6, low + 9)], SIDE)
    for y in (r.front, r.back):
        tip = np.array([y, r.tip])
        top, bottom = tip + 6 * r.along, tip - DEEP * r.along
        s += slab([tuple(top + 4.5 * across), tuple(bottom + 4.5 * across), tuple(bottom - 4.5 * across), tuple(top - 4.5 * across)], SIDE)
    # cradle and the stop behind the rim
    back = at(-57, 31)
    s += slab([at(V_AT[0] - FIT, 9.5), at(-41, 9.5), at(-52, 31), back, (back[0] + 12, low), (0, low)], SIDE)
    # under and in front of the V
    s += slab([at(-4, 1), at(V_AT[1] + 7, 1), at(V_AT[1] + 7, -9), at(-4, -9)], SIDE)
    f = V_AT[1] + FIT
    s += slab([at(f, 0), at(f, 50), at(f + 5, 50), at(f + 9, 0)], SIDE)
    s -= slab([at(V_AT[0] - FIT, 1), at(f, 1), at(f, 80), at(V_AT[0] - FIT, 80)], 30)      # the V slides in from above
    s -= box((-9, 9), (-200, 200), (-50, low - 1)) & slab([(r.front + 12, 0), (r.back - 16, 0), (r.back - 16, low), (r.front + 12, low)], 30)
    for y in (r.front, r.back):
        tip = np.array([y, r.tip])
        b = tip - (DEEP + 1) * r.along
        s -= Pos(0, b[0], b[1]) * Rot(-r.lean, 0, 0) * rod(r.tine + LOOSE, "z", (0, 0, 0), DEEP + 1)
    s -= screw(3.4, 40)
    return s


def screw(d, length):
    """Cylinder along the V's screw, through the middle of it."""
    y, z = at(0, SCREW_U)
    return Pos(0, y, z) * Rot(90 + np.degrees(np.arctan2(N[1], -N[0])) * 1, 0, 0) * rod(d, "z", (0, 0, -length / 2), length)


def flat_v(r):
    """The V lying on the bed: x sideways, y up along the rim's plane, z 0 to V_T."""
    def plate(points):
        return extrude(make_face(Polyline(*points, close=True)), amount=V_T)
    x = r.x
    v = plate([(-x - 9, -6.5), (x + 9, -6.5), (x + 9, 9.5), (-x - 9, 9.5)])
    for s in (-1, 1):
        a, b = np.array([s * 20.0, -4.0]), np.array([s * 92.0, 140.0])
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([d[1], -d[0]]) * s       # outwards: the inner edge stays where the simulated rod's is
        v += plate([tuple(p) for p in (a - 2.5 * out, b - 2.5 * out, b + 6.5 * out, a + 6.5 * out)])
        v += Pos(s * x, SCREW_U, 0) * rod(13, "z", (0, 0, 0), V_T)
        v -= rod(3.4, "z", (s * x, SCREW_U, -1), V_T + 2)
        v -= box((s * x - SIDE / 2 - FIT, s * x + SIDE / 2 + FIT), (-8, 1 + FIT), (-1, V_T + 1))
    return v


def stand(r):
    """{name: solid}, in place."""
    flat = flat_v(r)
    o = at(V_AT[0], 0)
    place = Plane(origin=(0, *o), x_dir=(1, 0, 0), z_dir=(0, *N))
    v = place * flat
    return {"v": v, "left side": Pos(-r.x, 0, 0) * side(r), "right side": Pos(r.x, 0, 0) * side(r)}


def tines(r):
    out = []
    for y in (r.front, r.back):
        for k in range(-3, 4 + r.apart):
            x = -r.x + k * r.pitch
            b = np.array([y, r.tip]) - 50 * r.along
            out.append(Pos(x, b[0], b[1]) * Rot(-r.lean, 0, 0) * rod(r.tine, "z", (0, 0, 0), 50))
    return out


def volume(a, b):
    c = a & b
    return 0.0 if c is None else sum(s.volume for s in c.solids())


def check(r):
    parts = stand(r)
    names, bad = list(parts), []
    for i, a in enumerate(names):
        bad += [(a, b) for b in names[i + 1:] if volume(parts[a], parts[b]) > 0.5]
        bad += [(a, f"tine {k}") for k, t in enumerate(tines(r)) if volume(parts[a], t) > 0.1]
        if len(parts[a].solids()) != 1:
            bad.append((a, "is in pieces"))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, v, what in (("pitch", PITCH, "from one tine to the next along a row"), ("rows", BACK - FRONT, "from the front row's tips to the back row's, level"),
                          ("front", FRONT, "the front row's tips, from the rim's resting place"), ("tip", TIP, "height of the tips"),
                          ("lean", LEAN, "degrees the tines lean towards the back"), ("tine", TINE, "thickness of a tine, coating included")):
        ap.add_argument(f"--{name}", type=float, default=v, help=f"{what} (mm; {v:g})" if name != "lean" else f"{what} ({v:g})")
    ap.add_argument("--apart", type=int, default=APART, help=f"tines from one side to the other ({APART}); keep apart x pitch near 80 to 90 mm")
    ap.add_argument("--picture", action="store_true")
    a = vars(ap.parse_args())
    pic = a.pop("picture")
    r = Rack(**a)
    parts = stand(r)
    print("collisions:", check(r) or "none")
    out = HERE / "print"
    s = Rot(0, 90, 0) * side(r)
    for name, p in (("bowl_stand_v", flat_v(r)), ("bowl_stand_side", s)):
        b = p.bounding_box()
        p = Pos(-b.center().X, -b.center().Y, -b.min.Z) * p
        export_stl(p, str(out / f"{name}.stl"), 0.05, 0.3)
        print(name, [round(v) for v in p.bounding_box().size], f"{p.volume / 1000:.0f} cm3")
    if pic:
        picture(r, parts)


def _trim(im, head=90):
    """Cuts the empty margins under the title."""
    im = im.convert("RGB")
    a = np.array(im)[head:]
    rows, cols = np.nonzero((a < 250).any((1, 2)))[0], np.nonzero((a < 250).any((0, 2)))[0]
    mid = (cols[0] + cols[-1]) // 2
    w, tall = max(720, cols[-1] - cols[0] + 60), 760
    body = im.crop((mid - w // 2, head + rows[0] - 20, mid + w // 2, head + rows[0] + tall - 20))
    out = Image.new("RGB", (w, head + tall), "white")
    out.paste(im.crop((0, 0, w, head)), (0, 0))
    out.paste(body, (0, head))
    return out


def picture(r, parts):
    import cad_render as cr
    ms = [cr.mesh_of(s, color=(.93, .55, .2) if n == "v" else (.25, .5, .85)) for n, s in parts.items()]
    ms += [cr.mesh_of(t, color=(.6, .62, .66)) for t in tines(r)]
    from build123d import revolve
    ring = make_face(Plane.XZ * Polyline((0, 0), (40, 0), (76, 62), (73, 62), (38, 3), (0, 3), close=True))
    bowl = Plane(origin=(0, *(np.array([0, REST]) + 76 * U - 62 * N)), x_dir=(1, 0, 0), z_dir=(0, *N)) * revolve(ring, Axis.Z)
    with_bowl = cr.mesh_of(bowl, color=(.95, .95, .92))
    with_bowl.alpha = 0.35
    ims = [cr.Shot([ms + b], view_dir=d, size=(1400, 1400)).draw(ms + b, t, sub) for b, d, t, sub in (
        ([], (.5, .75, -.45), "Bowl stand", "On four tines of the lower rack, seen from the front"),
        ([with_bowl], (1, .15, -.1), "With a bowl", "The mouth faces the front, and the upper rim is free to pinch"))]
    ims = [_trim(im) for im in ims]
    cr.save(cr.contact_sheet(ims, columns=2), str(HERE.parents[2] / "docs" / "img" / "bowl_stand.png"))


if __name__ == "__main__":
    main()
