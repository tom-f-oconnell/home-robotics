"""Printed stands that hold bowls on edge over the lower dishwasher rack, so that the robot can pinch their free rims.

    python -m robot.cad.handheld.bowl_stand                         # three bowls, one behind the other: print files and the checks
    python -m robot.cad.handheld.bowl_stand --bowls 2               # or 1
    python -m robot.cad.handheld.bowl_stand --row -190 60 -20 --row -45 60 20 --row 70 60 20 --middle 15    # for another rack (see --help)
    python -m robot.cad.handheld.bowl_stand --picture

Shape from sim/bowl_placement/placements.py (stand_boxes): each rim leans on a V, its lowest part lies in a cradle with a stop behind.
All printed flat: one V for each bowl, and two sides, which are split in two if they don't fit the bed. The sides slip down over two rows of
tines that lean the same way. Rows that lean another way only carry the sides, in slots, because tines that lean apart can't both go into sockets.

Millimetres, in the rack: x along a row of tines, y from the front of the rack to the back, z up from the rack's wires. x = 0 is midway
between two tines.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from build123d import Axis, Plane, Polyline, Pos, Rot, export_stl, extrude, make_face, revolve

from .build import box, rod

HERE = Path(__file__).parent
TILT = 125.0                    # degrees from straight up that the bowl's mouth faces
REST = 72.0                     # height of the rim's lowest point
# the rack: the one in the simulation
PITCH, TINE = 28.6, 2.0
ROWS = ((-200.3, 59.2, -26.0), (-50.8, 59.0, 26.0), (73.1, 59.0, 26.0), (140.7, 65.5, -12.0))    # y and height of the tips, degrees they lean to the back
MIDDLE, SPACING = 30.0, 130.0   # where the middle bowl's rim rests, and from one bowl to the next: 130 is the least for bowls 83 mm deep
APART = 3                       # tines from one side to the other
DEEP, LOOSE = 20.0, 0.8         # the sockets
SLOT = (17.0, 10.0)             # of the rows that only carry: along y, and down from the tip
RAIL = 9.0
LAP = (-38.0, 2.0)              # where the sides are joined, and its screws
LAP_SCREWS = (-29.0, -7.0)
BED = 245.0
SIDE, V_T = 8.0, 5.0            # thickness of the sides and of the V
FIT = 0.2
_T = np.radians(TILT)
N, U = np.array([-np.sin(_T), np.cos(_T)]), np.array([np.cos(_T), np.sin(_T)])    # (y, z): out of the mouth, and up along the rim
V_AT = (3.5, 8.5)               # the V, in front of the rim
SCREW_U = 42.0


def at(n, u, y=0.0):
    """(y, z) of a point n in front of the plane of a rim that rests at y, and u up along it."""
    return tuple(np.array([y, REST]) + n * N + u * U)


def slab(points, thick):
    """Flat piece with this outline in (y, z), its middle at x = 0."""
    face = make_face(Plane.YZ * Polyline(*points, close=True))
    return extrude(face, amount=thick / 2, both=True)


def up(lean):
    """(y, z) up a tine that leans this much."""
    a = np.radians(lean)
    return np.array([np.sin(a), np.cos(a)])


class Rack:
    def __init__(self, bowls=3, rows=ROWS, middle=MIDDLE, spacing=SPACING, pitch=PITCH, tine=TINE, apart=APART):
        self.pitch, self.tine, self.x = pitch, tine, pitch * apart / 2      # the sides are at +-x
        self.apart = apart
        self.bowls = [middle + k * spacing for k in {1: (0,), 2: (0, 1), 3: (-1, 0, 1)}[bowls]]     # where the rims rest
        self.all_rows = sorted(rows)
        leans = [r[2] for r in rows]
        self.lean = max(leans, key=lambda v: (sum(abs(v - w) < 3 for w in leans), v))               # the sockets' direction
        first, last = self.bowls[0] - 75, self.bowls[-1] + 50
        held = [r for r in self.all_rows if abs(r[2] - self.lean) < 3]
        rest = [r for r in self.all_rows if r not in held and first - 40 < r[0] < last]
        if len(held) < 2:
            raise ValueError("two rows have to lean the same way")
        self.held, self.rest = held, rest
        self.low = min(r[1] for r in held + rest) + 1.0
        tips = [r[0] for r in held + rest]
        self.y = (min(tips + [self.bowls[0] + 2]) - 9, max(tips + [self.bowls[-1] + 34]) + 9)        # the rail's ends
        self.split = self.y[1] - self.y[0] > BED


def side(r):
    """One side in one piece, at x = 0. Both sides are the same."""
    low = r.low
    s = slab([(r.y[0], low), (r.y[1], low), (r.y[1], low + RAIL), (r.y[0], low + RAIL)], SIDE)
    f = V_AT[1] + FIT
    for y in r.bowls:                           # cradle and the stop behind the rim
        back = at(-57, 31, y)
        s += slab([at(V_AT[0] - FIT, 9.5, y), at(-41, 9.5, y), at(-52, 31, y), back, (back[0] + 12, low), (y, low)], SIDE)
        # under and in front of the V
        s += slab([at(-4, 1, y), at(V_AT[1] + 7, 1, y), at(V_AT[1] + 7, -9, y), at(-4, -9, y)], SIDE)
        s += slab([at(f, 0, y), at(f, 50, y), at(f + 5, 50, y), at(f + 9, 0, y)], SIDE)
    if r.split:
        s += box((-SIDE / 2, SIDE / 2), LAP, (low, low + 12))
    s -= box((-20, 20), (-400, 400), (-100, low - 1))
    along = up(r.lean)
    across = np.array([along[1], -along[0]])
    for y, z, _ in r.held:
        tip = np.array([y, z])
        top, bottom = tip + 6 * along, tip - DEEP * along
        s += slab([tuple(top + 4.5 * across), tuple(bottom + 4.5 * across), tuple(bottom - 4.5 * across), tuple(top - 4.5 * across)], SIDE)
    for y, z, _ in r.rest:
        s += box((-SIDE / 2, SIDE / 2), (y - SLOT[0] / 2 - 4, y + SLOT[0] / 2 + 4), (z - SLOT[1], max(z + 3.5, low + RAIL)))
    for y, z, _ in r.held:
        b = np.array([y, z]) - (DEEP + 1) * along
        s -= Pos(0, b[0], b[1]) * Rot(-r.lean, 0, 0) * rod(r.tine + LOOSE, "z", (0, 0, 0), DEEP + 1)
    for y, z, _ in r.rest:
        w = (r.tine + LOOSE) / 2
        s -= box((-w, w), (y - SLOT[0] / 2, y + SLOT[0] / 2), (z - SLOT[1] - 1, z + .2))
    for y in r.bowls:                           # the V slides in from above
        s -= slab([at(V_AT[0] - FIT, 1, y), at(f, 1, y), at(f, 80, y), at(V_AT[0] - FIT, 80, y)], 30)
        s -= screw(3.4, 40, y)
    return s


def pieces(r):
    """{name: solid} of one side, at x = 0."""
    s = side(r)
    if not r.split:
        return {"side": s}
    for y in LAP_SCREWS:
        s -= rod(3.4, "x", (-10, y, r.low + 6), 20)
    a, b, top = LAP[0], LAP[1], r.low + 12
    front = s - box((-20, 20), (b, 400), (-100, 300)) - box((-.05, 20), (a - .1, 400), (-100, 300)) - box((-20, 20), (a - .1, 400), (top, 300))
    back = s - box((-20, 20), (-400, a), (-100, 300)) - box((-20, .05), (a - 1, b + .1), (-100, top + .1))
    return {"side front": front, "side back": back}


def screw(d, length, y=0.0):
    """Cylinder along a V's screw, through the middle of it."""
    y, z = at(0, SCREW_U, y)
    return Pos(0, y, z) * Rot(90 + np.degrees(np.arctan2(N[1], -N[0])), 0, 0) * rod(d, "z", (0, 0, -length / 2), length)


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
    out, flat = {}, flat_v(r)
    for k, y in enumerate(r.bowls):
        out[f"v {k + 1}"] = Plane(origin=(0, *at(V_AT[0], 0, y)), x_dir=(1, 0, 0), z_dir=(0, *N)) * flat
    for n, p in pieces(r).items():
        out |= {f"left {n}": Pos(-r.x, 0, 0) * p, f"right {n}": Pos(r.x, 0, 0) * p}
    return out


def tines(r):
    out = []
    for y, z, lean in r.all_rows:
        for k in range(-1, 2 + r.apart):
            b = np.array([y, z]) - 50 * up(lean)
            out.append(Pos(-r.x + k * r.pitch, b[0], b[1]) * Rot(-lean, 0, 0) * rod(r.tine, "z", (0, 0, 0), 50))
    return out


def bowl(y, radius=76.0, depth=62.0):
    """A plain bowl whose rim rests at y."""
    foot = radius * .52
    ring = make_face(Plane.XZ * Polyline((0, 0), (foot, 0), (radius, depth), (radius - 3, depth), (foot - 2, 3), (0, 3), close=True))
    return Plane(origin=(0, *(np.array([y, REST]) + radius * U - depth * N)), x_dir=(1, 0, 0), z_dir=(0, *N)) * revolve(ring, Axis.Z)


def volume(a, b):
    c = a & b
    return 0.0 if c is None else sum(s.volume for s in c.solids())


def check(r):
    """What touches that shouldn't, in place and while the sides go down over the tines."""
    parts, sticks = stand(r), tines(r)
    names, bad = list(parts), []
    for i, a in enumerate(names):
        bad += [(a, b) for b in names[i + 1:] if volume(parts[a], parts[b]) > 0.5]
        if len(parts[a].solids()) != 1:
            bad.append((a, "is in pieces"))
        for up_by in (0, 4, 8, 12, 16, 20) if "side" in a else (0,):
            d = up_by * up(r.lean)
            bad += [(a, f"tine {k}", f"{up_by} mm up") for k, t in enumerate(sticks) if volume(Pos(0, d[0], d[1]) * parts[a], t) > 0.1]
    for radius, depth in ((76, 62), (70, 83)):
        bowls = [bowl(y, radius, depth) for y in r.bowls]
        bad += [(f"bowl {k + 1}", f"bowl {k + 2}") for k in range(len(bowls) - 1) if volume(bowls[k], bowls[k + 1]) > 1]
        bad += [(f"bowl {k + 1}, {depth} deep", n, round(v)) for k, b in enumerate(bowls) for n, p in parts.items() if (v := volume(b, p)) > 30]
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bowls", type=int, choices=(1, 2, 3), default=3)
    ap.add_argument("--row", dest="rows", type=float, nargs=3, action="append", metavar=("Y", "HEIGHT", "LEAN"),
                    help="a row of tines: where its tips are from front to back, how high, and degrees they lean to the back (minus: to the front). "
                         "Give every row; two have to lean the same way. Default: " + ", ".join(f"{a:g} {b:g} {c:g}" for a, b, c in ROWS))
    for name, v, what in (("middle", MIDDLE, "where the middle bowl's rim rests, or the only one's, on the same scale as the rows"),
                          ("spacing", SPACING, "from one bowl to the next"), ("pitch", PITCH, "from one tine to the next along a row"),
                          ("tine", TINE, "thickness of a tine, coating included")):
        ap.add_argument(f"--{name}", type=float, default=v, help=f"{what} (mm; {v:g})")
    ap.add_argument("--apart", type=int, default=APART, help=f"tines from one side to the other ({APART}); keep apart x pitch near 80 to 90 mm")
    ap.add_argument("--picture", action="store_true")
    a = vars(ap.parse_args())
    pic, a["rows"] = a.pop("picture"), a["rows"] or ROWS
    r = Rack(**a)
    print("collisions:", check(r) or "none")
    out = HERE / "print"
    flat = {"v": flat_v(r)} | {n.replace(" ", "_"): Rot(0, 90 if n == "side back" else -90, 0) * p for n, p in pieces(r).items()}
    for old in out.glob("bowl_stand_*.stl"):
        old.unlink()
    for name, p in flat.items():
        b = p.bounding_box()
        p = Pos(-b.center().X, -b.center().Y, -b.min.Z) * p
        export_stl(p, str(out / f"bowl_stand_{name}.stl"), 0.05, 0.3)
        print(f"bowl_stand_{name}, {len(r.bowls) if name == 'v' else 2} needed", [round(v) for v in p.bounding_box().size], f"{p.volume / 1000:.0f} cm3 each")
    if pic:
        picture(r, stand(r))


def _trim(im, head=90):
    """Cuts the empty margins under the title."""
    im = im.convert("RGB")
    a = np.array(im)[head:]
    rows, cols = np.nonzero((a < 250).any((1, 2)))[0], np.nonzero((a < 250).any((0, 2)))[0]
    mid = (cols[0] + cols[-1]) // 2
    w, tall = 1000, 640
    body = im.crop((mid - w // 2, head + rows[0] - 20, mid + w // 2, head + rows[0] + tall - 20))
    out = Image.new("RGB", (w, head + tall), "white")
    out.paste(im.crop((0, 0, w, head)), (0, 0))
    out.paste(body, (0, head))
    return out


def picture(r, parts):
    import cad_render as cr
    colour = {"v": (.93, .55, .2), "front": (.25, .5, .85), "back": (.3, .65, .55)}
    ms = [cr.mesh_of(s, color=colour["v" if n[0] == "v" else "back" if n.endswith("back") else "front"]) for n, s in parts.items()]
    ms += [cr.mesh_of(t, color=(.6, .62, .66)) for t in tines(r)]
    bowls = [cr.mesh_of(bowl(y), color=(.95, .95, .92)) for y in r.bowls]
    for b in bowls:
        b.alpha = 0.35
    ims = [cr.Shot([ms + b], view_dir=d, size=(1400, 1400)).draw(ms + b, t, sub) for b, d, t, sub in (
        ([], (.6, .7, -.5), "Bowl stand", "On four rows of tines in the lower rack, seen from the front"),
        (bowls, (1, .12, -.12), "With bowls", "The mouths face the front, and the upper rims are free to pinch"))]
    cr.save(cr.contact_sheet([_trim(im) for im in ims], columns=2), str(HERE.parents[2] / "docs" / "img" / "bowl_stand.png"))


if __name__ == "__main__":
    main()
