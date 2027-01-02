"""Checks and files of our own arm: see arm.py.

    python -m robot.cad.arm.build                # fit, movement, print files, weights, simulation shapes, STEP; about 4 min
    python -m robot.cad.arm.build --pictures     # also docs/img/own_arm*.png
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace as NS

import numpy as np
from build123d import Compound, export_step, mirror, Plane
from cad_build import checks
from cad_build.geom import to_print
from scipy import ndimage

from ..belt_hand.build import voxels
from . import arm as A

PETG_CF, ALU, STEEL = 1.29e-3, 2.70e-3, 7.85e-3     # g/mm3
WALLS, INFILL = 2.4, 0.30                           # printed: 4 lines of 0.6 mm all round, 30% inside. But these, which decide how much the hand sags:
DENSER = {"bracket": (2.4, 1.0), "block_half": (3.0, 0.30), "elbow_fork": (3.0, 0.30), "wrist_housing": (3.0, 0.30)}       # 5 lines, or solid
BOUGHT = {"servo": 50.0, "horn": 5.0, "bearing": 5.2}                  # g. Servo with horn 55 g, its maker; bearing estimated from its rings
WIRES = {"upper": 35.0, "fore": 30.0, "yoke": 15.0, "tilt": 10.0, "hand": 5.0, "bracket": 10.0}     # cables and small screws, estimated
# file: (which way is up on the printer, how many for two arms, needs supports)
PRINT = {"block_half": ("-z", 8, "under the plug"), "hub": ("-z", 8, ""), "bracket": ("y", 2, "under both fork ends"), "elbow_fork": ("y", 2, ""), "wrist_housing": ("-z", 2, "under the plug; print one of the two mirrored"),
         "turn_hub": ("-z", 4, ""), "turn_disc": ("z", 4, ""), "spacer": ("z", 4, ""), "ring": ("-z", 4, ""), "dish": ("z", 4, ""), "cap": ("z", 4, ""), "yoke": ("-z", 2, ""), "tilt_body": ("x", 2, ""), "wire_cover": ("-y", 4, "")}
AXES = {"x": (1, 0, 0), "-x": (-1, 0, 0), "y": (0, 1, 0), "-y": (0, -1, 0), "z": (0, 0, 1), "-z": (0, 0, -1)}
UP_TO = ((-65, 0), (-60, 30), (-50, 60), (-35, 90), (-20, 120), (0, 150), (0, 180))       # how far the wrist bends up (minus) with the belt hand on, by roll


def pool():
    """Fresh processes: a fork after OpenCascade has started its threads can hang."""
    return ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn"))


def printed(shape, file="", size=0.7):
    """(grams, centre) of a printed part: solid walls, sparse inside."""
    walls, infill = DENSER.get(file.removesuffix("_mirrored"), (WALLS, INFILL))
    if infill == 1:
        return shape.volume * PETG_CF, np.array([*shape.center()])
    g, lo = voxels(shape, size)
    deep = ndimage.distance_transform_edt(np.pad(g, 1), sampling=size)[1:-1, 1:-1, 1:-1]
    w = np.where(deep <= walls, 1.0, infill)[g]
    at = np.stack(np.nonzero(g), 1)
    return float(w.mean() * shape.volume * PETG_CF), (at * w[:, None]).sum(0) / w.sum() * size + lo + size / 2


def _weigh_link(link):
    """(link, [(name, grams, centre, box)])."""
    rows = []
    for p in A.LINKS[link]():
        b = p.shape.bounding_box().size
        c = np.array([*p.shape.center()])
        if p.kind == "print":
            g, c = printed(p.shape, p.file)
        elif p.kind in BOUGHT:
            g = BOUGHT[p.kind]
        else:
            g = p.shape.volume * (ALU if p.kind == "alu" else STEEL)
        rows.append((p.name, g, c, (b.X, b.Y, b.Z)))
    m = sum(r[1] for r in rows)
    rows.append(("cables, small screws", WIRES[link], sum(r[1] * r[2] for r in rows) / m, (30, 30, 30)))
    return link, rows


def weights():
    """{link: NS(kg, centre in m, inertia in kg m2 about it, rows)}. Inertia takes each part as the box round it."""
    out = {}
    with pool() as p:
        for link, rows in p.map(_weigh_link, A.LINKS):
            m = sum(r[1] for r in rows)
            c = sum(r[1] * r[2] for r in rows) / m
            I = np.zeros((3, 3))
            for _, g, at, size in rows:
                sq, r = np.array(size) ** 2 / 12, at - c
                I += g * (np.diag(sq.sum() - sq) + (r @ r) * np.eye(3) - np.outer(r, r))
            out[link] = NS(kg=m / 1000, centre=c / 1000, inertia=I * 1e-9, rows=rows)
    return out


# --- does it fit and move? ------------------------------------------------------------------------------------
def _inside(link):
    return f"{link} itself", checks.interferences(A.LINKS[link](), tolerance=0.3)


def _between(job):
    a, b, q = job
    at = A.place(**{"fold": 100, **q})
    parts = [[NS(name=p.name, shape=at[k] * p.shape) for p in A.LINKS[k]()] for k in (a, b)]
    return f"{a} and {b} at {q}", checks.cross_interferences(*parts, tolerance=0.3)


def movement():
    jobs = [("bracket", "upper", {"swing": s}) for s in (-105, -80, -40, 0, 40, 80, 105)]
    jobs += [("upper", "fore", {"fold": f}) for f in (13, 15, 18, 30, 60, 100, 140, 170, 180, 191)]
    jobs += [("fore", "yoke", {"turn": t}) for t in range(-180, 180, 30)]
    jobs += [("yoke", "tilt", {"bend": t}) for t in range(-90, 91, 10)]
    jobs += [("yoke", "hand", {"bend": t}) for t in range(-90, 91, 10)]
    jobs += [("fore", "tilt", {"bend": t, "turn": u}) for t in (-90, -60, -30, 0) for u in (0, 90, 180)]
    jobs += [("fore", "hand", {"bend": t, "turn": u}) for t in (-90, -60, -30, 0) for u in (0, 90, 180)]
    jobs += [("tilt", "hand", {"roll": t}) for t in (0, 30, 60)]
    jobs += [("upper", "yoke", {"fold": f, "turn": t}) for f, t in ((19, 0), (13, 90), (19, 180), (30, 45))]
    return jobs


def _with_hand(job):
    """The belt hand against the arm's other parts."""
    from .pictures import hand_parts
    link, q = job
    at = A.place(**{"fold": 180, **q})
    hand = [NS(name=p.name, shape=at["hand"] * p.shape) for p in hand_parts(126)]
    return f"hand and {link} at {q}", checks.cross_interferences(hand, [NS(name=p.name, shape=at[link] * p.shape) for p in A.LINKS[link]()], tolerance=0.3)


def fit():
    with pool() as p:
        own = list(p.map(_inside, A.LINKS))
        jobs = movement()
        rows = own + list(p.map(_between, jobs, chunksize=3))
        hand = [(k, {"bend": b, "roll": r}) for b, r in UP_TO for k in ("tilt", "yoke")]
        hand += [(k, {"bend": b, "roll": r}) for b in (0, 45, 90) for r in (0, 90, 180, 270) for k in ("tilt", "yoke")]
        hand += [("fore", {"bend": b, "roll": r, "turn": t}) for b, r, t in ((90, 0, 180), (45, 0, 180), (0, 0, 180), (0, 90, 180), (0, 90, 90), (-45, 0, 0), (-30, 90, 0), (0, 180, 0))]
        rows += p.map(_with_hand, hand, chunksize=4)
    bad = [r for r in rows if r[1]]
    assert not bad, bad
    return f"no two parts overlap, in {len(jobs) + len(hand)} places over every joint's range"


def printable():
    """{file: NS(shape as printed, size, n, supports, overhangs)}; fails if a part isn't one closed solid or doesn't fit the bed."""
    parts = {}
    for f in A.LINKS.values():
        for p in f():
            if p.kind == "print":
                parts.setdefault(p.file, getattr(A, p.file))
    assert set(parts) == set(PRINT), set(parts) ^ set(PRINT)
    out = {}
    for name, (up, n, supports) in PRINT.items():
        s = parts[name]()
        assert not checks.solid_problems(s), (name, checks.solid_problems(s))
        s = to_print(s, AXES[up])
        b = s.bounding_box().size
        assert max(b.X, b.Y) < 205 and b.Z < 140, (name, b)
        out[name] = NS(shape=s, size=(b.X, b.Y, b.Z), n=n, supports=supports, over=checks.overhangs(s))
    s = out["wrist_housing"]
    out["wrist_housing_mirrored"] = NS(shape=mirror(s.shape, Plane.XZ), size=s.size, n=1, supports="under the plug", over=s.over)
    s.n, s.supports = 1, "under the plug"
    return out


# --- for the simulation ------------------------------------------------------------------------------------------
def _box(x0, x1, y0, y1, z0, z1):
    return [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]


def _round(r, a, b, axis="z", at=(0, 0), n=16):
    """Corners of an n-sided bar that holds a round one."""
    r = r / math.cos(math.pi / n)
    ring = [(r * math.cos(2 * math.pi * k / n) + at[0], r * math.sin(2 * math.pi * k / n) + at[1]) for k in range(n)]
    put = {"z": lambda u, v, w: [u, v, w], "x": lambda u, v, w: [w, u, v], "y": lambda u, v, w: [u, w, v]}[axis]
    return [put(u, v, w) for u, v in ring for w in (a, b)]


def simple_shapes():
    """{link: {name: corner points in mm}}: convex pieces that hold each link's real shape. A test checks that nothing sticks out more than 3 mm."""
    w, t = A.BLOCK_W, A.TOP
    y0, y1 = A.SIDE - A.T_W / 2, A.SIDE + A.T_W / 2
    low, top = -A.DROP + A.YOKE_TOP, -A.DROP + A.YOKE_TOP + A.WH + A.S_HORN + A.S_BACK + 6.5
    side, x0 = A.Y_BACK + 4.0, -(A.S_L - A.S_AX) - 0.5
    bx0, m = -A.PLATE_OUT, A.WH + A.S_HORN + A.S_BACK + 6.5
    u = A.S_L - A.S_AX + 3.2
    flat = [(-23, -23), (0, y0), (A.WEB1, y0), (A.WEB1, y1), (A.WEB0 - 4, 12.7), (12, 23), (-23, 23)]
    fork = [(bx0, -A.BRACKET_W), (bx0 + 9, -A.BRACKET_W), (23, -9), (23, 9), (bx0 + 9, A.BRACKET_W), (bx0, A.BRACKET_W), (-9, -23), (9, -23), (9, 23), (-9, 23)]
    out = {
        "bracket": {"back": _box(bx0, bx0 + A.BACK_T, -A.BRACKET_W, A.BRACKET_W, -A.BRACKET_H, A.BRACKET_H)},
        "upper": {"block_shoulder": _box(-19, A.BLOCK_X1, -w, w, -t, t), "round_shoulder": _round(19, -t, t), "block_elbow": _box(A.UPPER - A.BLOCK_X1, A.UPPER + 19, -w, w, -t, t),
                  "round_elbow": _round(19, -t, t, at=(A.UPPER, 0)), "tube": _box(A.BLOCK_X1, A.UPPER - A.BLOCK_X1, -A.T_W / 2 - 2.5, A.T_W / 2 + 2.5, -A.T_H / 2, A.T_H / 2)},
        "fore": {"web": _box(A.WEB0 - 9, A.WEB1, y0, y1, -A.PLATE1, A.PLATE1), "tube": _box(A.WEB1, A.TUBE_F1, y0 - 2.5, y1 + 2.5, -A.T_H / 2, A.T_H / 2),
                 "housing": [[x, y, z] for z in (low + A.LID + A.DISH_H, top) for x, y in ((A.TUBE_F1, y0), (A.TUBE_F1, y1), (A.FORE - u, 16.8), (A.FORE + 13.5, 16.8), (A.FORE + 13.5, -16.8), (A.FORE - u, -16.8))],
                 "step": _box(A.TUBE_F1, A.TUBE_F1 + 14, y0, y1, -A.T_H / 2, low + A.LID + A.DISH_H), "dish": _round(37.5, low + 2.4, low + 14, at=(A.FORE, 0)), "round": _round(19.5, low + 14, low + 27, at=(A.FORE, 0))},
        "yoke": {"lid": _round(37.5, A.YOKE_TOP - 0.1, A.YOKE_TOP + 2.4)},
        "tilt": {"servo": _box(A.FACE - m, A.FACE - 13.8, -16.8, 16.8, -u, 13.6), "tube": _round(19.5, 5, A.FACE - 3, "x"), "dish": _round(37.5, A.FACE - 13.8, A.FACE - 2.9, "x")},
        "hand": {"lid": _round(37.5, A.FACE - 2.4, A.FACE, "x")},
    }
    for s, k in ((1, "up"), (-1, "down")):
        z = sorted((s * A.PLATE0, s * A.PLATE1))
        out["bracket"][f"fork_{k}"] = [[x, y, q] for x, y in fork for q in z]
        out["bracket"][f"ribs_{k}"] = [[x, y * e, s * q] for e in (-1, 1) for x, y, q in ((bx0, A.BRACKET_W, A.PLATE1), (bx0, A.BRACKET_W, A.BRACKET_H), (bx0 + 9, A.BRACKET_W, A.BRACKET_H), (-22, 20, A.PLATE1))]
        out["fore"][f"fork_{k}"] = [[x, y, q] for x, y in flat for q in z]
    # the yoke's arch: from above, in slices across
    ys = [-side, -47, -37.5, -26, -12, 12, 26, 37.5, 47, side]
    under = lambda y: math.sqrt(max(A.DISH_R + A.DISH_WALL, abs(y)) ** 2 - y * y + 28.0 ** 2) + 1.8  # noqa: E731
    for k, (a, b) in enumerate(zip(ys, ys[1:])):
        if abs(a + b) / 2 > 37.5:
            lo = (A.S_W / 2, A.S_W / 2)
        else:
            lo = (under(a), under(b))
        ztop = lambda y: A.YOKE_TOP - max(0.0, abs(y) - (side - 12)) * 7 / 12  # noqa: E731
        out["yoke"][f"arch_{k}"] = [[x, y, z] for x in (x0, 15) for y, z in ((a, lo[0]), (b, lo[1]), (a, ztop(a)), (b, ztop(b)))]
    for s, k in ((1, "left"), (-1, "right")):
        out["yoke"][f"servo_{k}"] = _box(x0, 15, *sorted((s * (A.Y_HORN + 1.6), s * side)), -A.S_W / 2 - 0.5, A.S_W / 2 + 0.3)
        out["yoke"][f"cover_{k}"] = _box(-33, 8, *sorted((s * side, s * (side + 3.2))), -9.3, 9.3)
    return out


def sticking_out(link, shapes):
    """How far the real parts of a link stand out of its simple shapes, at most, in mm. From the corners of the real parts' meshes.
    Left out: horns and hubs, which sit inside the neighbour's shapes."""
    from scipy.spatial import ConvexHull
    v = np.vstack([checks.print_mesh(p.shape, 0.3, 0.5)[0] for p in A.LINKS[link]() if p.kind != "horn" and not p.name.startswith(("hub", "disc", "turn hub"))] or [np.zeros((1, 3)) + [A.FACE - 1, 0, 0]])
    out = np.full(len(v), 1e9)
    for pts in shapes.values():
        e = ConvexHull(np.array(pts)).equations
        out = np.minimum(out, (v @ e[:, :3].T + e[:, 3]).max(1))
    k = out.argmax()
    return float(out[k]), v[k].round(1).tolist()


def write_sim(w):
    """sim/arm.json and meshes to look at: all a simulation needs, in metres and kilograms."""
    folder = A.HERE / "sim"
    folder.mkdir(exist_ok=True)
    m = lambda q: [round(float(v) / 1000, 5) for v in q]  # noqa: E731
    shapes = simple_shapes()
    out = {"note": "Made by build.py. Metres, kilograms. Each link has its own axes, as in arm.py: bracket (fixed to the carriage or post; x outwards, origin on the shoulder's axis), "
                   "upper (joint 2), fore (joint 3; the arm folds towards +y), yoke (joint 4), tilt (joint 5; bends about y), hand (joint 6; what the arm adds to the hand, rolls about x). "
                   "For the left arm mirror bracket, upper and fore in y. Yoke, tilt and hand are the same on both.",
           "upper": A.UPPER / 1000, "fore": A.FORE / 1000, "drop": A.DROP / 1000, "plate_out": A.PLATE_OUT / 1000, "face": A.FACE / 1000,
           "range_deg": {"swing": [-105, 105], "fold, between upper arm and forearm": [13, 191], "fold while the hand points along the folded forearm": [19, 191],
                         "turn": [-180, 180], "bend, down is plus": [-90, 90], "roll": [-160, 160]}, "bend_up_deg with the belt hand, by roll": {str(r): -b for b, r in UP_TO}, "links": {}}
    for link in A.LINKS:
        far, where = sticking_out(link, shapes[link])
        assert far < 3.0, (link, far, where)
        vs, ts, n = [], [], 0
        for p in A.LINKS[link]():
            v, t = checks.print_mesh(p.shape, 0.2, 0.5)
            vs.append(v)
            ts.append(np.asarray(t) + n)
            n += len(v)
        checks.write_stl(folder / f"{link}.stl", np.vstack(vs), np.vstack(ts))
        out["links"][link] = {"kg": round(w[link].kg, 4), "centre": [round(float(v), 5) for v in w[link].centre], "inertia": np.round(w[link].inertia, 8).tolist(),
                              "shapes": {k: [m(q) for q in v] for k, v in shapes[link].items()}}
    (folder / "arm.json").write_text(json.dumps(out) + "\n")


def whole(**q):
    at = A.place(**q)
    return [NS(name=p.name, kind=p.kind, link=k, shape=at[k] * p.shape) for k, f in A.LINKS.items() for p in f()]


def main():
    ap = argparse.ArgumentParser(description=A.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pictures", action="store_true")
    ap.add_argument("--quick", action="store_true", help="leave out the check over every joint's range")
    a = ap.parse_args()
    if not a.quick:
        print(fit())
    A.OUT.mkdir(exist_ok=True)
    grams = 0
    for name, p in printable().items():
        v, t = checks.print_mesh(p.shape, 0.02, 0.15)
        checks.write_stl(A.OUT / f"{name}.stl", v, t)
        g = printed(p.shape, name)[0]
        grams += g * p.n
        o = p.over
        print(f"{name:22} x{p.n}  {p.size[0]:4.0f} x {p.size[1]:3.0f} x {p.size[2]:3.0f} mm {g:4.0f} g   steep {o.steep_area:.0f} mm2, roofs {o.roof_area:.0f} mm2, bridges up to {o.bridge_span:.0f} mm   {p.supports}")
    print(f"plastic for two arms: {grams:.0f} g")
    w = weights()
    for link, q in w.items():
        print(f"{link:8} {q.kg:.3f} kg, middle at {np.round(q.centre * 1000, 0)}   " + ", ".join(f"{n} {g:.0f}" for n, g, _, _ in q.rows if g > 15))
    print(f"moving from the shoulder on: {sum(q.kg for k, q in w.items() if k != 'bracket'):.2f} kg")
    write_sim(w)
    export_step(Compound(children=[Compound(children=p.shape.solids(), label=f"{p.link} {p.name}") for p in whole(fold=100)]), str(A.HERE / "arm.step"))
    if a.pictures:
        from . import pictures
        pictures.main()


if __name__ == "__main__":
    main()
