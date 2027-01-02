"""Checks and files of the belt hand: see hand.py."""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace as NS

import numpy as np
from build123d import Compound, export_step
from cad_build import checks
from cad_build.geom import to_print
from scipy import ndimage

from . import hand as h

PETG_CF, SILICONE, STEEL = 1.29e-3, 1.15e-3, 7.85e-3       # g/mm3
WALLS, INFILL = 1.8, 0.20                                   # printed: 3 lines of 0.6 mm all round, 20% inside
BOUGHT = {"servo": 55.0, "rail": 0.22 * h.RAIL_L, "carriage": 10.0, "bearing": 1.8, "belt": 10.0, "tag": 1.0, "camera": 15.0}     # g, makers' figures; belt, tags and camera estimated
# print: (which way is up, how many, name)
PRINT = {"spine": ("x", 1), "shell_plain": ("x", 1), "shell_wrist": ("-x", 1), "wrist_arm": ("z", 1), "camera_mount": (None, 1), "drive_pulley": ("z", 1),
         "flange_ring": ("z", 1), "idler": ("z", 1), "idler_slide": ("-y", 1), "palm_strip": ("z", 1), "side_cover +x": ("-x", 2), "finger": ("-x", 2), "clamp_bar": ("x", 2)}
AXES = {"x": (1, 0, 0), "-x": (-1, 0, 0), "y": (0, 1, 0), "-y": (0, -1, 0), "z": (0, 0, 1), "-z": (0, 0, -1)}


def voxels(shape, size):
    """(grid of booleans, lowest corner) of a solid."""
    import trimesh
    v, t = checks.print_mesh(shape, 0.05, 0.3)
    m = trimesh.Trimesh(v, t, process=True)
    lo = m.bounds[0] + 1e-4
    n = np.ceil((m.bounds[1] - lo) / size).astype(int)
    grid = np.zeros(n, bool)
    xs, ys = (np.arange(n[0]) + 0.5) * size + lo[0] + 1.3e-4, (np.arange(n[1]) + 0.5) * size + lo[1] + 0.7e-4
    zs = (np.arange(n[2]) + 0.5) * size + lo[2]
    tri = m.triangles
    parity = np.zeros((n[0], n[1], n[2] + 1), np.int32)
    for a, b, c in tri:                             # every column of voxels is a vertical ray; flip everything above each crossing
        d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-12:
            continue
        i0, i1 = np.searchsorted(xs, [min(a[0], b[0], c[0]), max(a[0], b[0], c[0])])
        j0, j1 = np.searchsorted(ys, [min(a[1], b[1], c[1]), max(a[1], b[1], c[1])])
        if i0 == i1 or j0 == j1:
            continue
        X, Y = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing="ij")
        u = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / d
        w = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / d
        ok = (u >= 0) & (w >= 0) & (u + w <= 1)
        k = np.searchsorted(zs, a[2] + u * (b[2] - a[2]) + w * (c[2] - a[2]))
        ii, jj = np.nonzero(ok)
        np.add.at(parity, (ii + i0, jj + j0, k[ii, jj]), 1)
    grid = np.cumsum(parity, 2)[:, :, :-1] % 2 == 1
    return grid, lo


def printed(shape, size=0.6):
    """(grams, centre) of a printed part: solid walls, sparse inside."""
    g, lo = voxels(shape, size)
    deep = ndimage.distance_transform_edt(np.pad(g, 1), sampling=size)[1:-1, 1:-1, 1:-1]
    w = np.where(g, np.where(deep <= WALLS, 1.0, INFILL), 0.0)
    at = np.stack(np.nonzero(g), 1)
    mass = w[g]
    scale = shape.volume / (g.sum() * size ** 3)
    return mass.sum() * size ** 3 * PETG_CF * scale, (at * mass[:, None]).sum(0) / mass.sum() * size + lo + size / 2


def weigh(p):
    if p.kind in ("print", "finger"):
        return printed(p.shape)
    c = np.array([*p.shape.center()])
    if p.kind != "screw":
        for k, v in BOUGHT.items():
            if p.name.startswith(k):
                return v, c
    return p.shape.volume * (SILICONE if p.kind == "pad" else STEEL), c


def weights():
    """{"body": (grams, centre), "finger": (grams, centre with the pad's face at y = 0)} and a list per part."""
    F, G = h.fixed_parts(), h.finger_parts()
    rows, out, groups = [], {}, {}
    for name, group in (("body", F), ("finger", G)):
        w = [weigh(p) for p in group]
        if name == "body":
            w += [(BOUGHT["tag"], np.array(c)) for c, _ in tag_places()]
            t = math.radians(h.CAMERA[2])
            w.append((BOUGHT["camera"], np.array([h.CAMERA[0] + h.CAMERA[3] * math.sin(t) * 0.7, 0, h.CAMERA[1] - h.CAMERA[3] * math.cos(t) * 0.7])))
            group = group + [NS(name=f"tag {k}", kind="bought") for k in range(5)] + [NS(name="camera", kind="bought")]
        m = sum(q for q, _ in w)
        out[name] = (m, sum(q * c for q, c in w) / m)
        groups[name] = (group, w)
        rows += [(name, p.name, p.kind, q) for p, (q, _) in zip(group, w)]
    return out, rows, groups


def _inertia(group, masses, centre):
    """(3, 3) kg m2 about `centre`, each part taken as the box round it."""
    out = np.zeros((3, 3))
    for p, (m, c) in zip(group, masses):
        b = p.shape.bounding_box().size if hasattr(p, "shape") else NS(X=1, Y=1, Z=1)
        sq = np.array([b.X, b.Y, b.Z]) ** 2 / 12
        r = np.asarray(c) - centre
        out += m * (np.diag(sq.sum() - sq) + (r @ r) * np.eye(3) - np.outer(r, r))
    return out * 1e-9


def _corners(x, y, z):
    return [[a, b, c] for a in x for b in y for c in z]


def simple_shapes():
    """Convex shapes for the simulation, as corner points (mm). The covers close the sides, so what moves inside them is left out."""
    e, t = h.END + h.WALL, math.radians(h.CAMERA[2])
    lx, lz, back = h.CAMERA[0], h.CAMERA[1], h.CAMERA[3]
    plate = [[lx + back * math.sin(t) + u * math.cos(t) - n * math.sin(t), y, lz - back * math.cos(t) + u * math.sin(t) + n * math.cos(t)]
             for u in (-20, 21) for y in (-20.5, 20.5) for n in (-8, 4)]                     # with a camera board on it
    ring = [[h.ROLL_X + 16 * math.cos(a), 16 * math.sin(a), z] for a in np.linspace(-math.pi / 2, math.pi / 2, 9) for z in (h.WRIST_Z, h.WRIST_Z + h.NECK)]
    x, top = h.SHELL + 4.5, h.WRIST_Z + h.NECK
    body = {"box": _corners((-h.SHELL, h.SHELL), (-e, e), (h.Z0, h.Z1)), "covers": _corners((-h.SHELL - 1.9, h.SHELL + 1.9), (-e, e), (h.Z1, h.PALM - 0.4)),
            "flange": _corners((h.SHELL, x), (-25.5, 29.4), (h.Z0, h.Z1)), "neck": ring + _corners((h.RISER[0],), (-16, 16), (h.WRIST_Z, top)),
            "riser": _corners(h.RISER[:2], (-16, 16), (h.WRIST_Z, h.RISER[2])),
            "beam": [[a, y, z] for y in (-16, 16) for a, z in ((x, h.Z0), (h.RISER[1], h.Z0), (h.RISER[1], h.RISER[2]), (x, h.Z1))],
            "camera": plate, "camera_legs": _corners((31, 45), (-19.2, 19.2), (50, 88))}
    (z0, t0), (z1, t1), (z2, t2) = h.BLADE
    p = h.PAD_T
    zc = 137.5                                      # below this the blade is cut away on one side, for the other finger's fillet when the hand is shut
    tc = t0 + (zc - z0) * (t1 - t0) / (z1 - z0)
    root = [[x, y, z] for x in (-h.FACE + 0.6, h.OUTER) for y, z in ((p, z0), (p + t0, z0), (p, zc), (p + tc, zc))]
    blade = [[x, y, z] for x in (h.BLADE_X0, h.OUTER) for y, z in ((p, zc), (p + tc, zc), (p + t1, z1))]
    for z, over in ((z2 - 5, 0), (z2, 5)):          # the tip's cut corners
        half = p + t2 + (z2 - z) * (t1 - t2) / (z2 - z1) if z < z2 else p + 1.4
        blade += [[x, y, z] for x in (h.BLADE_X0 + over, h.OUTER - over) for y in (p, half)]
    fillet = [[x, y, z] for x in (h.FACE, h.OUTER) for y, z in ((-13, 123), (p, 123), (p, 136))]
    return body, {"blade": blade, "root": root, "fillet": fillet}


def write_sim(w, groups):
    """sim/hand.json and the meshes to look at: everything a simulation needs, in metres and kilograms. sim.py puts it on a robot."""
    folder = h.HERE / "sim"
    folder.mkdir(exist_ok=True)
    F, G = h.fixed_parts(), h.finger_parts()
    for name, group in (("body", [p for p in F if p.name.startswith(("shell", "wrist", "camera", "side", "palm"))]), ("finger", [p for p in G if p.kind in ("finger", "print")]), ("pad", [p for p in G if p.kind == "pad"])):
        vs, ts, n = [], [], 0
        for p in group:
            v, t = checks.print_mesh(p.shape, 0.15, 0.5)
            vs.append(v)
            ts.append(np.asarray(t) + n)
            n += len(v)
        checks.write_stl(folder / f"{name}.stl", np.vstack(vs), np.vstack(ts))
    m = lambda q: [round(float(v) / 1000, 5) for v in q]  # noqa: E731
    body, finger = simple_shapes()
    out = {"note": "Made by build.py. Metres, kilograms. Axes as in hand.py: origin where the wrist's axes meet, z out through the fingers, y the way they open, "
                   "x towards the roll axis. Finger: with its pad's face at y = 0; the other one is turned half round about z.",
           "tcp": [0, 0, h.TCP_Z / 1000], "roll_axis_x": h.ROLL_X / 1000, "wrist_face_z": h.WRIST_Z / 1000, "travel": h.OPEN / 2000, "tip_past_tcp": (h.TIP_Z - h.TCP_Z) / 1000,
           "wrist_bolts": {"screw": "M3", "count": 4, "circle": h.HORN_PCD / 1000, "turned_deg": 45},
           "pad": {"middle": m((0, h.PAD_T / 2, h.TIP_Z - h.PAD_L / 2)), "half": m((h.PAD_W / 2, h.PAD_T / 2, h.PAD_L / 2))},
           "camera": {"lens": m((h.CAMERA[0], 0, h.CAMERA[1])), "lean_deg": h.CAMERA[2]},
           "tags": [{"middle": m(c), "faces": n} for c, n in tag_places()], "bodies": {}}
    for name, shapes in (("body", body), ("finger", finger)):
        g, c = w[name]
        out["bodies"][name] = {"kg": round(float(g) / 1000, 4), "centre": m(c), "inertia": np.round(_inertia(*groups[name], c), 8).tolist(), "shapes": {k: [m(q) for q in v] for k, v in shapes.items()}}
    (folder / "hand.json").write_text(json.dumps(out, indent=1) + "\n")


def tag_places():
    """(middle of the marker, which way it faces) for the five markers, glued flat on the body."""
    e, s, z = h.END + h.WALL + h.TAG_T, h.SHELL + h.TAG_T, h.TAG_Z
    return [((-s, h.TAG_Y, z), [-1, 0, 0]), ((-s, -46.0, z), [-1, 0, 0]), ((s, h.TAG_Y, z), [1, 0, 0]), ((0, e, z), [0, 1, 0]), ((0, -e, z), [0, -1, 0])]


def _one(job):
    """Fit of the fixed parts, or of everything at one opening."""
    F = h.fixed_parts()
    if job is None:
        return [("fixed", checks.interferences(F, tolerance=0.3)), ("finger", checks.interferences(h.finger_parts(), tolerance=0.3))]
    G = h.finger_parts()
    a, b = h.placed(G, job), h.placed(G, job, True)
    return [(f"{job} mm", checks.cross_interferences(F, a, tolerance=0.3) + checks.cross_interferences(F, b, tolerance=0.3)
             + checks.cross_interferences(a, b, tolerance=0.3))]


def fit(openings=(0, 1, 15, 30, 45, 63, 80, 96, 110, 125, 126)):
    with ProcessPoolExecutor(4) as pool:
        rows = [r for part in pool.map(_one, [None, *openings]) for r in part]
    bad = [r for r in rows if r[1]]
    assert not bad, bad
    return f"no two parts overlap, at {len(openings)} openings from 0 to {openings[-1]} mm"


def printable():
    """{name: NS(shape as printed, size, overhang area)}; fails if a part isn't one closed solid or doesn't fit the bed."""
    parts = {p.name: p.shape for p in h.fixed_parts() + h.finger_parts() if p.kind in ("print", "finger")}
    out = {}
    for name, (up, n) in PRINT.items():
        s = parts[name]
        assert not checks.solid_problems(s), (name, checks.solid_problems(s))
        if name == "camera_mount":                  # lies on the camera's plate
            t = math.radians(h.CAMERA[2])
            s = to_print(s, (math.sin(t), 0, -math.cos(t)))
        else:
            s = to_print(s, AXES[up])
        b = s.bounding_box().size
        assert max(b.X, b.Y) < 205 and b.Z < 200, (name, b)
        out[name.split()[0]] = NS(shape=s, size=(b.X, b.Y, b.Z), n=n, over=checks.overhangs(s))
    return out


def main():
    ap = argparse.ArgumentParser(description=h.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pictures", action="store_true")
    a = ap.parse_args()
    print(fit())
    h.OUT.mkdir(exist_ok=True)
    for name, p in printable().items():
        rep = checks.mesh_report(p.shape)
        v, t = checks.print_mesh(p.shape, 0.02, 0.15)
        checks.write_stl(h.OUT / f"{name}.stl", v, t)
        print(f"{name:14} x{p.n}  {p.size[0]:5.0f} x {p.size[1]:4.0f} x {p.size[2]:4.0f} mm   {p.over}")
    w, rows, groups = weights()
    for _, name, kind, g in rows:
        if kind != "screw":
            print(f"   {name:16} {g:6.1f} g")
    whole = w["body"][0] + 2 * w["finger"][0]
    print(f"screws {sum(r[3] * (2 if r[0] == 'finger' else 1) for r in rows if r[2] == 'screw'):.0f} g;  body {w['body'][0]:.0f} g, each finger {w['finger'][0]:.0f} g, "
          f"whole hand {whole:.0f} g")
    at = (w["body"][0] * w["body"][1] + w["finger"][0] * 2 * np.array([0, 0, w["finger"][1][2]])) / whole
    print(f"its middle is {at[2]:.0f} mm from the wrist, {h.ROLL_X - at[0]:.0f} mm beside the roll axis")
    everything = h.fixed_parts() + h.placed(h.finger_parts(), 60) + h.placed(h.finger_parts(), 60, True)
    export_step(Compound(children=[Compound(children=p.shape.solids(), label=p.name) for p in everything]), str(h.HERE / "belt_hand.step"))
    write_sim(w, groups)
    if a.pictures:
        from . import pictures
        pictures.main()


if __name__ == "__main__":
    main()
