"""How stiff the mast and base are: sag at the hand, sway, and stress, by beams (beams.py). Nothing is measured.

    python -m robot.cad.mast.stiffness
"""

from __future__ import annotations

import numpy as np

from . import sizes as S
from .beams import Frame, Section, square_tube

G = 9.81
P3060 = Section(5.83e-4, 5.43e-8, 19.7e-8, 0.9e-8, kg_m=1.49)  # Iz: strong way, here with the beam's y up. J is a guess
P3030 = Section(3.15e-4, 2.75e-8, 2.75e-8, 0.4e-8, kg_m=0.85)
P2020 = Section(1.6e-4, 0.7e-8, 0.7e-8, 0.1e-8, kg_m=0.45)
STEEL_RAIL = 1.45  # kg per m, each
ARM = {"left": (3.2, 0.45), "right": (2.3, 0.0)}  # kg that rides on the carriage, and the post's height (m)
REACH, PAYLOAD = 0.70, 1.5  # from the carriage's face, m; kg in the hand
JOINT = 2.0e4  # N m/rad, a bolted corner of T-slot bars with plates: a guess
TYRE, CASTER = 3.0e5, 6.0e5  # N/m up and down, guesses for solid rubber


def slide45():
    """A bought belt slide of 45 x 45 mm: like a 45 mm profile, sizes guessed from common ones."""
    return Section(8.0e-4, 1.4e-7, 1.4e-7, 1.5e-8, kg_m=2.9)


def robot(kind="mast", struts=True, lift=1.0, way=(0, 1), floor="tyres", payload=PAYLOAD, tube=None, bars=P3030, front=P3060):
    """Frame of the whole robot, both arms stretched towards `way` (x, y), lifts at `lift` (0 to 1). Returns (frame, hands)."""
    f, m = Frame(), 1e-3
    z = (S.RAIL_Z0 + S.RAIL_Z1) / 2 * m
    xs = sorted({0.0, *S.CROSS_X, -306.0, S.STRUT_FOOT[0]})
    side = {}
    for s in (1, -1):
        side[s] = {x: f.node(x * m, s * S.RAIL_Y * m, z) for x in xs}
        f.line([side[s][x] for x in xs], bars, up=(0, 1, 0))
    mids = []
    for x in S.CROSS_X:
        a, c, b = f.node(x * m, S.RAIL_Y * m, z), f.node(x * m, 0, z), f.node(x * m, -S.RAIL_Y * m, z)
        f.line([a, c, b], front if x == S.CROSS_X[0] else bars, up=(1, 0, 0))
        f.spring(side[1][x], a, [1e9] * 3 + [JOINT] * 3)
        f.spring(side[-1][x], b, [1e9] * 3 + [JOINT] * 3)
        mids.append(c)
    # wheels, and the rear axle's middle bearing
    k = (TYRE, CASTER) if floor == "tyres" else (1e9, 1e9)
    for s in (1, -1):
        w = f.node(0, s * S.WHEEL_Y * m, S.WHEEL_R * m)
        hub = f.node(0, s * S.RAIL_Y * m, S.WHEEL_R * m)
        f.rigid(hub, side[s][0.0])
        f.beam(hub, w, Section(2e-4, 3.2e-9, 3.2e-9, 6.4e-9, 205e9, 80e9), up=(1, 0, 0))  # 16 mm steel axle
        f.spring(w, None, [1e6, 3e5, k[0], 0, 0, 0])
        f.mass[w] = (S.WHEEL_KG, 0)
    piv = f.node(S.AXIS_X * m, 0, 0.21)
    f.rigid(piv, mids[2])
    f.rigid(mids[1], mids[2])  # the bearing plate
    f.spring(piv, None, [0, 2e5, 2 * k[1], 0, 0, 0])
    f.mass[piv] = (6.5, 0)
    for s in (1, -1):  # battery and electronics on the side rails
        f.mass[side[s][-306.0]] = (10.5, 0.02)
    ztop, zlow = S.TUBE_Z1 * m, S.CARRIAGE_Z0 * m
    zc = zlow + lift * S.TRAVEL * m
    zs = sorted({round(v, 4) for v in [z, S.STRUT_TOP[2] * m, zc, ztop, *np.arange(0.35, ztop, 0.25)]})
    hands = {}
    if kind == "mast":
        t = tube or square_tube(S.TUBE * m, S.WALL * m)
        t = Section(t.A, t.Iy, t.Iz, t.J, t.E, t.G, t.kg_m + 2 * STEEL_RAIL + 0.35)
        col = {v: f.node(0.0, 0, v) for v in zs}
        f.line([col[v] for v in zs], t, up=(1, 0, 0))
        f.rigid(mids[0], f.node(S.CROSS_X[0] * m + 0.02, 0, z))
        f.spring(len(f.p) - 1, None, [0] * 6)
        # 1/4 in plate between tube and beam: stiff in its plane, soft out of it
        plate = f.node(0.0, 0, z)
        f.rigid(len(f.p) - 2, plate)
        f.spring(plate, col[round(z, 4)], [1e8, 1e8, 1e8, 3e5, 1.5e4, 1e5])
        cols = {"left": col, "right": col}
        f.mass[col[round(ztop, 4)]] = (1.0, 0.002)
        f.mass[mids[0]] = (3.6, 0.01)
    else:
        cols = {}
        for name, s in (("left", 1), ("right", -1)):
            c = {v: f.node(0, s * 0.045, v) for v in zs}
            f.line([c[v] for v in zs], slide45(), up=(1, 0, 0))
            q = f.node(0, s * 0.045, z)
            f.rigid(mids[0], q)
            f.spring(q, c[round(z, 4)], [1e8, 1e8, 1e8, 1.5e4, 1.5e4, 1e4])
            f.mass[c[zs[1]]] = (1.8, 0.01)
            cols[name] = c
        for v in (S.STRUT_TOP[2] * m, ztop):  # ties between the two
            f.beam(cols["left"][round(v, 4)], cols["right"][round(v, 4)], Section(6e-4, 2e-7, 5e-9, 1e-8), up=(0, 0, 1))
    if struts:
        for s, name in ((1, "left"), (-1, "right")):
            f.beam(cols[name][round(S.STRUT_TOP[2] * m, 4)], side[s][S.STRUT_FOOT[0]], P2020, pins=True)
    way = np.array(way, float) / np.linalg.norm(way)
    for name, s in (("left", 1), ("right", -1)):
        kg, post = ARM[name]
        c = cols[name][round(zc, 4)]
        face = f.node(0, s * S.CARRIAGE_FACE * m, zc)
        f.rigid(c, face)
        sh = face
        if post:
            sh = f.node(0, s * S.CARRIAGE_FACE * m, zc + post)
            f.rigid(face, sh)
        h = f.node(way[0] * REACH, s * S.CARRIAGE_FACE * m + way[1] * REACH, zc + post)
        f.rigid(sh, h)  # the arm itself is the arms' task: taken as stiff here
        f.mass[sh] = (kg * 0.6, 0.01)
        f.mass[h] = (kg * 0.15 + payload, 0.001)
        mid = f.node(way[0] * REACH * 0.4, s * S.CARRIAGE_FACE * m + way[1] * REACH * 0.4, zc + post)
        f.rigid(sh, mid)
        f.mass[mid] = (kg * 0.25, 0.005)
        hands[name] = h
    return f, hands


def report(**kw):
    out = {}
    for label, way in (("forwards", (1, 0)), ("sideways", (0, 1))):
        f, h = robot(way=way, **kw)
        f0, h0 = robot(way=way, **{**kw, "payload": 0.0})
        u, _ = f.solve({}, (0, 0, -G))
        u0, _ = f0.solve({}, (0, 0, -G))
        out[f"load sag {label}"] = max(np.linalg.norm(u[h[s]][:3] - u0[h0[s]][:3]) for s in h) * 1e3
        out[f"sway {label}"] = f.modes(3)[0]
    f, h = robot(way=(1, 0), **kw)
    u, _ = f.solve({}, (-2.2, 0, 0))
    out["braking 2.2 m/s2"] = max(abs(u[h[s]][0]) for s in h) * 1e3
    u, _ = f.solve({h["left"]: [0, 20, 0, 0, 0, 0]})
    out["20 N sideways at a hand"] = np.linalg.norm(u[h["left"]][:3]) * 1e3
    return out


def main():
    rows = [("mast, struts", {}), ("mast, struts, all 3060", dict(bars=P3060)), ("mast, struts, all 3030", dict(front=P3030)), ("mast, no struts", dict(struts=False)), ("two bought 45 mm slides, tied, struts", dict(kind="slides")),
            ("the same, no struts", dict(kind="slides", struts=False))]
    for floor in ("hard", "tyres"):
        for name, kw in rows:
            r = report(floor=floor, **kw)
            print(f"{floor:5} {name:38}", "  ".join(f"{k}: " + (", ".join(f"{x:.1f}" for x in v) + " Hz" if np.ndim(v) else f"{v:.1f} mm") for k, v in r.items()))


if __name__ == "__main__":
    main()
