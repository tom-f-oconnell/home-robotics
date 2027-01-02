"""Forces, stress, sag, play and motor loads of our own arm.   python -m robot.cad.arm.strength     (about 2 minutes; needs sim/arm.json from build.py)

Finite elements (small cubes) for the printed parts, formulas for tubes, bearings, screws and motors. Everything is calculated, nothing is measured.
"""
from __future__ import annotations

import json
import math
from types import SimpleNamespace as NS

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from build123d import Pos, Rot
from scipy import ndimage

from ..belt_hand.build import voxels
from ..belt_hand.strength import E as E_BELT
from ..belt_hand.strength import _cube
from . import arm as A
from .build import DENSER, INFILL, WALLS, pool

G = 9.81
E_WALL = 4000.0                 # MPa, printed PETG-CF's solid walls along the layers; makers give 4,000 to 5,000
# sparse insides count with infill ** 1.6, the usual rule for gyroid-like infill
STRONG, ACROSS = 30.0, 15.0     # MPa that a part may see once, along the layers and across; makers give 45 to 60 along
E_ALU, G_ALU, Y_ALU = 69000.0, 26000.0, 240.0       # 6061-T6
RATED, STALL = 0.98, 2.94       # N m, STS3215 at 12 V: 10 and 30 kg cm
PLAY = 0.5                      # degrees, one servo's play by its data sheet
BEAR_C0, BALL, BALLS = 840.0, 2.38, 21              # N, static rating (NTN 6705); ball size and number estimated from the rings
PAYLOAD = 1.5
TCP = np.array([190.0, 0.0, -72.0])                 # from the wrist's middle, hand level: sizes.toml
HAND_KG, HAND_AT = 0.483, 94.0
LIFT = 150.0                    # N, the most a lift pushes with: sizes.toml
SWAY = 200.0                    # N, a guess for a crash at the hand, as in ../arm_post.py


def links():
    return json.loads((A.HERE / "sim" / "arm.json").read_text())["links"]


def gravity(payload=PAYLOAD):
    """Weight (N) and turning force about a level axis (N m) that every place carries, arm straight out and hand level."""
    q = links()
    at = {"upper": 0.0, "fore": A.UPPER, "yoke": A.UPPER + A.FORE, "tilt": A.UPPER + A.FORE, "hand": A.UPPER + A.FORE}
    mass = [(q[k]["kg"], at[k] + q[k]["centre"][0] * 1000) for k in at]
    wrist = A.UPPER + A.FORE
    mass += [(HAND_KG, wrist + HAND_AT), (payload, wrist + TCP[0])]
    out = {}
    for name, x, skip in (("shoulder", 0.0, 0), ("elbow", A.UPPER, 1), ("turn", wrist, 2), ("bend", wrist, 3)):
        some = mass[skip:]
        out[name] = (G * sum(m for m, _ in some), G * sum(m * (c - x) for m, c in some) / 1000)
    roll = G * (payload * abs(TCP[2]) + HAND_KG * 64.0) / 1000          # the hand's middle sits 64 mm beside the roll axis
    out["roll"] = (G * (payload + HAND_KG), roll)
    return out


# --- finite elements ---------------------------------------------------------------------------------------------
def solve(shape, size, held, loads, file="", up=2):
    """Like belt_hand's, with soft insides. loads: [(mask function, force in N, moment in N mm about the loaded nodes' middle)].
    Returns (places, movement, cube middles, (von Mises stress, pull along axis `up`, which is the printer's)).
    """
    walls, infill = DENSER.get(file, (WALLS, INFILL))
    grid, lo = voxels(shape, size)
    lab, n = ndimage.label(grid)
    if n > 1:
        grid = lab == 1 + np.argmax(ndimage.sum(grid, lab, range(1, n + 1)))
    deep = ndimage.distance_transform_edt(np.pad(grid, 1), sampling=size)[1:-1, 1:-1, 1:-1]
    soft = np.where(deep[grid] <= walls + size / 2, E_WALL, E_WALL * infill ** 1.6) / E_BELT
    cubes = np.stack(np.nonzero(grid), 1)
    corner, K, DB = _cube(size)
    keys, inv = np.unique((cubes[:, None] + corner).reshape(-1, 3), axis=0, return_inverse=True)
    el = inv.reshape(-1, 8)
    dof = (3 * el[:, :, None] + np.arange(3)).reshape(-1, 24)
    m = 3 * len(keys)
    data = (soft[:, None] * K.ravel()).ravel()
    M = sp.coo_matrix((data, (np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel())), (m, m)).tocsr()
    p = keys * size + lo
    f = np.zeros((len(p), 3))
    for where, force, moment in loads:
        mask = where(p)
        assert mask.sum() > 3, "a load that touches nothing"
        q = p[mask] - p[mask].mean(0)
        J = (q ** 2).sum() * np.eye(3) - q.T @ q
        f[mask] += np.asarray(force, float) / mask.sum() + np.cross(np.linalg.solve(J, np.asarray(moment, float)), q)
    fixed = held(p)
    assert fixed.sum() > 8
    free = np.repeat(~fixed, 3)
    u = np.zeros(m)
    u[free] = sla.splu(M[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}).solve(f.ravel()[free])
    s = (u[dof] @ DB.T) * soft[:, None]
    d = s[:, :3] - s[:, :3].mean(1, keepdims=True)
    vm = np.sqrt(1.5 * (d ** 2).sum(1) + 3 * (s[:, 3:] ** 2).sum(1))
    return p, u.reshape(-1, 3), (cubes + 0.5) * size + lo, (vm, s[:, up])


def carried(p, u, mask, point):
    """How a far point moves that is carried rigidly by the nodes in mask."""
    q, w = p[mask] - p[mask].mean(0), u[mask]
    X = np.zeros((len(q) * 3, 3))
    for k in range(3):
        X[:, k] = np.cross(np.eye(3)[k], q).ravel()
    t = np.linalg.lstsq(X, (w - w.mean(0)).ravel(), rcond=None)[0]
    return w.mean(0) + np.cross(t, point - p[mask].mean(0))


SEATS = A.SEAT + A.B_T / 2                          # the big joints' bearings above and below the middle


def _pair(V, M):
    """Forces on the upper and lower seat of a joint for a weight V (N) and a turning force M (N m) that wants to drop the +x side."""
    F = M * 1000 / (2 * SEATS)
    return (F, 0, -V / 2), (-F, 0, -V / 2)


def _seat(s, r0, r1, x=0.0):
    return lambda p: (abs(p[:, 2] - s * SEATS) < A.B_T / 2 + 0.8) & (np.hypot(p[:, 0] - x, p[:, 1]) > r0) & (np.hypot(p[:, 0] - x, p[:, 1]) < r1)


def bracket_case(V, M, size=2.2):
    shape = A.bracket() + A.both(A.hub())
    bolts = [(y, s * 78.5) for y in (-30, 30) for s in (-1, 1)]
    # the bolts hold it, and below it leans on the sensor mount's angle, a strip 19 mm high
    held = lambda p: (p[:, 0] < -A.PLATE_OUT + 1) & (np.any([np.hypot(p[:, 1] - y, p[:, 2] - z) < 7 for y, z in bolts], 0) | (abs(p[:, 2] + 76.5) < 9.5))  # noqa: E731
    up, down = _pair(V, M)
    p, u, mid, vm = solve(shape, size, held, [(_seat(1, 8, 14), up, (0, 0, 0)), (_seat(-1, 8, 14), down, (0, 0, 0))], file="bracket", up=1)
    return carried(p, u, _seat(1, 8, 14)(p) | _seat(-1, 8, 14)(p), np.array([A.UPPER + A.FORE + TCP[0], 0, -A.DROP + TCP[2]])), _peak(vm)


def _peak(stress):
    """(von Mises, pull across the layers), leaving out the highest 1 in 1,000 cubes: the corners of cubes are sharper than the part's."""
    return tuple(float(np.percentile(q, 99.9)) for q in stress)


def _block():
    return A.both(A.block_half()) + Rot(0, 0, 0) * A.box(44, 49, -10, 10, -6, 6)


def block_case(V, M, size=2.0):
    """One block held in its tube, loaded at both bearings. Weight and turning force act as on the elbow's end."""
    held = lambda p: (p[:, 0] > A.BLOCK_X1 + 4) & (abs(p[:, 1]) > A.T_W / 2 - A.T_T - 1.5)  # noqa: E731
    up, down = _pair(V, M)
    # drawn with the joint at the origin and the tube towards +x; on the elbow's end the far side is -x
    up, down = (-up[0], 0, up[2]), (-down[0], 0, down[2])
    p, u, mid, vm = solve(_block(), size, held, [(_seat(1, 14.5, 18), up, (0, 0, 0)), (_seat(-1, 14.5, 18), down, (0, 0, 0))], file="block_half")
    return carried(p, u, _seat(1, 14.5, 18)(p) | _seat(-1, 14.5, 18)(p), np.array([-(A.FORE + TCP[0]), 0, -A.DROP + TCP[2]])), _peak(vm)


def fork_case(V, M, size=2.0):
    """The elbow's fork held at its hubs, loaded at the plug by what hangs beyond it."""
    shape = A.elbow_fork() + A.both(A.hub())
    held = lambda p: _seat(1, 8, 14)(p) | _seat(-1, 8, 14)(p)  # noqa: E731
    plug = lambda p: p[:, 0] > A.WEB1 + 6  # noqa: E731
    x = A.WEB1 + 6 + (A.PLUG - 6) / 2
    p, u, mid, vm = solve(shape, size, held, [(plug, (0, 0, -V), (-V * A.SIDE * -1, (M * 1000 - V * x), 0))], file="elbow_fork", up=1)
    return carried(p, u, plug(p), np.array([A.FORE + TCP[0], 0, -A.DROP + TCP[2]])), _peak(vm)


def housing_case(V, M, sideways=False, size=1.8):
    """The forearm's end held at its plug, loaded in the bearings' tube."""
    held = lambda p: (p[:, 0] < A.TUBE_F1 - 4) & (abs(p[:, 1] - A.SIDE) > A.T_W / 2 - A.T_T - 1.5)  # noqa: E731
    low = -A.DROP + A.YOKE_TOP
    tube = lambda p: (np.hypot(p[:, 0] - A.FORE, p[:, 1]) < 18.5) & (p[:, 2] < low + 20.0) & (np.hypot(p[:, 0] - A.FORE, p[:, 1]) > 14)  # noqa: E731
    m = (M * 1000, 0, 0) if sideways else (0, M * 1000, 0)
    p, u, mid, vm = solve(A.wrist_housing(), size, held, [(tube, (0, 0, -V), m)], file="wrist_housing")
    far = np.array([A.FORE, -TCP[0], -A.DROP + TCP[2]]) if sideways else np.array([A.FORE + TCP[0], 0, -A.DROP + TCP[2]])
    return carried(p, u, tube(p), far), _peak(vm)


def yoke_case(V, M, size=1.8):
    """Yoke and its hub, held in the bearings, loaded where the bending servos are screwed on."""
    shape = A.yoke() + A.TURN * A.turn_hub()
    held = lambda p: p[:, 2] > A.YOKE_TOP + A.LID + 0.5  # noqa: E731
    held2 = lambda p: held(p) & (np.hypot(p[:, 0], p[:, 1]) < 14)  # noqa: E731
    sides = [lambda p, s=s: (s * p[:, 1] > A.Y_BACK) & (p[:, 2] < 13.5) for s in (-1, 1)]
    p, u, mid, vm = solve(shape, size, held2, [(w, (0, 0, -V / 2), (0, M * 500 + V / 2 * -14, 0)) for w in sides])
    return carried(p, u, sides[0](p) | sides[1](p), TCP), _peak(vm)


def tilt_case(V, M, size=1.5):
    """The bent body, held by the horns, loaded in the roll bearings."""
    held = lambda p: (abs(p[:, 1]) > A.Y_HORN - 1.2) & (np.hypot(p[:, 0], p[:, 2]) < 9.5)  # noqa: E731
    tube = lambda p: (p[:, 0] > 11) & (np.hypot(p[:, 1], p[:, 2]) < 18.5)  # noqa: E731
    p, u, mid, vm = solve(A.tilt_body(), size, held, [(tube, (0, 0, -V), (0, M * 1000 - V * 19, 0))], up=0)
    return carried(p, u, tube(p), TCP), _peak(vm)


def crash_cases():
    """The lift lowers the wrist onto something solid with all its force; and the weight is doubled."""
    V, M = LIFT, LIFT * (A.UPPER + A.FORE) / 1000
    e = LIFT * A.FORE / 1000
    return {"bracket": ("bracket_case", V, M), "block at the shoulder": ("block_case", V, M), "block at the elbow": ("block_case", V, e), "elbow fork": ("fork_case", V, e),
            "wrist housing": ("housing_case", V, 2 * gravity()["turn"][1]), "yoke": ("yoke_case", 2 * gravity()["bend"][0], 2 * STALL), "tilt body": ("tilt_case", 2 * gravity()["bend"][0], 2 * STALL)}


def _run(job):
    f, *a = job
    return globals()[f](*a)


# --- by formula ------------------------------------------------------------------------------------------------------
def tube_section():
    b, h, t = A.T_W, A.T_H, A.T_T
    I = (b * h ** 3 - (b - 2 * t) * (h - 2 * t) ** 3) / 12
    Iz = (h * b ** 3 - (h - 2 * t) * (b - 2 * t) ** 3) / 12
    Am = (b - t) * (h - t)
    return NS(I=I, Iz=Iz, J=4 * Am ** 2 * t / (2 * (b + h - 2 * t)), W=I / (h / 2), Wz=Iz / (b / 2))


def tube_sag(where, payload=PAYLOAD):
    """How far the fingertips sink because one tube bends, mm."""
    g, s = gravity(payload), tube_section()
    V, M = g[where]
    L = (A.UPPER - 2 * A.BLOCK_X1) if where == "shoulder" else A.TUBE_F1 - A.WEB1
    x0 = A.BLOCK_X1 if where == "shoulder" else A.WEB1
    far = (A.UPPER if where == "shoulder" else 0) + A.FORE + TCP[0]
    x = np.linspace(x0, x0 + L, 50)
    m = M * 1000 - V * x                            # N mm; a little too much, as the tube's own weight is taken at its end
    return float(np.trapezoid(m / (E_ALU * s.I) * (far - x), x))


def bearing_sag(M, span, lever):
    """Sinking at the fingertips from a pair of bearings. Balls pressed into their grooves, all play taken up."""
    F = M * 1000 / span
    return F, 2 * 4.36e-4 * ((5 * F / BALLS) ** 2 / BALL) ** (1 / 3) / span * lever


def sag(payload=PAYLOAD):
    """[(what, mm at the fingertips)], arm straight out, hand level, one direction: down."""
    g = gravity(payload)
    jobs = {"shoulder's bracket": ("bracket_case", *g["shoulder"]), "elbow's block": ("block_case", *g["elbow"]), "elbow's fork": ("fork_case", *g["elbow"]),
            "wrist's housing": ("housing_case", *g["turn"]), "yoke": ("yoke_case", *g["bend"]), "what the yoke bends": ("tilt_case", *g["bend"])}
    shoulder_block = ("block_case", *g["shoulder"])
    with pool() as p:
        got = dict(zip([*jobs, "shoulder's block"], p.map(_run, [*jobs.values(), shoulder_block])))
    rows = []
    for name, (move, stress) in got.items():
        rows.append([name, abs(float(move[2])), stress])
    # the shoulder's block turns the whole arm: scale its turn from the elbow's lever to the shoulder's
    for r in rows:
        if r[0] == "shoulder's block":
            r[1] *= (A.UPPER + A.FORE + TCP[0]) / (A.FORE + TCP[0])
    s = tube_section()
    rows.append(["upper arm's tube", tube_sag("shoulder", payload), (g["shoulder"][1] * 1000 - g["shoulder"][0] * A.BLOCK_X1) / s.W])
    rows.append(["forearm's tube", tube_sag("elbow", payload), (g["elbow"][1] * 1000 - g["elbow"][0] * 70) / s.W])
    full, half = A.UPPER + A.FORE + TCP[0], A.FORE + TCP[0]
    rows.append(["shoulder's bearings", bearing_sag(g["shoulder"][1], 2 * SEATS, full)[1], None])
    rows.append(["elbow's bearings", bearing_sag(g["elbow"][1], 2 * SEATS, half)[1], None])
    rows.append(["wrist's bearings, turn and roll", bearing_sag(g["turn"][1], A.B_T + 8, TCP[0])[1] + bearing_sag(g["bend"][1], A.B_T + 8, TCP[0])[1], None])
    return rows


def play():
    """Movement at the fingertips from the servos' play, mm each way: (joint, one servo alone, as designed, why)."""
    full, half = A.UPPER + A.FORE + TCP[0], A.FORE + TCP[0]
    lever = {"shoulder": full, "elbow": half, "wrist turn": math.hypot(TCP[0], 0), "wrist bend": math.hypot(TCP[0], TCP[2]), "roll": abs(TCP[2])}
    why = {"shoulder": "two servos pushing against each other", "elbow": "the same", "wrist turn": "one servo", "wrist bend": "the hand's weight, and two servos", "roll": "one servo; the hand's weight helps unless it hangs straight"}
    out = []
    for k, v in lever.items():
        one = math.radians(PLAY) * v
        paired = why[k].startswith(("two", "the"))
        out.append((k, one, math.radians(0.05) * v if paired else one, why[k]))
    return out


def motors():
    """[(what, N m on each servo, share of its rating, share of its stall)]."""
    rows = []
    for name, m in (("empty", 0.0), ("0.79 kg (1.7 lb), a pet's water", 0.79), ("1.5 kg (3.3 lb)", 1.5)):
        g = gravity(m)
        rows += [(f"bend, {name}", g["bend"][1] / 2, 2), (f"roll, {name}, fingertips level with the axis", g["roll"][1], 1)]
    # recorded in simulated chores with the earlier arm: requirements.md
    rows += [("shoulder, worst minute of loading", 2.9 / 2, 2), ("elbow, worst minute of mopping", 3.3 / 2, 2), ("wrist turn, worst minute of loading", 1.6, 1)]
    return [(n, t, t / RATED, t / STALL) for n, t, _ in rows]


def screws():
    """[(what, load, value, limit, unit)]."""
    g = gravity()
    F = 2 * g["shoulder"][1] * 1000 / (2 * 78.5) / 2            # twice the load, two bolts share the pull
    horn = 2 * STALL / 2 * 1000 / (4 * 7.0)
    tube = 2 * (g["shoulder"][1] * 1000 - g["shoulder"][0] * A.BLOCK_X1) / 2
    r = [(x, z) for x in (-12, 12) for z in (-14, 14)]
    per = tube * math.hypot(12, 14) / sum(x * x + z * z for x, z in r) * 2 / 2
    return [("M5 bolts of the shoulder, pull", "twice 1.5 kg (3.3 lb), stretched", F, 5000, "N, a class 8.8 bolt holds 9,000"),
            ("M3 in a servo's horn, across", "servo stalled", horn, 1200, "N, aluminium threads 2.4 mm deep"),
            ("Tube's wall at an M3", "twice 1.5 kg (3.3 lb)", per / 2 / (3.0 * A.T_T), 1.5 * Y_ALU, "MPa"),
            ("M3 in the yoke, pull", "servos stalled", 2 * STALL * 1000 / (2 * 9.9) / 2, 1200, "N")]


def main():
    g = gravity()
    print("arm straight out, hand level, 1.5 kg (3.3 lb):  " + "; ".join(f"{k} {v:.1f} N, {m:.2f} N m" for k, (v, m) in g.items()))
    for who, span in (("shoulder", 2 * SEATS), ("elbow", 2 * SEATS), ("turn", A.B_T + 8), ("bend", A.B_T + 8)):
        F = bearing_sag(g[who][1], span, 1)[0]
        print(f"   bearings of {who:9} {F:4.0f} N each, {100 * F / BEAR_C0:.0f}% of their static rating")
    V, M = LIFT, LIFT * (A.UPPER + A.FORE) / 1000
    print(f"   lift pushing the wrist onto something with {LIFT:.0f} N: {M * 1000 / (2 * SEATS):.0f} N on the shoulder's bearings, {100 * M * 1000 / (2 * SEATS) / BEAR_C0:.0f}%")
    rows = sag()
    print("sag at the fingertips:")
    for n, mm, stress in sorted(rows, key=lambda r: -r[1]):
        print(f"   {n:34} {mm:5.2f} mm" + (f"   {stress[0] if isinstance(stress, tuple) else stress:5.1f} MPa" if stress else ""))
    print(f"   {'in all':34} {sum(r[1] for r in rows):5.2f} mm, sensor mount and post not counted")
    print("once, without breaking:")
    jobs = crash_cases()
    with pool() as p:
        for (n, _), (_, s) in zip(jobs.items(), p.map(_run, jobs.values())):
            print(f"   {n:24} {s[0]:5.1f} MPa, {STRONG / s[0]:4.1f}x   pulled across the layers {s[1]:5.1f} MPa, {ACROSS / s[1]:4.1f}x")
    s = tube_section()
    print(f"   {'upper tube':24} {V * (A.UPPER + A.FORE - A.BLOCK_X1) / s.W:5.1f} MPa   {Y_ALU / (V * (A.UPPER + A.FORE - A.BLOCK_X1) / s.W):4.1f}x")
    print("play, each way:")
    for n, one, got, why in play():
        print(f"   {n:12} {one:4.1f} mm with one servo, {got:4.1f} as designed   {why}")
    print(f"   typical sum (root of squares): {math.sqrt(sum(r[1] ** 2 for r in play())):.1f} mm with single servos, {math.sqrt(sum(r[2] ** 2 for r in play())):.1f} as designed")
    print("motors, each servo:")
    for n, t, a, b in motors():
        print(f"   {n:52} {t:4.2f} N m   {100 * a:3.0f}% of its rating, {100 * b:3.0f}% of stall")
    for n, load, v, lim, unit in screws():
        print(f"{n:34} {load:34} {v:6.0f} of {lim} {unit}")


if __name__ == "__main__":
    main()
