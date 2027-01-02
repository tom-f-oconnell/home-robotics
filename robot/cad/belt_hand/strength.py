"""Forces, stress and bending of the belt hand.   python -m robot.cad.belt_hand.strength     (about a minute)

By hand for the belt, motor and guides, and with finite elements (small cubes) for the printed finger, spine and wrist arm.
Everything is calculated. Printed plastic varies, so the strength used is the weak direction's, well below the maker's figure.
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from . import hand as h
from .build import voxels

G = 9.81
E, NU = 3500.0, 0.35            # MPa, printed PETG-CF with 20% infill and three walls: an estimate, makers give 4,000 to 5,000 for solid
STRONG = 30.0                   # MPa along the layers that a part may see once; makers give 45 to 60. Across the layers about half
STEADY, BRIEF = 20.0, 40.0      # N a finger
RATED, STALL = 10 * G / 100, 30 * G / 100       # N m, STS3215 at 12 V
BELT_MAX = 285.0 * 9 / 25.4 * 0.9               # N, Gates' working tension for a 1 in wide HTD 3M belt, 10% less for a narrow one
BELT_STIFF = 30000 * 4.448 * 9 / 25.4           # N per unit of stretch
CAR_LOAD, CAR_MR, CAR_MP = 1240.0, 4.70, 2.84   # N and N m, static, HIWIN's MGN7C
PAYLOAD = 1.5                   # kg


def belt_and_guides(force=BRIEF, pretension=45.0, friction=0.08):
    """Rows of (what, value, limit, unit)."""
    r = h.R_PITCH / 1000
    torque = 2 * force * r / (1 - friction)
    pad = h.TIP_Z - h.PAD_L / 2
    couple = force * (pad - h.BELT_Z) / 1000            # N m on a finger, held by its two carriages
    each = couple / (2 * h.BASE / 1000)
    side = PAYLOAD * G * 2 / 2                          # N sideways on each finger: twice the payload's weight, shared
    roll = side * (pad - h.RAIL_Z) / 1000 / 2           # N m a carriage
    yaw = side * abs(h.CAR_MID) / 1000 / (2 * h.BASE / 1000)
    run = 2 * h.AXIS_Y + 20
    return [("motor torque", torque, RATED, "N m"), ("belt's tight side", pretension + force, BELT_MAX, "N"),
            ("load on a carriage", each + side / 2 + yaw, CAR_LOAD, "N"), ("twist on a carriage, load held sideways", roll, CAR_MR, "N m"),
            ("belt stretch at the finger", force * run / BELT_STIFF, 1.0, "mm"),
            ("belt teeth in a clamp, each", (pretension + force) / 5, BELT_MAX / 6, "N")]


def _cube(size):
    D = np.zeros((6, 6))
    D[:3, :3] = NU
    D[range(3), range(3)] = 1 - NU
    D[range(3, 6), range(3, 6)] = (1 - 2 * NU) / 2
    D *= E / (1 + NU) / (1 - 2 * NU)
    corner = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])

    def B(p):
        sgn = 2 * corner - 1
        f = (1 + sgn * p) / 2
        g = np.stack([sgn[:, a] / 2 * np.prod(np.delete(f, a, 1), 1) for a in range(3)], 1) * 2 / size
        b = np.zeros((6, 24))
        for n, (x, y, z) in enumerate(g):
            b[:, 3 * n:3 * n + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
        return b
    q = 1 / np.sqrt(3)
    # incompatible modes would be better in bending; instead the shear terms are taken at the middle only, which avoids locking
    K = np.zeros((24, 24))
    B0 = B(np.zeros(3))
    for a in (-1, 1):
        for b in (-1, 1):
            for c in (-1, 1):
                Bq = B(np.array([a, b, c]) * q)
                Bq[3:] = B0[3:] + 0.05 * (Bq[3:] - B0[3:])
                K += Bq.T @ D @ Bq * (size / 2) ** 3
    return corner, K, D @ B0


def solve(shape, size, held, loads):
    """held(points) -> mask of nodes that don't move. loads: [(mask function, force vector in N)], spread over the nodes.
    Returns (node places, movement in mm, cube middles, von Mises stress)."""
    grid, lo = voxels(shape, size)
    from scipy import ndimage
    lab, n = ndimage.label(grid)
    if n > 1:
        grid = lab == 1 + np.argmax(ndimage.sum(grid, lab, range(1, n + 1)))
    cubes = np.stack(np.nonzero(grid), 1)
    corner, K, DB = _cube(size)
    keys, inv = np.unique((cubes[:, None] + corner).reshape(-1, 3), axis=0, return_inverse=True)
    el = inv.reshape(-1, 8)
    dof = (3 * el[:, :, None] + np.arange(3)).reshape(-1, 24)
    m = 3 * len(keys)
    A = sp.coo_matrix((np.tile(K.ravel(), len(el)), (np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel())), (m, m)).tocsr()
    p = keys * size + lo
    f = np.zeros((len(p), 3))
    for where, force in loads:
        mask = where(p)
        assert mask.sum() > 3, "a load that touches nothing"
        f[mask] += np.asarray(force) / mask.sum()
    fixed = held(p)
    assert fixed.sum() > 8
    free = np.repeat(~fixed, 3)
    Aff = A[free][:, free].tocsc()
    u = np.zeros(m)
    u[free] = sla.splu(Aff, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}).solve(f.ravel()[free])
    s = u[dof] @ DB.T
    d = s[:, :3] - s[:, :3].mean(1, keepdims=True)
    vm = np.sqrt(1.5 * (d ** 2).sum(1) + 3 * (s[:, 3:] ** 2).sum(1))
    return p, u.reshape(-1, 3), (cubes + 0.5) * size + lo, vm


def _near(p, points, r, axes):
    return np.any([np.hypot(*(p[:, a] - q for a, q in zip(axes, pt))) < r for pt in points], 0)


def finger_case(size=1.1):
    """40 N on the pad's middle pushing the finger open; the carriages hold it against turning, the belt holds it along y."""
    f = h.finger()
    spots = [(h.CAR_MID + c, h.RAIL_Z) for c in (-h.BASE, h.BASE)]
    held = lambda p: (p[:, 0] < h.FACE + 0.6) & _near(p, spots, 7.5, (1, 2))  # noqa: E731
    pad = lambda p: (abs(p[:, 2] - (h.TIP_Z - h.PAD_L / 2)) < 8) & (p[:, 1] < h.PAD_T + 0.6)  # noqa: E731
    out = {}
    for name, v in (("grip, 40 N (9 lbf)", (0, BRIEF, 0)), ("load held sideways, 15 N (3.3 lbf)", (-PAYLOAD * G, 0, 0))):
        p, u, mid, vm = solve(f, size, held, [(pad, v)])
        tip = p[:, 2] > h.TIP_Z - 3
        keep = mid[:, 2] > 104
        out[f"finger, {name}"] = (float(np.percentile(vm[keep], 99.9)), float(abs(u[tip] @ (np.array(v) / np.linalg.norm(v))).mean()))
    return out


def arm_case(size=1.5):
    """Twice the payload at the fingertips, sideways and along the opening, held at the wrist's horn."""
    a = h.wrist_arm()
    horn = lambda p: (p[:, 2] < h.WRIST_Z + 1.3) & (np.hypot(p[:, 0] - h.ROLL_X, p[:, 1]) < 10)  # noqa: E731
    F = 2 * PAYLOAD * G
    lever = h.TCP_Z - 65.0
    out = {}
    for name, axis in (("sideways", 0), ("along the opening", 1)):
        loads = []
        for y, z in h.BOLTS:
            v = np.zeros(3)
            v[axis] = F / 4
            if axis == 0:                       # the moment about y: pulls the upper bolts out and pushes the lower ones in
                v[0] += math.copysign(F * lever / (2 * 24.0), z - 65)
            else:                               # the moment about x: the bolts go round
                rr = sum((q - 2) ** 2 + (w - 65) ** 2 for q, w in h.BOLTS)
                v += np.array([0, (z - 65), -(y - 2)]) * F * lever / rr
            loads.append((lambda p, y=y, z=z: (p[:, 0] < h.SHELL + 5) & (np.hypot(p[:, 1] - y, p[:, 2] - z) < 4.2), v))
        p, u, mid, vm = solve(a, size, horn, loads)
        far = p[:, 0] < h.SHELL + 1.3
        # the hand turns with the flange: movement at the fingertips
        c = p[far].mean(0)
        q, w = p[far] - c, u[far]
        t = np.linalg.lstsq(np.vstack([np.concatenate([np.cross(np.eye(3)[k], q).ravel() for k in range(3)]).reshape(3, -1)]).T, (w - w.mean(0)).ravel(), rcond=None)[0]
        tip = w.mean(0) + np.cross(t, [0, 0, h.TCP_Z] - c)
        out[f"wrist arm, 3 kg (6.6 lb) at the tips, {name}"] = (float(np.percentile(vm[(mid[:, 0] > h.SHELL + 6) & (mid[:, 2] > h.WRIST_Z + 3)], 99.9)), float(abs(tip[axis])))
    return out


def spine_case(size=1.4):
    """Twice the payload sideways at the tips, through the rails, held where the shells clamp it. The end walls' help isn't counted."""
    s = h.spine()
    held = lambda p: p[:, 2] < h.Z1 - 0.6  # noqa: E731
    F, lever = 2 * PAYLOAD * G, h.TCP_Z - h.RAIL_Z
    # the rails pass the moment on as a couple over their screws' pull: taken as opposite pushes on the strip's top and bottom edge
    c = F * lever / 17.0
    hi = lambda p: (p[:, 2] > h.RAIL_Z + 6) & (abs(p[:, 1]) < 60)  # noqa: E731
    low = lambda p: (abs(p[:, 2] - (h.RAIL_Z - 8.5)) < 1.5) & (abs(p[:, 1]) < 60)  # noqa: E731
    p, u, mid, vm = solve(s, size, held, [(hi, (c + F / 2, 0, 0)), (low, (-c + F / 2, 0, 0))])
    a, b = u[hi(p)][:, 0].mean(), u[low(p)][:, 0].mean()
    return {"spine, 3 kg (6.6 lb) at the tips, sideways": (float(np.percentile(vm, 99.9)), float(a + (a - b) / 17.0 * (h.TCP_Z - h.RAIL_Z)))}


def _run(k):
    return (finger_case, arm_case, spine_case)[k]()


def main():
    for force in (STEADY, BRIEF):
        print(f"{force:.0f} N a finger")
        for n, v, lim, u in belt_and_guides(force):
            print(f"   {n:42} {v:7.2f} of {lim:7.2f} {u}  ({100 * v / lim:.0f}%)")
    with ProcessPoolExecutor(3) as pool:
        for part in pool.map(_run, range(3)):
            for n, (s, d) in part.items():
                print(f"{n:60} {s:5.1f} MPa of {STRONG:.0f} ({STRONG / s:.1f}x)   moves {d:.2f} mm at the tips")


if __name__ == "__main__":
    main()
