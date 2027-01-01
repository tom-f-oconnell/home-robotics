"""How stiff and strong is the arms' touch sensor mount?   python -m robot.cad.arm_sensor_strength   (10 min)

Finite elements (small aluminium cubes, 0.8 mm) for one unit of robot/cad/arm_sensor.py: two angles and the load cell between them.
The mount is two such units, the lower one upside down. Screws count as glued spots the size of their washers, and nothing else
touches, so the real thing should be a little stiffer. The cell's inner shape isn't published: a 25 mm slot with 1.6 mm left above
and below is assumed. The shoulder's plastic isn't included, and neither are the overload stops.
"""
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

H = 0.79375                     # mm: 1/32 in
E, NU = 69000.0, 0.33
S = 25                          # cubes from the carriage to the arm's face
APART = 119.3                   # mm between the two cells' middles
MIDDLE = 9.0                    # cubes: the cell's middle above the carriage's shelf
REACH = 0.77                    # m, shoulder to hand
CARRIAGE = [(-15.7, z) for z in (-37.8, 37.8)]          # screws, (y, z) in cubes


def unit_cubes():
    """(n, 3) lowest corners of the cubes. x outwards, y up, z front to back; y = 0 on top of the carriage's shelf."""
    def box(x, y, z):
        return np.stack(np.meshgrid(*(np.arange(*r) for r in (x, y, z)), indexing="ij"), -1).reshape(-1, 3)
    cell = box((4, 20), (1, 17), (-50, 50))
    hollow = (cell[:, 1] >= 3) & (cell[:, 1] < 15) & (abs(cell[:, 2] + 0.5) < 16)
    parts = {"carriage angle": np.vstack([box((0, 4), (-24, 0), (-63, 63)), box((4, 24), (-4, 0), (-63, 63))]),
             "cell": cell[~hollow],
             "washers": np.vstack([box((4, 20), (0, 1), (-48, -24)), box((4, 20), (17, 18), (24, 48))]),
             "arm angle": np.vstack([box((S - 4, S), (18, 42), (-63, 63)), box((S - 24, S - 4), (18, 22), (-63, 63))])}
    return np.vstack(list(parts.values())), np.repeat(list(parts), [len(p) for p in parts.values()])


def cube_matrices():
    D = np.zeros((6, 6))
    D[:3, :3] = NU
    D[range(3), range(3)] = 1 - NU
    D[range(3, 6), range(3, 6)] = (1 - 2 * NU) / 2
    D *= E / (1 + NU) / (1 - 2 * NU)
    corner = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])

    def B(p):
        sgn = 2 * corner - 1
        f = (1 + sgn * p) / 2
        g = np.stack([sgn[:, a] / 2 * np.prod(np.delete(f, a, 1), 1) for a in range(3)], 1) * 2 / H
        b = np.zeros((6, 24))
        for n in range(8):
            x, y, z = g[n]
            b[:, 3 * n:3 * n + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
        return b
    q = 1 / np.sqrt(3)
    K = sum(B(np.array([a, b, c]) * q).T @ D @ B(np.array([a, b, c]) * q) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)) * (H / 2) ** 3
    return corner, K, D @ B(np.zeros(3))


def solve_unit(arm_z):
    """Moves the arm's screws by each of 6 unit motions about the cell's middle. Returns forces (6, 6), and stresses per cube."""
    cubes, names = unit_cubes()
    corner, K, DB = cube_matrices()
    keys, inv = np.unique((cubes[:, None] + corner).reshape(-1, 3), axis=0, return_inverse=True)
    el = inv.reshape(-1, 8)
    dof = (3 * el[:, :, None] + np.arange(3)).reshape(-1, 24)
    n = 3 * len(keys)
    A = sp.coo_matrix((np.tile(K.ravel(), len(el)), (np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel())), (n, n)).tocsr()

    def spot(x, at, r=5.0):
        return (keys[:, 0] == x) & np.any([np.hypot(keys[:, 1] - y, keys[:, 2] - z) * H <= r for y, z in at], 0)
    held = spot(0, CARRIAGE)
    arm = spot(S, [(32.8, s * arm_z / H) for s in (-1, 1)])
    p = (keys - [0, MIDDLE, 0]) * H
    motions = np.zeros((n, 6))
    for a in range(3):
        motions[a::3, a] = 1
        axis = np.eye(3)[a]
        motions[:, 3 + a] = np.cross(axis, p).ravel()
    fixed = np.repeat(held | arm, 3)
    free = ~fixed
    U = motions * np.repeat(arm, 3)[:, None]
    Aff, rhs = A[free][:, free], -(A[free][:, fixed] @ U[fixed])
    jac = sp.diags(1 / Aff.diagonal())
    for a in range(6):
        x, info = sla.cg(Aff, rhs[:, a], rtol=1e-5, maxiter=20000, M=jac)
        assert info == 0
        U[free, a] = x
    grip = np.repeat(arm, 3)
    F = motions[grip].T @ (A @ U)[grip]
    # cubes at the glued spots carry made-up peaks: leave out those within 2 cubes of them
    mid = cubes + 0.5
    away = np.ones(len(cubes), bool)
    for x, at in ((0, CARRIAGE), (S, [(32.8, s * arm_z / H) for s in (-1, 1)])):
        for y, z in at:
            away &= ~((abs(mid[:, 0] - x) < 4.5) & (np.hypot(mid[:, 1] - y, mid[:, 2] - z) * H < 6.6))
    stress = np.einsum("ij,ejk->eik", DB, U[dof])
    return (F + F.T) / 2, stress, names, away


def mises(s):
    a, b, c, d, e, f = np.moveaxis(s, 1, 0)
    return np.sqrt(0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) + 3 * (d ** 2 + e ** 2 + f ** 2))


def assembled(F):
    """Stiffness of both units together, about the middle of the carriage's face."""
    flip = np.diag([1, -1, 1, -1, 1, -1])       # mirrored top to bottom: forces like a vector, turns like an axial one
    total, to = np.zeros((6, 6)), []
    for y, k in ((APART / 2, F), (-APART / 2, flip @ F @ flip)):
        T = np.eye(6)                            # motion at this unit from the motion at the middle
        r = np.array([0, y, 0])
        T[:3, 3:] = -np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        total += T.T @ k @ T
        to.append(T if y > 0 else flip @ T)
    return total, to


def main():
    out, saved = {}, {}
    for arm, arm_z in (("right", 14.0), ("left", 30.0)):
        F, stress, names, away = solve_unit(arm_z)
        K, to = assembled(F)
        part = stress[(names == "cell") & away]  # the cell's worst cubes for many mixed motions, enough to find its peak for any load
        rng, scale = np.random.default_rng(0), np.linalg.cholesky(np.linalg.inv(F))
        worst = np.unique([np.argmax(mises(part @ (scale @ rng.normal(size=6)))) for _ in range(150)])
        saved[arm] = {"stiffness": F.round(1).tolist(), "cell_stress": part[worst].round(2).tolist()}
        print(f"{arm} arm")
        for way, r in (("reaching sideways", np.array([REACH * 1000, 0, 0])), ("reaching forwards", np.array([0, 0, REACH * 1000]))):
            push = np.array([0, -1.5 * 9.81, 0])
            u = np.linalg.solve(K, np.r_[push, np.cross(r, push)])
            sag = -(u[:3] + np.cross(u[3:], r))[1]
            turn = np.cross(r / REACH / 1000, [0, -1, 0])
            jolt = np.linalg.solve(K, np.r_[[0, -90, 0], 34000 * turn])
            worst = {}
            for T in to:
                v = mises(stress @ (T @ jolt))
                for n in np.unique(names):
                    worst[n] = max(worst.get(n, 0), np.percentile(v[(names == n) & away], 99.9))
            print(f"  {way}: 1.5 kg sags the hand {sag:.2f} mm more; in a jolt (34 N m, 90 N), MPa:",
                  ", ".join(f"{n} {v:.0f}" for n, v in worst.items() if n != "washers"))
            out[arm, way] = sag, worst
        lift = np.linalg.solve(K, [0, -196.2, 0, 0, 0, 0])
        print(f"  20 kg straight down lowers the arm {-lift[1]:.2f} mm")
    (Path(__file__).parent / "arm_sensor" / "stiffness.json").write_text(json.dumps(saved))  # for arm_sensor_stops.py
    return out


if __name__ == "__main__":
    main()
