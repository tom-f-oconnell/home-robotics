"""Do the hard stops protect the load cells in a crash?   python -m robot.cad.arm_sensor_stops   (1 s)

The arm is a rigid body on the two cells (stiffness from arm_sensor_strength.py, which has to run first) and four stop bolts. A bolt
does nothing until the arm has moved by its gap: up or down between two nuts, or level inside its hole. From then on it is a spring, worked
out by hand from the bolt's and the angle's bending (estimates). Static: loads are the safety plan's, which already count the jolt.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from . import arm_sensor as a
from .arm_sensor_strength import APART, mises

BOLT = 5.0
HEIGHT = (a.ARM + a.T / 2 - a.SHELF - 4) / 1000      # m, from the nut on the carriage's angle to the middle of the arm's
STRESS_D = BOLT * 0.895                              # mm, over the thread
SECTION = np.pi * STRESS_D ** 3 / 32
RATED = 196.0                                        # N a cell, 20 kg
FREE = {"down": ([0, -100, 0], 0, 0), "up": ([0, 80, 0], 0, 0), "tilt": ([0, 0, 0], 20, 0), "level push": (50, 0, 0), "twist": ([0, 0, 0], 0, 7)}
HOLD = {"down": ([0, -1000, 0], 0, 0), "up": ([0, 400, 0], 0, 0), "tilt": ([0, 0, 0], 40, 0), "level push": (200, 0, 0), "twist": ([0, 0, 0], 0, 15)}
POST_TILT = 80.0


def load(case):
    """Loads (N, N mm about the carriage's middle) in every level direction: case is (force or level force, tilt N m, twist N m)."""
    f, tilt, twist = case
    out = []
    for ang in np.radians(range(0, 360, 15)):
        d = np.array([np.cos(ang), 0, np.sin(ang)])
        out.append(np.r_[f * d if np.isscalar(f) else f, 1000 * tilt * d + [0, 1000 * twist, 0]].astype(float))
        if not tilt and not np.isscalar(f):
            break
    return out


def springs(hole):
    """(stiffness up and down, level), N/mm, for one bolt with its two angles."""
    inertia = np.pi * STRESS_D ** 4 / 64
    level = 3 * 205000 * inertia / (HEIGHT * 1000) ** 3 / 2          # halved: the angle under it gives too
    shelf = 3 * 69000 * (20 * a.T ** 3 / 12) / (a.CX - a.T) ** 3     # 20 mm of the angle helps
    return shelf / 2, level


def settle(side, w, gap, hole, broken=False):
    """Motion under load w, and what each cell (F, M about its middle) and each bolt (up and down, level) then carries."""
    data = json.loads((a.OUT / "stiffness.json").read_text())[side]
    k1 = np.array(data["stiffness"])
    flip = np.diag([1, -1, 1, -1, 1, -1.0])
    units = []
    for s in (1, -1):
        T = np.eye(6)
        y = s * APART / 2
        T[:3, 3:] = -np.array([[0, 0, y], [0, 0, 0], [-y, 0, 0]])
        units.append(T if s > 0 else flip @ T)
    live = units[:1] if broken else units
    K = sum(T.T @ k1 @ T for T in live)
    at = np.array([[a.CX, s * (a.ARM + a.T / 2), z] for s in (1, -1) for z in (-a.STOP_Z, a.STOP_Z)])
    kv, kl = springs(hole)
    slack = (hole - BOLT) / 2

    def bolts(u):
        d = u[:3] + np.cross(u[3:], at)
        lev = np.hypot(d[:, 0], d[:, 2])
        return np.maximum(abs(d[:, 1]) - gap, 0), np.maximum(lev - slack, 0)
    size = np.array([1, 1, 1, .01, .01, .01])

    def energy(v):
        u = v * size
        up, lev = bolts(u)
        return u @ K @ u / 2 - w @ u + (kv * up @ up + kl * lev @ lev) / 2
    best = minimize(energy, np.linalg.solve(K, w) / size, method="BFGS", options={"gtol": 1e-4, "maxiter": 2000})
    u = best.x * size
    up, lev = bolts(u)
    stress = max(mises(np.array(data["cell_stress"]) @ (T @ u)).max() for T in live)
    vert = max(abs((k1 @ T @ u)[1]) for T in live)
    return {"cell MPa": stress, "cell share of rating": vert / RATED, "bolt N up": kv * up.max(), "bolt N level": kl * lev.max(),
            "bolt MPa": kl * lev.max() * HEIGHT * 1000 / SECTION + kv * up.max() / (np.pi * STRESS_D ** 2 / 4),
            "angle MPa": kv * up.max() * (a.CX - a.T) / (20 * a.T ** 2 / 6), "touches": bool(up.max() > 0 or lev.max() > 0)}


def worst(side, case, gap=a.STOP_GAP, hole=a.STOP_HOLE, broken=False):
    got = [settle(side, w, gap, hole, broken) for w in load(case)]
    return {k: max(g[k] for g in got) for k in got[0]}


def main():
    for side in ("right", "left"):
        print(f"{side} arm")
        for what, cases in (("free", FREE), ("hold", HOLD | ({"tilt on the post": ([0, 0, 0], POST_TILT, 0)} if side == "left" else {}))):
            for n, c in cases.items():
                print(f"  {what} {n:17}", ", ".join(f"{k} {v:.2f}" if "share" in k else f"{k} {v:.0f}" if not isinstance(v, bool) else f"{k} {v}"
                                                 for k, v in worst(side, c).items()))
        print("  one cell broken, 20 N m:", {k: round(float(v), 2) for k, v in worst(side, ([0, 0, 0], 20, 0), broken=True).items()})


if __name__ == "__main__":
    main()
