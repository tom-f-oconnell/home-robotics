"""Where do the battery and the weight plates balance tall_onepost best? Static, from estimated masses.

    python -m robot.cad.balance            # the chosen layout, and others to compare, 20 s
    python -m robot.cad.balance --search   # also tries battery and plate places, 1 min

Two numbers per direction, both as the slope (degrees) it could stand on:
  lean   a front wheel lifts. With the pivoting rear axle the body then rocks up to 4 degrees, onto the axle's stop.
  tip    it falls over. Hard braking is the same as a slope: 10 degrees is 1.7 m/s2.
Poses: both arms stretched as far as they go in one direction, lifts at the top, 1.5 kg in each hand (the
published limit); and driving, arms folded and lifts low. The casters are turned the worst way.
"""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aharobot"))
import variants  # noqa: E402

from . import base_layout as layout  # noqa: E402
from .rear_axle import old_frame as axle  # noqa: E402

G = 9.81
PAYLOAD = 1.5
FRONT_Y = 0.217
REAR = {"stock": (-0.4725, 0.2125), "axle": (axle.AXIS_X / 1000, axle.CASTER_Y / 1000)}  # where the casters swivel
TRAIL, PIVOT_Z, STOP = 0.035, 0.211, np.radians(4)
DIRECTIONS = {"forwards": 0, "left": 90, "right": -90, "backwards": 180}
PLATE_KG, BATTERY_KG = 2.268, 9.6  # a 5 lb plate; the battery's published weight

# What the simulated robot doesn't weigh (kg, centre in the base frame, m; y for a battery on the left, mirrored
# for one on the right). Everything but the battery is an estimate.
FIXED = {
    "longer lifts and braces": (4.0, (-0.015, 0, 1.0)),   # as in sim/base_rolling
    "skirts and roof": (4.0, (-0.28, 0, 0.20)),
    "computer": (1.5, (-0.19, -0.165, 0.215)),
    "electronics and wiring": (2.5, (-0.35, -0.06, 0.21)),
    "battery mount": (2.5, (-0.25, 0, 0.09)),  # four hangers, 1.6 kg of steel, and plywood
}
AXLE_KG, AXLE_AT = 4.0, (-0.56, 0, 0.17)  # beam, plates, shaft, bearings


@lru_cache
def poses():
    """{pose: (mass, centre of mass)} of the simulated robot with its load."""
    m = variants.make_spec("tall_onepost", cover=False).compile()
    d = mujoco.MjData(m)
    out = {}
    top = m.joint("joint_r1").range[1]
    for name, deg in {"driving": None, **DIRECTIONS}.items():
        variants.set_home(m, d, "tall_onepost", lift=0.3 if deg is None else top)
        extra = []
        if deg is not None:
            way = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0])
            for s in "rl":
                for _ in range(4):
                    for j in (f"joint_{s}{k}" for k in (2, 3, 4, 5)):
                        best = (-9, 0)
                        for q in np.linspace(*m.joint(j).range, 60):
                            d.joint(j).qpos = q
                            mujoco.mj_kinematics(m, d)
                            best = max(best, (d.site(f"{s}_tcp").xpos @ way, q))
                        d.joint(j).qpos = best[1]
            mujoco.mj_forward(m, d)
            extra = [(PAYLOAD, d.site(f"{s}_tcp").xpos.copy()) for s in "rl"]
        M = m.body_subtreemass[0]
        out[name] = total([(M, d.subtree_com[0].copy()), *extra])
    return out


def total(items):
    M = sum(k for k, _ in items)
    return M, sum(k * np.asarray(c, float) for k, c in items) / M


INSIDE = np.array([-0.28, 0, 0])  # a point between the wheels


def _axis(a, b):
    """Unit vector along the line a to b, signed so that turning about it tips the robot out over that line."""
    u = (b - a) / np.linalg.norm(b - a)
    return u if np.array([u[1], -u[0]]) @ (a - INSIDE)[:2] > 0 else -u


def _slope(c, a, b, way):
    """Slope (rad) downhill towards `way` at which weight at c starts to tip out over the line a to b."""
    u, r = _axis(a, b), c - a
    tips = lambda s: np.cross(r, way * np.sin(s) - np.array([0, 0, np.cos(s)])) @ u > 0  # noqa: E731
    lo, hi = 0.0, np.radians(80)
    if tips(lo) or not tips(hi):
        return 0.0 if tips(lo) else np.inf
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if tips(mid) else (mid, hi)
    return lo


def _edges(rear):
    """Support lines on the floor, casters turned so that each line is as far in as it gets."""
    x, y = REAR[rear]
    fl, fr = np.array([0, FRONT_Y, 0]), np.array([0, -FRONT_Y, 0])
    return [(fl, fr), (fl, np.array([x, y - TRAIL, 0])), (fr, np.array([x, -y + TRAIL, 0])), (np.array([x + TRAIL, 1, 0]), np.array([x + TRAIL, -1, 0]))]


def margins(c, deg, rear):
    """(lean, tip) in degrees towards `deg`."""
    way = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0])
    quad = lambda p: min(_slope(p, a, b, way) for a, b in _edges(rear))  # noqa: E731
    if rear == "stock":
        k = quad(c)
        return np.degrees(k), np.degrees(k)
    pivot = np.array([REAR["axle"][0], 0, PIVOT_Z])
    lean, side = min((_slope(c, np.array([0, s * FRONT_Y, 0]), pivot, way), s) for s in (1, -1))
    flat = [_slope(c, a, b, way) for a, b in (_edges(rear)[0], _edges(rear)[3])]
    if min(flat) <= lean:
        return (np.degrees(min(flat)),) * 2
    a = np.array([0, side * FRONT_Y, 0])
    u, r = _axis(a, pivot), c - a
    leaned = a + r * np.cos(STOP) + np.cross(u, r) * np.sin(STOP) + u * (u @ r) * (1 - np.cos(STOP))
    return np.degrees(lean), np.degrees(max(lean, quad(leaned)))


def evaluate(battery, plates=(), rear="axle", fixed=None, battery_kg=BATTERY_KG):
    """{case: (lean, tip)}; battery: its centre; plates: [(number, centre)]."""
    s = np.array([1, np.sign(battery[1]) or 1, 1])
    parts = [(k, s * c) for k, c in (FIXED if fixed is None else fixed).values()] + [(battery_kg, battery)] + [(n * PLATE_KG, p) for n, p in plates if n]
    if rear == "axle":
        parts.append((AXLE_KG, AXLE_AT))
    out = {}
    for pose, (M, c) in poses().items():
        weight, com = total([(M, c), *parts])
        for way, deg in DIRECTIONS.items():
            if pose in ("driving", way):
                out[f"{'driving, ' if pose == 'driving' else 'reaching '}{way}"] = margins(com, deg, rear)
    out["weight"], out["com"] = weight, com
    return out


def row(name, e):
    cases = [k for k in e if k not in ("weight", "com")]
    return f"| {name} | {e['weight']:.0f} kg | " + " | ".join(
        f"{e[k][1]:.0f}" if abs(e[k][0] - e[k][1]) < 0.5 else f"{e[k][1]:.0f} (leans at {e[k][0]:.0f})" for k in cases) + " |"


def worst(e):
    """(tip, lean): the smallest over every pose and direction."""
    v = [x for k, x in e.items() if k not in ("weight", "com")]
    return min(x[1] for x in v), min(x[0] for x in v)


def chosen(sets=1, rear="axle"):
    return evaluate(layout.battery_centre(), [(layout.PLATES, layout.weights_centre(k=k)) for k in range(sets)], rear)


def search(n):
    """Battery and plates moved about the two bays: [(worst, battery x, battery side, plates x)], best first."""
    _, y, z = layout.battery_centre()
    out = []
    for side in (1, -1):
        for bx in (-0.335, -0.315, -0.295, -0.275, layout.battery_centre()[0]):
            for px in (-0.37, -0.29, -0.205) if n else (0,):
                e = evaluate((bx, side * y, z), [(n, (px, -side * y, layout.weights_centre(n)[2]))])
                out.append((tuple(round(float(v), 1) for v in worst(e)), bx, "left" if side > 0 else "right", px))
    return sorted(out, reverse=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", action="store_true")
    a = ap.parse_args()
    cases = [k for k in chosen() if k not in ("weight", "com")]
    print("| Setup | Weight | " + " | ".join(cases) + " |\n|" + " --- |" * (len(cases) + 2))
    for sets in (0, 1, 2):
        print(row(f"pivoting axle, {sets} sets of plates", chosen(sets)))
    for sets in (0, 1, 2):
        print(row(f"stock casters, {sets} sets of plates", chosen(sets, "stock")))
    for sets in (0, 1, 2):
        (tip, lean), (x, y, z) = worst(chosen(sets)), chosen(sets)["com"]
        print(f"{sets} sets: worst {tip:.1f} degrees ({G * np.tan(np.radians(tip)):.1f} m/s2), front wheel lifts at {lean:.1f}; driving, centre of mass x {x * 100:.1f} y {y * 100:.1f} z {z * 100:.1f} cm")
    if a.search:
        for n in (0, 4):
            r = search(n)
            print(f"{n} plates, best and worst places (tip, lean), battery x, side, plates x:", *r[:4], "...", r[-1], sep="\n  ")


if __name__ == "__main__":
    main()
