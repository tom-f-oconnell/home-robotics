"""Side-view (y-z) reach check of candidate arm + lift designs against a wall cupboard.

Much simpler than sim/dish_unloading/scripts/aharobot_reach.py (which uses the full
AhaRobot MuJoCo model): each design is a planar arm in the vertical plane facing the
wall, links are capsules, fixtures are rectangles. It answers one question: how high
can a cupboard shelf be before the gripper can no longer reach its front (8 cm in)
or back (25 cm in), gripper level within 15 degrees?

Kitchen geometry is the dish_unloading scene's: counter front y=0, top z=0.90, wall
y=0.65, cupboard front y=0.30 (35 cm deep), bays 20.8 cm clear. Link lengths and
shoulder heights for products are ESTIMATES from published total reach and lift
range; DIY designs are hypothetical.

    python sim/design_study/reach_2d.py
"""

from __future__ import annotations

import numpy as np

COUNTER_Z, WALL_Y, CAB_Y0, BOARD, BAY_H = 0.90, 0.65, 0.30, 0.012, 0.208
BASE_FRONT = -0.02  # robot bumper 2 cm from the counter front
FRONT_Y, BACK_Y = 0.38, 0.558  # targets 8 cm and ~25 cm into the shelf
TARGET_DZ = 0.06  # target 6 cm above the shelf floor


def obstacles(floor):
    """Side-view rectangles (ymin, ymax, zmin, zmax); bottom shelf floor at `floor`."""
    r = [(0.0, WALL_Y, -1, COUNTER_Z), (CAB_Y0, WALL_Y, floor - BOARD - 0.30, floor)]
    z = floor
    for _ in range(3):
        z += BAY_H + BOARD
        r.append((CAB_Y0, WALL_Y, z - BOARD, z))
    r.append((WALL_Y - BOARD, 3, -1, 3))
    return r


def seg_clear(p, q, rad, rects, n=25):
    for t in np.linspace(0, 1, n):
        x = p + t * (q - p)
        for y0, y1, z0, z1 in rects:
            if np.hypot(max(y0 - x[0], 0, x[0] - y1), max(z0 - x[1], 0, x[1] - z1)) < rad:
                return False
    return True


def vert_arm_reach(d, target, rects, tol=15):
    """Pitch shoulder at height hs on a lift, links L1, L2, wrist pitch, wrist-to-TCP Lg."""
    L1, L2, Lg = d["L1"], d["L2"], d["Lg"]
    ys = BASE_FRONT - d["setback"]
    for hs in np.arange(d["hs_min"], d["hs_max"] + 1e-9, 0.01):
        S = np.array([ys, hs])
        for pitch in np.deg2rad(np.arange(-tol, tol + 0.1, 5)):
            u = np.array([np.cos(pitch), np.sin(pitch)])
            W = target - Lg * u
            v = W - S
            r = np.linalg.norm(v)
            if r > L1 + L2 - 1e-3 or r < abs(L1 - L2) + 1e-3:
                continue
            a = np.arctan2(v[1], v[0])
            c = np.arccos((L1**2 + r**2 - L2**2) / (2 * L1 * r))
            for sgn in (1, -1):
                E = S + L1 * np.array([np.cos(a + sgn * c), np.sin(a + sgn * c)])
                if (seg_clear(S, E, d["rad"], rects) and seg_clear(E, W, d["rad"], rects)
                        and seg_clear(W, target - 0.02 * u, 0.035, rects)):
                    return dict(lift=round(float(hs), 2), pitch=round(float(np.rad2deg(pitch))))
    return None


def tele_arm_reach(d, target, rects, tol=15):
    """Stretch-style horizontal telescoping arm at height h, then wrist pitch + gripper."""
    ys = BASE_FRONT - d["setback"]
    for h in np.arange(d["hs_min"], d["hs_max"] + 1e-9, 0.01):
        for pitch in np.deg2rad(np.arange(-tol, tol + 0.1, 5)):
            u = np.array([np.cos(pitch), np.sin(pitch)])
            W = target - d["Lg"] * u
            if abs(W[1] - h) > 0.006 or not d["ext_min"] <= W[0] - ys <= d["ext_max"]:
                continue
            S = np.array([ys, h])
            if seg_clear(S, W, d["rad"], rects) and seg_clear(W, target - 0.02 * u, 0.035, rects):
                return dict(lift=round(float(h), 2), pitch=round(float(np.rad2deg(pitch))))
    return None


def reach(d, target, rects):
    return (vert_arm_reach if d["kind"] == "vert" else tele_arm_reach)(d, target, rects)


def max_shelf_floor(d, y):
    best = None
    for fl in np.arange(1.10, 2.01, 0.02):
        if reach(d, np.array([y, fl + TARGET_DZ]), obstacles(fl)) is not None:
            best = round(float(fl), 2)
    return best


def down_height(d, dist=0.40):
    """Highest TCP with the gripper pointing straight down, `dist` m out from the shoulder."""
    if d["kind"] == "tele":
        return round(d["hs_max"] - d["Lg"], 2)
    r = d["L1"] + d["L2"]
    return None if dist > r else round(d["hs_max"] + np.sqrt(r**2 - dist**2) * 0.98 - d["Lg"], 2)


DESIGNS = {
    "Nori A3 (est. shoulder 0.59-1.35 m, 55 cm arm)": dict(kind="vert", L1=0.22, L2=0.20, Lg=0.13, setback=0.22, hs_min=0.59, hs_max=1.35, rad=0.035),
    "Piper arms on YOR lift (shoulder 0.60-1.24 m)": dict(kind="vert", L1=0.285, L2=0.25, Lg=0.15, setback=0.20, hs_min=0.60, hs_max=1.24, rad=0.04),
    "Piper arms, shoulder to 1.60 m": dict(kind="vert", L1=0.285, L2=0.25, Lg=0.15, setback=0.20, hs_min=0.60, hs_max=1.60, rad=0.04),
    "DIY pitch arm 30+28 cm, shoulder to 1.45 m": dict(kind="vert", L1=0.30, L2=0.28, Lg=0.15, setback=0.20, hs_min=0.45, hs_max=1.45, rad=0.035),
    "DIY pitch arm 30+28 cm, shoulder to 1.60 m": dict(kind="vert", L1=0.30, L2=0.28, Lg=0.15, setback=0.20, hs_min=0.45, hs_max=1.60, rad=0.035),
    "DIY pitch arm 33+30 cm, shoulder to 1.45 m": dict(kind="vert", L1=0.33, L2=0.30, Lg=0.15, setback=0.20, hs_min=0.45, hs_max=1.45, rad=0.035),
    "Telescoping arm, 0.20-1.60 m": dict(kind="tele", Lg=0.15, setback=0.15, hs_min=0.20, hs_max=1.60, ext_min=0.10, ext_max=0.70, rad=0.03),
}


def main():
    print("max bottom-shelf floor height reachable (m): front / back, by shoulder setback behind the bumper")
    for name, d in DESIGNS.items():
        cols = []
        for sb in (0.05, 0.12, 0.20):
            dd = dict(d, setback=sb)
            cols.append(f"setback {sb:.2f}: {max_shelf_floor(dd, FRONT_Y)} / {max_shelf_floor(dd, BACK_Y)}")
        print(f"{name}\n   " + "; ".join(cols) + f"; gripper-down top at 40 cm: {down_height(d)}")


if __name__ == "__main__":
    main()
