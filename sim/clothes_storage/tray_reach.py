"""Can the arms do what tray_bench.py does with a tray that nobody holds? One hand grips a lip at the tray's near end,
sets the tray down in the open drawer, and later draws it out: level, then tilted up over the drawer's front. Meanwhile
the other hand's closed fingertips press the garment's far edge down. Looks for a place of the base and arm motions that
touch nothing (dresser, other clothes, robot). Only a search: nothing is moved in physics, the tray itself is checked
against the drawer's front alone, and getting the loaded tray to the drawer isn't checked.

    python sim/clothes_storage/tray_reach.py --robot tall_onepost,pitch_onepost --homes 50,51,52,53,54,55
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

import put_away as pa

dr, fs, g, al, sm = pa.dr, pa.fs, pa.g, pa.al, pa.sm
X, Y, Z = np.eye(3)
BEYOND, SPARE = 0.035, 0.03  # m: the garment past the tray's far edge; the tray past the garment's near edge
LIP, GRIP = 0.045, 0.028  # the lip's length and how far up it is gripped
WALL = 0.17


def path(w, spot, lean):
    """Hand poses [(position, axes)] and the index where the tray lies in the drawer; None if the tray would hit
    the drawer's front. `lean`: of the lip from upright, over the garment."""
    o, _ = w.drawer_pose(spot.drawer)
    size = dr.TYPES[w.kind][0]
    depth = dr.turned_size(size, spot.facing)[1]
    floor = o[2] + spot.z - size[2] / 2
    front = o[1] - dr.IN_D / 2
    far = min(o[1] + spot.pos[1] + depth / 2, o[1] + dr.IN_D / 2 - 0.005)
    L = depth - BEYOND + SPARE
    x = o[0] + spot.pos[0]
    end = np.array([x, far - BEYOND, floor + 0.004])  # the tray's far end
    level = max(0.0, end[1] - L - front - 0.01)
    steep = np.arctan2(WALL - (floor - o[2]), end[1] - level - front - 0.02)
    out = L - level + 0.05
    raw = [(end + 0.22 * Z, 0.0), (end, 0.0), (end - level * Y, 0.0), (end - level * Y + 0.006 * Z, steep)]
    raw.append((raw[-1][0] + out * np.array([0, -np.cos(steep), np.sin(steep)]), steep))
    poses, at = [], None
    for (p, a), (q, b) in zip(raw[:-1], raw[1:]):
        n = max(1, int(np.ceil(max(np.linalg.norm(q - p) / 0.03, (b - a) / 0.12))))
        poses += [(p + (q - p) * k / n, a + (b - a) * k / n) for k in range(0 if not poses else 1, n + 1)]
        at = len(poses) - 1 if at is None else at
    hands = []
    for p, a in poses:
        along = np.array([0, -np.cos(a), np.sin(a)])
        up = np.array([0, np.sin(lean - a), np.cos(lean - a)])
        near = p + L * along
        for u, v in ((p, near), (near, near + LIP * up)):  # against the front
            for t in np.linspace(0, 1, 30):
                q = u + (v - u) * t
                if front - dr.T - 0.003 < q[1] < front + 0.003 and q[2] < o[2] + WALL - 0.004:
                    return None
        hands.append((near + GRIP * up, up))
    return hands, at, np.array([x, far - 0.015, floor + 0.010 + pa.TIP]), depth


def slope_path(w, spot, handle):
    """The same for a tray with a long handle that slopes over the drawer's front all the time (tray_bench.py --slope).
    `handle`: m from the drawer's front to the grasp point along the slope."""
    o, _ = w.drawer_pose(spot.drawer)
    size = dr.TYPES[w.kind][0]
    depth = dr.turned_size(size, spot.facing)[1]
    floor = o[2] + spot.z - size[2] / 2
    front = o[1] - dr.IN_D / 2
    far = min(o[1] + spot.pos[1] + depth / 2, o[1] + dr.IN_D / 2 - 0.005)
    x = o[0] + spot.pos[0]
    end = np.array([x, far - BEYOND, floor + 0.004])
    reach = end[1] - front
    long = reach / np.cos(np.arctan2(WALL - (floor - o[2]), reach)) + handle  # far end to grasp point
    out = depth - BEYOND + 0.02
    n = int(np.ceil(out / 0.025))
    hands = []
    for k in range(n + 1):  # the far end slides along the floor, the tray rests on the drawer's front and gets steeper
        q = end - out * k / n * Y
        a = np.arctan2(WALL - (floor - o[2]), q[1] - front)
        along = np.array([0, -np.cos(a), np.sin(a)])
        hands.append((q + long * along, along))
    hands = [(hands[0][0] + 0.03 * k * Z, hands[0][1]) for k in range(4, 0, -1)] + hands
    return hands, 4, np.array([x, far - 0.015, floor + 0.010 + pa.TIP]), depth


def job(a):
    robot, seed, kind, tries, slope, T = a
    P = "l" if T == "r" else "r"  # T: the arm with the tray, P: the one that presses
    fs.S = T  # for base_arm_ik
    warnings.filterwarnings("ignore")
    t0 = time.time()
    r = dict(robot=robot, tray_arm=T, home=seed, type=kind, found=False)
    home = dr.random_home(seed)
    look = dr.World(seed, robot, home=home)
    look.reset(base=sm.LOOK_BASE)
    sm.arms_aside(look)
    spot, _ = sm.choose_spot(sm.learn(look), kind)
    if spot is None:
        return r | dict(why="no spot")
    r |= dict(drawer=spot.drawer, style=spot.style, facing=spot.facing)
    if spot.style != "flat":
        return r | dict(why="stands on its edge: not with a tray")
    w = dr.World(seed, robot, kind, home)
    w.reset(base=(0.0, pa.CLEAR_Y, np.pi / 2))
    m = w.m
    ctrl = al.Controller(m, w.d)
    for s in "rl":
        g.close_gripper(ctrl, s)
    w.open_now(spot.drawer)
    d2 = mujoco.MjData(m)
    d2.qpos[:] = w.d.qpos
    c2 = al.Controller(m, d2)
    rng = np.random.default_rng(seed)
    if slope:  # fingers along the handle, or from above onto an upright grip at its end; above and below the plate or beside it
        ways = [(style, sg, slope_path(w, spot, hd)) for hd in (0.10, 0.20) for style in ("along flat", "along upright", "above", "above across") for sg in (1, -1)]
    else:
        ways = [(lean, sg, got) for lean in np.radians((0, 15, 30, 45)) for sg in (1, -1) if (got := path(w, spot, lean))]
    if not ways:
        return r | dict(why="the tray hits the drawer's front")
    why, hit = Counter(), [""]

    def clear():
        mujoco.mj_forward(m, d2)
        h = g.robot_collisions(m, d2, ["garment"], touch_ok=g.FINGERS[P] + g.FINGERS[T], touch_tol=0.012, self_collide=True)
        if h:
            hit[0] = " on ".join(h[0])
        return not h

    for t in range(tries):
        lean, sg, (hands, at, press, _) = ways[t % len(ways)]
        if slope:
            frame = []
            for p, u in hands:
                n = np.cross(u, X)
                frame.append((p, g.tcp_frame(-u if "along" in lean else -abs(n[2]) / n[2] * n, sg * {"along flat": n, "along upright": X, "above": X, "above across": u}[lean])))
        else:
            frame = [(p, g.tcp_frame(-u, sg * np.cross(X, u))) for p, u in hands]
        mid = (at + len(frame)) // 2
        d2.qpos[:] = w.d.qpos
        q, e, good = fs.base_arm_ik(ctrl, d2, *frame[mid], rng)
        if e > 0.006 or not good:
            why["out of reach"] += 1
            continue
        g._set_base(m, d2, *q[:3])
        arm = {mid: q[3:]}
        for order in (range(mid - 1, -1, -1), range(mid + 1, len(frame))):
            last = q[3:]
            for k in order:
                d2.qpos[c2.qadr[T]] = last
                new, e = c2._ik_once(T, frame[k][0], False, 60, None, frame[k][1])
                if e > 0.006 or np.abs(new[1:] - last[1:]).max() > 0.6:
                    break
                arm[k] = last = new
        if len(arm) < len(frame):
            why["tray's path: " + ("above" if 0 not in arm else "drawing out")] += 1
            continue
        qs = [arm[k] for k in range(len(frame))]
        if not all((d2.qpos.__setitem__(c2.qadr[T], v), clear())[1] for v in qs):
            why["tray arm: " + hit[0]] += 1
            continue
        d2.qpos[c2.qadr[T]] = qs[at]
        if min(c2._ik_once(P, press, False, 60, seed, g.tcp_frame(np.array([0, 0.34, -0.94]), v))[1] for v in (X, Y) for seed in (None, *(("abs", p) for p in c2.seed_poses[:2]))) > 0.06:
            why["pressing arm far from it"] += 1
            continue
        for tip in np.radians((0, 20, 40)):
            for turn in (0.0, np.pi / 2, np.pi / 4, -np.pi / 4):
                for dx in (0.0, 0.03, -0.03):
                    z = np.array([0, np.sin(tip), -np.cos(tip)])
                    R = g.tcp_frame(z, np.cos(turn) * X + np.sin(turn) * Y)
                    d2.qpos[c2.qadr[T]] = qs[at]
                    q1, e1 = c2._ik_search(P, press + dx * X, R, 100, 0.004)
                    if e1 > 0.008:
                        why["pressing arm out of reach"] += 1
                        continue
                    d2.qpos[c2.qadr[P]] = q1
                    q0, e0 = c2._ik_once(P, press + dx * X + 0.10 * Z, False, 100, None, R)
                    if e0 > 0.008 or np.abs(q0[1:] - q1[1:]).max() > 0.7:
                        why["pressing arm can't lift"] += 1
                        continue
                    ok = True
                    for ql, some in ((q0, qs[at:at + 1]), ((q0 + q1) / 2, qs[at:at + 1]), (q1, qs[at:])):
                        d2.qpos[c2.qadr[P]] = ql
                        for v in some:
                            d2.qpos[c2.qadr[T]] = v
                            ok = ok and clear()
                    if ok:
                        return r | dict(found=True, tries=t + 1, lip=lean if slope else round(float(np.degrees(lean))), base=np.round(q[:3], 2).tolist(), s=round(time.time() - t0))
                    why["pressing arm hits"] += 1
    return r | dict(why=dict(why.most_common(8)), s=round(time.time() - t0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost,pitch_onepost")
    ap.add_argument("--homes", default="50,51,52,53,54,55")
    ap.add_argument("--types", nargs="+", default=list(dr.TYPES))
    ap.add_argument("--slope", action="store_true", help="a tray with a long handle that slopes over the drawer's front")
    ap.add_argument("--tray-arm", choices=["r", "l"], default="r")
    ap.add_argument("--tries", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = [(r, int(h), k, a.tries, a.slope, a.tray_arm) for h in a.homes.split(",") for k in a.types for r in a.robot.split(",")]
    n = Counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job, jobs):
            print(json.dumps(r), flush=True)
            if r.get("style") == "flat":
                n[r["robot"], r["found"]] += 1
    for r in a.robot.split(","):
        print(f"{r}: {n[r, True]} of {n[r, True] + n[r, False]} flat garments")


if __name__ == "__main__":
    main()
