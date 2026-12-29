"""The robot puts one folded garment away: it opens the drawer, looks in, picks the garment
off the side table, lays it where its kind goes, facing the same way, and closes the drawer.

    MUJOCO_GL=egl python sim/clothes_storage/put_away.py --robot tall --homes 0-3
    MUJOCO_GL=egl python sim/clothes_storage/put_away.py --robot pitch --homes 1 --types tshirt --mp4 runs/clothes

Real contact and friction throughout, nothing is welded. What is assumed:

* the garment has been folded and lies with one edge 6 cm over the table's front edge. Which
  edge (the folded one or the one opposite) is chosen here from the way the garments in the
  drawer face, so the folding step would have to be told;
* what is in every drawer was learned beforehand (storage_map.learn, with the drawers slid
  open by the simulator); the target drawer is opened by the robot and looked into again;
* garments can't come unfolded (see dresser.py and carry_bench.py).

How it lays a garment down: held by one edge it hangs from the hand. The far edge touches
down first and the hand then moves over and down in an arc, like closing a book. For a
standing row the garment is simply lowered, folded edge up.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "design_study", HERE.parent / "dish_unloading", HERE.parent / "dishwasher_loading"):
    sys.path.insert(0, str(p))
import dresser as dr  # noqa: E402
import first_shelf as fs  # noqa: E402  (its base + arm planner)
import storage_map as sm  # noqa: E402

g, al = fs.g, fs.al
S = fs.S  # the right arm
X, Y, Z = np.eye(3)
CLEAR_Y = -1.25  # the robot drives sideways at this distance
NUDGE = 0.02  # how far the hand's grasp point goes in past the garment's edge


@dataclass
class Trial:
    robot: str
    home: int
    type: str
    stage: str = "start"
    success: bool = False
    notes: list = field(default_factory=list)
    result: dict = field(default_factory=dict)


# the planner in first_shelf.py was written for a kitchen counter at y = 0; here only real
# overlaps count, which it checks itself
al.chassis_blocked = lambda x, y, yaw: False
fs.front_y = lambda yaw: -0.30
fs.BACK_Y = -1.15


def body_points(w):
    d = w.d
    names = ["garment"] + [f"garment_{i}" for i in range(1, dr.SEGMENTS)]
    return np.array([d.body(n).xpos for n in names])


def others(w):
    return {it.name: w.d.body(it.name).xpos.copy() for it in w.home.items}


def held(w):
    return g.holding(w.m, w.d, S, "garment")


# --------------------------------------------------------------------------------- drawers
def handle_pose(w, i):
    o, _ = w.drawer_pose(i)
    yf = -(dr.IN_D + dr.T) / 2 - 0.004 - dr.T / 2 - dr.HANDLE_OUT
    return o + [dr.HANDLE_X, yf, 0.09], g.tcp_frame(Y, Z)


def open_drawer(w, ctrl, i, tr):
    m, d = w.m, w.d
    p, R = handle_pose(w, i)
    tr.stage = "open drawer"
    pl = fs.plan(ctrl, [[(p - 0.10 * Y, R), (p + 0.012 * Y, R)]], 1, [f"drawer{i}"], st := {})
    if pl is None:
        tr.notes.append(f"can't reach the handle {st}")
        return False
    base, qs, _ = pl
    g.set_gripper(ctrl, S, 0.03)
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
    ctrl.move_joints(S, qs[0], 2.5, transit=False)
    g.drive_base(ctrl, *base, clear_y=None)
    fs.go(ctrl, qs[1], 1.0)
    g.close_gripper(ctrl, S)
    q = lambda: d.qpos[m.joint(f"drawer{i}").qposadr[0]]  # noqa: E731
    # pull straight back with the base
    g.drive_base(ctrl, base[0], base[1] - dr.OPEN - 0.005, base[2], clear_y=None, speed=0.2)
    g.set_gripper(ctrl, S, 0.03)
    tr.notes.append(f"drawer pulled out {100 * q():.0f} cm")
    x, y, yaw = (d.qpos[m.joint(j).qposadr[0]] for j in ("base_x", "base_y", "base_yaw"))
    g.drive_base(ctrl, x, min(y - 0.12, CLEAR_Y), yaw, clear_y=None)
    return q() > 0.9 * dr.OPEN


def close_drawer(w, ctrl, i, tr):
    m, d = w.m, w.d
    o, _ = w.drawer_pose(i)
    tr.stage = "close drawer"
    # closed fingertips on the front, between the handles
    p = o + [0.05, -(dr.IN_D + dr.T) / 2 - 0.004 - dr.T / 2, 0.075]
    R = g.tcp_frame(Y, X)
    pl = fs.plan(ctrl, [[(p - 0.10 * Y, R), (p - 0.03 * Y, R)]], 1, ["garment"], st := {})
    if pl is None:
        tr.notes.append(f"can't reach the drawer front {st}")
        return False
    base, qs, _ = pl
    g.drive_base(ctrl, d.qpos[m.joint("base_x").qposadr[0]], CLEAR_Y, base[2], clear_y=None)
    g.close_gripper(ctrl, S, seconds=0.5)
    ctrl.move_joints(S, qs[0], 2.5, transit=False)
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
    g.drive_base(ctrl, *base, clear_y=None)
    fs.go(ctrl, qs[1], 0.6)
    g.drive_base(ctrl, base[0], base[1] + dr.OPEN + 0.03, base[2], clear_y=None, speed=0.2)
    left = d.qpos[m.joint(f"drawer{i}").qposadr[0]]
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
    tr.notes.append(f"drawer left {100 * left:.1f} cm open")
    return left < 0.03


# --------------------------------------------------------------------------------- garment
def pick(w, ctrl, tr):
    m, d = w.m, w.d
    size = dr.TYPES[w.kind][0 if w.style == "flat" else 1]
    p0 = d.body("garment").xpos.copy()
    edge = p0 - [0, size[1] / dr.SEGMENTS / 2, 0]
    R = g.tcp_frame(Y, Z)
    grasp = edge + NUDGE * Y
    tr.stage = "pick"
    pl = fs.plan(ctrl, [[(grasp - 0.10 * Y, R), (grasp, R), (grasp + 0.10 * Z, R)]], 1, ["garment"], st := {})
    if pl is None:
        tr.notes.append(f"can't reach the garment {st}")
        return False
    base, qs, _ = pl
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=CLEAR_Y)
    g.set_gripper(ctrl, S, size[2] / 2 + 0.018)
    ctrl.move_joints(S, qs[0], 2.5, transit=False)
    g.drive_base(ctrl, *base, clear_y=None)
    fs.go(ctrl, qs[1], 1.0)
    g.close_gripper(ctrl, S)
    fs.go(ctrl, qs[2], 1.0)
    ctrl.run(0.3)
    if not held(w) or d.body("garment").xpos[2] < p0[2] + 0.05:
        tr.notes.append("didn't get hold of the garment")
        return False
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
    return True


def lay_paths(w, spot, size):
    """Hand paths (lists of TCP poses) that put the held garment on the spot, best first, and
    for each the direction from the garment's middle to the edge in the hand."""
    o, _ = w.drawer_pose(spot.drawer)
    mid = o + [*spot.pos, spot.z]
    wd, ln, t = size
    over = o[2] + dr.WALL_H / 2 - 0.008 + (dr.WALL_H + 0.045) / 2 + 0.02  # to clear the drawer's front going in
    out = []
    if spot.style == "filed":  # lower it, folded edge up, a finger on either side
        end = mid + [0, 0, ln - NUDGE + 0.006]
        for s in (1, -1):
            R = g.tcp_frame(-Z, s * Y)
            out.append(([(np.r_[end[:2], over + ln - NUDGE], R), (end + [0, 0, 0.08], R), (end, R), (end + [0, 0, 0.16], R)], Z))
        return out
    away = {"front": -Y, "back": Y, "left": -X, "right": X}[spot.facing]
    if w.held == "open":
        away = -away
    for tilt in (np.radians(t_) for t_ in (0, 25, 45)):
        a = -np.cos(tilt) * Z - np.sin(tilt) * away  # fingers point down, and in over the garment
        n = np.cross(np.cross(a, Z if tilt else away), a)
        n = away if not tilt else np.cos(tilt) * away - np.sin(tilt) * Z
        for low in (0.022, 0.045, 0.08):
            end = mid + away * (ln / 2 - NUDGE - 0.015) + [0, 0, t / 2 + low]
            # The hand goes round the far edge, where the garment touches down first: sideways
            # at first, then down. (Down first makes the cloth belly out ahead of the hand and
            # fold up under it.)
            tail = mid - away * ln / 2
            r = ln - NUDGE
            high = r - 0.012 - (end[2] - mid[2])  # from where the hanging far edge just touches
            arc = [end + (tail + 0.04 * ln * away - end) * (1 - np.sin(f)) * [1, 1, 0] + [0, 0, high * np.cos(f)]
                   for f in np.linspace(0, np.pi / 2, 9)]
            # The hand can't go in under the drawers above. If the far edge lies there, lay the
            # garment down nearer to the robot and slide it back with the hand still on it,
            # stopping a little early: pushed against the back, it slides the drawer shut.
            short = max(0.0, max(q[1] for q in arc) + 0.09)
            arc = [q - short * Y for q in arc] + ([arc[-1] - 0.015 * Y] if short > 0.02 else [])
            for s in (1, -1):
                R = g.tcp_frame(a, s * n)
                out.append(([(np.r_[arc[0][:2], max(arc[0][2] + 0.03, over + r)], R), *((q, R) for q in arc), (arc[-1] - 0.14 * a, R)], away))
    return out


def place(w, ctrl, spot, tr):
    m, d = w.m, w.d
    size = dr.TYPES[w.kind][0 if spot.style == "flat" else 1]
    paths = lay_paths(w, spot, size)
    tr.stage = "plan place"
    best = None
    for k in range(0, len(paths), 2):  # the least tilt that works
        pair = [p for p, _ in paths[k:k + 2]]
        at = len(pair[0]) - 2
        pl = fs.plan(ctrl, pair, at, ["garment"], st := {}, tries=400 if k == 0 else 120, keep=2)
        if pl:
            best = (*pl[:2], len(pair[0]), k)
            break
    if best is None:
        tr.notes.append(f"no way to lay it there: {dict(sorted(st.items(), key=lambda kv: -kv[1])[:4])}")
        return False
    base, qs, n, k = best
    tr.result["way"] = k // 2
    tr.stage = "carry"
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=CLEAR_Y)
    high = qs[0].copy()
    high[0] = min(max(high[0], d.qpos[ctrl.qadr[S][0]]) + 0.10, m.jnt_range[ctrl.jids[S][0], 1])
    now = d.qpos[ctrl.qadr[S]].copy()
    up = now.copy()
    up[0] = high[0]
    ctrl.move_joints(S, up, 1.0, transit=False)
    ctrl.move_joints(S, high, 3.0, transit=False)
    if not held(w):
        tr.notes.append("dropped while carrying")
        return False
    g.drive_base(ctrl, *base, clear_y=None, speed=0.25)
    ctrl.run(0.5)
    fs.go(ctrl, qs[0], 1.0)
    tr.stage = "place"
    for q in qs[1:-1]:
        # slowly when it slides the garment along (the last leg of some flat ones)
        d2 = mujoco.MjData(m)
        d2.qpos[:] = d.qpos
        d2.qpos[ctrl.qadr[S]] = q
        mujoco.mj_kinematics(m, d2)
        far = np.linalg.norm(g.tcp_pose(m, d2, S)[0] - g.tcp_pose(m, d, S)[0])
        fs.go(ctrl, q, max(0.45, far / 0.08) if spot.style == "flat" else 1.0)
    ctrl.run(0.4)
    if not held(w):
        tr.notes.append("lost it while laying it down")
    g.set_gripper(ctrl, S, size[2] / 2 + 0.012 if spot.style == "filed" else 0.035, seconds=0.6)
    fs.go(ctrl, qs[-1], 1.2)
    ctrl.move_joints(S, high, 1.0, transit=False)
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
    return True


def judge(w, spot, before, tr):
    """Where the garment ended up, from the simulator."""
    o, _ = w.drawer_pose(spot.drawer)
    pts = body_points(w) - o
    mid = pts.mean(0)
    size = dr.TYPES[w.kind][0 if w.style == "flat" else 1]
    off = np.linalg.norm(mid[:2] - spot.pos)
    if w.style == "flat":
        to_spine = (pts[0] - pts[-1]) * (1 if w.held == "spine" else -1)
        want = {"front": -Y, "back": Y, "left": -X, "right": X}[w.truth.facing]
        turn = np.degrees(np.arccos(np.clip(to_spine[:2] @ want[:2] / np.linalg.norm(to_spine[:2]), -1, 1)))
        flat = np.ptp(pts[:, 2]) < 0.025 + 0.4 * size[2]
    else:
        turn = np.degrees(np.arccos(np.clip((pts[0] - pts[-1])[2] / np.linalg.norm(pts[0] - pts[-1]), -1, 1)))
        flat = turn < 25
    top = max(w.d.geom(f"garment_g{i}").xpos[2] for i in range(dr.SEGMENTS)) - o[2] + size[2] / 2
    now = others(w)
    slid = w.d.qpos[w.m.joint(f"drawer{spot.drawer}").qposadr[0]] - before[1]
    moved = max([np.linalg.norm(now[n] - p + [0, slid * (w.home.regions[it.region].drawer == spot.drawer), 0])
                 for it in w.home.items for n, p in [(it.name, before[0][it.name])]], default=0.0)
    inside = abs(mid[0]) < dr.IN_W / 2 and abs(mid[1]) < dr.IN_D / 2 and -0.01 < mid[2] < dr.WALL_H
    tr.result |= dict(off_cm=round(100 * off, 1), off_xy=[round(100 * float(v), 1) for v in mid[:2] - spot.pos], turn_deg=round(float(turn)), lies_well=bool(flat), top_cm=round(100 * top, 1),
                      others_moved_cm=round(100 * moved, 1), in_drawer=bool(inside))
    return bool(inside and off < 0.04 and turn < (15 if w.style == "flat" else 25) and flat and top < dr.WALL_H + 0.01 and moved < 0.03)


def run(robot, seed, kind, on_step=None):
    warnings.filterwarnings("ignore")
    tr = Trial(robot, seed, kind)
    home = dr.random_home(seed)
    look = dr.World(seed, robot, home=home)
    look.reset(base=sm.LOOK_BASE)
    sm.arms_aside(look)
    smap = sm.learn(look)
    spot, why = sm.choose_spot(smap, kind)
    if spot is None:
        tr.stage, tr.notes = "choose spot", [why]
        return tr
    # the hand should end at the near side, or at whichever side is freer
    edge = "spine"
    if spot.facing == "back" or (spot.facing in ("left", "right") and (spot.pos[0] > 0) == (spot.facing == "right")):
        edge = "open"
    w = dr.World(seed, robot, kind, home, held=edge)
    if w.style != spot.style:
        tr.stage, tr.notes = "choose spot", ["took flat for filed or the reverse"]
        return tr
    w.reset(base=(0.0, CLEAR_Y, np.pi / 2))
    ctrl = al.Controller(w.m, w.d, on_step=on_step)
    ctrl.run(0.5)
    if not open_drawer(w, ctrl, spot.drawer, tr):
        return tr
    before = (others(w), w.d.qpos[w.m.joint(f"drawer{spot.drawer}").qposadr[0]])
    if not pick(w, ctrl, tr):
        return tr
    tr.result.update(edge=edge, spot=[round(float(v), 3) for v in (*spot.pos, spot.z)], style=spot.style, facing=spot.facing, on=spot.on)
    if not place(w, ctrl, spot, tr):
        return tr
    ctrl.run(0.5)
    ok = judge(w, spot, before, tr)
    closed = close_drawer(w, ctrl, spot.drawer, tr)
    tr.result["closed"] = bool(closed)
    tr.stage = "done"
    tr.success = ok and closed
    return tr


def job(a):
    robot, seed, kind, mp4 = a
    t0 = time.time()
    frames, rend, on_step = [], [None], None
    if mp4:
        def on_step(m, d, c=[0]):  # noqa: B006
            c[0] += 1
            if c[0] % 100 == 0:  # 5 pictures a second; drawing takes most of the time
                if rend[0] is None:
                    rend[0] = mujoco.Renderer(m, 480, 640)
                rend[0].update_scene(d, "view")
                frames.append(rend[0].render().copy())
    try:
        tr = run(robot, seed, kind, on_step)
    except Exception as e:  # a crash is a failed trial, not the end of the batch
        import traceback

        tr = Trial(robot, seed, kind, "crash", notes=[repr(e), traceback.format_exc()[-600:]])
    if frames:
        import imageio

        Path(mp4).mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(Path(mp4) / f"{robot}_{seed}_{kind}.mp4"), frames, fps=20)
    return dict(robot=robot, home=seed, type=kind, success=bool(tr.success), stage=tr.stage, **tr.result, notes=tr.notes, wall_s=round(time.time() - t0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall", help="names from robot/aharobot/variants.py, comma separated")
    ap.add_argument("--homes", default="0-1", help="seeds, e.g. 0-3 or 1,5")
    ap.add_argument("--types", nargs="+", default=list(dr.TYPES))
    ap.add_argument("--mp4", default=None, help="folder for videos")
    ap.add_argument("--out", default=None, help="add one JSON line per trial to this file")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    seeds = [s for part in a.homes.split(",") for s in (range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1))]
    jobs = [(r, s, t, a.mp4) for r in a.robot.split(",") for s in seeds for t in a.types]
    done = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in (f.result() for f in as_completed([ex.submit(job, j) for j in jobs])):
            done.append(r)
            print(json.dumps(r, default=float), flush=True)
            if a.out:
                with open(a.out, "a") as fh:
                    fh.write(json.dumps(r, default=float) + "\n")
    for robot in a.robot.split(","):
        mine = [r for r in done if r["robot"] == robot]
        print(f"{robot}: {sum(r['success'] for r in mine)} of {len(mine)} put away")


if __name__ == "__main__":
    main()
