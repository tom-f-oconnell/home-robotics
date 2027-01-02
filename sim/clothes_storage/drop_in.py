"""Socks and underwear aren't folded or stacked: one hand carries a piece (or a joined pair of socks) over its section of the top
drawer and lets go. The sections start out with loose pieces lying any way round.

    MUJOCO_GL=egl python sim/clothes_storage/drop_in.py --homes 100-107 --workers 4 --out drop.jsonl

Good = nothing hangs over the drawer's front, the drawer closes, and the middle of the piece is then in its own section. A piece may stick up
above the rim before closing (`below_rim_before_closing` tells). Exact positions: the robot is
told where the section and the piece on the table are. `tall_onepost`'s drawers are taken to stay open when pushed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import cv2
import mujoco
import numpy as np
import put_away as pa
from put_away import CLEAR_Y, S, X, Y, Z, al, dr, fs, g
from self_check import judge
from two_hands import stand_firm

KINDS = ("socks", "underwear")
# Underwear isn't folded: boxer briefs, men's large, about 33 x 33 cm flat (from a photo with a caliper in it). Held by its middle, it gathers
# to about half its width and hangs about 19 cm down on both sides of the hand (est.). Held by an edge, it hangs 33 cm down and ends up over
# the drawer's front. What is already in the drawer lies crumpled.
HANGING = dict(underwear=(0.16, 0.33, 0.010))
CRUMPLED = dict(underwear=(0.17, 0.16, 0.030))


def loose_home(seed):
    """An arranged dresser whose socks and underwear lie loose in their sections."""
    home, rng = dr.random_home(seed, True), np.random.default_rng([seed, 7])
    home.items = [it for it in home.items if it.type not in KINDS]
    n = 0
    for k, r in enumerate(home.regions):
        if r.type not in KINDS:
            continue
        size = CRUMPLED.get(r.type, dr.TYPES[r.type][0])
        half = np.hypot(*size[:2]) / 2
        cx, slack = (r.x[0] + r.x[1]) / 2, max(0.01, (r.x[1] - r.x[0]) / 2 - half)
        levels = []
        for _ in range(int(rng.integers(3, 9))):
            p = np.array([cx + rng.uniform(-slack, slack), rng.uniform(-1, 1) * (dr.IN_D / 2 - half - 0.01)])
            under = [z for q, z in levels if np.linalg.norm(q - p) < 2 * half]
            z = max(under, default=0.0) + size[2] / 2 + 0.002
            if z > 0.085:
                continue
            levels.append((p, z + size[2] / 2))
            home.items.append(dr.Item(f"l{n}", r.type, "flat", size, np.r_[p, z], rng.uniform(-np.pi, np.pi), k, dr.COLORS[rng.integers(len(dr.COLORS))]))
            n += 1
    for i, it in enumerate(home.items):
        it.name = f"c{i}"
    return home


STICKS_UP = 0.14  # m above the drawer's floor: its front is 16 cm high
PAT = 0.11  # m above the drawer's floor to which the open fingers go down after letting go; its walls are 15 cm high


def lies(w, r):
    """Middle of the piece in the drawer's frame, how far it reaches past its section's sides, whether any of it is outside the drawer's
    front or back, and its highest point above the drawer's floor."""
    o, _ = w.drawer_pose(r.drawer)
    pts = pa.body_points(w) - o
    top = max(w.d.geom(f"garment_g{i}").xpos[2] for i in range(dr.SEGMENTS)) - o[2]
    return pts.mean(0), max(0.0, r.x[0] - pts[:, 0].min(), pts[:, 0].max() - r.x[1]), bool((np.abs(pts[:, 1]) > dr.IN_D / 2).any()), top


def pat(w, ctrl, z):
    """The open fingers push down what stays propped up against a wall, straight down to height z: closing the drawer on it can jam. They stop
    above the drawer itself, or when something holds them up. Returns how far they went (cm)."""
    m, d, side = w.m, w.d, ctrl.qadr[S]
    d2 = mujoco.MjData(m)
    loose = ["garment", *(it.name for it in w.home.items)]
    q = d.ctrl[ctrl.aids[S]].copy()
    steps = int(max(0.0, g.tcp_pose(m, d, S)[0][2] - z) / 0.01)
    for n in range(steps):
        lower = q - np.r_[0.01 * (n + 1), np.zeros(len(q) - 1)]
        d2.qpos[:] = d.qpos
        d2.qpos[side] = lower
        mujoco.mj_forward(m, d2)
        if g.robot_collisions(m, d2, loose, tol=-0.005, self_collide=True) or abs(d.qpos[side][0] - d.ctrl[ctrl.aids[S]][0]) > 0.015:
            return n
        ctrl.move_joints(S, lower, 0.15, transit=False)
    return steps


def pat_at(w, ctrl, xy, z):
    """Moves the open hand sideways over xy and pats there. False if it can't get there."""
    m, d = w.m, w.d
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    p, R = g.tcp_pose(m, d, S)
    loose = ["garment", *(it.name for it in w.home.items)]
    path = fs.follow(al.Controller(m, d2), d2, d.ctrl[ctrl.aids[S]].copy(), (np.r_[xy, p[2]], R), 0.02)
    for q in path or []:
        d2.qpos[ctrl.qadr[S]] = q
        mujoco.mj_forward(m, d2)
        if g.robot_collisions(m, d2, loose, self_collide=True):
            return False
    for q in path or []:
        ctrl.move_joints(S, q, 0.2, transit=False)
    if path:
        pat(w, ctrl, z)
    return bool(path)


def in_drawer(sight, r):
    """Points in the open drawer (its frame), from the head camera's depth picture, without the robot's own arms and the drawer's walls."""
    f = sight.deep.see(sight.bd)
    m = sight.bm  # its own arms are in the picture: it knows where they are, so leave those pixels out
    m.vis.global_.offheight, m.vis.global_.offwidth = np.maximum((m.vis.global_.offheight, m.vis.global_.offwidth), f.depth.shape)
    smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0  # some graphics drivers blend the numbers of parts that meet at an edge
    rend = mujoco.Renderer(m, *f.depth.shape)
    m.vis.quality.offsamples = smooth
    with rend:
        rend.enable_segmentation_rendering()
        rend.update_scene(sight.bd, "head_cam")
        seg = rend.render()
    geom = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
    own = np.append(m.body_rootid[m.geom_bodyid] == m.body_rootid[m.jnt_bodyid[m.joint("base_x").id]], False)
    clear = cv2.dilate(own[geom].astype(np.uint8), np.ones((41, 41), np.uint8)) == 0
    o, _ = sight.world.drawer_pose(r.drawer)
    q = f.points(clear) - o
    return q[(np.abs(q[:, 0]) < dr.IN_W / 2 - 0.015) & (q[:, 1] > -dr.IN_D / 2 + 0.015) & (q[:, 1] < dr.IN_D / 2) & (q[:, 2] > 0.02) & (q[:, 2] < 0.40)]


def sight_of_top(sight, r):
    """The highest thing in the open drawer, from the head camera's depth picture: (x, y, z) in the room, or None."""
    q = in_drawer(sight, r)
    q = q[q[:, 1] < sight.opened[r.drawer] - dr.IN_D / 2 - 0.07]  # the last 7 cm are under the dresser's edge and the handles above
    if len(q) < 200:
        return None
    top = np.sort(q[:, 2])[-40]  # single wrong readings don't count
    return sight.world.drawer_pose(r.drawer)[0] + np.r_[np.median(q[q[:, 2] > top - 0.01, :2], axis=0), top]


def qs_xy(w, ctrl, q):
    """Where the hand is with arm targets q."""
    d2 = mujoco.MjData(w.m)
    d2.qpos[:] = w.d.qpos
    d2.qpos[ctrl.qadr[S]] = q
    mujoco.mj_kinematics(w.m, d2)
    return g.tcp_pose(w.m, d2, S)[0][:2]


def run(robot, seed, kind, divided=False, eyes=False, on_step=None):
    warnings.filterwarnings("ignore")
    tr = pa.Trial(robot, seed, kind)
    home = loose_home(seed)
    home.divided = divided
    r = next(x for x in home.regions if x.type == kind)
    if kind in HANGING:
        dr.TYPES[kind] = (HANGING[kind], *dr.TYPES[kind][1:])
        dr.LIMP[kind] = 0.0008  # two layers of knit, 5e-5 N*m each per m of width (est.), 32 cm wide, hinges 4.7 cm apart
        dr.BY_MIDDLE.add(kind)
    size = dr.TYPES[kind][0]
    low, thick = (size[1] * 4 / dr.SEGMENTS, 2 * size[2]) if kind in dr.BY_MIDDLE else size[1:]
    w = dr.World(seed, robot, kind, home, held="open")
    w.reset(base=(0.0, CLEAR_Y, np.pi / 2))
    ctrl = al.Controller(w.m, w.d)
    g.close_gripper(ctrl, S)
    w.open_now(r.drawer)
    o, _ = w.drawer_pose(r.drawer)
    over = o[2] + dr.WALL_H / 2 - 0.008 + (dr.WALL_H + 0.045) / 2 + 0.02  # clear of the drawer's front
    at = np.array([o[0] + (r.x[0] + r.x[1]) / 2, min(o[1], -pa.UNDER), over + 0.03])  # the hand stays above the rim, the piece hangs into the drawer
    tr.stage = "plan place"
    pl = None
    for tilt in np.radians((0, 25, 45)):
        a = -np.cos(tilt) * Z + np.sin(tilt) * Y
        pairs = [[(q, R) for q in (at + [0, 0, low], at, at + [0, 0, 0.10])]
                 for s in (1, -1) for R in [g.tcp_frame(a, s * np.cross(a, X))]]  # a piece held by its middle opens out the way the fingers do: front to back, where there's room, not into the next section
        pl = fs.plan(ctrl, pairs, 1, ["garment"], st := {}, tries=300, keep=2)
        if pl:
            break
    if pl is None:
        tr.notes.append(f"no way to hold it over the section: {st}")
        return tr
    w = truth = dr.World(seed, robot, kind, home, held="open")
    w.reset(base=(0.0, CLEAR_Y, np.pi / 2))
    sight = None
    if eyes:  # from here on w is what the robot believes, and truth the real scene
        from tray_eyes import Sight
        from vision.camera import Camera

        sight = Sight(w, seed)
        sight.deep = Camera(sight.bm, "head_cam", seed=seed)  # the same camera, with depth
        w = sight.world
        ctrl = al.Controller(w.m, w.d, on_step=on_step and (lambda *_: on_step(truth.m, truth.d)))
        ctrl.run(0.5)
        sight.since = 9.0  # it has only a rough idea where it is: look whatever the way driven
        sight.eyes(ctrl)
    else:
        ctrl = al.Controller(w.m, w.d, on_step=on_step)
        ctrl.run(0.5)
    w.stays = truth.stays = True

    def firm():
        stand_firm(truth.m, [truth.d.qpos[truth.m.joint(j).qposadr[0]] for j in ("base_x", "base_y", "base_yaw")])

    tr.stage = "open drawer"
    if not pa.open_drawer(w, ctrl, r.drawer, tr) or not pa.pick(w, ctrl, tr):
        return tr
    dof = w.m.joint(f"drawer{r.drawer}").dofadr[0]
    slides, truth.m.dof_frictionloss[dof] = truth.m.dof_frictionloss[dof], pa.STAYS_N
    tr.stage = "drop"
    base, qs, _ = pl
    if sight:  # not quite as far out as planned for
        base = np.asarray(base, float) + [0, dr.OPEN - sight.opened[r.drawer], 0]
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=CLEAR_Y)
    ctrl.move_joints(S, qs[0], 3.0, transit=False)
    g.drive_base(ctrl, *base, clear_y=None, speed=0.25)
    firm()
    if not pa.held(w):
        tr.notes.append("dropped while carrying")
        return tr
    fs.go(ctrl, qs[1], 1.0)
    if np.linalg.norm(w.d.body("garment").xpos - g.tcp_pose(w.m, w.d, S)[0]) > 0.10:  # touching down in the drawer may already take it out of one finger
        tr.notes.append("dropped while carrying")
        return tr
    g.set_gripper(ctrl, S, thick / 2 + 0.03, seconds=0.5)
    fs.go(ctrl, qs[-1], 1.0)
    ctrl.run(0.5)
    here = qs_xy(w, ctrl, qs[-1])
    for n in range(5):  # push down what sticks up, from above
        if sight:  # the arm would be in the picture: back off first
            stand_firm(truth.m, None)
            g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
            high = sight_of_top(sight, r)
            tr.result.setdefault("saw_top_cm", []).append(None if high is None else round(100 * float(high[2] - o[2])))
        else:  # told where, to about 1 cm
            high = max((w.d.geom(f"garment_g{i}").xpos.copy() for i in range(dr.SEGMENTS)), key=lambda x: x[2])
            high[:2] += np.random.default_rng([seed, n]).normal(0, 0.01, 2)
        if high is None or high[2] - o[2] < STICKS_UP or n == 4:
            break
        if sight:
            g.drive_base(ctrl, base[0] + np.clip(high[0] - here[0], -0.06, 0.06), *base[1:], clear_y=None, speed=0.25)
            firm()
        if not any(pat_at(w, ctrl, high[:2] + f * (here - high[:2]), o[2] + PAT) for f in (0.0, 0.5)):
            pat(w, ctrl, o[2] + PAT)  # the arm can't reach sideways from here; the open fingers are 8 cm wide
        tr.result["pats"] = n + 1
        fs.go(ctrl, qs[-1], 1.0)
        ctrl.run(0.3)
    stand_firm(truth.m, None)
    truth.m.dof_frictionloss[dof] = slides
    g.drive_base(ctrl, base[0], CLEAR_Y, base[2], clear_y=None)
    _, _, over_front, top = lies(truth, r)
    closed = pa.close_drawer(w, ctrl, r.drawer, tr)
    mid, spill, over_after, _ = lies(truth, r)
    if sight:
        closed = closed and truth.d.qpos[truth.m.joint(f"drawer{r.drawer}").qposadr[0]] < 0.03
        tr.result |= {k: v for k, v in sight.summary().items() if "tray" not in k}
        sight.close()
    inside = not over_front and not over_after and r.x[0] - 0.01 < mid[0] < r.x[1] + 0.01
    tr.result.update(in_section=bool(inside), over_front=over_front, spill_cm=round(100 * float(spill), 1),
                     from_middle_cm=round(100 * float(mid[0] - sum(r.x) / 2), 1), top_before_closing_cm=round(100 * float(top), 1),
                     below_rim_before_closing=bool(top < dr.WALL_H), closed=bool(closed), seconds=round(w.d.time))
    tr.stage, tr.success = "done", bool(inside and closed)
    return tr


def job(a):
    t = time.time()
    try:
        tr = run(*a)
        r = dict(robot=a[0], home=a[1], type=a[2], success=tr.success, stage=tr.stage, **tr.result, notes=tr.notes)
    except Exception as e:  # noqa: BLE001
        r = dict(robot=a[0], home=a[1], type=a[2], success=False, stage="crash", notes=[repr(e)])
    return judge(r | dict(wall_s=round(time.time() - t)), "success", parts=[a[2]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--homes", default="100-107")
    ap.add_argument("--types", nargs="+", default=list(KINDS))
    ap.add_argument("--dividers", action="store_true", help="boards 10 cm high between the drawer's sections")
    ap.add_argument("--eyes", action="store_true", help="the robot finds its own place, the drawer and what sticks up with its head camera")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    lo, _, hi = a.homes.partition("-")
    jobs = [(a.robot, s, t, a.dividers, a.eyes) for s in range(int(lo), int(hi or lo) + 1) for t in a.types]
    good = 0
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job, jobs):
            good += r["success"]
            print(json.dumps(r, default=str), flush=True)
            if a.out:
                with open(a.out, "a") as fh:
                    fh.write(json.dumps(r, default=str) + "\n")
    print(f"{a.robot}: {good} of {len(jobs)} dropped into their section")


if __name__ == "__main__":
    main()
