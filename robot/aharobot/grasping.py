"""Shared AhaRobot manipulation layer for MuJoCo scenes: base placement, driving,
gripper closing with real contact, grasp checks and carrying a held object to a pose.

Conventions
-----------
* A TCP frame is a 3x3 matrix whose columns are the TCP x, y, z axes in world:
  z = approach direction (out of the gripper), y = finger opening direction.
  `tcp_frame(approach, opening)` builds one.
* Grasps are physical: the fingers are position-controlled and squeeze with up to the
  actuator's force limit (40 N per finger). Nothing is welded.
* The base is the model's planar x/y/yaw base, driven with its velocity actuators.
  `drive_base` goes through a waypoint `clear_y` in front of the kitchen so the
  chassis doesn't cross an open dishwasher door; pass clear_y=None to go straight.

Typical use (see sim/dishwasher_loading/dishwasher_loading/aharobot_loading.py):

    ctrl = Controller(m, d)
    plan = plan_base(m, d, "r", [pre_pose, grasp_pose], near=item_xy, ignore=[item])
    drive_base(ctrl, *plan.base)
    move_tcp_pose(ctrl, "r", *pre_pose); move_tcp_pose(ctrl, "r", *grasp_pose)
    close_gripper(ctrl, "r"); assert holding(m, d, "r", item)
    rel = grasp_transform(m, d, "r", item)
    carry_to(ctrl, "r", rel, item_pos_target, item_R_target)
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from aharobot_utils import GRIPPER, GRIPPER_OPEN, Controller  # noqa: F401

FINGERS = {s: (f"link_{s}7l", f"link_{s}7r") for s in "rl"}


# ---------------------------------------------------------------------------- frames
def tcp_frame(approach, opening) -> np.ndarray:
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(opening, float)
    y = y - z * (y @ z)
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def rot_about(axis, angle) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def quat_to_R(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


# ------------------------------------------------------------------------ collisions
def robot_bodies(m) -> set[int]:
    root = m.body("base_link").id
    out = set()
    for b in range(m.nbody):
        p = b
        while p not in (0, root):
            p = m.body_parentid[p]
        if p == root:
            out.add(b)
    return out


def subtree(m, body: str) -> set[int]:
    root = m.body(body).id
    out = {root}
    for b in range(m.nbody):
        p = b
        while p not in (0, root):
            p = m.body_parentid[p]
        if p == root:
            out.add(b)
    return out


def robot_collisions(m, d, ignore=(), tol=0.003, touch_ok=(), touch_tol=0.012, self_collide=False):
    """(robot body, other body) pairs that interpenetrate more than `tol` (after mj_forward).

    Robot bodies named in `touch_ok` (e.g. fingers pinching something flat off a counter)
    may press up to `touch_tol` into things. With self_collide, robot links touching each
    other count too (e.g. a rolled wrist hitting the forearm), except finger on finger."""
    ok = {m.body(n).id for n in touch_ok}
    rb = robot_bodies(m)
    ign = set()
    for name in ignore:
        ign |= subtree(m, name)
    fingers = {m.body(f).id for fs in FINGERS.values() for f in fs}
    hits = []
    for c in d.contact[: d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        r1, r2 = b1 in rb, b2 in rb
        if c.dist > -tol or not (r1 or r2):
            continue
        if r1 and r2:
            if self_collide and not (b1 in fingers and b2 in fingers):
                hits.append((m.body(b1).name, m.body(b2).name))
            continue
        other = b2 if r1 else b1
        mine = b1 if r1 else b2
        if other in ign or (mine in ok and c.dist > -touch_tol):
            continue
        hits.append((m.body(b1 if r1 else b2).name, m.body(other).name))
    return hits


# ------------------------------------------------------------------- base placement
@dataclass
class BasePlan:
    base: tuple[float, float, float]  # x, y, yaw
    qs: list[np.ndarray]  # arm joint targets (lift + 5) for each requested TCP pose
    err: float


def _set_base(m, d, x, y, yaw):
    for j, v in (("base_x", x), ("base_y", y), ("base_yaw", yaw)):
        d.qpos[m.joint(j).qposadr[0]] = v


def plan_base(m, d, side, tcp_poses, near, ignore=(), radii=(0.30, 0.38, 0.46, 0.54),
              n_dirs=24, yaw_offsets=(0.0, 0.35, -0.35, 0.7, -0.7), keep_out=None, tol=0.006,
              touch_ok=None, stats: dict | None = None, self_collide=False, aligned_first=False):
    """Find a base pose from which `side` can reach every (pos, R) in `tcp_poses` without
    the robot overlapping anything (bodies named in `ignore`, e.g. the item, excepted).
    Pass a dict as `stats` to count why candidates were rejected (IK error or collision).
    self_collide=True also rejects arm poses where the robot's own links overlap.

    Candidates sit on rings around `near` (x, y), facing it with a few yaw offsets.
    `keep_out(x, y, yaw) -> bool` can veto base poses (e.g. over an open door).
    Returns the plan with the smallest summed IK error, or None. The fingers of `side`
    may lightly touch things at the last pose (`touch_ok`, default: those fingers).
    """
    if touch_ok is None:
        touch_ok = FINGERS[side]
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    ctrl = Controller(m, d2)
    if ctrl.pitch_arm:
        # The pitch arm is ~0.8 m long and folds badly up close: stand further back.
        radii = tuple(dict.fromkeys(round(r + dr, 3) for dr in (0.15, 0.25, 0.0) for r in radii))
    other = "l" if side == "r" else "r"
    other_lift = float(d.qpos[ctrl.qadr[other][0]])
    other_lift = other_lift if other_lift > 1.05 else 1.0  # parked higher up (planning.py), or as usual
    best = None
    near = np.asarray(near, float)[:2]
    # rings of groups of candidate ((x, y), yaw): one group per direction around `near`, its
    # yaw offsets inside; the search stops after a group once a good enough plan is found
    rings = [[[(near + r * np.array([np.cos(a), np.sin(a)]), np.arctan2(-np.sin(a), -np.cos(a)) + off)
               for off in yaw_offsets] for a in 2 * np.pi * np.arange(n_dirs) / n_dirs] for r in radii]
    if ctrl.pitch_arm:
        aligned = _pitch_aligned_bases(m, d2, ctrl, side, tcp_poses[-1])
        # Tried after the rings, not before: with aligned poses first the plate pinches
        # slipped (0 of 6 plates loaded against 6 of 6), though cutlery did better.
        # aligned_first=True: much quicker where the hand's direction has to be exact.
        rings = aligned + rings if aligned_first else rings + aligned
    for ring in rings:
        for group in ring:
            for (bx, by), yaw in group:
                if keep_out is not None and keep_out(bx, by, yaw):
                    if stats is not None:
                        stats["keep_out"] = stats.get("keep_out", 0) + 1
                    continue
                d2.qpos[:] = d.qpos
                _set_base(m, d2, bx, by, yaw)
                # both lifts up (arms clear of counters) before checking the base
                d2.qpos[ctrl.qadr[other][0]] = other_lift
                d2.qpos[ctrl.qadr[side][0]] = 1.0
                mujoco.mj_forward(m, d2)
                hits = robot_collisions(m, d2, ignore)
                if hits:
                    if stats is not None:
                        stats["base_collide"] = stats.get("base_collide", 0) + 1
                        for h in hits:
                            stats.setdefault("hits", {}).setdefault(str(h), 0)
                            stats["hits"][str(h)] += 1
                    continue
                qs, tot, ok = [], 0.0, True
                for i, (pos, R) in enumerate(tcp_poses):
                    q, err = ctrl.ik_pose(side, pos, R, iters=150)
                    if err > tol:
                        ok = False
                        if stats is not None:
                            stats[f"ik_fail_pose{i}"] = stats.get(f"ik_fail_pose{i}", 0) + 1
                            stats["best_err"] = min(stats.get("best_err", 9.0), float(err))
                        break
                    d2.qpos[ctrl.qadr[side]] = q
                    mujoco.mj_forward(m, d2)
                    last = i == len(tcp_poses) - 1
                    hits = robot_collisions(m, d2, ignore, touch_ok=touch_ok if last else (),
                                            self_collide=self_collide)
                    if hits:
                        ok = False
                        if stats is not None:
                            stats[f"collide_pose{i}"] = stats.get(f"collide_pose{i}", 0) + 1
                            for h in hits if isinstance(hits, (list, tuple, set)) else []:
                                stats.setdefault("hits", {}).setdefault(str(h), 0)
                                stats["hits"][str(h)] += 1
                        break
                    qs.append(q)
                    tot += err
                if ok and (best is None or tot < best.err):
                    best = BasePlan((bx, by, yaw), qs, tot)
            if best is not None and best.err < 2 * tol:
                return best
        if best is not None:
            return best
    return best


def _pitch_aligned_bases(m, d2, ctrl, side, pose, dists=(0.40, 0.35, 0.45, 0.30, 0.50, 0.55, 0.25, 0.60, 0.20, 0.65),
                         yaw_offsets=(0.0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4)):
    """Base poses for the pitch arm that put its shoulder-yaw axis on the vertical plane
    through the target TCP that holds the gripper's approach axis. Its yaw, three pitch
    joints and roll can then match the full pose exactly; with only five joints, a base
    pose off that plane can't (the old rings only matched it by luck). Returns rings (each one
    group) of ((x, y), yaw), most comfortable reach first, or [] when the approach is near vertical (then yaw and
    roll overlap and any base pose works)."""
    pos, R = pose
    jy, jr = ctrl.jids[side][1], ctrl.jids[side][5]
    anchor = {}  # shoulder-yaw axis xy with the base at (0, 0, yaw)
    _set_base(m, d2, 0.0, 0.0, 0.0)
    mujoco.mj_kinematics(m, d2)
    Rt = tcp_pose(m, d2, side)[1]
    col = int(np.argmax(np.abs(Rt.T @ d2.xaxis[jr])))
    sign = np.sign(Rt[:, col] @ d2.xaxis[jr]) or 1.0
    a = sign * np.asarray(R)[:, col]
    ah = a[:2]
    if np.linalg.norm(ah) < 0.25:
        return []
    ah = ah / np.linalg.norm(ah)
    head = np.arctan2(ah[1], ah[0])
    for off in yaw_offsets:
        _set_base(m, d2, 0.0, 0.0, head + off)
        mujoco.mj_kinematics(m, d2)
        anchor[off] = d2.xanchor[jy][:2].copy()
    rings = []
    for t in dists:
        q = np.asarray(pos)[:2] - t * ah  # shoulder axis behind the target along the approach
        ring = []
        for off in yaw_offsets:
            ring.append((q - anchor[off], head + off))
        rings.append([ring])
    return rings


def _path_clear(path, start, keep_out, step=0.02, ang_step=0.05) -> bool:
    """Whether every sampled base pose along the waypoint legs passes keep_out (False = free)."""
    cur = np.array(start, float)
    for p in path:
        nxt = np.array([p[0], p[1], cur[2] if p[2] is None else p[2]], float)
        nxt[2] = cur[2] + (nxt[2] - cur[2] + np.pi) % (2 * np.pi) - np.pi
        n = int(max(np.linalg.norm(nxt[:2] - cur[:2]) / step, abs(nxt[2] - cur[2]) / ang_step, 1))
        for t in np.linspace(0, 1, n + 1):
            if keep_out(*(cur + t * (nxt - cur))):
                return False
        cur = nxt
    return True


def base_path(start, x, y, yaw, clear_y: float | None = -1.0, keep_out=None):
    """Waypoints (x, y, yaw-or-None) from start=(x0, y0, yaw0) to the goal.

    Without keep_out: back out to clear_y, turn to face along x, drive, turn to yaw, drive in.
    With keep_out(x, y, yaw) -> blocked, a few orderings are tried (turn before or after the
    final approach, or a straight line) and the first whose swept poses stay clear is used.
    """
    x0, y0, yaw0 = start
    if clear_y is None or (abs(x - x0) <= 0.05 and abs(y - y0) <= 0.05):
        cands = [[(x, y, yaw)]]
    else:
        heading = 0.0 if x >= x0 else np.pi
        out = [(x0, clear_y, None), (x0, clear_y, heading), (x, clear_y, heading)]
        cands = [
            out + [(x, clear_y, yaw), (x, y, yaw)],  # turn in the clear lane, then drive in
            out + [(x, y, heading), (x, y, yaw)],  # drive in, then turn at the goal
            [(x0, clear_y, None), (x, clear_y, None), (x, clear_y, yaw), (x, y, yaw)],  # no heading turn
            [(x0, clear_y, None), (x0, clear_y, yaw), (x, clear_y, yaw), (x, y, yaw)],  # turn first
            [(x, y, yaw)],
        ]
        cands = [[p for p in c if not (p[0] == x0 and p[1] == y0 and p[2] is None)] for c in cands]
    if keep_out is None:
        return cands[0]
    for c in cands:
        if _path_clear(c, start, keep_out):
            return c
    return None


def drive_base(ctrl: Controller, x, y, yaw, clear_y: float | None = -1.0, speed=0.4, settle=0.3,
               accel=0.5, yaw_accel=1.5, keep_out=None):
    """Drive the planar base to (x, y, yaw); via (·, clear_y) waypoints when clear_y is set.

    keep_out(x, y, yaw) -> True for blocked base poses picks a waypoint ordering that avoids them
    (see base_path); ctrl.path_blocked is set when none does.
    Commanded velocity is rate limited (accel m/s^2, yaw_accel rad/s^2), as a real diff-drive
    base would be; without it the velocity actuators jerk and shake held items loose.
    """
    m, d = ctrl.m, ctrl.d
    q = lambda j: d.qpos[m.joint(j).qposadr[0]]  # noqa: E731
    start = (q("base_x"), q("base_y"), q("base_yaw"))
    pts = base_path(start, x, y, yaw, clear_y, keep_out)
    ctrl.path_blocked = pts is None  # for this drive only (it used to stay set for later drives)
    if pts is None:  # nothing clear: fall back to the default ordering, and say so
        pts = base_path(start, x, y, yaw, clear_y)
    aid = {j: m.actuator(j).id for j in ("base_x", "base_y", "base_yaw")}
    dt = m.opt.timestep
    v_prev = np.zeros(3)
    for tx, ty, tyaw in pts:
        tyaw = q("base_yaw") if tyaw is None else tyaw
        # unwrap yaw target to the nearest equivalent angle
        tyaw = q("base_yaw") + (tyaw - q("base_yaw") + np.pi) % (2 * np.pi) - np.pi
        for _ in range(int(15.0 / m.opt.timestep)):
            e = np.array([tx - q("base_x"), ty - q("base_y"), tyaw - q("base_yaw")])
            if np.linalg.norm(e[:2]) < 0.004 and abs(e[2]) < 0.006:
                break
            v = 2.0 * e
            # slow down early enough to stop within the acceleration limit
            dist = np.linalg.norm(e[:2])
            vmax = min(speed, np.sqrt(2 * accel * dist))
            n = np.linalg.norm(v[:2])
            if n > vmax:
                v[:2] *= vmax / n
            v[2] = np.clip(v[2], -min(1.0, np.sqrt(2 * yaw_accel * abs(e[2]))), min(1.0, np.sqrt(2 * yaw_accel * abs(e[2]))))
            dv = v - v_prev
            lim = np.array([accel, accel, yaw_accel]) * dt
            dv[:2] *= min(1.0, lim[0] / max(np.linalg.norm(dv[:2]), 1e-12))
            dv[2] = np.clip(dv[2], -lim[2], lim[2])
            v = v_prev + dv
            v_prev = v
            for j, vv in zip(("base_x", "base_y", "base_yaw"), v):
                d.ctrl[aid[j]] = vv
            ctrl.run(m.opt.timestep)
    for j in aid.values():
        d.ctrl[j] = 0.0
    ctrl.run(settle)


# ------------------------------------------------------------------------- gripper
def set_gripper(ctrl: Controller, side, opening, seconds=0.6):
    ctrl.set(GRIPPER[side], opening)
    ctrl.run(seconds)


def close_gripper(ctrl: Controller, side, seconds=1.2):
    """Command the fingers fully closed and let them stall on whatever is between them."""
    ctrl.set(GRIPPER[side], 0.0)
    ctrl.run(seconds)
    return float(ctrl.d.qpos[ctrl.m.joint(f"joint_{side}7r").qposadr[0]])


def finger_contacts(m, d, side, body) -> tuple[bool, bool]:
    """Whether the left / right finger touches `body` (or any body in its subtree)."""
    target = subtree(m, body)
    fl, fr = (m.body(f).id for f in FINGERS[side])
    touch = [False, False]
    for c in d.contact[: d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        for i, f in enumerate((fl, fr)):
            if (b1 == f and b2 in target) or (b2 == f and b1 in target):
                touch[i] = True
    return touch[0], touch[1]


def holding(m, d, side, body) -> bool:
    return all(finger_contacts(m, d, side, body))


# --------------------------------------------------------------------- carrying
def tcp_pose(m, d, side):
    s = m.site(f"{side}_tcp").id
    return d.site_xpos[s].copy(), d.site_xmat[s].reshape(3, 3).copy()


def grasp_transform(m, d, side, body):
    """Item pose in the TCP frame (pos, R), to keep while carrying."""
    p, R = tcp_pose(m, d, side)
    b = m.body(body).id
    return R.T @ (d.xpos[b] - p), R.T @ d.xmat[b].reshape(3, 3)


def tcp_for_item(rel, item_pos, item_R):
    """TCP pose that puts a held item (grasp transform `rel`) at (item_pos, item_R)."""
    rp, rR = rel
    R = np.asarray(item_R) @ rR.T
    return np.asarray(item_pos) - R @ rp, R


def move_tcp_pose(ctrl: Controller, side, pos, R, seconds=1.5, tol=0.01):
    if getattr(ctrl, "pitch_arm", False):
        # The pitch-arm variant's joint-space moves can swing the hand well off the
        # straight line between two nearby poses, so go there in short Cartesian steps.
        # (The stock AhaRobot keeps the single joint-space move its results came from.)
        p0 = tcp_pose(ctrl.m, ctrl.d, side)[0]
        n = int(np.clip(np.linalg.norm(np.asarray(pos) - p0) / 0.03, 1, 12))
        err = 0.0
        for k in range(1, n + 1):
            pk = p0 + (np.asarray(pos) - p0) * k / n
            q, err = ctrl._ik_once(side, pk, False, 150, None, np.asarray(R, float))  # stay on this branch
            if err > 0.01:
                q, err = ctrl.ik_pose(side, pk, R)
            ctrl.move_joints(side, q, seconds / n, transit=False)
        return err
    q, err = ctrl.ik_pose(side, pos, R)
    ctrl.move_joints(side, q, seconds)
    return err


def carry_to(ctrl: Controller, side, rel, item_pos, item_R, seconds=1.5):
    return move_tcp_pose(ctrl, side, *tcp_for_item(rel, item_pos, item_R), seconds=seconds)
