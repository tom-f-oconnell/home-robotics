"""Folding the arms in front of the robot, and lowering them, so that it fits through a doorway.

With both elbows out tall_onepost is 97 cm wide, its base 55 cm. Home doorways are often 76 to 81 cm (30 to 32 in).
robot.drive_to() and path_to() use this by themselves when the arms are what is in the way (AhaRobotSim._folded_way).
An arm that carries something only turns about its upright joints, so what it holds stays as level as it is.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "robot/aharobot"))
import grasping as g  # noqa: E402
import hands as lows  # noqa: E402

SPARE = 0.05  # m: a fold has to make the robot at least this much narrower to be worth it
TOP = 1.96  # m: nothing on an arm stays higher than this; doorways are about 2.03 m (80 in) high
TRIES = 1500  # arm shapes looked at per arm
SIDE = {"right": "r", "left": "l"}


def _points(m, d, geoms):
    """Corners of geoms in the world: a mesh's own, else those of its box."""
    out = []
    for i in geoms:
        if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[i]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        else:
            a = m.geom_aabb[i]
            v = a[:3] + a[3:] * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        out.append(v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i])
    return np.vstack(out)


def _solid(m, bodies):
    return [i for i in range(m.ngeom) if m.geom_bodyid[i] in bodies and (m.geom_contype[i] or m.geom_conaffinity[i])]


def held_by(robot, carried=()) -> dict | None:
    """{hand: names of the loose things it carries}; None if both hands hold one thing, which can't be folded in."""
    m, d = robot.m, robot.d
    H = lows.of(m)
    names = set(carried) | {m.body(b).name for b in H.held(d)}
    fingers = {h: {m.body(f).id for f in g.FINGERS[SIDE[h]]} for h in robot.hands}
    out = {h: [] for h in robot.hands}
    pairs = [tuple(m.geom_bodyid[c].tolist()) for c in d.contact.geom[:d.ncon]]
    for n in names:
        own = g.subtree(m, n)
        on = [h for h in robot.hands if any((a in own and b in fingers[h]) or (b in own and a in fingers[h]) for a, b in pairs)]
        if len(on) > 1:
            return None
        if not on:  # it lies on or hangs from something: it goes with the nearest hand, if it is near one
            at = d.xpos[m.body(n).id]
            h = min(robot.hands, key=lambda k: np.linalg.norm(robot.tcp_pose(k)[0] - at))
            on = [h] if np.linalg.norm(robot.tcp_pose(h)[0] - at) < 0.5 else []
        for h in on:
            out[h].append(n)
    return out


def shapes(robot, carried=()) -> dict | None:
    """{hand: joint targets} that make the robot about as wide as its base and no higher than TOP, or None if it is already, or the arms
    can't do much about it. The lifts only go down if something is too high. The two wrist joints that could tip what a hand holds stay
    as they are. Arms that fold in an upright plane are only lowered: they aren't what makes the robot wide."""
    held = held_by(robot, carried)
    if held is None:
        return None
    m, d, c = robot.m, robot.d, robot.ctrl
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    g._set_base(m, d2, 0.0, 0.0, 0.0)
    mujoco.mj_kinematics(m, d2)
    arms = {h: g.subtree(m, f"link_{SIDE[h]}1") for h in robot.hands}
    rest = g.robot_bodies(m) - set().union(*arms.values())
    base = float(np.abs(_points(m, d2, _solid(m, rest))[:, 1]).max())
    rng, near, wide, low = np.random.default_rng(0), {}, 0.0, {}  # wide: how far the arms stick out past the base now
    for h in robot.hands:
        s = SIDE[h]
        geoms, adr = _solid(m, arms[h]), c.qadr[s]
        now = np.array([d.ctrl[a] for a in c.aids[s]])
        lo, hi = m.jnt_range[c.jids[s]].T
        # what it holds, in the hand's own frame
        tp, tR = robot.tcp_pose(h)
        things = [i for n in held[h] for i in _solid(m, g.subtree(m, n))]
        item = (_points(m, d, things) - tp) @ tR if things else None

        def extent(q):
            d2.qpos[adr] = q
            mujoco.mj_kinematics(m, d2)
            pts = _points(m, d2, geoms)
            if item is not None:
                p, R = g.tcp_pose(m, d2, s)
                pts = np.vstack([pts, p + item @ R.T])
            return max(float(np.abs(pts[:, 1]).max()) - base, 0.0), float(pts[:, 0].max()), float(pts[:, 2].max())

        out0, _, top = extent(now)
        if top > TOP:
            now[0] = max(now[0] - (top - TOP), lo[0])
            low[h] = now
        d2.qpos[adr] = now
        if robot.folding_arms:
            continue
        wide = max(wide, out0)
        found = []
        for _ in range(TRIES):
            q = now.copy()
            q[1:4] = rng.uniform(lo[1:4] + 0.02, hi[1:4] - 0.02)
            out, front, _ = extent(q)
            found.append((10 * out + front + 0.05 * float(np.abs(q - now).sum()), out, q))
        found.sort(key=lambda f: f[0])
        near[h] = found[:25]
        d2.qpos[adr] = now
    if wide < SPARE or robot.folding_arms:
        return low or None
    hands, best = list(robot.hands), None
    combos = sorted(((a[0] + b[0], i, j) for i, a in enumerate(near[hands[0]]) for j, b in enumerate(near[hands[1]])), key=lambda v: v[0])
    for _, i, j in combos:
        pick = {hands[0]: near[hands[0]][i], hands[1]: near[hands[1]][j]}
        for h, f in pick.items():
            d2.qpos[c.qadr[SIDE[h]]] = f[2]
        if min(g.self_gap(m, d2, SIDE[h]) for h in hands) >= g.SELF_ROOM - 1e-6:
            best = pick
            break
    if best is None or max(f[1] for f in best.values()) > wide - SPARE:
        return low or None
    return {h: f[2] for h, f in best.items()}
