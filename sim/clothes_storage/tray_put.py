"""The robot puts a garment away on the tray it was folded on (tray_bench.py has the same with real cloth, without a robot):
right hand on the tray's fin, tray into the open drawer sloping over its front, the left hand's closed fingertips on the
garment's far edge, tray drawn out with its far end sliding along the floor, tray back on the table. Used by put_away.py --tray.

As in put_away.py the garment is a chain of plates that can't unfold, and it lies on the tray the way it has to face in the drawer.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import mujoco
import numpy as np

import put_away as pa
from tray_eyes import Sight, look_tray, real

dr, fs, g, al = pa.dr, pa.fs, pa.g, pa.al
X, Y, Z = np.eye(3)
S, P = pa.S, pa.Holder.side  # the arm with the tray, the one that presses
WALL = 0.178  # the front's top above the drawer's floor, and the tray's bar
SAG = np.radians(4)  # how much the loaded tray sags in the hand until the posts bear on the fingers; planned with
PRESS_N = 12, 25  # N, the force it presses with while the tray is drawn out: at 6 N sweaters came along by 4 cm
REACH_DOWN = 0.047  # m below `on it` to `pressing`, while the garment is held on the tray
DEEPEST = 1.6  # times REACH_DOWN: how far down the hand may follow a tray that hangs low
HOLD_N = 3, 10  # N, on the garment while the tray is in the air: enough against layers sliding down the slope, and little for the hand with the tray to bear
TRACE = False
HOLD = True  # hold the garment on the tray from before it tilts, where the left arm can
FINGER_MID = np.array([-0.006, 0, 0])  # the middle of the fingers' width (2 cm), in the hand's frame
TOO_HARD, LIFTED = 30, -0.8  # N, above this the pressing hand gives way at once: at 80 N and more trousers were pushed 8 to 11 cm sideways; how far up, times REACH_DOWN
TIPS = 4  # degrees the tray may tip under the fingertips before both hands level it again
INSIDE_HEAVY = 0.20  # first for trousers and sweaters: pressed near its far end, the tray gives way until they slide off; pressing harder makes that worse
INSIDE = 0.08, 0.13, 0.03  # m from the tray's far end, where the fingertips may hold the garment
DEEPER = 0.037  # m the pressing hand can go below where the garment's top should be
OFF, OFF_BELOW, LOW = 0.07, 0.10, 0.05  # m; OFF_BELOW: under a drawer whose handles stick out 4.5 cm, which at 7 cm caught the fold's end
ABOVE = 0.28  # the level tray comes in this far above where it will lie


@dataclass
class Plan:
    base: np.ndarray
    qs: list  # right arm: level above the drawer, sloping, down (index `down`), then drawing out
    way: list  # the tray's poses for qs
    down: int
    left: tuple  # left arm: above the garment's far edge, on it, and further down
    pick_base: np.ndarray
    q_above: np.ndarray  # above the fin, along it
    q_pick: np.ndarray  # right arm, hand at the fin on the table: like qs[0], but without the sag
    raised: float  # how far it can lift the tray off the table
    hold: list | None = None  # left arm for qs[0] to qs[down]: (fingertips on the garment, further down); None: press only once the tray is down
    grip: tuple | None = None  # for `hold`: (m to the side, m from the tray's far end, the hand's axes with the tray level, whether it tilts with the tray)


def rx(a):
    """Turns -y up by a."""
    return np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])


def reaches_over(w):
    """m the fold on the tray reaches further past the tray's far end than planned, as it lies on the table: folds land up to 1 cm off and askew."""
    far = max((w.d.geom_xpos[i] + np.abs(w.d.geom_xmat[i].reshape(3, 3)) @ w.m.geom_size[i])[1] for i in range(w.m.ngeom) if (w.m.geom(i).name or "").startswith("garment_g"))
    return float(np.clip(far - w.d.xpos[w.m.body("tray").id][1] - dr.TRAY_BEYOND, 0, 0.03))


def tray_path(w, spot):
    """[(position of the tray's far end, slope)], and the index where it lies in the drawer."""
    o, _ = w.drawer_pose(spot.drawer)
    size = dr.TYPES[w.kind][0]
    depth = dr.turned_size(size, spot.facing)[1]
    floor = o[2] + spot.z + 0.001  # what it will lie on
    front = o[1] - dr.IN_D / 2 - dr.T - 0.004
    far = min(o[1] + spot.pos[1] + depth / 2, o[1] + dr.IN_D / 2 - 0.004)
    x, y0 = o[0] + spot.pos[0], far - dr.TRAY_BEYOND
    # what the tray has to clear in front: the drawer's front, and clothes between it and the garment
    near = far - depth
    over = [(front, o[2] + WALL)]
    for it in w.home.items:
        if w.home.regions[it.region].drawer != spot.drawer:
            continue
        i = w.m.geom(f"{it.name}_g").id
        half = np.abs(w.d.geom_xmat[i].reshape(3, 3)) @ w.m.geom_size[i]
        c = w.d.geom_xpos[i]
        if c[1] + half[1] < near + 0.03 and abs(c[0] - o[0] - spot.pos[0]) < half[0] + dr.turned_size(size, spot.facing)[0] / 2:
            over.append((c[1] + half[1], c[2] + half[2] + 0.006))
    slope = lambda y: max(np.arctan2(z - floor, y - at) for at, z in over)  # noqa: E731
    back = y0 - (OFF_BELOW if spot.drawer else OFF) - reaches_over(w)  # it comes down in front of the closed drawers above, and then goes in under them
    out = [(np.array([x, back, floor + ABOVE]), a) for a in np.linspace(0, slope(back), 5)]
    out += [(np.array([x, back, floor + h]), slope(back)) for h in np.linspace(ABOVE, LOW, 8)[1:]]
    out += [(np.array([x, y, floor + LOW]), slope(y)) for y in np.linspace(back, y0, 4)[1:]]
    out += [(np.array([x, y0, floor + h]), slope(y0)) for h in np.linspace(LOW, 0, 3)[1:]]
    down = len(out) - 1
    pull = min(depth - dr.TRAY_BEYOND + 0.05, y0 - front - 0.06, *(y0 - at - 0.03 for at, _ in over[1:]))  # any further and the tray stands upright
    n = int(np.ceil(pull / 0.02))
    out += [(np.array([x, y0 - pull * k / n, floor]), None) for k in range(1, n + 1)]
    out = [(p, slope(p[1]) if a is None else a) for p, a in out]
    p, a = out[-1]
    out += [(p + 0.04 * k * Z, a) for k in (1, 2)]
    return out, down, np.array([x, far - 0.016, floor + size[2] + pa.TIP + 0.008])


def grip_in_tray(w, flip):
    """The hand in the tray's frame: at the fin, pointing down along it, the fingers on either side."""
    R = rx(w.fin_lean) @ g.tcp_frame(-Z, flip * X)
    return np.array([0, -dr.TRAY_LONG, dr.TRAY_T + dr.FIN_GRIP]) - R @ FINGER_MID, R


def set_free(w, d2, name, p, R):
    a = w.m.joint(name).qposadr[0]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(R, float).ravel())
    d2.qpos[a: a + 7] = [*p, *quat]


def hits(w, d2, tray_ok=(), cloth_ok=None):
    """What the robot touches, and what of the robot, dresser or other clothes the tray does (index-free, after mj_forward)."""
    m = w.m
    h = g.robot_collisions(m, d2, ["garment", "tray"], tol=0.001, self_collide=True)
    if h:
        return " on ".join(h[0])
    cloth = g.subtree(m, "garment")
    tray, fingers = m.body("tray").id, {m.body(f).id for f in g.FINGERS[S]}
    skip = g.subtree(m, "garment") | fingers | {tray} | {m.body(b).id for b in tray_ok}
    for c in d2.contact[: d2.ncon]:
        a, b = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if tray in (a, b):
            other = b if a == tray else a
            if other not in skip and c.dist < -0.004:
                return f"tray on {m.body(other).name or 'world'}"
        if cloth_ok is not None and (a in cloth) != (b in cloth):
            other = b if a in cloth else a
            if other != tray and other not in cloth_ok and c.dist < -0.004:
                return f"garment on {m.body(other).name or 'world'}"
    return None


def plan(w, ctrl, spot, tries=2500, seed=0):
    m = w.m
    way, down, press = tray_path(w, spot)
    why = Counter()
    d2 = mujoco.MjData(m)
    d2.qpos[:] = w.d.qpos
    g._set_base(m, d2, 0.0, pa.CLEAR_Y, np.pi / 2)  # the search for a place to stand starts in front of the dresser
    start = d2.qpos.copy()
    b, T = m.body("garment").id, w.d.xmat[m.body("tray").id].reshape(3, 3)
    lies = T.T @ (w.d.xpos[b] - w.d.xpos[m.body("tray").id]), T.T @ w.d.xmat[b].reshape(3, 3)
    inside = {m.body(f"drawer{spot.drawer}").id} | {m.body(it.name).id for it in w.home.items if w.home.regions[it.region].drawer == spot.drawer}
    start[m.joint("garment_free").qposadr[0] + 2] = 9.0  # out of the way
    c2 = al.Controller(m, d2)
    rng = np.random.default_rng(seed)
    lift = m.jnt_range[ctrl.jids[S][0]]
    table_tray = w.d.xpos[m.body("tray").id].copy()
    mid = (down + len(way)) // 2

    def put(q, k):
        d2.qpos[c2.qadr[S]] = q
        p, a = way[k]
        set_free(w, d2, "tray_free", p, rx(a))
        cloth_ok = None
        if k <= down:  # the garment rides on it
            set_free(w, d2, "garment_free", p + rx(a) @ lies[0], rx(a) @ lies[1])
            cloth_ok = inside
        else:
            d2.qpos[m.joint("garment_free").qposadr[0] + 2] = 9.0
        mujoco.mj_forward(m, d2)
        return hits(w, d2, (f"drawer{spot.drawer}",) if k >= down else (), cloth_ok)

    plain, others, last_try = None, 0, tries
    for t in range(tries):
        if t > last_try:
            break
        flip = (1, -1)[t % 2]
        fin = grip_in_tray(w, flip)[0]
        hand = [(p + rx(a) @ fin, rx(a - SAG) @ grip_in_tray(w, flip)[1]) for p, a in way]
        d2.qpos[:] = start
        q, e, good = fs.base_arm_ik(ctrl, d2, *hand[mid], rng)
        if e > 0.006 or not good:
            why["out of reach"] += 1
            continue
        g._set_base(m, d2, *q[:3])
        arm = {mid: q[3:]}
        for order in (range(mid - 1, -1, -1), range(mid + 1, len(way))):
            last = q[3:]
            for k in order:
                d2.qpos[c2.qadr[S]] = last
                new, e = c2._ik_once(S, hand[k][0], False, 60, None, hand[k][1])
                if e > 0.006 or np.abs(new[1:] - last[1:]).max() > 0.6:
                    break
                arm[k] = last = new
        if len(arm) < len(way):
            why["the tray's path"] += 1
            continue
        qs = [arm[k] for k in range(len(way))]
        if h := next((h for k, v in enumerate(qs) if (h := put(v, k))), None):
            why[f"right: {h}"] += 1
            continue
        # Nearly the same arm pose at the table: the lift and the base differ, and the tray doesn't sag yet
        d2.qpos[c2.qadr[S]] = qs[0]
        q_pick, e = c2._ik_once(S, hand[0][0], False, 80, None, grip_in_tray(w, flip)[1])
        if e > 0.006 or np.abs(q_pick[1:] - qs[0][1:]).max() > 0.7:
            why["hand level at the table"] += 1
            continue
        d2.qpos[c2.qadr[S]] = q_pick
        mujoco.mj_kinematics(m, d2)
        p, _ = g.tcp_pose(m, d2, S)
        q_pick[0] += table_tray[2] + fin[2] - p[2]
        raised = min(lift[1] - q_pick[0], 0.12)
        if q_pick[0] < lift[0] or raised < 0.03:
            why["lift too short at the table"] += 1
            continue
        up = rx(w.fin_lean) @ Z
        d2.qpos[c2.qadr[S]] = q_pick
        q_above, e = c2._ik_once(S, p + (table_tray[2] + fin[2] - p[2]) * Z + 0.10 * up, False, 300, None, grip_in_tray(w, flip)[1])
        if e > 0.002 or np.abs(q_above[1:] - q_pick[1:]).max() > 0.7:  # the posts leave little room
            why["above the fin"] += 1
            continue
        pick_base = np.r_[q[:2] + (table_tray + fin - p)[:2], q[2]]
        g._set_base(m, d2, *pick_base)
        d2.qpos[c2.qadr[S]] = q_pick
        set_free(w, d2, "tray_free", table_tray, np.eye(3))
        d2.qpos[m.joint("garment_free").qposadr[0] + 2] = 9.0
        mujoco.mj_forward(m, d2)
        if h := hits(w, d2, ("world",)):
            why[f"at the table: {h}"] += 1
            continue
        left = press_with(w, d2, c2, q[:3], qs, press, put, down, why)
        if left:
            hold, grip = follow(w, d2, c2, q[:3], qs, way, down, put) if HOLD else None, None
            if hold:
                grip = hold.pop()
                left = hold.pop(), *hold.pop()
                hold.append(left[1:])
            found = Plan(q[:3], qs, way, down, left, pick_base, q_above, q_pick, raised, hold, grip), dict(tries=t + 1)
            if hold or not HOLD:
                return found
            plain = plain or found  # good enough only if a few more tries find no way that can hold the garment too
            others += 1
            if others == 1:
                last_try = t + 500
            elif others >= 3:
                break
    if plain:
        return plain
    return None, dict(why.most_common(8))


def press_with(w, d2, c2, base, qs, press, put, down, why):
    m = w.m
    g._set_base(m, d2, *base)
    d2.qpos[c2.qadr[S]] = qs[down]
    rough = g.tcp_frame(np.array([0, 0.34, -0.94]), X), g.tcp_frame(np.array([0, 0.34, -0.94]), Y)
    if min(c2._ik_once(P, press, False, 60, s, R)[1] for R in rough for s in (None, *(("abs", p) for p in c2.seed_poses[:2]))) > 0.06:
        why["left far from it"] += 1
        return None
    for tip in np.radians((0, 20, 40, 55)):
        z = np.array([0, np.sin(tip), -np.cos(tip)])
        for turn in (0.0, np.pi / 2, np.pi / 4, -np.pi / 4):
            R = g.tcp_frame(z, np.cos(turn) * X + np.sin(turn) * Y)
            for dx, dy in ((0, 0), (0.03, 0), (-0.03, 0), (0.06, 0), (-0.06, 0), (0, -0.03), (0.03, -0.03), (-0.03, -0.03), (0, -0.06)):
                at = press + np.array([dx, dy, 0])  # nearer than the far edge only when it can't be reached
                g._set_base(m, d2, *base)
                d2.qpos[c2.qadr[S]] = qs[down]
                q1, e1 = c2._ik_search(P, at, R, 100, 0.004)
                if e1 > 0.008:
                    why["left out of reach"] += 1
                    continue
                d2.qpos[c2.qadr[P]] = q1
                q0, e0 = c2._ik_once(P, at + 0.10 * Z, False, 100, None, R)
                if e0 > 0.008 or np.abs(q0[1:] - q1[1:]).max() > 0.7:
                    why["left can't lift"] += 1
                    continue
                d2.qpos[c2.qadr[P]] = q1
                q2, e2 = c2._ik_once(P, at - DEEPER * Z, False, 100, None, R)
                if e2 > 0.008 or np.abs(q2[1:] - q1[1:]).max() > 0.4:
                    why["left can't press"] += 1
                    continue
                for ql, ks in (*((q0 + (q1 - q0) * f, [down]) for f in (0, 0.25, 0.5, 0.75)), (q1, range(down, len(qs)))):
                    d2.qpos[c2.qadr[P]] = ql
                    if h := next((h for k in ks if (h := put(qs[k], k))), None):
                        why[f"left: {h}"] += 1
                        break
                else:
                    return q0, q1, q2
    return None


def palm_near(w, d2, room=0.035):  # the tray may hang 5 to 10 degrees steeper than planned
    """Would the rest of the left hand touch the garment when the fingertips press on it? (They're 8 mm above it here.)"""
    m = w.m
    body = m.body_parentid[m.body(g.FINGERS[P][0]).id]
    hand = [i for i in range(m.ngeom) if m.geom_bodyid[i] == body and m.geom_contype[i] | m.geom_conaffinity[i]]
    ft = np.zeros(6)
    near = lambda geoms, room: any(mujoco.mj_geomDistance(m, d2, i, j, room, ft) < room for i in hand for j in geoms)  # noqa: E731
    tray = m.body("tray").id
    # beside a small piece the hand would meet the tray, before the fingertips reach the cloth
    return near([m.geom(f"garment_g{j}").id for j in range(dr.SEGMENTS)], room) or near(
        [j for j in range(m.ngeom) if m.geom_bodyid[j] == tray and m.geom_contype[j] | m.geom_conaffinity[j]], 0.008 + dr.TYPES[w.kind][0][2] + 0.005)


def follow(w, d2, c2, base, qs, way, down, put, why=None):
    """Left arm targets that hold the garment on the tray from before it tilts until it lies in the drawer:
    [(on it, pressing) for steps 0 to down], the one above it at step 0, and where on the tray and how the hand is; None if there's no way."""
    why = Counter() if why is None else why
    top = dr.TYPES[w.kind][0][2] + pa.TIP + 0.008
    wide = dr.turned_size(dr.TYPES[w.kind][0], w.tray)[0]
    # a small piece is held in its middle: near an edge the fingertips miss it, or it slips out from under them
    deep = dr.turned_size(dr.TYPES[w.kind][0], w.tray)[1] - dr.TRAY_BEYOND  # of it on the tray
    heavy = dr.TYPES[w.kind][2] > 0.3
    for inside in dict.fromkeys(min(v, deep / 2 if v == INSIDE[0] else deep - 0.03) for v in ((INSIDE_HEAVY, *INSIDE) if heavy else INSIDE)):
        for tip in np.radians((0, 20, 40, 55)):
            far = 0  # hand poses out of reach
            for turn in (0.0, np.pi / 2, np.pi / 4, -np.pi / 4):
                R0 = g.tcp_frame(np.array([0, np.sin(tip), -np.cos(tip)]), np.cos(turn) * X + np.sin(turn) * Y)
                for dx in [v for v in (0, 0.04, -0.04, 0.08, -0.08) if abs(v) <= max(0, wide / 2 - 0.02)] if far < 12 else ():  # on the garment, not beside it
                    for turns in (True, False):  # the hand tilts with the tray, or keeps its direction
                        g._set_base(w.m, d2, *base)
                        last, out = None, []
                        for k in range(down, -1, -1):
                            p, a = way[k]
                            at, n, R = p + rx(a) @ np.array([dx, -inside, top]), rx(a) @ Z, rx(a) @ R0 if turns else R0
                            d2.qpos[c2.qadr[S]] = qs[k]
                            if last is None:
                                q, e = c2._ik_search(P, at, R, 100, 0.004)
                            else:
                                d2.qpos[c2.qadr[P]] = last
                                q, e = c2._ik_once(P, at, False, 100, None, R)
                            if e > 0.008 or (last is not None and np.abs(q[1:] - last[1:]).max() > 0.6):
                                why["out of reach in the drawer" if last is None else "can't follow"] += 1
                                far += last is None
                                break
                            d2.qpos[c2.qadr[P]] = q
                            deep, e = c2._ik_once(P, at - REACH_DOWN * n, False, 100, None, R)  # the tray gives way too, about 2 cm
                            if e > 0.008 or np.abs(deep[1:] - q[1:]).max() > 0.4:
                                why["can't press"] += 1
                                break
                            if h := put(qs[k], k):
                                why[h] += 1
                                break
                            if palm_near(w, d2):
                                why["the hand itself would lean on the garment"] += 1
                                break
                            out.insert(0, (q, deep))
                            last = q
                        else:
                            above, e = c2._ik_once(P, at + 0.08 * Z, False, 100, None, R)
                            d2.qpos[c2.qadr[P]] = above
                            if e < 0.008 and np.abs(above[1:] - q[1:]).max() < 0.7 and not put(qs[0], 0):
                                return [*out, above, (dx, inside, R0, turns)]
                            why["can't lift"] += 1
    return None


def tray_lean(w):
    """Degrees the tray is away from level."""
    look_tray(w)
    return float(np.degrees(np.arccos(np.clip(w.d.xmat[w.m.body("tray").id].reshape(3, 3)[2, 2], -1, 1))))


def on_tray(w):
    """The garment's middle in the tray's frame, for the score."""
    w = real(w)
    b = w.m.body("tray").id
    return (pa.body_points(w).mean(0) - w.d.xpos[b]) @ w.d.xmat[b].reshape(3, 3)


def feel(w):
    m, d, total, f = w.m, w.d, 0.0, np.zeros(6)
    cloth, fingers = g.subtree(m, "garment"), {m.body(b).id for b in g.FINGERS[P]}
    for i in range(d.ncon):
        a, b = m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]
        if (a in fingers and b in cloth) or (b in fingers and a in cloth):
            mujoco.mj_contactForce(m, d, i, f)
            total += abs(f[0] * d.contact[i].frame[2])
    return total


def in_hand(w):
    """Where the hand is in the tray's frame now."""
    look_tray(w)
    b = w.m.body("tray").id
    T = w.d.xmat[b].reshape(3, 3)
    pos, R = g.tcp_pose(w.m, w.d, S)
    return T.T @ (pos - w.d.xpos[b]), T.T @ R


def at_fin(w, ctrl, heights, near):
    """Right arm targets, close to `near`, with the hand in the middle between the posts, `heights` above the grip, where base and tray
    are now. Stops at the first one out of reach."""
    look_tray(w)
    m, d, b = w.m, w.d, w.m.body("tray").id
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    c2 = al.Controller(m, d2)
    d2.qpos[c2.qadr[S]] = near
    mujoco.mj_kinematics(m, d2)
    T, R0 = d.xmat[b].reshape(3, 3), g.tcp_pose(m, d2, S)[1]
    mid, R = min((grip_in_tray(w, f) for f in (1, -1)), key=lambda x: np.linalg.norm(T @ x[1] - R0))
    out = []
    for up in heights:
        q, e = c2._ik_once(S, d.xpos[b] + T @ (mid + up * rx(w.fin_lean) @ Z), False, 300, None, T @ R)
        if e > 0.004 or np.abs(q[1:] - near[1:]).max() > 0.7:
            break
        d2.qpos[c2.qadr[S]] = q
        out.append(q)
    return out


def holding_level(w, ctrl, base, at, near):
    """Right arm targets, close to `near`, with the tray level at `at` as it hangs in the hand now; None if out of reach."""
    rel, Rr = in_hand(w)
    d2 = mujoco.MjData(w.m)
    d2.qpos[:] = w.d.qpos
    c2 = al.Controller(w.m, d2)
    g._set_base(w.m, d2, *base)
    d2.qpos[c2.qadr[S]] = near
    q, e = c2._ik_once(S, at + rel, False, 100, None, Rr)
    return q if e < 0.01 and np.abs(q[1:] - near[1:]).max() < 0.9 else None


def refit(w, ctrl, p, tr, ks):
    """The loaded tray sags a few degrees in the hand. Looks how it hangs and
    corrects the arm targets p.qs[k] so that the tray is where it was planned."""
    m, d = w.m, w.d
    rel, Rr = in_hand(w)
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    c2 = al.Controller(m, d2)
    g._set_base(m, d2, *p.base)
    qs = list(p.qs)
    for k in ks:
        at, a = p.way[k]
        d2.qpos[c2.qadr[S]] = p.qs[k]
        q, e = c2._ik_once(S, at + rx(a) @ rel, False, 80, None, rx(a) @ Rr)
        if e > 0.01 or np.abs(q[1:] - p.qs[k][1:]).max() > 0.6:
            tr.notes.append(f"can't correct the sagging tray at step {k} of {len(qs)} ({1000 * e:.0f} mm)")
            return p.qs
        qs[k] = q
    sag = np.degrees(np.arccos(np.clip(-Rr[2, 2], -1, 1)))
    if len(ks) == len(qs):
        tr.result["corrected_deg"] = [*tr.result.get("corrected_deg", []), round(float(sag), 1)]
    return qs


def refit_left(w, ctrl, p, k0, ks):
    """The tray hangs a few cm from where it was planned: corrects p.hold[k] by what it is off now, at step k0."""
    m, d = w.m, w.d
    b = m.body("tray").id
    at0, a0 = p.way[k0]
    off, turned = d.xpos[b] - at0, d.xmat[b].reshape(3, 3) @ rx(a0).T
    dx, inside, R0, turns = p.grip
    top = dr.TYPES[w.kind][0][2] + pa.TIP + 0.008
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    c2 = al.Controller(m, d2)
    g._set_base(m, d2, *p.base)
    for k in ks:
        at, a = p.way[k]
        T = turned @ rx(a)
        R, new = rx(a) @ R0 if turns else R0, []
        for q, deeper in zip(p.hold[k], (0, REACH_DOWN)):
            d2.qpos[c2.qadr[P]] = q
            q1, e = c2._ik_once(P, at + off + T @ np.array([dx, -inside, top - deeper]), False, 100, None, R)
            if e > 0.01 or np.abs(q1[1:] - q[1:]).max() > 0.5:
                break
            new.append(q1)
        else:
            p.hold[k] = tuple(new)


def lift_both(w, ctrl, p, tr, k, deep):
    """Brings a tray that hangs low under the fingertips back to where it should be at step k, the left hand rising with it. Returns how deep it presses then."""
    look_tray(w)
    low = p.way[k][0][2] - w.d.xpos[w.m.body("tray").id][2]
    if abs(low) < (0.015 if k else 0.006):
        return deep
    now = w.d.ctrl[ctrl.aids[S]].copy()
    p.qs = refit(w, ctrl, p, tr, range(k, len(p.qs)))
    n = max(4, int(np.ceil(abs(low) / 0.005)))
    for i in range(1, n + 1):
        both(ctrl, {S: now + i / n * (p.qs[k] - now), P: at_left(p.hold[k], deep)}, 0.1)
        step = held(feel(w), 0.0)  # the force's say
        deep = float(np.clip(deep - 0.75 * low / REACH_DOWN / n + min(step, 0.04), -0.3, DEEPEST))
    return deep


def at_left(q, deep):
    return q[0] + deep * (q[1] - q[0])


def held(n, deep):
    """How deep to press next, from the force `n` on the garment now."""
    return float(np.clip(deep + (0.08 if n < HOLD_N[0] else -min(0.3, 0.02 * (n - HOLD_N[1])) if n > HOLD_N[1] else 0.0), LIFTED, DEEPEST))


def both(ctrl, targets, seconds):
    """Both arms at once."""
    start = {s: ctrl.d.ctrl[ctrl.aids[s]].copy() for s in targets}
    n = max(1, round(seconds / 0.02))
    for i in range(1, n + 1):
        for s, q in targets.items():
            ctrl.d.ctrl[ctrl.aids[s]] = start[s] + (q - start[s]) * i / n
        ctrl.run(seconds / n)


def left_above(w, ctrl, tr, q):
    """Closes the left hand and brings it above the garment; returns where the arm was."""
    rest = w.d.qpos[ctrl.qadr[P]].copy()
    g.close_gripper(ctrl, P, seconds=0.3)
    if not pa.ArmPlanner(ctrl, timeout=20.0).move(P, q):
        tr.notes.append("no planned way for the left arm")
        ctrl.move_joints(P, q, 3.0, transit=False)
    return rest


def carry(w, ctrl, tr, p, spot):
    """From the table to the garment lying in the drawer."""
    m, d = w.m, w.d
    lifted = lambda q, dz: q + dz * np.eye(len(q))[0]  # noqa: E731
    move = lambda q, s: ctrl.move_joints(S, q, s, transit=False)  # noqa: E731
    tr.stage = "take the tray"
    t0 = d.time
    g.set_gripper(ctrl, S, dr.FIN_T / 2 + 0.015)
    move(p.q_above, 2.5)
    g.drive_base(ctrl, *p.pick_base, clear_y=pa.CLEAR_Y)
    before = on_tray(w)
    # The base stops a few mm off, more than the posts forgive: look at the handle and correct that
    way_down = at_fin(w, ctrl, (0.10, 0.05, 0.0), p.q_above)
    if len(way_down) < 3:
        tr.notes.append("can't line the hand up with the handle")
        way_down = [p.q_pick]
    for q in way_down:
        fs.go(ctrl, q, 0.6)
    p.q_pick = way_down[-1]
    g.close_gripper(ctrl, S)
    at = d.xpos[m.body("tray").id].copy()
    # The handle has up to 12 degrees of play in the fingers. Lifted straight up, the far end drops by that much as it leaves the
    # table and the garment slides off a slick tray. So first turn the hand where it is until the far end just comes up.
    def far_up():
        look_tray(w)
        return float(np.degrees(np.arcsin(d.xmat[m.body("tray").id].reshape(3, 3)[2, 1])))

    q, (rel, Rr) = p.q_pick, in_hand(w)
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    c2 = al.Controller(m, d2)
    g._set_base(m, d2, *p.pick_base)
    for turned in range(1, 31):
        if far_up() > 0.7:
            break
        d2.qpos[c2.qadr[S]] = q
        q2, e = c2._ik_once(S, at + rel, False, 100, None, rx(-np.radians(turned)) @ Rr)
        if e > 0.01 or np.abs(q2[1:] - q[1:]).max() > 0.3:
            tr.notes.append(f"can't turn the hand further than {turned - 1} deg")
            break
        q = q2
        move(q, 0.15)
    tr.result["play_deg"] = turned - 1
    steps = int(np.ceil(p.raised / 0.02))
    for i in range(1, steps + 1):  # and level it as it rises
        q = lifted(q, p.raised / steps)
        move(q, 0.4)
        for _ in range(3):
            ctrl.run(0.1)
            if tray_lean(w) < 1.5 or (level := holding_level(w, ctrl, p.pick_base, at + p.raised * i / steps * Z, q)) is None:
                break
            q = level
            move(q, 0.4)
    if g.tcp_pose(m, d, S)[0][2] < dr.TABLE_Z + dr.FIN_GRIP + 0.5 * p.raised or not g.holding(m, d, S, "tray"):
        tr.notes.append("didn't lift the tray")
        return False
    tr.result["tray_sags_deg"] = round(tray_lean(w), 1)
    g.drive_base(ctrl, p.pick_base[0], pa.CLEAR_Y, p.pick_base[2], clear_y=None, speed=0.25)
    p.qs = refit(w, ctrl, p, tr, range(len(p.qs)))  # as it hangs now, or it would tip on the way there
    move(p.qs[0], max(1.0, abs(p.q_pick[0] + p.raised - p.qs[0][0]) / 0.15))
    ctrl.run(0.3)
    p.qs = refit(w, ctrl, p, tr, range(len(p.qs)))
    move(p.qs[0], 1.0)
    g.drive_base(ctrl, p.base[0], pa.CLEAR_Y, p.base[2], clear_y=None, speed=0.3)
    g.drive_base(ctrl, *p.base, clear_y=None, speed=0.2)
    tr.result["slid_on_tray_cm"] = round(100 * float(np.linalg.norm((on_tray(w) - before)[:2])), 1)
    tr.stage = "set it in the drawer"
    p.qs = refit(w, ctrl, p, tr, range(len(p.qs)))
    deep = 0.0  # 0 to 1

    def ease(arm_at, deep):
        """Let the pressing hand give way until it no longer presses too hard. arm_at(deep): its joints."""
        while feel(w) > TOO_HARD and deep > LIFTED:
            deep = max(deep - 0.04, LIFTED)
            ctrl.move_joints(P, arm_at(deep), 0.05, transit=False)
        return deep

    if p.hold:
        rest = left_above(w, ctrl, tr, p.left[0])
        refit_left(w, ctrl, p, 0, range(p.down + 1))
        on, down_on = p.hold[0]
        ctrl.move_joints(P, on, 1.0, transit=False)
        # A light load leaves the tray loose in the right hand: it swings down under the fingertips until the handle's posts
        # bear on the fingers. So press, lift it again with both hands, and so on until it resists.
        # Level it again before it tips far enough for the garment to slide.
        for _ in range(6):
            while (n := feel(w)) < HOLD_N[0] and deep < DEEPEST and far_up() > -TIPS:
                deep = min(deep + 0.03, DEEPEST)
                ctrl.move_joints(P, on + deep * (down_on - on), 0.12, transit=False)
            deep = lift_both(w, ctrl, p, tr, 0, deep)
            if n >= HOLD_N[0]:
                break
        felt, before = [n], on_tray(w)
        for k in range(1, p.down + 1):
            deep = lift_both(w, ctrl, p, tr, k - 1, deep)  # under the fingertips the tray hangs lower: look again
            for f in (0.25, 0.5, 0.75, 1.0):  # small steps, feeling in between
                both(ctrl, {S: p.qs[k - 1] + f * (p.qs[k] - p.qs[k - 1]), P: (1 - f) * at_left(p.hold[k - 1], deep) + f * at_left(p.hold[k], deep)}, 0.125)
                felt.append(n := feel(w))
                TRACE and print('T', k, f, 'N', round(n, 1), 'deep', round(float(deep), 2), 'tray off mm', (1000 * (d.xpos[m.body('tray').id] - (1 - f) * p.way[k - 1][0] - f * p.way[k][0])).round(), flush=True)
                deep = ease(lambda v: (1 - f) * at_left(p.hold[k - 1], v) + f * at_left(p.hold[k], v), held(n, deep))  # noqa: B023
                for _ in range(12):  # never go on without a firm press: the garment would slide
                    if n >= HOLD_N[0] or deep >= DEEPEST:
                        break
                    deep = min(deep + 0.03, DEEPEST)
                    ctrl.move_joints(P, (1 - f) * at_left(p.hold[k - 1], deep) + f * at_left(p.hold[k], deep), 0.08, transit=False)
                    n = feel(w)
        tr.result |= dict(hold_N=[round(min(felt), 1), round(float(np.median(felt)), 1), round(max(felt), 1)], slid_while_lowering_cm=round(100 * float(np.linalg.norm((on_tray(w) - before)[:2])), 1))
    else:
        for q in p.qs[1:p.down + 1]:
            move(q, 0.35)
    ctrl.run(0.3)

    def off(k):  # m between the tray's far end and where it should be
        look_tray(w)
        return float(np.linalg.norm(d.xpos[m.body("tray").id] - p.way[k][0]))

    for _ in range(3):  # resting on the drawer's front it hangs differently in the hand: look again
        if off(p.down) < 0.008:
            break
        p.qs = refit(w, ctrl, p, tr, range(p.down, len(p.qs)))
        move(p.qs[p.down], 0.5)
        ctrl.run(0.2)
    tr.result["tray_off_cm"] = round(100 * off(p.down), 1)
    if not p.hold:
        rest = left_above(w, ctrl, tr, p.left[0])
    tr.stage = "press and draw the tray out"
    if not p.hold:
        ctrl.move_joints(P, p.left[1], 1.0, transit=False)
    left = p.hold[p.down] if p.hold else p.left[1:]
    press = lambda: at_left(left, deep)  # noqa: E731
    while (n := feel(w)) < PRESS_N[0] and deep < 1:  # down until it presses
        deep = min(deep + 0.06, 1)
        ctrl.move_joints(P, press(), 0.12, transit=False)
    deep = ease(lambda v: at_left(left, v), deep)
    tr.result["press_N"] = round(feel(w))
    lay = pa.body_points(real(w)).mean(0)
    for k in range(p.down + 1, len(p.qs)):
        if off(k - 1) > 0.012:
            p.qs = refit(w, ctrl, p, tr, range(k, len(p.qs)))
        move(p.qs[k], 0.25)
        n = feel(w)
        deep = np.clip(deep + (0.06 if n < PRESS_N[0] else -0.02 if n > PRESS_N[1] else 0.0), LIFTED, 1)
        ctrl.move_joints(P, press(), 0.05, transit=False)
        deep = ease(lambda v: at_left(left, v), deep)
    tr.result["drawing_out_moved_cm"] = round(100 * float(np.linalg.norm((pa.body_points(real(w)).mean(0) - lay)[:2])), 1)
    ctrl.move_joints(P, lifted(left[0], 0.10) if p.hold else p.left[0], 0.8, transit=False)
    move(lifted(p.qs[-1], min(0.08, m.jnt_range[ctrl.jids[S][0], 1] - p.qs[-1][0])), 0.6)
    g.drive_base(ctrl, p.base[0], pa.CLEAR_Y, p.base[2], clear_y=None)
    if not pa.ArmPlanner(ctrl, timeout=20.0).move(P, rest):
        ctrl.move_joints(P, rest, 3.0, transit=False)
    tr.result["laid_s"] = round(d.time - t0)
    return True


def put_back(w, ctrl, tr, p):
    """The empty tray back on the table."""
    m, d = w.m, w.d
    t0 = d.time
    tr.stage = "put the tray back"
    home = np.array([dr.TABLE_X, dr.TABLE_Y + dr.TRAY_LONG - dr.FIN_OUT, dr.TABLE_Z])
    b = m.body("tray").id
    base = np.array(p.pick_base, float)
    down = holding_level(w, ctrl, base, home + 0.002 * Z, p.q_pick)
    if down is None:
        # as it was picked up, then: move the base and the lift by what that puts the tray's middle off
        tr.notes.append("can't hold the empty tray level")
        rel, Rr = in_hand(w)
        d2 = mujoco.MjData(m)
        d2.qpos[:] = d.qpos
        g._set_base(m, d2, *base)
        d2.qpos[ctrl.qadr[S]] = p.q_pick
        mujoco.mj_kinematics(m, d2)
        pos, R = g.tcp_pose(m, d2, S)
        T = R @ Rr.T
        miss = home - (pos + T @ (np.array([0, -dr.TRAY_LONG / 2, 0]) - rel) + np.array([0, dr.TRAY_LONG / 2, 0]))
        tr.notes.append(f"{np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))):.0f} deg off level")
        base[:2] += miss[:2]
        down = p.q_pick.copy()
        down[0] = np.clip(down[0] + miss[2] + 0.01, *m.jnt_range[ctrl.jids[S][0]])
    high = down.copy()
    high[0] = min(high[0] + 0.12, m.jnt_range[ctrl.jids[S][0], 1])
    ctrl.move_joints(S, high, 2.5, transit=False)
    g.drive_base(ctrl, *base, clear_y=pa.CLEAR_Y, speed=0.3)
    ctrl.move_joints(S, down, 1.2, transit=False)
    g.set_gripper(ctrl, S, dr.FIN_T / 2 + 0.015)
    # The posts fit closely: first take the hand to the middle between them, then out along the fin, or it drags the light tray along.
    ctrl.run(0.3)
    out = at_fin(w, ctrl, (0.0, 0.03, 0.06, 0.09), d.qpos[ctrl.qadr[S]].copy())
    for q, seconds in zip(out, (0.5, 0.8, 0.6, 0.6)):
        fs.go(ctrl, q, seconds)
    if len(out) < 4:  # the arm can't follow the fin all the way: straight up with the lift, or the base would pull the tray off the table
        tr.notes.append(f"hand followed the tray's grip for {len(out)} of 4 steps")
        q = d.qpos[ctrl.qadr[S]].copy()
        q[0] = min(q[0] + 0.03 * (4 - max(len(out), 1)), m.jnt_range[ctrl.jids[S][0], 1])
        fs.go(ctrl, q, 1.5)
    g.drive_base(ctrl, p.pick_base[0], pa.CLEAR_Y, p.pick_base[2], clear_y=None)
    look_tray(w)
    off = real(w).d.xpos[b] - home  # for the score: where it really is
    tr.result["tray_back_off_cm"] = round(100 * float(np.linalg.norm(off)), 1)
    tr.result["tray_back_s"] = round(d.time - t0)
    if np.linalg.norm(off) > 0.05:
        tr.notes.append("the tray isn't back in its place")
        return False
    return True


def run(robot, seed, kind, on_step=None, eyes=False, arranged=False):
    tr = pa.Trial(robot, seed, kind)
    home = dr.random_home(seed, arranged)
    look = dr.World(seed, robot, home=home)
    look.reset(base=pa.sm.LOOK_BASE)
    pa.sm.arms_aside(look)
    smap = pa.sm.learn(look, eyes=seed if eyes else None)
    spot, why = pa.sm.choose_spot(smap, kind)
    if spot is None:
        tr.stage, tr.notes = "choose spot", [why]
        return tr
    if spot.style != "flat":
        tr.stage, tr.notes = "choose spot", ["stands on its edge: not with a tray"]
        return tr
    r = np.random.default_rng([seed, list(dr.TYPES).index(kind)])  # folds land up to 2 cm off on the tray, a little turned
    w = dr.World(seed, robot, kind, home, tray=spot.facing, lies=(r.uniform(-0.01, 0.01), r.uniform(-0.02, 0.01), np.radians(r.uniform(-4, 4))))
    start = (0.0, pa.CLEAR_Y, np.pi / 2)
    sight = None
    if eyes:  # at the table, as after folding
        start = (dr.TABLE_X - 0.05, -0.62, np.pi / 2)
        w.reset(base=start)
        sight = Sight(w, seed)
        w = sight.world
        ctrl = al.Controller(w.m, w.d, on_step=on_step and (lambda *_: on_step(w.real.m, w.real.d)))
        ctrl.run(0.5)
        sight.since = 9.0  # it has only a rough idea where it is: look whatever the way driven
        sight.eyes(ctrl)
        tr.stage = "look at the tray"
        if not sight.look_tray():
            tr.notes.append("can't see the tray")
            return tr
        if not sight.find_garment(sight.picture_empty()):
            tr.notes.append("can't see the garment")
            return tr
        view = smap.views[spot.drawer]
        sight.put_items(spot.drawer, view.seen)
        sight.opened[spot.drawer] = dr.OPEN
        sight._places()
    else:
        w.reset(base=start)
        w.open_now(spot.drawer)
        ctrl = al.Controller(w.m, w.d)
    tr.stage = "plan"
    t0 = time.time()
    if not eyes:
        g.close_gripper(ctrl, P)
        w.open_now(spot.drawer)
    p, st = plan(w, ctrl, spot)
    tr.result["plan_wall_s"] = round(time.time() - t0)
    if p is None:
        tr.notes.append(f"no way found: {st}")
        return tr
    tr.result |= dict(holds=bool(p.hold), inside_cm=p.grip and round(100 * p.grip[1]), plan_tries=st["tries"], spot=[round(float(v), 3) for v in (*spot.pos, spot.z)], facing=spot.facing, on=spot.on, drawer=spot.drawer)
    if sight:
        sight.opened[spot.drawer] = 0.0
        sight._places()
    else:
        w.reset(base=start)
        ctrl = al.Controller(w.m, w.d, on_step=on_step)
    ctrl.run(0.5)
    if not pa.open_drawer(w, ctrl, spot.drawer, tr):
        return tr
    if sight:  # not quite as far out as planned for
        short = (dr.OPEN - sight.opened[spot.drawer]) * Y
        p.base = p.base + short
        p.way = [(at + short, a) for at, a in p.way]
    truth = real(w)
    before = (pa.others(truth), truth.d.qpos[w.m.joint(f"drawer{spot.drawer}").qposadr[0]])
    if not carry(w, ctrl, tr, p, spot):
        return tr
    back = put_back(w, ctrl, tr, p)
    ok = pa.judge(truth, spot, before, tr)
    closed = pa.close_drawer(w, ctrl, spot.drawer, tr)
    if sight:
        closed = closed and truth.d.qpos[truth.m.joint(f"drawer{spot.drawer}").qposadr[0]] < 0.03
        back = back and np.linalg.norm(truth.d.xpos[truth.m.body("tray").id] - [dr.TABLE_X, dr.TABLE_Y + dr.TRAY_LONG - dr.FIN_OUT, dr.TABLE_Z]) < 0.05
        tr.result |= sight.summary()
    tr.result |= dict(closed=bool(closed), seconds=round(w.d.time))
    tr.stage = "done"
    tr.success = ok and closed and back
    return tr
