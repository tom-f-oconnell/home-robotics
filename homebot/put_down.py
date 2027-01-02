"""Ending a chore early: whatever the hands hold is put down safely, the arms fold, and the person hears what lies where.

One routine for every chore (docs/safety.md, "ending a chore"). It starts when Controller.step raises StopChore, because somebody pressed Abort in
the app or the battery is down to its reserve. The robot then stands still and can be anywhere in a motion, so nothing of the chore's own plans counts.

    told = end_early(ctx, task, "asked")          # [{"thing", "where", "how"}], in the order it was done

For each hand that holds something:

1. What stands on the floor or hangs on a hinge (a chair, a door, a tap) is let go.
2. What the chore itself would put away in its own holder (a wand, a mop, a scoop) goes there, by the chore's own step, if that works.
3. Everything else goes onto the nearest clear flat top, and if there is none onto the floor. The arm keeps the shape it has: the base drives the
   thing over the free spot and the lift lowers it until it touches. So a cup stays as level as it was, whatever way the hand holds it.
4. If nowhere is clear, the robot holds still, calls for the person and keeps looking.

A chore can ask for something to be done first (a tap shut, a jug levelled): `ctx.memory["make_safe"]["tap"] = function`, taken out again when it's over.
"""

from __future__ import annotations

import numpy as np

from .core import SKILLS, run_skill

ROOM, TIGHT = 0.06, 0.025  # m round the thing that has to be free, at first and if there is no such place
ABOVE = 0.08  # m over the top while driving to it
SPEED = 0.06  # m/s downwards, the last bit
FAR = 4.0  # m: no further than this
OWN_WAY = ("put_back_tool", "hang_up_tool", "hang_tool", "slide_back", "drop_used_cloth", "seat_on_fixture")  # steps that put a thing into its holder
HIGHEST, LOWEST = 1.35, 0.25  # m: tops between these
NOT_ON = ("chair", "stool",  # small, easily pushed, and somebody sits down on them: a bottle rolled off one
          "printer", "heatbed", "stove", "cooktop", "burner")  # hot, or moving


def held_now(ctx) -> dict:
    """{root body: [hands]} of loose things between the fingers, by touch."""
    import hands as H

    r = ctx.robot
    d, m, h = r.d, r.m, H.of(r.m)
    loose, out = h.held(d), {}
    if not loose:
        return out
    b = m.geom_bodyid[d.contact.geom[:d.ncon]]
    for hand, s in (("right", "r"), ("left", "l")):
        for root in {int(m.body_rootid[y]) for x, y in np.r_[b, b[:, ::-1]].tolist() if x in h.fingers[s]} & loose:
            out.setdefault(root, []).append(hand)
    return out


def _bodies(ctx, item):
    try:
        return ctx.world.bodies(item)
    except KeyError:  # a place, not a thing
        return []


class Held:
    """A thing in one or both hands, as points that move with the hand."""

    def __init__(self, ctx, root, hands):
        self.ctx, self.root, self.hands = ctx, root, hands
        self.m, self.d = ctx.robot.m, ctx.robot.d
        self.bodies = [b for b in range(self.m.nbody) if int(self.m.body_rootid[b]) == root]
        self.geoms = [i for i in range(self.m.ngeom) if int(self.m.geom_bodyid[i]) in self.bodies and (self.m.geom_contype[i] or self.m.geom_conaffinity[i])]
        item = next((i for i in ctx.tools.items if root in {int(self.m.body_rootid[self.m.body(n).id]) for n in _bodies(ctx, i)}), None)
        self.item = item
        self.name = (ctx.tools.get(item).get("name") if item else None) or " ".join(w for w in self.m.body(root).name.split("_") if not w.isdigit())

    def points(self) -> np.ndarray:
        from .simple_env import _geom_points

        if not hasattr(self, "_p"):
            rng = np.random.default_rng(0)
            self._p = {i: _geom_points(self.m, i, 40, rng) for i in self.geoms}
        return np.vstack([q @ self.d.geom_xmat[i].reshape(3, 3).T + self.d.geom_xpos[i] for i, q in self._p.items() if len(q)])

    @property
    def names(self):
        return tuple(self.m.body(b).name for b in self.bodies)


def tops(ctx) -> list:
    """(name, middle (x, y, z), half sizes, turn) of the flat tops: those the house list knows, and the upper faces of fixed boxes."""
    import mujoco

    r, out = ctx.robot, []
    for i, t in ctx.tools.items.items():
        if "top" in t:
            out.append((t.get("name", i), np.array(t["top"]["center"], float), np.array(t["top"]["half_size"][:2], float), float(t["top"].get("yaw", 0.0))))
    m, d = r.m, r.d
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or m.body_weldid[b] != 0 or not m.geom_contype[g] or r.describe_body(b) is not None:
            continue
        R, s, p = d.geom_xmat[g].reshape(3, 3), m.geom_size[g], d.geom_xpos[g]
        if abs(R[2, 2]) < 0.999 or min(s[:2]) < 0.10 or not LOWEST < p[2] + s[2] < HIGHEST:
            continue
        c = np.array([p[0], p[1], p[2] + s[2]])
        if not any(abs(c[2] - q[1][2]) < 0.01 and np.hypot(*(c - q[1])[:2]) < 0.1 for q in out):
            name = (b and m.body(b).name) or m.geom(g).name or "surface"  # body 0 is the "world"
            name = ctx.memory.get("top_names", {}).get(name, name)
            out.append((" ".join(w for w in name.split("_") if not w.isdigit()), c, s[:2].copy(), float(np.arctan2(R[1, 0], R[0, 0]))))
    return [t for t in out if LOWEST < t[1][2] < HIGHEST and not any(w in t[0].lower() for w in NOT_ON)]


def _others(ctx, mine):
    """Points of everything solid that isn't the robot or the thing itself: (n, 3)."""
    from .simple_env import _geom_points

    m, d, r = ctx.robot.m, ctx.robot.d, ctx.robot
    if not hasattr(r, "_all_points"):
        rng = np.random.default_rng(0)
        r._all_points = {}
        for g in range(m.ngeom):
            if (m.geom_contype[g] or m.geom_conaffinity[g]) and r.describe_body(int(m.geom_bodyid[g])) is None and m.geom_type[g] != 0:
                big = float(max(m.geom_rbound[g], 0.01))
                r._all_points[g] = _geom_points(m, g, int(np.clip(60 * (big / 0.1) ** 2, 40, 1500)), rng)
    return np.vstack([np.zeros((0, 3)), *(q @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, q in r._all_points.items() if g not in mine and len(q))])


def spots(ctx, held: Held, step=0.06, about=ROOM):
    """[(name, height, move (3,), turn)]: where the thing could go, nearest first. move and turn take the thing (and with it the robot) there from where it
    is now, turning about the thing's middle."""
    r = ctx.robot
    P = held.points()
    mid = (P.min(0) + P.max(0)) / 2
    bx, by, _ = r.base_pose()
    O = _others(ctx, set(held.geoms))
    low = P[P[:, 2] < P[:, 2].min() + 0.10]  # what comes near the top; the rest only has to miss what stands higher
    out = []

    def clearance(z):
        """How far (m) each 2 cm square is from whatever stands higher than z there."""
        from scipy.ndimage import distance_transform_edt

        near = O[(O[:, 2] > z + 0.01) & (O[:, 2] < z + 0.5) & (np.abs(O[:, :2] - [bx, by]) < FAR + 1.5).all(1), :2]
        grid = np.ones((int((2 * FAR + 4) / 0.02),) * 2, bool)
        ij = np.floor((near - [bx - FAR - 2, by - FAR - 2]) / 0.02).astype(int)
        grid[ij[:, 0], ij[:, 1]] = False
        return distance_transform_edt(grid) * 0.02 if len(near) else np.full(grid.shape, 9.0)

    flat = low[:: max(1, len(low) // 150), :2] - mid[:2]
    whole = P[:: max(1, len(P) // 150), :2] - mid[:2]  # all of it has to be over a top: what sticks out past the edge, such as a long handle, tips it off

    def free(room, c, turn):
        co, si = np.cos(turn), np.sin(turn)
        Q = flat @ np.array([[co, si], [-si, co]]) + c
        ij = np.floor((Q - [bx - FAR - 2, by - FAR - 2]) / 0.02).astype(int).clip(0, room.shape[0] - 1)
        return Q, bool((room[ij[:, 0], ij[:, 1]] > about).all())

    places = [(n, c, h, y) for n, c, h, y in tops(ctx)]
    for name, c, half, yaw in places:
        if np.hypot(c[0] - bx, c[1] - by) - np.hypot(*half) > FAR:
            continue
        ax = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        found, room = [], clearance(float(c[2]))
        for u in np.arange(-half[0] + 0.03, half[0], step):
            for v in np.arange(-half[1] + 0.03, half[1], step):
                xy = c[:2] + np.array([u, v]) @ ax
                for turn in np.arange(8) * np.pi / 4:
                    Q, ok = free(room, xy, turn)
                    L = (whole @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]]) + xy - c[:2]) @ ax.T
                    if ok and (np.abs(L) < half - 0.015).all():
                        found.append((float(np.hypot(xy[0] - bx, xy[1] - by)), name, float(c[2]), xy, turn))
        found.sort(key=lambda f: f[0])
        out += found[:: max(1, len(found) // 200)][:200]
    out.sort(key=lambda f: f[0])
    floor, room = [], clearance(0.0)
    for rad in np.arange(0.4, 2.6, 0.2):
        for a in np.arange(0, 2 * np.pi, 0.5):
            xy = np.array([bx + rad * np.cos(a), by + rad * np.sin(a)])
            for turn in np.arange(4) * np.pi / 2:
                if free(room, xy, turn)[1]:
                    floor.append((rad, "the floor", 0.0, xy, turn))
    return [(n, z, np.array([xy[0] - mid[0], xy[1] - mid[1]]), turn, mid) for _, n, z, xy, turn in out + floor[::3]]


def _raise(ctx, hands, by) -> bool:
    """All these arms straight up together, as one: what two hands hold stays level."""
    r = ctx.robot
    qs, far = {}, by
    for h in hands:
        q = r.arm_joints(h)
        top = float(r.m.jnt_range[r.ctrl.jids[h[0]][0]][1]) - 0.005
        far = min(far, top - q[0])
        qs[h] = q
    if far < 1e-3:
        return by < 1e-3
    r.move_joint_targets({h: np.r_[q[0] + far, q[1:]] for h, q in qs.items()}, max(0.5, 1.6 * far / 0.2))
    r.wait(0.2)
    return far > by - 1e-3


def _lower(ctx, hands, by, lag=0.010):
    """Down with the lifts until something holds the arms up, at most `by` and 2 cm more. Returns how far."""
    r, dt = ctx.robot, 0.01
    a = {h: r.ctrl.aids[h[0]][0] for h in hands}
    q = {h: r.ctrl.qadr[h[0]][0] for h in hands}
    lo = {h: float(r.m.jnt_range[r.ctrl.jids[h[0]][0]][0]) for h in hands}
    sag = {h: float(r.d.qpos[q[h]] - r.d.ctrl[a[h]]) for h in hands}
    gone = 0.0
    while gone < by + 0.02:
        v = 0.18 if gone < by - 0.06 else SPEED
        if any(r.d.ctrl[a[h]] - v * dt < lo[h] for h in hands):
            break
        for h in hands:
            r.d.ctrl[a[h]] -= v * dt
        r.ctrl.run(dt)
        gone += v * dt
        if gone > by - 0.05 and any(r.d.qpos[q[h]] - r.d.ctrl[a[h]] - sag[h] > lag + (0.01 if v > SPEED else 0) for h in hands):
            break
    for h in hands:  # stop pressing
        r.d.ctrl[a[h]] = r.d.qpos[q[h]] - sag[h]
    r.wait(0.3)
    return gone


def _let_go(ctx, hands, up=0.0):
    r = ctx.robot
    for h in hands:
        r.set_gripper(h, min(r.max_opening, r.gripper_opening(h) + 0.05), 0.8)
    r.wait(0.3)
    if up:
        _raise(ctx, hands, up)
    held = ctx.memory.get("held", {})
    for h in hands:
        held.pop(h, None)
        ctx.memory.get("tool_in_hand", {}).pop(h, None)


def _forget_plans(ctx):
    """The motion it was in is over: nothing that was worked out for it holds any more."""
    r = ctx.robot
    r.planned.clear()
    r._carrying, r._rolling, r.last_drive = (), np.zeros(3), {}
    for j in ("base_x", "base_y", "base_yaw"):
        r.d.ctrl[r.m.actuator(j).id] = 0.0
    for s in "rl":  # hold what it has, not where it was going
        for a, q in zip(r.ctrl.aids[s], r.ctrl.qadr[s]):
            if abs(r.d.ctrl[a] - r.d.qpos[q]) > 0.03:
                r.d.ctrl[a] = r.d.qpos[q]
    r.wait(0.2)


def put_down(ctx, held: Held, tries=40, about=ROOM):
    """Onto the nearest clear top, or the floor, with so much room about it. Returns where, or None."""
    r, hands = ctx.robot, held.hands
    P = held.points()
    need = 0.0
    found = spots(ctx, held, about=about)
    for name in dict.fromkeys(n for n, *_ in found):
        there, tried = [s for s in found if s[0] == name], 0
        z = there[0][1]
        bottom = float(held.points()[:, 2].min())
        need = z + ABOVE - bottom
        if need > 0 and not _raise(ctx, hands, need):
            continue  # the lift doesn't reach that high with this arm shape
        bottom = float(held.points()[:, 2].min())
        b = np.array(r.base_pose())
        for _, _, move, turn, mid in there:
            now = held.points()
            at = (now.min(0) + now.max(0))[:2] / 2
            goal_xy = mid[:2] + move
            c, s = np.cos(turn), np.sin(turn)
            d = b[:2] - at
            goal = (float(goal_xy[0] + c * d[0] - s * d[1]), float(goal_xy[1] + s * d[0] + c * d[1]), float((b[2] + turn + np.pi) % (2 * np.pi) - np.pi))
            if r.keep_out is not None and r.keep_out(*goal):
                continue
            if any(v < 0.01 for v in r.near_things(goal, held.names).values()):
                continue
            tried += 1
            if tried > tries:  # what comes now is slow to work out
                break
            down = bottom - z
            qs = {h: r.arm_joints(h) for h in hands}
            if any(q[0] - down + 0.02 < float(r.m.jnt_range[r.ctrl.jids[h[0]][0]][0]) for h, q in qs.items()):
                continue
            if not all(r._arm_path_clear(h, [np.r_[q[0] - down + 0.02, q[1:]]], n=6, base=goal, held=held.names) for h, q in qs.items()):
                continue
            if not r.drive_to(*goal, carried=held.names):
                continue
            _lower(ctx, hands, float(held.points()[:, 2].min()) - z)
            top = float(held.points()[:, 2].max())
            _let_go(ctx, hands, max(0.12, top - min(r.tcp_pose(h)[0][2] for h in hands) + 0.08))
            r.wait(0.7)
            if z > 0 and float(held.points()[:, 2].min()) < z - 0.05:
                return "the floor" if float(held.points()[:, 2].min()) < 0.05 else f"fell off the {name}"
            return name
    return None


def _still_stands(ctx, root) -> bool:
    """Whether the hand has only just closed on it: it is where it was when the chore began, and something holds it up."""
    m, d = ctx.robot.m, ctx.robot.d
    j = m.body_jntadr[root]
    if j < 0 or m.jnt_type[j] != 0:
        return False
    q0, q = (a[m.jnt_qposadr[j]:][:7] for a in (m.qpos0, d.qpos))
    if np.linalg.norm(q[:3] - q0[:3]) > 0.008 or abs(float(q[3:] @ q0[3:])) < np.cos(np.radians(4) / 2):
        return False
    for g in d.contact.geom[:d.ncon]:
        a, b = (int(m.body_rootid[m.geom_bodyid[x]]) for x in g)
        if root in (a, b) and ctx.robot.describe_body(b if a == root else a) is None:
            return True
    return False


def _draw_in(ctx, held, tries=24) -> bool:
    """One arm that is stretched out to the side or behind the robot has hardly any way down from there. So the hand comes round to the front, with the thing
    turned only about the upright axis: what is level stays level."""
    import mujoco
    from aharobot_utils import Controller
    from grasping import rot_about

    r, hand = ctx.robot, held.hands[0]
    if len(held.hands) != 1:
        return False
    d2 = mujoco.MjData(r.m)
    d2.qpos[:] = r.d.qpos
    mujoco.mj_kinematics(r.m, d2)
    c, (bx, by, yaw), (p, R) = Controller(r.m, d2), r.base_pose(), r.tcp_pose(hand)
    lo, hi = r.m.jnt_range[r.ctrl.jids[hand[0]]].T
    now, out = r.arm_joints(hand), []
    side = -1 if hand == "right" else 1
    for seed in r.arm_shapes(hand, 4):
        for turn in np.arange(12) * np.pi / 6:
            for x, y in ((0.40, 0.10), (0.50, 0.20)):
                at = np.array([bx, by, 0.0]) + rot_about([0, 0, 1.0], yaw) @ [x, side * y, p[2]]
                q, e = c._ik_once(hand[0], at, False, 60, ("cmd", np.asarray(seed, float)), rot_about([0, 0, 1.0], turn) @ R)
                if e < 0.01 and (q >= lo).all() and (q <= hi).all():
                    out.append((float(np.abs(q[1:] - now[1:]).sum()), q))
    return any(r.arm_to(hand, q, timeout=2.0) for _, q in sorted(out, key=lambda o: o[0])[:tries:3])


def _patiently(ctx, f, *args, tell=lambda text: None):
    """Does f, and again as often as an animal keeps the arms from moving."""
    from .animals import CatInTheWay

    while True:
        try:
            return f(ctx, *args)
        except CatInTheWay:
            tell("A pet is in the way of the arms")
            ctx.robot.wait(5.0)


def end_early(ctx, task=None, why="asked", tell=lambda text: None) -> list:
    """Make things safe, empty the hands, fold the arms."""
    _forget_plans(ctx)
    for name, f in list(ctx.memory.get("make_safe", {}).items()):
        _patiently(ctx, lambda ctx, f=f: f(), tell=tell)
    out, r = [], ctx.robot
    for root, hands in held_now(ctx).items():
        h = Held(ctx, root, hands)
        low = float(h.points()[:, 2].min())
        if low < 0.02 and len(hands) == 2 or _still_stands(ctx, root):  # a chair that is being moved stands on the floor
            _let_go(ctx, hands, 0.05)
            out.append({"thing": h.name, "item": h.item, "where": "where it stood", "how": "let go"})
            continue
        step = own_way(ctx, task, h)
        if step is not None:
            again = step.get("on_fail")
            for k in range(2 + (again.get("retry", 0) if isinstance(again, dict) else 0)):
                if k == 1:  # it may have begun in the middle of something, too low or too near to get past
                    _patiently(ctx, _raise, hands, 0.10, tell=tell)
                res = run_skill(ctx, step["skill"], dict(step.get("args", {})))
                if res.ok or root not in held_now(ctx):
                    break
                _forget_plans(ctx)
            if res.ok and root not in held_now(ctx):
                out.append({"thing": h.name, "item": h.item, "where": "in its place", "how": step["skill"]})
                continue
            _forget_plans(ctx)
            if root not in held_now(ctx):
                out.append({"thing": h.name, "item": h.item, "where": None, "how": "dropped"})
                continue
        r.wait(0.1)
        _patiently(ctx, _raise, hands, 0.10, tell=tell)  # out of whatever it is in
        where = _patiently(ctx, put_down, h, tell=tell)
        if where is None and _patiently(ctx, _draw_in, h, tell=tell):
            where = _patiently(ctx, put_down, h, tell=tell)
        if where is None:  # a full counter: closer to what stands there
            where = _patiently(ctx, put_down, h, 40, TIGHT, tell=tell)
        while where is None:
            tell(f"There is no clear place for the {h.name}")
            r.wait(10.0)
            if root not in held_now(ctx):
                break
            where = _patiently(ctx, put_down, h, tell=tell)
        out.append({"thing": h.name, "item": h.item, "where": where, "how": "put down" if where else "taken or dropped"})
    for h in r.hands:  # a handle, a door, a lid: let go of it
        if r.gripper_opening(h) < 0.02:
            r.set_gripper(h, 0.04, 0.5)
    ctx.memory["held"] = {}
    if not run_skill(ctx, "tuck_arms", {}).ok:  # something is in the way: a bit back, as chores do before they fold them
        run_skill(ctx, "back_away", {"distance": 0.35, "at_least": 0.0})
        run_skill(ctx, "tuck_arms", {"planned": True})
    return out


def own_way(ctx, task, held):
    """The chore's own step that puts this thing into its holder, or None."""
    if not task or held.item is None:
        return None

    def plain(steps):
        for s in steps:
            yield from plain(s["steps"]) if "for_each" in s else (s,)

    return next((s for s in plain(task.get("steps", [])) if s["skill"] in OWN_WAY and s["skill"] in SKILLS and held.item in s.get("args", {}).values()
                 and not s.get("args", {}).get("spot")), None)


def said(told) -> str:
    """For the phone: "Sock on the coffee table. Mug on the floor."."""
    parts = []
    for t in told:
        name = t["thing"][:1].upper() + t["thing"][1:]
        parts.append(f"{name} {t['where'] if t['where'] and t['where'].startswith(('in ', 'where ', 'fell ')) else 'on ' + _the(t['where']) if t['where'] else 'was dropped or taken: look before you walk there'}.")
    return " ".join(parts) or "Its hands were empty."


def _the(where):
    return where if where.startswith("the ") else "the " + where
