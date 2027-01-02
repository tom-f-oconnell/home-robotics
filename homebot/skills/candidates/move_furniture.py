"""Candidate: drag a chair (or another light piece of furniture with a back) somewhere else,
holding it with both hands. By Claude in the project thread, 2026-12-30."""

import numpy as np

from homebot import coverage
from homebot.core import Check, SkillResult, skill
from homebot.eyes import look, sees
from homebot.skills.candidates.mopping import find_place
from homebot.skills.manipulation import drive, grasp_tcp, holding_checks, item_bodies, wrists_apart


def _wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def _yaw(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _back(b, d):
    return b[0] - d * np.cos(b[2]), b[1] - d * np.sin(b[2]), b[2]


@skill(start="both hands are empty; the way there is dry and wide enough for the robot with the item in front of it",
       success="the item stands on the spot, upright, and both hands are empty",
       recovery="look where it stands now and try again from there", hands="two", status="candidate", tags=("floor", "furniture", "move"))
def move_furniture(ctx, item: str, spot: str, left_point: str = "back_left", right_point: str = "back_right", speed: float = 0.2,
                   tolerance: float = 0.05, lift: float = 0.015):
    """Take a chair by the top edge of its back with both hands, pull it straight out, drive it to
    one of its `spots` in the tool list (facing any way, if the spot has no yaw_deg) along a route planned for robot and chair together, slide
    it in, let go and back away."""
    r = ctx.robot
    room, hall = ctx.memory["env"].props["room"], ctx.memory["env"].props["hall"]
    entry = ctx.tools.get(item)
    goal, half = entry["spots"][spot], entry["half_size_m"]
    tolerance = goal.get("tolerance_m", tolerance)
    find_place(ctx, anyway=True)  # where the robot stands, and then where the item is
    look(ctx, item)
    p, R = ctx.world.pose(item)
    if sees(ctx):
        room.move(item, p[:2], _yaw(R))
    if np.hypot(*(p[:2] - np.array(goal["pos"][:2]))) < tolerance and abs(_wrap(_yaw(R) - np.radians(goal.get("yaw_deg", np.degrees(_yaw(R)))))) < np.radians(5):
        return SkillResult.from_checks([Check("item_on_spot", True, "it stood there already", None, "sim_state", real_robot="head camera")], "move:")
    pts = wrists_apart(ctx, {"left": grasp_tcp(ctx, item, left_point), "right": grasp_tcp(ctx, item, right_point)})
    targets = {h: [(p + [0, 0, 0.10], R), (p, R)] for h, (p, R) in pts.items()}
    p0, R0 = ctx.world.pose(item)
    mid = np.mean([p for p, _ in pts.values()], axis=0)
    bare = room.without(item)
    for name, foot in ctx.memory["env"].props.get("standing", {}).items():  # other things on the floor, such as the mop
        bare.add_footprint(name, *foot)
    low = [q for rs in bare.footprints(legs=True).values() for q in rs] + [(tuple(b.center[:2]), tuple(b.half[:2]), b.yaw) for b in bare.walls()]

    def carry_box(rel):  # the item and the arms, in front of the base
        c, s = abs(np.cos(rel[2])), abs(np.sin(rel[2]))
        hx, hy = c * half[0] + s * half[1], s * half[0] + c * half[1]
        return 0.07, rel[0] + hx, min(rel[1] - hy, -0.30), max(rel[1] + hy, 0.30)

    def stands_free(p, yaw, room_left=0.015):  # no wall or furniture leg inside or right beside its outline there
        c, s = np.cos(yaw), np.sin(yaw)
        w = np.array([[p[0] + c * u * half[0] - s * v * half[1], p[1] + s * u * half[0] + c * v * half[1]] for u in np.linspace(-1, 1, 9) for v in np.linspace(-1, 1, 9)])
        for xy, h, a in low:
            d = w - xy
            loc = np.c_[np.cos(a) * d[:, 0] + np.sin(a) * d[:, 1], -np.sin(a) * d[:, 0] + np.cos(a) * d[:, 1]]
            if np.hypot(*np.maximum(np.abs(loc) - h, 0).T).min() < room_left:
                return False
        return True

    def way_out(b, rel, less=0.0):
        """Straight back from b until robot and item have room to turn off; None if something is in the way.
        less: how much less room than usual will do (m)."""
        box = carry_box(rel)
        best = None
        for d in np.arange(0.0, 1.5, 0.05):
            q = _back(b, d)
            c, s = np.cos(q[2]), np.sin(q[2])
            if bare.keep_out(*q, margin=0.02 - less) or not stands_free((q[0] + c * rel[0] - s * rel[1], q[1] + s * rel[0] + c * rel[1]), q[2] + rel[2], 0.015 - less / 2):
                return best
            if not bare.keep_out(*q, margin=0.06 - less) and not bare.keep_out(*q, margin=0.04 - less, outline=((box[0], box[1]), (box[2], box[3]))):
                best = q
                if d > 0.34:  # far enough to line up on the way in
                    break
        return best

    def bases_for(rel, anyway=False, less=0.0):
        """Where the base may stand when the item is on its spot, [(base, way in)]. A spot without
        yaw_deg may be faced any way. anyway: without looking for a way in."""
        out = []
        for yaw in [np.radians(goal["yaw_deg"]) - rel[2]] if "yaw_deg" in goal else coverage.HEADINGS:
            c, s = np.cos(yaw), np.sin(yaw)
            q = goal["pos"][0] - c * rel[0] + s * rel[1], goal["pos"][1] - s * rel[0] - c * rel[1], _wrap(yaw)
            w = way_out(q, rel, less)
            if w is not None or anyway:
                out.append((q, w))
        return out

    # a base pose from which both hands reach, with a way out from under the table and a way in at the other end
    found, tried = None, {}
    for turn in np.radians([0, 15, -15, 30, -30, 45, -45]):
        yaw = _wrap(_yaw(R0) + turn)
        for dist in (0.45, 0.40, 0.50, 0.35, 0.55):
            base = (mid[0] - dist * np.cos(yaw), mid[1] - dist * np.sin(yaw), yaw)
            c, s = np.cos(yaw), np.sin(yaw)
            e = p0[:2] - base[:2]
            rel = (c * e[0] + s * e[1], -s * e[0] + c * e[1], _wrap(_yaw(R0) - yaw))
            if r.keep_out(*base):
                why = "no room to stand"
            elif way_out(base, rel) is None:
                why = "no way out"
            elif not bases_for(rel):
                why = "no way in at the spot"
            else:
                qs = r.reachable_from(base, targets, ignore=item_bodies(ctx, item))
                if qs is None:
                    why = r.last_unreachable
                elif r.path_to(*base) is None:
                    why = "no clear route to it"
                else:
                    found = base, qs
                    break
            tried[(round(float(np.degrees(turn))), dist)] = why
        if found:
            break
    if found is None:
        return SkillResult(False, [Check("base_pose_found", False, tried, None, "robot")], "no_base_pose")
    base, qs = found
    for h in r.hands:  # an arm still held out, as after a grip that failed, leaves the other too little room to fold
        now = np.array([r.d.ctrl[a] for a in r.ctrl.aids[{"left": "l", "right": "r"}[h]]])
        home = np.array(r._home(h, now[0]))
        if h not in r.parked and np.abs(home - now).max() > 0.02 and not r.arm_to(h, home):
            return SkillResult(False, [Check("arm_way_found", False, r.last_unreachable, None, "robot", h)], "move:no_arm_way")
    fail = drive(ctx, base, "to the item")
    if fail:
        return fail
    if sees(ctx):  # from here it can be seen well
        find_place(ctx, anyway=True)
        look(ctx, item)
        pts = wrists_apart(ctx, {"left": grasp_tcp(ctx, item, left_point), "right": grasp_tcp(ctx, item, right_point)})
        targets = {h: [(p + [0, 0, 0.10], R), (p, R)] for h, (p, R) in pts.items()}
    for again in (True, False):
        qs = r.reachable_here(targets, ignore=item_bodies(ctx, item)) or qs
        for h in r.hands:
            r.set_gripper(h, 0.06, 0.3)
            if not r.arm_to(h, qs[h][0]):
                return SkillResult(False, [Check("arm_way_found", False, r.last_unreachable, None, "robot", h)], "move:no_arm_way")
        r.move_hands({h: v[1] for h, v in targets.items()}, 1.2, steps=4, joints={h: qs[h][1] for h in qs})
        for h in r.hands:
            r.close_gripper(h)
        checks = holding_checks(ctx, item, r.hands)
        for h, name in (("left", left_point), ("right", right_point)):  # fingers that feel the item but closed further than it is thick have only its edge, and slip off
            thick, wide = entry["grasp_points"][name].get("thickness_m"), float(r.gripper_opening(h))
            if thick:
                checks.append(Check(f"{h}_grips_all_of_it", wide > 0.6 * thick, round(wide, 3), thick, "robot", "how far apart the fingers stopped (m)"))
        if all(c.passed for c in checks):
            break
        ctx.note("a hand missed it", again=again, missed=[c.name for c in checks if not c.passed])
        for h in r.hands:  # let go before anything else moves, or it gets dragged along
            r.set_gripper(h, 0.07, 0.3)
        r.move_hands({h: v[0] for h, v in targets.items()}, 1.2, steps=4)
        look(ctx, item)
        if not again:
            return SkillResult.from_checks(checks, "move:")
        pts = wrists_apart(ctx, {"left": grasp_tcp(ctx, item, left_point), "right": grasp_tcp(ctx, item, right_point)})
        targets = {h: [(p + [0, 0, 0.10], R), (p, R)] for h, (p, R) in pts.items()}
    ctx.memory.setdefault("held", {}).update({h: item for h in r.hands})

    def raise_by(z):
        """Both arms up on their lifts, joints unchanged."""
        now = np.split(r.joint_state()[1], 2)  # right arm, left arm; the lift comes first in each
        r.move_joint_targets({h: q + np.eye(len(q))[0] * z for h, q in zip(("right", "left"), now)}, 0.6)

    raise_by(lift)  # the back legs off the floor: less weight on it, less drag

    def seen():  # where the item is, from the base
        p, R = ctx.world.pose(item)
        x, y, yaw = r.base_pose()
        c, s = np.cos(yaw), np.sin(yaw)
        d = p[:2] - [x, y]
        return c * d[0] + s * d[1], -s * d[0] + c * d[1], _wrap(_yaw(R) - yaw)

    def go(q, beside=0.02):
        """Turn, straight, turn: a base with wheels cannot slide sideways. Up to
        `beside` metres off the line it only goes along. Returns why it stopped, or None."""
        at = r.base_pose()
        d = np.array([q[0] - at[0], q[1] - at[1]])
        along, across = float(d @ [np.cos(at[2]), np.sin(at[2])]), float(d @ [-np.sin(at[2]), np.cos(at[2])])
        if abs(across) < beside or np.hypot(*d) < 0.12:  # a little beside the line is fine, wiggling with the item is not
            on = _back(at, -along)
            legs = [on, (on[0], on[1], q[2])]
        else:
            line = np.arctan2(d[1], d[0])
            line = _wrap(line if abs(_wrap(line - at[2])) < np.pi / 2 else line + np.pi)
            legs = [(at[0], at[1], line), (q[0], q[1], line), q]
        for g in legs:
            at = r.base_pose()
            far, turn = float(np.hypot(g[0] - at[0], g[1] - at[1])), abs(_wrap(g[2] - at[2]))
            if far < 0.004 and turn < np.radians(0.5):
                continue
            why = r._drive_leg(*g, speed=speed, accel=0.25, yaw_accel=0.12, timeout=1.5 * far / speed + 20.0 * turn + 6.0)  # with both hands out it turns slowly
            at = r.base_pose()
            if why and np.hypot(g[0] - at[0], g[1] - at[1]) < 0.03 and abs(_wrap(g[2] - at[2])) < np.radians(3):
                why = None  # the drag of the item holds the base a little off
            if not why and not all(any(r.touching(h, ctx.world.body(item))) for h in r.hands):
                why = "a hand came off"
            if why:
                return why
            if sees(ctx):  # wheels drift; the legs after this one make up for what the look shows
                ctx.world.marks()(r.ctrl)
        return None

    rel = seen()
    mop = coverage.Mop()
    names = {r.m.body(i).name for i in range(r.m.nbody)}
    mop.carry = carry_box(rel)
    x, y, yaw = r.base_pose()  # the elbows stand out further than the item, and high enough to meet only walls
    joints = np.array([r.d.body(f"link_{side}{k}").xpos[:2] for side in "lr" for k in range(2, 8) if f"link_{side}{k}" in names]) - [x, y]
    joints = joints @ np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    mop.arms = tuple((float(lo) - 0.06, float(hi) + 0.06) for lo, hi in zip(joints.min(0), joints.max(0)))
    ctx.note("holding it", item=[round(v, 3) for v in rel], base=[round(v, 2) for v in r.base_pose()])
    route, end = None, None
    for less in (0.0, 0.01, 0.02):  # gripped a little to one side, the item can be too wide for the usual room
        planner = coverage.FloorPlanner(bare, mop, hall=hall, strokes=False, margin=0.05 - less)
        a = way_out(r.base_pose(), rel, less)
        ways = [(planner.route(a, w), q) for q, w in bases_for(rel, less=less)] if a else []
        ways = sorted((w for w in ways if w[0]), key=lambda w: coverage._length(w[0]) + 0.5 * len(w[0]))
        if ways:
            route, end = ways[0]
            break
        ctx.note("no route with the usual room", less_m=less)
    checks += [Check("route_found", bool(route), {"from": a, "to": end}, None, "robot")]
    why = None
    if route:
        ctx.note("route", way=[[round(float(v), 2) for v in q] for q in route])
        # the route starts beside a, not on it: turns made there are made at a, the same way round
        near = [q if np.hypot(q[0] - a[0], q[1] - a[1]) > 0.2 else (a[0], a[1], q[2]) for q in route[1:]]
        for q in [a, *near]:
            why = why or go(q)
        look(ctx, item)
        for k in range(4):  # then in, looking each time where the item is: it shifts a little in the fingers
            rel = seen()
            at = r.base_pose()
            q = min((w[0] for w in bases_for(rel) or bases_for(rel, anyway=True)), key=lambda w: abs(_wrap(w[2] - at[2])))
            left = (q[0] - at[0]) * np.cos(at[2]) + (q[1] - at[1]) * np.sin(at[2])
            if why or (k and abs(left) < 0.01):
                break
            why = go(q if k == 0 else _back(at, -left), beside=max(0.01, 0.7 * tolerance if tolerance > 0.05 else 0.0))
    checks += holding_checks(ctx, item, r.hands)
    raise_by(-lift)
    for h in r.hands:
        r.set_gripper(h, 0.07)
        ctx.memory.get("held", {}).pop(h, None)
    up = {h: r.tcp_pose(h) for h in r.hands}
    for z in np.linspace(0.0, 0.12, 31)[1:]:  # both hands straight up, in the arm shape they are in
        for h, (q, Rh) in up.items():
            r.stream_hand(h, (q + [0, 0, z], Rh), 0.02)
    if sees(ctx):  # it stands on the floor again, level, whatever it seemed to do in the hands
        p, R = ctx.world.pose(item)
        a = _yaw(R)
        ctx.world.place(item, np.array([p[0], p[1], p0[2]]), np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]]))
    r._drive_leg(*_back(r.base_pose(), 0.30), speed=0.25)
    find_place(ctx, anyway=True)
    look(ctx, item)
    p, R = ctx.world.pose(item)
    room.move(item, p[:2], _yaw(R))
    ctx.tools.set_location(item, p, float(np.degrees(_yaw(R))), place=spot)
    off, turn = float(np.hypot(*(p[:2] - np.array(goal["pos"][:2])))), abs(np.degrees(_wrap(_yaw(R) - np.radians(goal["yaw_deg"])))) if "yaw_deg" in goal else 0.0
    checks += [Check("drove_the_route", why is None and bool(route), why, None, "robot"),
               Check("item_on_spot", off < tolerance and turn < 5, {"off_m": round(off, 3), "turned_deg": round(float(turn), 1)}, f"{tolerance} m, 5 deg", "sim_state",
                     real_robot="head camera"),
               Check("item_upright", bool(R[2, 2] > 0.999), round(float(R[2, 2]), 4), 0.999, "sim_state", real_robot="head camera")]
    return SkillResult.from_checks(checks, "move:")
