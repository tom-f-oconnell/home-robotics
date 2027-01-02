"""Unloading dishes with one arm on a post: the low right arm takes a dish out of the rack
and sets it on the counter, then the high left arm puts it on a shelf.

The dishwasher holds sim/dish_unloading's random full load; the shelves are empty and the
cutlery drawer is shut. Real finger contact, dish poses from the simulator. Cups come out
upside down and stay that way. Bases are planned together with the arm, as in first_shelf.py.

    MUJOCO_GL=egl python sim/design_study/unload_onepost.py --robot tall_onepost --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import first_shelf as fs  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from self_check import judge  # noqa: E402

st, al, g, scene = fs.st, fs.al, fs.g, fs.scene
X, Y, Z = np.array([1.0, 0, 0]), fs.Y, fs.Z
TYPES = ["dinner_plate", "side_plate", "bowl", "mug", "glass"]
UPPER = ("bowl", "mug", "glass")
LIFT_OUT = {"plate": 0.32, "hollow": 0.22}  # how far straight up a dish goes to clear rack and neighbours

# With 0, the scene's setting, everything held slides about 5 mm/s through closed fingers: solver
# creep, not friction. A real grip doesn't do that, and dishes were dropped because of it.
NOSLIP = 10


def use_arm(side):
    fs.S = st.SIDE = side


def build(robot, seed, upper, fill=1.0, both=False, cutlery=False, loaded=None):
    """loaded: {name: (position, quaternion)} in the lower rack for the cutlery, where a robot put it; the rest of the load's cutlery is left out."""
    lay = scene.sample_layout(seed, fill)
    if loaded is not None:
        lay.items = [i for i in lay.items if i.where != "dishwasher_lower" or i.type not in scene.CUTLERY or i.name in loaded]
        for i in lay.items:
            if i.name in loaded:
                i.pos, i.quat = (np.array(v, float) for v in loaded[i.name])
    # only what's in the rack in use, without cutlery: the rest costs time and isn't touched
    lay.items = [i for i in lay.items if i.where == ("dishwasher_upper" if upper else "dishwasher_lower")
                 or both and i.where == "dishwasher_upper" or cutlery and i.where.startswith(("slot", "block"))]
    lay.items = [i for i in lay.items if cutlery or i.where.startswith("dishwasher")
                 and (scene.ITEM_TYPES[i.type].kind != "cutlery" or i.type == "chef_knife")]
    al.VARIANT, al.LIFT_EXTRA, al.RISER, al.RISER_ARMS = robot, None, None, None
    m = al.attach_robot(scene.build_mjcf(lay, gripper=False, removable_basket=True))
    m.opt.noslip_iterations = NOSLIP
    m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)  # dishes at rest cost nothing: many times faster
    if scene.DISHWASHER == "real":  # plates tremble in its wire racks (0.02 rad/s) and would never sleep
        m.opt.sleep_tolerance = 5e-3
    d = mujoco.MjData(m)
    d.qpos[m.joint(("upper" if upper else "lower") + "_rack_slide").qposadr[0]] = scene.RACK_OUT_Q
    for i in lay.items:  # laid out for: lower rack out, upper rack in
        a = m.joint(f"{i.name}_free").qposadr[0]
        if i.where == "dishwasher_upper" and upper:
            d.qpos[a + 1] += scene.RACK_OUT_Q
    if cutlery:  # the pieces already in the drawer are laid out for it open
        d.qpos[m.joint("drawer_slide").qposadr[0]] = scene.DRAWER_OPEN_Q
    for j, v in al.variants.home(robot).items():
        d.qpos[m.joint(j).qposadr[0]] = v
    for j, v in zip(("base_x", "base_y", "base_yaw"), al.START_BASE):
        d.qpos[m.joint(j).qposadr[0]] = v
    for a in range(m.nu):
        jn = m.joint(m.actuator_trnid[a, 0]).name
        if not jn.startswith("base"):
            d.ctrl[a] = d.qpos[m.joint(jn).qposadr[0]]
    mujoco.mj_forward(m, d)
    env = al.DishLoadingEnv()
    env.model, env.data, env.layout, env.grasped = m, d, lay, None
    env._item_names = [i.name for i in lay.items]
    env._item_type = {i.name: i.type for i in lay.items}
    return env


def rack_grasps(m, d, name, t, top=False, seen=None):
    """[(TCP position, rotation)] and finger opening for a dish standing in its rack.
    seen: its position and rotation as found by camera, instead of the simulator's."""
    spec = scene.ITEM_TYPES[t]
    b = m.body(name).id
    p, R = seen or (d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy())
    if spec.kind == "plate":  # top of the rim, from above, square to a plate that leans
        u = Z - R[:, 2] * R[2, 2]
        u /= np.linalg.norm(u)
        return [(p + (spec.dims[0] - 0.04) * u, g.tcp_frame(-u, R[:, 2]))], 0.02 if abs(R[2, 2]) > 0.05 else 0.018 if seen else 0.012
        # wider would push the next plate over; a plate that leans needs it, or a finger lands on its rim, and so
        # does one found by camera: at 0.012 the aim may be only 3 mm off
    rb, rt, h, _ = spec.dims
    if t == "bowl":  # too wide for the gripper: pinch round the foot, from above
        return [(p + 0.004 * R[:, 2] + 0.012 * Z, g.tcp_frame(-Z, a)) for a in (X, Y, X + Y, X - Y)], rb + 0.015
    if top:  # round the base, which is uppermost, from above: at the rack's edge the hand has no room beside it
        return [(p + 0.2 * h * R[:, 2], g.tcp_frame(-Z, a)) for a in (X, Y, X + Y, X - Y)], min(0.06, rb + 0.015)
    out = []
    for a in np.arange(8) * np.pi / 4:  # level, round the body, from any side the handle isn't on
        ap = np.array([np.cos(a), np.sin(a), 0.0])
        if spec.handle and ap @ R[:, 0] < 0.6:
            continue
        for tilt, up in ((0.0, 0.3), (0.5, 0.35), (0.9, 0.35)):  # sloping down clears the rack's wall and the neighbours
            out.append((p + up * h * R[:, 2], g.tcp_frame(np.cos(tilt) * ap - np.sin(tilt) * Z, np.cross(ap, Z))))
    return out, min(0.06, rt + 0.015)


def from_rack(ctrl, env, name, t, notes, seed=0, seen=None):
    m, d = env.model, env.data
    S, b = fs.S, m.body(name).id
    up = LIFT_OUT[scene.ITEM_TYPES[t].kind]
    others = [i.name for i in env.layout.to_unload if i.name != name]
    ways = [(top, ignore) for top in ((False, True) if t == "glass" else (False,))
            for ignore in ([name], [name, *others])]  # second try: nudging neighbours is allowed
    for top, ignore in ways[2:] + ways[:2] if seed else ways:
        grasps, opening = rack_grasps(m, d, name, t, top, seen)
        down = grasps[0][1][2, 2] < -0.9
        options = []
        for p, R in grasps:
            pre = p + 0.10 * Z if down else p - 0.10 * R[:, 2]
            options.append([(pre + 0.15 * Z, R), (pre, R), (p, R), (p + up * Z, R)])
        pl = fs.plan(ctrl, options, 2, ignore, stats := {}, tries=1500 * (1 + 2 * (0 if seen else seed)), anywhere=True, seed=seed)
        if pl:
            break
    if pl is None:
        notes.append(f"{name}: no pose reaches the grasp {dict(sorted(stats.items(), key=lambda kv: -kv[1])[:5])}")
        return "plan pick"
    base, qs, opt = pl
    clear = al.clear_y() - 0.35
    notes.append(f"{name}: base {np.round(base, 2).tolist()}" + ("" if len(ignore) == 1 else ", may nudge neighbours"))
    if not fs.drive_raising(ctrl, (base[0], clear, base[2]), qs[0], 3.0, opening=opening):
        g.drive_base(ctrl, base[0], clear, base[2], clear_y=clear, keep_out=al.chassis_blocked)
    fs.raise_to(ctrl, qs[0], 3.0)
    if abs(ctrl.d.ctrl[ctrl.m.actuator(g.GRIPPER[S]).id] - opening) > 1e-3:
        g.set_gripper(ctrl, S, opening)
    fs.drive_on(ctrl, base, clear_y=clear, keep_out=al.chassis_blocked)
    fs.go(ctrl, qs[0], 0.5)
    fs.go(ctrl, qs[1], 1.0)
    want = options[opt // 2][2][0]  # plan() also tries each with the hand rolled half a turn
    if seen and scene.ITEM_TYPES[t].kind == "plate":
        ease_down(ctrl, qs[2], notes=notes)
    else:
        fs.go(ctrl, qs[2], 1.2)
    short = np.linalg.norm(g.tcp_pose(m, d, S)[0] - want) > 0.02  # a finger stands on something
    if not short:
        g.close_gripper(ctrl, S)
        if not g.holding(m, d, S, name):  # fingertips caught between rack wires can't close: free them first
            fs.go(ctrl, qs[2] + 0.12 * (qs[3] - qs[2]), 0.5)
            ctrl.run(0.5)
    if seen and scene.ITEM_TYPES[t].kind == "plate" and (short or not g.holding(m, d, S, name)):
        short = not feel_for_plate(ctrl, name, base, qs, seen[1][:, 2], opening, notes)
    if short or not g.holding(m, d, S, name):
        g.set_gripper(ctrl, S, opening, seconds=0.5)  # don't carry it off by an edge
        fs.go(ctrl, qs[1], 1.0)
        fs.go(ctrl, qs[0], 1.0)
        notes.append("a finger landed on something" if short else "fingers not both on it")
        return "grasp"
    z0 = d.xpos[b][2]
    fs.go(ctrl, qs[3], 2.5)
    ctrl.run(0.3)
    if not g.holding(m, d, S, name) or d.xpos[b][2] < z0 + up - 0.08:
        notes.append("slipped while lifting")
        return "lift"
    return "held"


def touching(m, d, S):
    """What the arm or hand touches, for the log."""
    out = set()
    for c in d.contact[:d.ncon]:
        a, b = (m.body(m.geom_bodyid[x]).name for x in c.geom)
        for x, y in ((a, b), (b, a)):
            if x.startswith(f"link_{S}") and not y.startswith("link_"):
                out.add(f"{x} on {y}")
    return sorted(out)


def ease_down(ctrl, q1, seconds=1.2, notes=None):
    """fs.go down to a grip, stopping as soon as the hand lags behind: a finger stands on something.
    Pressing on would push the dish over. Returns whether it got there."""
    m, d, S = ctrl.m, ctrl.d, fs.S
    d2 = mujoco.MjData(m)

    def hand(q):
        d2.qpos[:] = d.qpos
        d2.qpos[ctrl.qadr[S]] = q
        mujoco.mj_kinematics(m, d2)
        return [x.copy() for x in g.tcp_pose(m, d2, S)]

    pose = hand(q1)
    path = fs.follow(al.Controller(m, d2), d2, d.qpos[ctrl.qadr[S]].copy(), pose, 0.01) or [q1]
    if np.abs(path[-1] - q1).max() < 0.1:
        path[-1] = q1
    for q in path:
        ctrl.move_joints(S, q, max(seconds / len(path), 0.08), transit=False)
        if np.linalg.norm(g.tcp_pose(m, d, S)[0] - hand(q)[0]) > 0.010:
            ctrl.run(0.15)  # or was it only slow to follow?
            if np.linalg.norm(g.tcp_pose(m, d, S)[0] - hand(q)[0]) > 0.007:
                if notes is not None:
                    left = 1000 * np.linalg.norm(g.tcp_pose(m, d, S)[0] - pose[0])
                    notes.append(f"stopped {left:.0f} mm before the grip: {', '.join(touching(m, d, S)) or 'nothing touched'}")
                return False
    return True


def feel_for_plate(ctrl, name, base, qs, across, opening, notes):
    """The camera and the drive together can be off by more than the fingers' room beside a plate.
    When a finger lands on the rim, or they close beside it, try again with the fingers further apart, there
    and to either side: the touch may have tipped the plate over to its other tine, its rim 27 mm away.
    The base moves, the arm does the same as before."""
    m, d, S = ctrl.m, ctrl.d, fs.S
    opening = max(opening, 0.02)
    for off in (0.0, 0.010, -0.010, 0.020, -0.020):
        g.set_gripper(ctrl, S, opening, seconds=0.4)
        fs.go(ctrl, qs[1], 0.8)
        g.drive_base(ctrl, base[0] + off * across[0], base[1] + off * across[1], base[2], clear_y=None)
        if not ease_down(ctrl, qs[2], notes=notes):
            continue
        g.close_gripper(ctrl, S)
        if g.holding(m, d, S, name):
            notes.append(f"felt for it, {off * 1000:+.0f} mm")
            return True
    return False


def to_counter(ctrl, env, name, t, notes, x=None):
    m, d = env.model, env.data
    S, b = fs.S, m.body(name).id
    spec = scene.ITEM_TYPES[t]
    rel = g.grasp_transform(m, d, S, name)
    _, Rh = g.tcp_pose(m, d, S)
    Rrel = Rh.T @ d.xmat[b].reshape(3, 3)
    options, spare = [], []
    x = al.STAGE[0] if x is None else x

    def level(R):
        f = np.diag([1.0, 1.0, 1.0] if R[2, 2] > 0 else [1.0, -1.0, -1.0])
        return st.upright(R @ f) @ f

    plate = spec.kind == "plate"
    for a in (0.0, 0.3, -0.3, 0.6, -0.6) if plate else np.arange(16) * np.pi / 8:
        if plate:  # flat, front rim over the counter's edge with the fingers outside, for the other hand
            Rs = [level(g.tcp_frame(g.rot_about(Z, a) @ Y, s * Z) @ Rrel) for s in (1, -1)]
            xy = x, spec.dims[0] - al.PLATE_OVERHANG
        else:
            aim = Rh[:, 2] if abs(Rh[2, 2]) < 0.9 else Y
            Rs = [g.rot_about(Z, a + np.arctan2(aim[0], aim[1])) @ level(d.xmat[b].reshape(3, 3))]
            xy = x, 0.17
        for iR in Rs:
            ip = np.array([*xy, scene.COUNTER_Z - st.item_low(m, d, b, iR) + 0.003])
            poses = [g.tcp_for_item(rel, q, iR) for q in (ip + 0.05 * Z - 0.10 * Y, ip + 0.05 * Z, ip)]
            P, R = poses[-1]
            back = -0.10 * Y if plate else -0.10 * R[:, 2]  # the way the hand points
            # a handle should end up left or right, out of the other hand's way
            good = not spec.handle or abs(iR[0, 0]) > 0.85
            (options if good else spare).append([*poses, (P + back, R)])
    stats = {}
    # a cup or bowl held from above only turns about its own axis when the last wrist joint turns
    turn = t in ("bowl", "glass") and Rh[2, 2] < -0.8
    pl = fs.plan(ctrl, options, 2, [name], stats, held=True, tries=2500, may_turn=turn)
    if pl is None and spare:
        pl = fs.plan(ctrl, spare, 2, [name], stats, held=True, tries=2500)
    if pl is None:
        notes.append(f"no pose sets it down {dict(sorted(stats.items(), key=lambda kv: -kv[1])[:5])}")
        return "plan set-down"
    base, qs, _ = pl
    clear = al.clear_y() - 0.35
    slow = 0.10 if t == "bowl" else 0.25
    turn = np.abs(qs[0][1:] - d.qpos[ctrl.qadr[S]][1:]).max()
    g.hands_up(ctrl, abs(d.qpos[0] - base[0]) + abs(d.qpos[1] - clear))  # the dish, or the base has to creep with it
    if not fs.drive_raising(ctrl, (base[0], clear, base[2]), qs[0], max(3.0, turn / 0.5), name, speed=slow):
        g.drive_base(ctrl, base[0], clear, base[2], speed=slow, clear_y=clear, keep_out=al.chassis_blocked)
    if not g.holding(m, d, S, name):
        notes.append("dropped while driving")
        return "carry"
    fs.raise_to(ctrl, qs[0], max(3.0, turn / 0.5))  # a fast swing pulls plates out of the fingers
    if not g.holding(m, d, S, name):
        notes.append("dropped while turning it to set it down")
        return "carry"
    fs.drive_on(ctrl, base, name, speed=slow, clear_y=None)
    for q, s in zip(qs[:3], (0.5, 1.5, 1.2)):
        fs.go(ctrl, q, s)
    g.set_gripper(ctrl, S, 0.05, seconds=0.8)
    fs.go(ctrl, qs[3], 1.0)
    if not fs.drive_raising(ctrl, (base[0], -1.1, base[2]), ready(S), 3.0):
        g.drive_base(ctrl, base[0], -1.1, base[2], clear_y=None)
    fs.run_awake(ctrl, 0.5)
    p, zup = d.xpos[b], d.xmat[b][8]
    notes.append(f"on the counter at {p.round(3).tolist()}, z.up {zup:+.2f}")
    low = p[2] + st.item_low(m, d, b, d.xmat[b].reshape(3, 3))
    return "on counter" if abs(zup) > 0.95 and abs(low - scene.COUNTER_Z) < 0.015 else "set down"


def ready(side, robot=None):
    h = al.variants.home(robot or al.VARIANT)
    return np.array([h.get(f"joint_{side}{k}", 0.0) for k in range(1, 7)])


def rest(ctrl, robot, side):
    """Fold an arm back to its ready pose, out of the other one's way."""
    q = ready(side, robot)
    if np.abs(np.array([ctrl.d.ctrl[a] for a in ctrl.aids[side]]) - q).max() < 0.02:  # done on the way
        return
    ctrl.move_joints(side, q, 3.0, transit=False)
    ctrl.run(0.5)


def run(robot, seed, t, shelf="shelf_0_0", on_step=None, counter_only=False, safety=None):
    """safety(ctrl, env) -> a safe_stop.SafeStop, to hold still near people and end early if need be."""
    env = build(robot, seed, t in UPPER)
    ctrl = al.Controller(env.model, env.data, on_step=on_step)
    ctrl.run(1.0)
    if safety is not None:
        ctrl.safety = safety(ctrl, env)
        return run_safely(ctrl, env, robot, t, shelf)
    notes, res = [], dict(counter=False, shelf=False)
    use_arm("r")
    for it in [i for i in env.layout.to_unload if i.type == t]:  # whichever of the kind comes out
        res["stage"] = from_rack(ctrl, env, it.name, t, notes)
        if res["stage"] not in ("plan pick", "grasp"):
            break
    if res["stage"] == "held":
        res["stage"] = to_counter(ctrl, env, it.name, t, notes)
    res["counter"] = res["stage"] == "on counter"
    if res["counter"] and not counter_only:
        rest(ctrl, robot, "r")
        use_arm("l")
        tr = al.Trial(it.name, t)
        res["shelf"] = bool(fs.pick(ctrl, env, it, t, tr) and fs.put_on_shelf(ctrl, env, it, t, tr, shelf))
        res["stage"] = "shelf: " + tr.stage
        notes += tr.notes
    return res | dict(notes=notes)


def run_safely(ctrl, env, robot, t, shelf):
    """The same under ctrl.safety (robot/aharobot/safe_stop.py). If it has to end early: a dish from the rack goes on to the
    counter, one on its way to the shelf goes back to where the left arm picked it up. It finishes first what is worse
    to leave halfway: getting a dish out of the rack, and putting it on the shelf once the hand is going in."""
    from safe_stop import NotStarted, StopChore, Spot, kind_of, mass

    m, d, S = env.model, env.data, ctrl.safety
    notes, tr, it = [], None, None
    up = LIFT_OUT[scene.ITEM_TYPES[t].kind]

    def busy():
        hand = g.tcp_pose(m, d, fs.S)[0]
        if fs.S == "l":
            return (tr.stage in ("place", "plan push", "push in", "done") or S.picked is not None and S.holding()
                    and hand[2] < S.picked[0][2] + 0.13)
        if S.picked is None or hand[1] < 0 and hand[2] < S.picked[0][2] + up - 0.03:  # among the other dishes, or nothing held yet
            o, Rr = env.frame_pose("upper_rack" if t in UPPER else "lower_rack")
            q = Rr.T @ (hand - o)
            return bool(np.all(np.abs(q[:2]) < 0.35) and q[2] < 0.35)
        low = d.xpos[m.body(it.name).id]
        return bool(low[1] > -0.10 and low[2] < scene.COUNTER_Z + 0.20 and hand[2] < scene.COUNTER_Z + 0.25)

    S.defer = busy
    res = dict(counter=False, shelf=False, stage="")
    try:
        use_arm("r")
        for it in [i for i in env.layout.to_unload if i.type == t]:
            S.item(it.name, kind_of(t), mass(m, it.name), "r")
            res["stage"] = from_rack(ctrl, env, it.name, t, notes)
            if res["stage"] not in ("plan pick", "grasp"):
                break
        if res["stage"] == "held":
            res["stage"] = to_counter(ctrl, env, it.name, t, notes)
        res["counter"] = res["stage"] == "on counter"
        if res["counter"]:
            rest(ctrl, robot, "r")
            tr = al.Trial(it.name, t)
            use_arm("l")
            S.item(it.name, kind_of(t), mass(m, it.name), "l")
            res["shelf"] = bool(fs.pick(ctrl, env, it, t, tr) and fs.put_on_shelf(ctrl, env, it, t, tr, shelf))
            res["stage"] = "shelf: " + tr.stage
    except NotStarted as why:
        res["stage"] = f"not started: {why}"
    except StopChore as why:
        notes.append(f"stopped with the {'left' if fs.S == 'l' else 'right'} arm{' at ' + tr.stage if tr else ''}: {why}")
        res["stage"] = f"stopped: {why}"
        if S.holding():
            if fs.S == "r":
                x = al.STAGE[0]
                spots, put = [Spot("counter", (x, 0.1), 20.0)], lambda _: to_counter(ctrl, env, it.name, t, notes) == "on counter"
            else:
                spots, put = [Spot("where it was", tuple(S.picked[0][:2]), 15.0)], lambda _: back_to(ctrl, it.name, S.picked, notes)
            notes.append(S.put_down(spots, put))
        if not S.holding():
            S.retreat(lambda: rest(ctrl, robot, fs.S))
    return res | dict(notes=notes + (tr.notes if tr else []), item=it.name)


def back_to(ctrl, name, picked, notes) -> bool:
    """Put a dish back on the counter with the hand where it was when it took it (left arm: backs away from the counter first)."""
    m, d, S = ctrl.m, ctrl.d, fs.S
    p, R = picked
    at = p + 0.003 * Z
    plate = R[2, 2] > -0.5 and abs(R[1, 2]) > 0.9  # held level, by the rim that hangs over the edge
    out = at - 0.10 * Y if plate else at + 0.12 * Z
    pl = fs.plan(ctrl, [[(at + 0.22 * Z, R), (at + 0.10 * Z, R), (at, R), (out, R)]], 2, [name], stats := {}, held=True, tries=2500)
    if pl is None:
        notes.append(f"no pose puts it back {stats}")
        return False
    base, qs, _ = pl
    g.drive_base(ctrl, d.qpos[m.joint("base_x").qposadr[0]], -1.1, d.qpos[m.joint("base_yaw").qposadr[0]], clear_y=None)
    g.drive_base(ctrl, base[0], -1.1, base[2], clear_y=None)
    fs.raise_to(ctrl, qs[0], 3.0)
    g.drive_base(ctrl, *base, clear_y=None)
    for q, s in zip(qs[:3], (0.5, 1.0, 1.0)):
        fs.go(ctrl, q, s)
    g.set_gripper(ctrl, S, 0.05, seconds=0.8)
    fs.go(ctrl, qs[3], 1.0)
    g.drive_base(ctrl, base[0], -1.1, base[2], clear_y=None)
    return not g.holding(m, d, S, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--types", nargs="+", default=TYPES)
    ap.add_argument("--shelf", default="shelf_0_0")
    ap.add_argument("--cab-z0", type=float, default=1.55)
    ap.add_argument("--spacing", type=float, default=0.28)
    ap.add_argument("--dishwasher", default="simple", choices=["simple", "real"])
    ap.add_argument("--counter-only", action="store_true")
    ap.add_argument("--gif", default=None, help="folder for GIFs")
    ap.add_argument("--noslip", type=int, default=10, help="solver's no-slip iterations; 0 lets held dishes creep")
    args = ap.parse_args()
    global NOSLIP
    NOSLIP = args.noslip
    scene.use_dishwasher(args.dishwasher)
    scene.set_cupboard_height(args.cab_z0, args.spacing)
    for seed in args.seeds:
        for t in args.types:
            frames, rend = [], [None, 0]

            def on_step(m, d):
                rend[1] += 1
                if rend[1] % 100 == 0:
                    rend[0] = rend[0] or mujoco.Renderer(m, 360, 480)
                    rend[0].update_scene(d, "overview")
                    frames.append(rend[0].render())

            t0 = time.time()
            r = run(args.robot, seed, t, args.shelf, on_step if args.gif else None, args.counter_only)
            r["ok"] = bool(r["counter"] and (r["shelf"] or args.counter_only))
            if judge(r, parts=[t]).get("touched_itself"):
                r["counter"] = r["shelf"] = False
            print(json.dumps(dict(robot=args.robot, seed=seed, type=t) | r | dict(wall_s=round(time.time() - t0))),
                  flush=True)
            if frames:
                import imageio

                os.makedirs(args.gif, exist_ok=True)
                imageio.mimsave(f"{args.gif}/{args.robot}_{t}_{seed}.gif", frames, duration=0.05, loop=0)


if __name__ == "__main__":
    main()
