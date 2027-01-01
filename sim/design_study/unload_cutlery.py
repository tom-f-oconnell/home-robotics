"""Cutlery into its drawer slots and the chef knife into its block, for the one-post robots.

The low right arm takes each piece from the basket and lays it straight into its slot,
turned the way the pieces already there point. Forks, knives and spoons go first, teaspoons
last, because the longer pieces lean over them. Where each kind belongs is read from
cameras above the drawer (sim/dish_unloading's perception.py, item labels from the simulator).

    MUJOCO_GL=egl python sim/design_study/unload_cutlery.py --robot tall_onepost --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import unload_onepost as uo

al, g, scene, fs = uo.al, uo.g, uo.scene, uo.fs
from dish_unloading.aharobot_unload import AhaRobotUnloadEnv, AhaRobotUnloader  # noqa: E402
from dish_unloading.items import CUTLERY  # noqa: E402
from dish_unloading.perception import infer_storage_map_vision  # noqa: E402

ORDER = ("table_knife", "fork", "spoon", "teaspoon")  # longest first: they lean over the short ones


class Scene(AhaRobotUnloadEnv):
    """unload_onepost.build()'s scene, seen through the interface the cutlery skills use."""

    def __init__(self, env, ctrl, robot):
        super().__init__(variant=robot, noslip=uo.NOSLIP)
        self.model, self.data, self.layout, self.ctrl = env.model, env.data, env.layout, ctrl
        self.grasped = None
        self._item_names, self._item_type = env._item_names, env._item_type
        self._grasp_bodies = list(self._item_names)


def slide_drawer(ctrl, open_, seconds=3.0):
    """Open or shut the cutlery drawer with a force on the drawer itself: the simulator does this."""
    m, d = ctrl.m, ctrl.d
    j = m.joint("drawer_slide")
    q0, goal = d.qpos[j.qposadr[0]], scene.DRAWER_OPEN_Q if open_ else 0.0
    n = int(seconds / 0.02)
    for i in range(n + 25):
        want = q0 + (goal - q0) * min(1.0, i / n)
        d.qfrc_applied[j.dofadr[0]] = np.clip(3000 * (want - d.qpos[j.qposadr[0]]) - 150 * d.qvel[j.dofadr[0]], -120, 120)
        ctrl.run(0.02)
    d.qfrc_applied[j.dofadr[0]] = 0.0
    return round(float(d.qpos[j.qposadr[0]]), 3)


def _drawer_q(ctrl):
    return float(ctrl.d.qpos[ctrl.m.joint("drawer_slide").qposadr[0]])


def _lane(ctrl, u, robot):
    """Back straight out of whatever the hand was at, and fold the arm."""
    q = lambda j: ctrl.d.qpos[ctrl.m.joint(j).qposadr[0]]  # noqa: E731
    g.drive_base(ctrl, q("base_x"), min(q("base_y") - 0.12, al.clear_y()), q("base_yaw"), clear_y=None)
    u._travel_lift()
    uo.rest(ctrl, robot, u.side)


def _squeeze(ctrl, side, seconds=1.2):
    """Close with the motor's full force. close_gripper() stops pushing harder at a target of 0, which on
    a 15 mm handle leaves 18 N a finger of the assumed 40 N, too little to pull a 40 N drawer."""
    m = ctrl.m
    a = m.actuator(g.GRIPPER[side]).id
    low = m.actuator_ctrlrange[a, 0]
    m.actuator_ctrlrange[a, 0] = -0.02
    ctrl.d.ctrl[a] = -0.02
    ctrl.run(seconds)
    return a, low


def open_drawer(ctrl, u, robot, tries=3, log=None):
    """Pinch the drawer's handle from above and below and pull it open by driving straight back."""
    m, d, s = ctrl.m, ctrl.d, u.side
    notes = []
    for again in range(tries):
        at = d.geom_xpos[m.geom("drawer_handle").id].copy()  # where the robot's map has it
        ways = []
        for dx in (0.0, 0.03, -0.03):
            for lean in np.radians((0, 15, -15, 30)):  # hand level, or its wrist raised or lowered
                for up in (1, -1):
                    fwd = np.cos(lean) * uo.Y - np.sin(lean) * uo.Z
                    p = at + [dx, 0.004, 0]
                    R = g.tcp_frame(fwd, up * uo.Z)
                    ways.append([(p - 0.10 * fwd, R), (p, R)])
        got = u._plan_any(ways, ["drawer"], openings=[0.03] * len(ways), tries=4000, stats=(st := {}))
        if not got:
            notes.append("no way to the handle " + _why(st))
            break
        plan = got[0]
        _to(ctrl, u, plan)
        g.set_gripper(ctrl, s, 0.03)
        fs.go(ctrl, plan.qs[1], 1.5)
        a, low = _squeeze(ctrl, s)
        x, y, yaw = plan.base
        g.drive_base(ctrl, x, y + scene.DRAWER_OPEN_Q - _drawer_q(ctrl), yaw, clear_y=None, speed=0.12)
        m.actuator_ctrlrange[a, 0] = low
        g.set_gripper(ctrl, s, 0.03)
        # back the way it came in, before the base moves sideways
        p, R = g.tcp_pose(m, d, s)
        g.move_tcp_pose(ctrl, s, p - 0.08 * R[:, 2], R, seconds=1.0)
        _lane(ctrl, u, robot)
        notes.append(f"pulled to {-100 * _drawer_q(ctrl):.0f} cm")
        if _drawer_q(ctrl) < scene.DRAWER_OPEN_Q + 0.03:
            return True, notes
    return False, notes


def close_drawer(ctrl, u, robot, tries=2):
    """Push the drawer shut with closed fingers on its front, driving forward."""
    m, d, s = ctrl.m, ctrl.d, u.side
    notes = []
    for again in range(tries):
        f = m.geom("drawer_front").id
        at = d.geom_xpos[f] + [0, -m.geom_size[f][1], 0]
        ways = []
        for dx in (0.12, -0.12, 0.17, -0.17):  # beside the handle
            for lean in np.radians((0, 15, -15, 30)):
                for roll in (uo.X, -uo.X, uo.Z, -uo.Z):
                    fwd = np.cos(lean) * uo.Y - np.sin(lean) * uo.Z
                    p, R = at + [dx, -0.03, 0.02], g.tcp_frame(fwd, roll)
                    ways.append([(p - 0.08 * fwd, R), (p, R)])
        got = u._plan_any(ways, [], openings=[0.0] * len(ways), tries=4000, stats=(st := {}))
        if not got:
            notes.append("no way to the front " + _why(st))
            break
        plan = got[0]
        g.close_gripper(ctrl, s, seconds=0.5)
        _to(ctrl, u, plan)
        fs.go(ctrl, plan.qs[1], 1.0)
        x, y, yaw = plan.base
        g.drive_base(ctrl, x, y - _drawer_q(ctrl) + 0.03, yaw, clear_y=None, speed=0.12)
        _lane(ctrl, u, robot)
        g.set_gripper(ctrl, s, 0.05)
        notes.append(f"{-100 * _drawer_q(ctrl):.1f} cm left open")
        if _drawer_q(ctrl) > -0.03:
            return True, notes
    return False, notes


def unload_cutlery(env, ctrl, robot, log=print, tries=3, only=None):
    """Every piece in the basket, into the open drawer. Lower rack out, drawer open."""
    sc = Scene(env, ctrl, robot)
    u = AhaRobotUnloader(sc, storage=infer_storage_map_vision(sc))
    m, d = ctrl.m, ctrl.d
    true = env.layout.type_to_zone
    log(json.dumps(dict(slots_read_wrong={t: [u.storage.type_to_zone.get(t), true[t]] for t in CUTLERY
                                          if u.storage.type_to_zone.get(t) != true[t]})))
    todo = sorted((i.name for i in env.layout.to_unload if i.type in (only or CUTLERY)),
                  key=lambda n: ORDER.index(env._item_type[n]))
    left = list(todo)
    for again in range(tries):
        for n in list(left):
            t0, notes = time.time(), []
            a = u.pick(n)
            notes.append(f"{a.stage}: {a.note}")
            if a.ok:
                a = u.place_cutlery(n)
                notes.append(f"{a.stage}: {a.note}")
                if g.holding(m, d, "r", n):  # no way into the drawer: back into the basket is not scripted
                    b = u.place_on_counter(n)
                    notes.append(f"{b.stage}: {b.note}")
                g.set_gripper(ctrl, "r", 0.05)
            r = next(r for r in sc.evaluate() if r.name == n)
            if r.correct_zone:
                left.remove(n)
            log(json.dumps(dict(robot=robot, item=n, attempt=again, ok=bool(r.correct_zone), aligned=bool(r.oriented and r.correct_zone),
                                notes=notes, sim_s=round(d.time), wall_s=round(time.time() - t0))))
        if not left:
            break
    return sc


def unload_seen(env, ctrl, robot, log=print, looks=30, seed=0):
    """unload_cutlery, but the robot finds the pieces and learns the slots with the camera on its
    wrist (see_cutlery.py). It takes the surest pieces, one per compartment, and looks again."""
    from see_cutlery import CutleryEyes

    sc = Scene(env, ctrl, robot)
    m, d = ctrl.m, ctrl.d
    u = AhaRobotUnloader(sc, storage="not known yet")
    eyes = CutleryEyes(sc, u, robot, seed=seed)
    t0, w0 = d.time, time.time()
    if ctrl.belief:
        from unload_full import find

        find(ctrl, "organiser", log)
    eyes.calibrate()
    u.storage = eyes.storage()
    true, face = env.layout.type_to_zone, env.layout.conventions
    log(json.dumps(dict(slots_seen=u.storage.type_to_zone,
                        slots_read_wrong={t: [u.storage.type_to_zone.get(t), true[t]] for t in CUTLERY
                                          if u.storage.type_to_zone.get(t) != true[t]},
                        facing_read_wrong=[t for t in CUTLERY if u.storage.conventions.get(true[t]) != face[true[t]]],
                        sim_s=round(d.time - t0), wall_s=round(time.time() - w0))))
    names = [i.name for i in env.layout.to_unload if i.type in CUTLERY]
    failed, idle = [], 0  # places where a grasp failed
    empty = set()  # wells it has taken the only piece from
    for look in range(looks):
        t0, w0 = d.time, time.time()
        found = eyes.basket(empty)
        again = lambda f: sum(np.linalg.norm(f.pos - p) < 0.008 for p, _ in failed) // 2  # noqa: E731
        enough = 1.3 if not idle else 1.1
        # and sure of the type too, unless nothing better is left
        good = [f for f in found if f.sure > enough and again(f) <= idle and (f.margin > 0.08 or idle) and eyes.cell(f) not in empty]
        # long pieces first, as they lie across the teaspoons
        good.sort(key=lambda f: -f.sure + (0.3 if f.type == "teaspoon" else 0.0) + 0.3 * again(f))
        log(json.dumps(dict(look=look, found=[(f.type, round(float(f.sure), 2), round(float(f.margin), 2)) for f in found], worth_trying=len(good),
                            sim_s=round(d.time - t0), wall_s=round(time.time() - w0))))
        if not good:
            idle += 1
            if idle > 3:
                break
            continue
        used, got_one = set(), False
        for f in good:
            if eyes.cell(f) in used:
                continue  # the pieces beside one that was taken have moved
            used.add(eyes.cell(f))
            t1 = time.time()
            near = min(names, key=lambda n: np.linalg.norm(d.xpos[m.body(n).id] - f.pos))  # for the log and the planner
            off = np.linalg.norm(d.xpos[m.body(near).id] - f.pos)
            before = set().union(*[t for p, t in failed if np.linalg.norm(p - f.pos) < 0.015])
            eyes.looks = []
            a = u.pick(near, seen=(f.type, f.pos, f.R), skip=before if len(before) < 12 else (), closer=eyes.closer)
            kind = u.seen[0]
            notes, n = [f"{a.stage}: {a.note}"], a.item
            if a.ok:
                got_one = True
                if scene.BASKET_WELLS:
                    empty.add(eyes.cell(f))
                u._stow(n)
                if g.holding(m, d, "r", n):
                    kind = eyes.held(kind, u.upper)
                a = u.place_cutlery(n, kind=kind)
                notes.append(f"{a.stage}: {a.note}")
                if g.holding(m, d, "r", n):
                    b = u.place_on_counter(n)
                    notes.append(f"{b.stage}: {b.note}")
            else:
                failed.append((u.seen[1], set(u.tried)))
            g.set_gripper(ctrl, "r", 0.05)
            r = next(r for r in sc.evaluate() if r.name == n)
            log(json.dumps(dict(robot=robot, item=n, taken_for=kind, closer=eyes.looks, sure=round(float(f.sure), 2), off_mm=round(1000 * off),
                                ok=bool(r.correct_zone), aligned=bool(r.oriented and r.correct_zone), notes=notes,
                                sim_s=round(d.time), wall_s=round(time.time() - t1))))
        idle = 0 if got_one else idle + 1
        if idle > 3:
            break
    eyes.close()
    return sc


def by_itself(env, ctrl, robot, log=print, seed=0):
    """From a shut drawer to a shut drawer, with nothing but the robot moving things or finding them."""
    uo.use_arm("r")
    from planning import ArmPlanner

    ctrl.planner = ArmPlanner(ctrl)  # else the pitch arm can hook behind the head's post, and stay there
    ok, notes = open_drawer(ctrl, AhaRobotUnloader(Scene(env, ctrl, robot), storage="not needed"), robot)
    log(json.dumps(dict(drawer_opened=bool(ok), notes=notes, sim_s=round(ctrl.d.time))))
    sc = unload_seen(env, ctrl, robot, log=log, seed=seed)
    ok, notes = close_drawer(ctrl, AhaRobotUnloader(sc, storage="not needed"), robot)
    log(json.dumps(dict(drawer_shut=bool(ok), notes=notes, sim_s=round(ctrl.d.time))))
    return sc


def _can_take(sc, u, name, c, R):
    """Could the high arm take the end of the knife's handle, level and straight on (the one grip that suits the
    block on both robots), if the knife lay at c, R on the counter? Beside the open door, one laid askew with
    its handle towards the door leaves the base nowhere to stand."""
    m, d2 = sc.model, mujoco.MjData(sc.model)
    d2.qpos[:] = sc.data.qpos
    h = al.variants.home(sc.variant)
    for k in range(1, 7):  # the low arm will be folded back by then
        d2.qpos[m.joint(f"joint_r{k}").qposadr[0]] = h.get(f"joint_r{k}", 0.0)
    mujoco.mj_forward(m, d2)
    p, ways = c - 0.125 * R[:, 0], []
    for s in (1, -1):
        Rt = g.tcp_frame(R[:, 0], s * R[:, 1])
        ways.append([(p - 0.10 * Rt[:, 2], Rt), (p, Rt)])
    return g.solve_base(m, d2, "l", ways, ignore=[name], tries=80, keep=3, openings=[0.025] * 2,
                        keep_out=lambda *b: u._footprint_blocked(*b, margin=0.03, counter=True)) is not None


def knife_to_block(sc, name, spot=(-0.70, -0.55, -0.85, -1.0), seen=None):
    """The chef knife, in the pulled-out upper rack: the low arm lays it on the counter with its
    handle over the front edge, at one of the x in `spot`. The high arm takes the end of the handle,
    turns its hand down so that the blade hangs, and lowers it into a free slot of the block,
    or lays it back and takes it another way if it sits in the fingers so that no slot fits.
    seen: (type, position, rotation) in the rack as found by camera. Returns [(stage, ok, note)]."""
    ctrl, m, d = sc.ctrl, sc.model, sc.data
    b = m.body(name).id
    u = AhaRobotUnloader(sc, storage="not needed")
    steps = []

    def done(stage, ok, note=""):
        steps.append((stage, bool(ok), note))
        return steps

    on_counter = d.xpos[b][1] > 0 and abs(d.xpos[b][2] - scene.COUNTER_Z) < 0.05
    if not on_counter:
        uo.use_arm("r")  # still the high arm after an earlier knife
        a = u.pick(name, seen=seen)
        done(a.stage, a.ok, a.note)
        if not a.ok:
            return steps
        u._stow(name)
        rel = g.grasp_transform(m, d, "r", name)
        up = 1.0 if d.xmat[b][8] > 0 else -1.0
        # As straight as it goes: 30 degrees askew, the knife was once pushed off the edge by the opening fingers.
        got = None
        st = "nowhere the high arm could take it from"
        for turns in ((0, 15, -15), (30, -30)):
            ways, spots = [], []
            for x0 in spot:
                for yaw in np.radians(turns):
                    blade = np.array([np.sin(yaw), np.cos(yaw), 0.0])
                    iR = np.stack([blade, np.cross([0, 0, up], blade), [0, 0, up]], axis=1)
                    at = np.array([x0, 0.0, scene.COUNTER_Z + 0.010]) + 0.075 * blade
                    if not _can_take(sc, u, name, at - 0.004 * uo.Z, iR):
                        continue
                    spots.append(((at + 0.10 * uo.Z, iR), (at, iR)))
                    ways.append([g.tcp_for_item(rel, *pose) for pose in spots[-1]])
            got = u._plan_any(ways, [name], tries=3000, stats=(st := {})) if ways else None
            if got:
                break
        if not got:  # 45 degrees isn't offered: the high arm then misses the handle or can't reach the block
            return done("plan set-down", False, str(st)[:300])
        if not g.holding(m, d, "r", name):
            return done("carry", False, "dropped while stowing")
        _to(ctrl, u, got[0], slow=True)
        if not g.holding(m, d, "r", name):
            return done("carry", False, "dropped on the way to the counter")
        _line_up(ctrl, "r", b, spots[got[1]])
        _lower(ctrl, "r", b, spots[got[1]], steps=4)
        g.set_gripper(ctrl, "r", 0.03, 0.8)
        ctrl.move_joints("r", got[0].qs[0], 1.0)
        ctrl.run(0.5)
        ok = abs(d.xpos[b][2] - scene.COUNTER_Z) < 0.03 and abs(d.xmat[b][8]) > 0.98
        done("on the counter's edge", ok, str(d.xpos[b].round(3).tolist()))
        a = type(a)(name, "", bool(ok))
        g.set_gripper(ctrl, "r", 0.05)
        if not a.ok:
            return steps
    clear = al.clear_y() - 0.35
    q = lambda j: d.qpos[m.joint(j).qposadr[0]]  # noqa: E731
    g.drive_base(ctrl, q("base_x"), clear, q("base_yaw"), clear_y=None)
    u._travel_lift()  # or the folding arm catches on its own base
    uo.rest(ctrl, sc.variant, "r")
    uo.use_arm("l")
    u.side = "l"
    # Ways to hold the end of the handle, and ways to hang the knife over a free slot, either way
    # round. Few grips suit the block, so find one that does before picking the knife up.
    R, c = d.xmat[b].reshape(3, 3).copy(), d.xpos[b].copy()
    L = scene.ITEM_TYPES["chef_knife"].dims[0]
    taken = [sc.zone_of_point(sc.item_center(i.name)) for i in sc.layout.items if i.type == "chef_knife"]
    goals = []
    block, block_R = sc.frame_pose("knife_block")
    full = [int(z[-1]) for z in taken if z]
    for k in sorted((2, 1, 0), key=lambda k: -min([abs(k - f) for f in full] + [9])):
        for s in (1, -1) if f"block_{k}" not in taken else ():
            x, z = -uo.Z, s * block_R[:, 0]
            iR = np.stack([x, np.cross(z, x), z], axis=1)
            at = block + block_R @ [scene.BLOCK_SLOTS_X[k], 0, 0.035 + L / 2 + 0.006]
            goals.append(((at + 0.20 * uo.Z, iR), (at, iR)))
    # from the end of the handle, along the knife; how the hand leans; which way round
    grips = [(back, lean, s) for back in (0.125, 0.14, 0.11) for lean in (0, 20, -20, 40, -40) for s in (1, -1)]

    def hand(back, lean, s):
        axis, a = R[:, 0] * [1, 1, 0], np.radians(lean)
        return c - axis * back, g.tcp_frame(np.cos(a) * axis + np.sin(a) * uo.Z, s * R[:, 1])

    pick_why = ""  # why the last grip that suits the block couldn't be had
    for grip in range(3):
        got = None
        for _ in range(10):
            if not grips:
                return done("plan pick, high arm", False, "no grip left")
            rels = [(Rt.T @ (c - p), Rt.T @ R) for p, Rt in (hand(*k) for k in grips)]
            # the slot farthest from the knives already there first: beside one, a few degrees
            # of swing in the fingers are enough to hit its handle
            for some in (range(2), range(len(goals))):
                pairs = [(i, j) for i in range(len(grips)) for j in some if j < len(goals)]
                ways = [[g.tcp_for_item(rels[i], *pose) for pose in goals[j]] for i, j in pairs]
                fit = u._plan_any(ways, [name], tries=4000, touch_ok=(), stats=(st := {}))
                if fit:
                    break
            if not fit and pick_why:  # what is left doesn't suit the block
                return done("plan pick, high arm", False, pick_why)
            if not fit:  # with its middle over about 43 cm from the counter's front edge it's too far back
                return done("plan block", False, f"{_why(st)}, block {100 * block[1]:.0f} cm from the front edge")
            i = pairs[fit[1]][0]
            back, lean, turn = grips.pop(i)
            p, Rt = hand(back, lean, turn)
            got = u._plan_any([[(p - 0.10 * Rt[:, 2], Rt), (p, Rt)]], [name], openings=[0.025], tries=800, stats=(st := {}))
            if got:
                break
            pick_why = _why(st)
            grips = [k for k in grips if k[1:] != (lean, turn)] or grips  # a cm along the handle won't bring it in reach
        if not got:
            return done("plan pick, high arm", False, _why(st))
        lie = got[0]
        _to(ctrl, u, lie)
        g.set_gripper(ctrl, "l", 0.025)
        fs.go(ctrl, lie.qs[1], 1.2)
        g.close_gripper(ctrl, "l")
        p, Rt = g.tcp_pose(m, d, "l")
        g.move_tcp_pose(ctrl, "l", p + 0.15 * uo.Z - 0.05 * uo.Y, Rt, seconds=2.0)
        if not g.holding(m, d, "l", name):
            return done("grasp, high arm", False)
        done("held by the high arm", True)
        # The knife swings in the fingers as the hand turns down, so the plan may be off when it gets
        # there. The slot leaves 4 mm on each side: plan again with how it hangs, until it fits.
        fits, why = False, ""
        for again in range(4):
            rel = g.grasp_transform(m, d, "l", name)
            ways = [[g.tcp_for_item(rel, *pose) for pose in goal] for goal in goals]
            got = u._plan_any(ways, [name], tries=3000, touch_ok=(), stats=(st := {}))
            if not got:
                why = _why(st)
                break
            _to(ctrl, u, got[0], slow=True, turn_first=again == 0)
            if not g.holding(m, d, "l", name):
                return done("carry to the block", False)
            goal = goals[got[1]]
            off, tilt = _line_up(ctrl, "l", b, goal)
            why = f"{np.round(off * 1000).tolist()} mm, {tilt:.0f} deg off"
            if fits := np.abs(off).max() < 0.005 and tilt < 3:
                break
            g.drive_base(ctrl, q("base_x"), clear, q("base_yaw"), clear_y=None, speed=0.15)
        if fits:
            break
        done("line up with the slot", False, why)
        if grip == 2:
            return steps
        # It sits in the fingers in a way that no slot takes: lay it back where it was, grip it another way.
        g.drive_base(ctrl, q("base_x"), clear, q("base_yaw"), clear_y=None, speed=0.15)
        back = u._plan_any([[g.tcp_for_item(rel, c + dz * uo.Z, R) for dz in (0.12, 0.004)]], [name], tries=2500, stats=(st := {}))
        if not back:
            return done("lay it back on the counter", False, _why(st))
        _to(ctrl, u, back[0], slow=True)
        fs.go(ctrl, back[0].qs[1], 1.5)
        g.set_gripper(ctrl, "l", 0.03, 0.8)
        fs.go(ctrl, back[0].qs[0], 1.2)
        ctrl.run(0.5)
        R, c = d.xmat[b].reshape(3, 3).copy(), d.xpos[b].copy()
        g.drive_base(ctrl, q("base_x"), clear, q("base_yaw"), clear_y=None)
        if abs(c[2] - scene.COUNTER_Z) > 0.03 or c[1] < -0.05:
            return done("lay it back on the counter", False, str(c.round(3).tolist()))
        done("laid back on the counter", True, str(c.round(3).tolist()))
    _lower(ctrl, "l", b, goal, steps=10)
    g.set_gripper(ctrl, "l", 0.03)
    p, Rt = g.tcp_pose(m, d, "l")
    g.move_tcp_pose(ctrl, "l", p - 0.12 * Rt[:, 2], Rt, seconds=1.2)
    fs.run_awake(ctrl, 1.0)
    r = next(r for r in sc.evaluate() if r.name == name)
    return done("block", r.success, f"zone={r.zone} upright={r.oriented} settled={r.settled}, "
                                    f"was {np.round(off * 1000).tolist()} mm off above the slot, plan {again + 1}")


def _why(stats):
    hits = sorted(stats.pop("hits", {}).items(), key=lambda kv: -kv[1])[:4]
    return f"{stats} {hits}"


def _reach(ctrl, side, b, pose, seconds):
    """Hand to where the held item `b`, as it sits in the fingers now, comes to `pose`."""
    p, R = g.tcp_for_item(g.grasp_transform(ctrl.m, ctrl.d, side, ctrl.m.body(b).name), *pose)
    ctrl.move_joints(side, ctrl._ik_once(side, p, False, 100, None, R)[0], seconds, transit=False)


def _line_up(ctrl, side, b, goal):
    """Correct the held item above its place, twice. Returns how far off it is (m) and its tilt (deg)."""
    for _ in range(2):
        _reach(ctrl, side, b, goal[0], 1.0)
        ctrl.run(0.3)
    R = ctrl.d.xmat[b].reshape(3, 3)
    turn = np.degrees(np.arccos(np.clip((np.trace(R.T @ goal[0][1]) - 1) / 2, -1, 1)))
    return ctrl.d.xpos[b] - goal[0][0], turn


def _lower(ctrl, side, b, goal, steps):
    """Straight down from above the place."""
    m, d = ctrl.m, ctrl.d
    rel = g.grasp_transform(m, d, side, m.body(b).name)
    (p0, R), (p1, _) = (g.tcp_for_item(rel, *pose) for pose in goal)
    for k in range(1, steps + 1):
        ctrl.move_joints(side, ctrl._ik_once(side, p0 + (p1 - p0) * k / steps, False, 100, None, R)[0], 0.4, transit=False)


def _to(ctrl, u, plan, slow=False, turn_first=False):
    """Bring the arm to a plan's first pose in the clear lane, facing the plan's way, and then
    drive in with it: unfolding next to the counter would sweep the knife into it."""
    d, s = ctrl.d, u.side
    clear = al.clear_y() - 0.35
    x, y, yaw = plan.base
    speed = 0.15 if slow else 0.3
    q = np.array(plan.qs[0], float)

    def drive():
        g.drive_base(ctrl, x, clear, yaw, clear_y=clear, speed=speed, keep_out=lambda *b: u._footprint_blocked(*b, margin=0.02))
        _say(u, "drove")

    def raise_():
        fs.raise_to(ctrl, q, max(2.0, np.abs(q[1:] - d.qpos[ctrl.qadr[s]][1:]).max() / (0.5 if slow else 1.0)))

    if turn_first:  # a knife held level by its end sags in the fingers on the way: hang it first
        bx, byaw = (d.qpos[ctrl.m.joint(j).qposadr[0]] for j in ("base_x", "base_yaw"))
        g.drive_base(ctrl, bx, clear, byaw, clear_y=None, speed=speed)
        raise_()
        _let_hang(u)
        drive()
    else:
        u._travel_lift()
        drive()
        raise_()
    _say(u, "raised")
    g.drive_base(ctrl, x, y, yaw, clear_y=None, speed=speed)
    _say(u, "drove in")


def _let_hang(u):
    """The knife turns in the fingers while the arm moves, and friction then keeps it askew. Ease the
    grip until it pivots under its own weight to hang straight down, and close again."""
    ctrl, d, s = u.env.ctrl, u.env.data, u.side
    n = next(i.name for i in u.env.layout.to_unload if i.type == "chef_knife" and g.holding(ctrl.m, d, u.side, i.name))
    b = ctrl.m.body(n).id
    at = d.qpos[ctrl.m.joint(f"joint_{s}7r").qposadr[0]]
    z0 = d.xpos[b][2]
    for ease in (0.6, 0.68, 0.75, 0.8, 0.85):  # at 0.9 it fell
        if abs(d.xmat[b][6]) > 0.965 or not g.holding(ctrl.m, d, s, n):
            break
        g.set_gripper(ctrl, s, at * ease, 0.8)
        _say(u, f"eased to {ease}, z {(d.xpos[b][2] - z0) * 1000:.0f} mm")
    g.close_gripper(ctrl, s)
    _say(u, "closed")


def _say(u, what):
    import os
    if os.environ.get("KNIFE_DEBUG"):
        m, d = u.env.model, u.env.data
        n = next(i.name for i in u.env.layout.to_unload if i.type == "chef_knife")
        print("   ", what, u.side, g.holding(m, d, u.side, n), "knife", d.xpos[m.body(n).id].round(2), "axis",
              d.xmat[m.body(n).id].reshape(3, 3)[:, 0].round(2), "tcp", g.tcp_pose(m, d, u.side)[0].round(2),
              "hand", g.tcp_pose(m, d, u.side)[1][:, 2].round(2), flush=True)


def score(sc):
    """{type: [put away, facing its slot's way, of]}"""
    out = {}
    for r in sc.evaluate():
        if r.type in CUTLERY + ("chef_knife",):
            v = out.setdefault(r.type, [0, 0, 0])
            v[0] += r.success
            v[1] += r.success and r.oriented
            v[2] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--dishwasher", default="simple", choices=["simple", "real"])
    ap.add_argument("--only", nargs="+", help="these kinds only")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--vision", action="store_true",
                    help="the robot opens and shuts the drawer and finds the cutlery and the slots with its wrist camera")
    ap.add_argument("--knife", action="store_true", help="only the chef knife, from the upper rack to the block")
    ap.add_argument("--insert", type=float, default=0.0, metavar="CM",
                    help="raise the floor of the cutlery basket by this much, so that teaspoons stick out (3 works well)")
    ap.add_argument("--sorted", action="store_true", help="basket loaded with one kind of cutlery per compartment; "
                    "the robot knows which, and --insert is then only under the teaspoons")
    ap.add_argument("--wells", action="store_true", help="each compartment of the basket split into 2 x 2 wells, one piece in each")
    ap.add_argument("--loaded", metavar="FILE", help="the cutlery stands where a robot loaded it: what full_load.py --save wrote for the same seed and basket")
    args = ap.parse_args()
    scene.use_dishwasher(args.dishwasher)
    scene.BASKET_INSERT = args.insert / 100
    scene.BASKET_SORTED, scene.BASKET_WELLS = args.sorted, args.wells
    scene.set_cupboard_height(1.55, 0.28)
    for seed in args.seeds:
        t0 = time.time()
        env = uo.build(args.robot, seed, args.knife, cutlery=True, loaded=json.loads(Path(args.loaded).read_text()) if args.loaded else None)
        ctrl = al.Controller(env.model, env.data)
        ctrl.run(1.0)
        if args.knife:
            slide_drawer(ctrl, False)
            for i in env.layout.to_unload:
                if i.type == "chef_knife":
                    steps = knife_to_block(Scene(env, ctrl, args.robot), i.name)
                    print(json.dumps(dict(robot=args.robot, seed=seed, dishwasher=args.dishwasher, knife=steps[-1][1],
                                          steps=steps, wall_s=round(time.time() - t0))), flush=True)
            continue
        say = lambda s: print(s, flush=True)  # noqa: E731
        if args.vision:
            slide_drawer(ctrl, False)
            sc = by_itself(env, ctrl, args.robot, log=say, seed=seed)
        else:
            sc = unload_cutlery(env, ctrl, args.robot, log=say, tries=args.tries, only=args.only)
        print(json.dumps(dict(robot=args.robot, seed=seed, dishwasher=args.dishwasher, score=score(sc),
                              wall_min=round((time.time() - t0) / 60, 1))), flush=True)


if __name__ == "__main__":
    main()
