"""Load a full mixed load from the counter into one dishwasher in a single run, dish after dish.

The whole load stands on the counter: cutlery in rows, each kind of plate in a pile, cups and bowls.
The robot loads cutlery and plates into the lower rack, pushes it in, pulls the upper one out
(sim/dishwasher_cycle), loads the chef knife, glasses, mugs and bowls, and pushes that in too.
Plates and cutlery may take another free slot, and cups may stand further along their row. A dish
that is still on the counter after a miss is tried again. Nothing is put right by hand: what falls
over in the rack stays that way. Only a dish that was given up on is taken away.

Dish positions come from the simulator, or with --vision from the robot's two cameras.
--handed and --slide-racks bring back the help from the simulator that earlier results had.

    MUJOCO_GL=egl python sim/dishwasher_loading/scripts/full_load.py --robot tall_onepost --dishwasher real --seeds 0 1 [--vision]
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "sim" / "dishwasher_loading"), str(ROOT / "sim" / "design_study")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from dishwasher_loading import aharobot_loading as al  # noqa: E402
from dishwasher_loading.seeing import Eyes, NotSeen  # noqa: E402
import unload_cycle  # noqa: E402
from unload_full import find, slide_racks  # noqa: E402

from belief import of as belief_of  # noqa: E402  (its folder is on the path once al is there)
import self_check  # noqa: E402

g, scene = al.g, al.scene
FIRST = {"cutlery": 0, "plate": 1, "hollow": 2}  # lower rack: the plates would be in the way of the basket


def order(items, targets):
    """Lower rack first; there cutlery, then plates; in the upper rack the back row first. Plates go in from left to right, dinner and side
    plates in turn: each one settles leaning left, and would close the slot for a side plate to its left."""
    def key(it):
        t = targets[it.name]
        upper = t.where == "dishwasher_upper"
        kind = al.ITEM_TYPES[it.type].kind
        # the chef knife lies flat in front of the glasses, which would be in the hand's way
        return upper, it.type != "chef_knife" if upper else FIRST[kind], t.pos[0] if kind == "plate" else -round(t.pos[1], 2), t.pos[0]
    return sorted(items, key=key)


def on_the_counter(lay, todo, seed) -> None:
    """The whole load on the counter, as someone might leave it: cutlery in rows left of the
    dishwasher, and right of it a pile of each kind of plate, cups in front and bowls behind.
    Nothing is exactly in line, and mug handles point anywhere."""
    rng = np.random.default_rng([seed, 5])
    kind = lambda it: al.ITEM_TYPES[it.type].kind
    z0 = scene.COUNTER_Z + 0.001
    near = lambda s: rng.uniform(-s, s)
    turned = lambda a: np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
    small = [i for i in todo if kind(i) == "cutlery" and i.type != "chef_knife"]
    small = [small[k] for k in rng.permutation(len(small))]
    for k, it in enumerate(small):  # two side by side in each row
        it.pos = np.array([-0.82 + 0.29 * (k % 2) + near(0.01), 0.05 + 0.055 * (k // 2) + near(0.004), z0 + 0.012])
        it.quat = turned(near(np.radians(8)) + rng.choice([0, np.pi]))
    for it in todo:
        if it.type == "chef_knife":
            it.pos, it.quat = np.array([-0.68, 0.06 + 0.055 * ((len(small) + 1) // 2), z0 + 0.012]), turned(near(np.radians(4)))
    for t, x in (("dinner_plate", 0.62), ("side_plate", 0.93)):
        pile = [i for i in todo if i.type == t][::-1]  # the first one to load on top
        r, th = al.ITEM_TYPES[t].dims
        for k, it in enumerate(pile):
            it.pos = np.array([x + near(0.005), r + 0.012 + near(0.005), z0 + th / 2 + (th + 0.001) * k])
            it.quat = turned(near(np.pi))
    cups = [i for i in todo if i.type in ("mug", "glass")]
    for k, it in enumerate([cups[k] for k in rng.permutation(len(cups))]):
        it.pos = np.array([1.12 + 0.16 * (k % 4) + near(0.01), (0.10 if k < 4 else 0.24) + near(0.015), z0 + 0.001])
        if k == 5 and sum(i.type == "bowl" for i in todo) > 2:  # the third bowl stands there
            it.pos[0] += 0.38 - 1.28  # between the dishwasher and the plates instead
            it.pos[1] += 0.12 - 0.24
        it.quat = turned(near(np.pi))
    for k, it in enumerate([i for i in todo if i.type == "bowl"]):
        it.pos = np.array([1.635 - 0.19 * k + near(0.005), 0.27 + near(0.015), z0 + 0.001])  # the widest scanned bowls are 17.4 cm
        it.quat = turned(near(np.pi))


def front_first(todo, targets) -> list:
    """What stands in front of something else on the counter has to go first."""
    todo = list(todo)
    for _ in range(len(todo) ** 2):
        for i, a in enumerate(todo):
            if al.ITEM_TYPES[a.type].kind != "hollow":
                continue
            j = next((j for j in range(i + 1, len(todo)) if al.ITEM_TYPES[todo[j].type].kind == "hollow"
                      and abs(todo[j].pos[0] - a.pos[0]) < 0.12 and todo[j].pos[1] < a.pos[1] - 0.05), None)
            if j is None:
                continue
            b = todo[j]
            if a.type == b.type:  # these can swap their places in the rack, which are filled in a good order
                todo[i], todo[j] = b, a
                targets[a.name].pos, targets[b.name].pos = targets[b.name].pos, targets[a.name].pos
                targets[a.name].quat, targets[b.name].quat = targets[b.name].quat, targets[a.name].quat
            else:
                todo.insert(i, todo.pop(j))
            break
        else:
            return todo
    return todo


PLATES_TO = {"dinner_plate": 0.06, "side_plate": 0.03}  # m: with the bowl stands, slots further right are taken


def make_room(lay, bowl):
    """Bowls go into printed stands in the lower rack (sim/bowl_placement), one behind the other, back one first.
    Plates that would stand there get another slot of their row. Returns what is left without a place."""
    sys.path.insert(0, str(ROOT / "sim" / "bowl_placement"))
    import robot_bowls as rb

    rb.P.use_bowl(bowl)
    rb.P.STAND_AT = rb.STANDS
    shape, out, targets = rb.P.Shape(bowl), [], lay.rack_targets
    bowls = [i for i in lay.items if i.type == "bowl"]
    for k, it in enumerate(bowls):
        t = targets.pop(it.name)
        it.name = t.name = f"bowl_{k}"
        t.where, t.pos = "dishwasher_lower", np.array([*rb.P.stand_spot(shape, *rb.STANDS[k]), 0.1])
        targets[it.name] = t
    last = scene.PLATE_ROWS["dinner_plate"][0] + 3 * scene.PLATE_PITCH
    for t, to in PLATES_TO.items():
        x0, _ = scene.PLATE_ROWS[t]
        mine = [targets[i.name] for i in lay.items if i.type == t]
        free = [x for x in (x0 + scene.PLATE_PITCH * k for k in range(5)) if x < to and all(abs(x - q.pos[0]) > 0.01 for q in mine)]
        if t == "dinner_plate":  # the slot nearest the bowls last: a plate there is in the hand's way when side plates go in front of it
            free.sort(key=lambda x: abs(x - last) < 0.01)
        for q in mine:
            if q.pos[0] > to or t == "dinner_plate" and abs(q.pos[0] - last) < 0.01 and free:
                if free:
                    q.pos = np.array([free.pop(0), *q.pos[1:]])
                else:
                    out.append(q.name)
    lay.items = [i for i in lay.items if i.name not in out]
    spots = al.free_spots
    al.free_spots = lambda env, name: [p for p in spots(env, name) if p[0] < PLATES_TO.get(env._item_type[name], 1.0)]
    return out


def bowl_washed(env, name) -> bool:
    """In the lower rack, its opening at least 10 degrees below level."""
    b = env.model.body(name).id
    o, Rr = env.frame_pose("lower_rack")
    p = Rr.T @ (env.data.xpos[b] - o)
    return bool(np.abs(p[:2]).max() < 0.27 and 0 < p[2] < 0.3 and env.data.xmat[b][8] < -0.17)


def put(m, d, name, pos, quat):
    j = m.body(name).jntadr[0]
    a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
    d.qpos[a:a + 3], d.qpos[a + 3:a + 7], d.qvel[v:v + 6] = pos, quat, 0
    if b := belief_of(d):
        b.take()
    else:
        mujoco.mj_forward(m, d)


def fold(ctrl, tr, before=None):
    """Arm back to its ready pose, and the robot back in front of the counter. `before`: x of what it goes to next. Moving
    everything together, it waits in front of that instead of always in the same place."""
    h = al.variants.home(al.VARIANT)
    home = np.array([h.get(f"joint_{al.SIDE}{k}", 0.0) for k in range(1, 7)])
    if al.together.ON and al.together.go(ctrl, to := (al.START_BASE if before is None else (before, *al.START_BASE[1:])), al.chassis_blocked, al.SIDE,
                                             first=home, grip={al.SIDE: 0.0}):
        return g.look_on_arrival(ctrl, *to)
    g.set_gripper(ctrl, al.SIDE, 0.0)
    al._patient_move(ctrl, home, 3.0, tr, exact=True)
    g.drive_base(ctrl, *al.START_BASE, clear_y=al.clear_y(), keep_out=al.chassis_blocked)


def look_over(eyes, ctrl, env, done, log) -> list:
    """The dishes seen on the counter, as [scene.PlacedItem] with the kind and place they are seen as,
    in no order. Which simulated dish each of them is only matters for the bookkeeping. The robot
    knows what is in the load, so that a pile holds more plates than the top one."""
    m, d, lay = env.model, env.data, env.layout
    left = {i.name: i for i in lay.items if i.name not in done}
    where = {n: d.xpos[m.body(n).id].copy() for n in left}
    out, ghosts, wrong = [], [], []
    for o in sorted(eyes.survey(ctrl), key=lambda o: -o.fit):
        flat = al.ITEM_TYPES[o.type].kind == "plate"
        near = [n for n in left if np.linalg.norm(where[n][:2] - o.pos[:2]) < 0.05]
        if o.fit < 0.72 or o.pos[2] > scene.COUNTER_Z + 0.2 or not near:
            ghosts.append([o.type, *np.round(o.pos, 2).tolist(), round(o.fit, 2)])
            continue
        if flat:  # all of the pile, from the top
            near = sorted((n for n in near if al.ITEM_TYPES[left[n].type].kind == "plate"), key=lambda n: -where[n][2]) or near[:1]
        else:
            near = [min(near, key=lambda n: np.linalg.norm(where[n] - o.pos))]
        for n in near:
            wrong += [[n, o.type]] if left[n].type != o.type else []
            out.append(scene.PlacedItem(n, o.type, o.pos.copy(), None, "counter"))
            del left[n]
    log(json.dumps(dict(looked_over_counter=len(out), not_seen=sorted(left), wrong_kind=wrong, not_there=ghosts)))
    return out


def assign(items, targets) -> None:
    """Rack places for the items by the kind they were seen as; one that is taken for another kind
    gets a place of that kind while there are any."""
    free = {}
    for t in (targets[i.name] for i in items):
        free.setdefault(t.type, []).append(t)
    new, over = {}, []
    for it in items:
        if free.get(it.type):
            new[it.name] = free[it.type].pop(0)
        else:
            over.append(it)
    rest = [t for ts in free.values() for t in ts]
    for it in over:
        new[it.name] = rest.pop(0)
        it.type = new[it.name].type  # there can't be one more of those: it must be one of these
    for it in items:
        targets[it.name] = dataclasses.replace(new[it.name], name=it.name)


def run(robot, hand, seed, bowls=True, on_step=None, log=print, push_racks=True, handed=False, eyes=None,
        localize=False, only=None, save=None, stand=None):
    """push_racks: the robot slides the racks itself (sim/dishwasher_cycle); else the simulator does.
    handed: the simulator hands it one dish at a time, else all stand on the counter from the start.
    eyes: a seeing.Eyes, to find the dishes with the head's two cameras; else the simulator says where they are."""
    if push_racks:
        unload_cycle.prepare()  # before the scene is built
    al.VARIANT, al.GRIPPER, al.PLANNER, al.FREE_SPOTS, al.EYES = robot, hand, True, True, eyes
    lay = al.loading_layout(seed)
    if not bowls:
        lay.items = [i for i in lay.items if i.type != "bowl"]
        lay.rack_targets = {i.name: lay.rack_targets[i.name] for i in lay.items}
    if only:
        lay.items = [i for i in lay.items if i.type in only]
        lay.rack_targets = {i.name: lay.rack_targets[i.name] for i in lay.items}
    al.adjust_targets(lay)
    no_room = make_room(lay, stand) if stand else []
    wait = {}
    for k, it in enumerate(lay.items):  # waiting on the floor, far from the robot
        it.pos, it.quat = np.array([4.0 + 0.4 * (k % 6), -4.0 - 0.4 * (k // 6), 0.02]), np.array([1.0, 0, 0, 0])
        wait[it.name] = it.pos
    todo = order(lay.items, lay.rack_targets)
    if not handed:
        on_the_counter(lay, todo, seed)
        todo = front_first(todo, lay.rack_targets)
    where = {n: t.where for n, t in lay.rack_targets.items()}
    env = al.make_env(lay, "dishwasher_lower" not in where.values(), al.WRIST_CONTROLLER, sleep=True, glaze=not handed)
    real, judge = (env.model, env.data), copy.copy(env)  # `judge` keeps the score
    if localize:  # from here on env, m and d are what the robot believes
        import belief
        from vision.landmarks import Eyes as Landmarks

        b, rng = belief.Belief(*real, seed=seed), np.random.default_rng(4100 + seed)
        b.within = dict(dishwasher=list(env._item_names))
        b.shift_real("dishwasher", *rng.uniform(-0.005, 0.005, 2), np.radians(rng.uniform(-0.4, 0.4)))
        env.model, env.data = b.bm, b.bd
        if eyes:  # its wheels' errors and the looks round are simulated instead
            eyes.drive_error = 0.0
    m, d = env.model, env.data
    ctrl = al.Controller(m, d, on_step=on_step)
    from planning import ArmPlanner

    ctrl.planner = ArmPlanner(ctrl)
    door = unload_cycle.Door(ctrl, robot, shut=False) if push_racks else None
    ctrl.run(1.0)
    if localize:
        b.eyes = Landmarks(b, seed)
        find(ctrl, "dishwasher", log)
    rows, racks = {}, {}
    loader = None
    if stand:
        import robot_bowls

        loader = robot_bowls.Loader(ctrl, env, robot, stand, hand, sum(i.type == "bowl" for i in lay.items))

    def fine():
        return {n for n in rows if (bowl_washed(judge, n) if stand and n.startswith("bowl") else al.result(judge, n).success)}

    def put_bowl(it):
        good, t0 = fine(), time.time()
        al.keep_awake(m, d, [it.name])
        fold(ctrl, al.Trial(it.name, it.type, planner=ctrl.planner))
        stage, notes = loader.put(it.name)
        g.set_gripper(ctrl, al.SIDE, 0.05)
        fold(ctrl, al.Trial(it.name, it.type, planner=ctrl.planner))
        al.keep_awake(m, d, env._item_names)
        ctrl.run(1.0)
        al.keep_awake(m, d, env._item_names, False)
        ok = bowl_washed(judge, it.name)
        if not ok and not stage == "in":
            put(m, d, it.name, wait[it.name], [1, 0, 0, 0])
        rows[it.name] = self_check.judge(dict(item=it.name, ok=ok, stage=stage, tries=1), parts=[it.type])
        log(json.dumps(dict(robot=robot, hand=hand, seed=seed) | rows[it.name] | dict(
            spoilt=sorted(good - fine()), notes=notes, sim_s=round(d.time), wall_s=round(time.time() - t0))))

    def put_away(it, after=None):
        """One dish into its rack, or up to two tries at it. after: the next one."""
        if it.type in scene.PLATE_ROWS:  # its slot may have been taken by an earlier plate
            tgt = lay.rack_targets[it.name]
            o, Rr = env.frame_pose("lower_rack")
            if any(abs((Rr.T @ (d.xpos[m.body(n).id] - o) - tgt.pos)[:2]).max() < 0.03 for n in rows):
                tgt.pos = (al.free_spots(env, it.name) or [tgt.pos])[0]
        if handed:
            put(m, d, it.name, *al.staged_pose(it.type))
        good, t0, notes = fine(), time.time(), []
        b = m.body(it.name).id
        if not handed and (np.linalg.norm((d.xpos[b] - it.pos)[:2]) > 0.05 or d.xmat[b][8] < 0.9):
            notes.append(f"already moved to {np.round(d.xpos[b], 2).tolist()} from {np.round(it.pos, 2).tolist()}, "
                         f"up {d.xmat[b][8]:.2f}")
        al.keep_awake(m, d, [it.name])
        for attempt in (1, 2):
            al.PATIENT = attempt == 2
            if attempt == 2 and scene.BASKET_SORTED and it.type in al.CUTLERY:  # the other end up: held by that end, it may fit
                w, x, y, z = lay.rack_targets[it.name].quat
                lay.rack_targets[it.name].quat = np.array([-z, y, -x, w])
            ctrl.run(1.0)
            if eyes:
                eyes.next_item(it.name, it.pos)
                eyes.log.clear()
            tr = al.Trial(it.name, it.type, planner=ctrl.planner)
            try:
                al.load_item(ctrl, env, it, tr, "roll_over" if al.ITEM_TYPES[it.type].kind == "hollow" else None)
            except NotSeen as e:
                tr.stage = "look"
                tr.notes.append(str(e))
            notes += [f"-- try {attempt}: {tr.stage}"] + tr.notes[-12:]
            if eyes and eyes.pos is not None and tr.stage == "side pick":  # it has been pulled to the edge: look for it there next
                it.pos = eyes.pos.copy()
            if g.holding(m, d, al.SIDE, it.name) and not tr.success and al.put_back(ctrl, it.name, tr):
                notes.append("no way into the rack found, put back on the counter")
                if tr.put_at is not None:
                    it.pos = np.array(tr.put_at)
            elif g.holding(m, d, al.SIDE, it.name) and not tr.success:
                notes.append("still in the hand, let go over the floor")
                g.drive_base(ctrl, al.START_BASE[0], -1.5, al.START_BASE[2], clear_y=al.clear_y(), keep_out=al.chassis_blocked)
            g.set_gripper(ctrl, al.SIDE, 0.05)
            fold(ctrl, tr, (it if not tr.success and attempt == 1 else after or it).pos[0])
            p = d.xpos[b]
            on_counter = p[2] > scene.COUNTER_Z - 0.05 and p[1] > -0.12
            if tr.success or not on_counter or (tr.stage == "plan place" and al.ITEM_TYPES[it.type].kind == "plate"):
                break  # (all free slots were tried for a plate)
        al.keep_awake(m, d, env._item_names)  # let anything that was knocked finish falling
        ctrl.run(1.0)
        al.keep_awake(m, d, env._item_names, False)
        if not tr.success and not al.result(judge, it.name).correct_zone:
            put(m, d, it.name, wait[it.name], [1, 0, 0, 0])  # given up on: taken away, from the counter or the floor
        rows[it.name] = self_check.judge(dict(item=it.name, ok=bool(tr.success and al.result(judge, it.name).success), stage=tr.stage, tries=attempt), parts=[it.type])
        spoilt = sorted(good - fine())
        tell = not tr.success or notes[0].startswith("already")
        log(json.dumps(dict(robot=robot, hand=hand, seed=seed) | rows[it.name] | dict(
            spoilt=spoilt, notes=notes if tell else [], looks=eyes.log if eyes else [], sim_s=round(d.time),
            wall_s=round(time.time() - t0))))

    def move_racks(how):
        """how: "swap" (lower in, upper out) or "shut" (upper in)."""
        nonlocal racks
        before, t0 = fine(), d.time
        if not door:
            racks = slide_racks(ctrl, True)
        else:
            door.swap("upper") if how == "swap" else door.push_in("upper")
            fold(ctrl, al.Trial("", "", planner=ctrl.planner))
            if how == "swap":
                find(ctrl, "dishwasher", log)
            racks = {k: round(door.cycle.machine.rack(k), 3) for k in ("lower", "upper")}
        name = lambda i: m.body(m.geom_bodyid[i]).name
        dishes = {i.name for i in lay.items}
        stuck = sorted({" on ".join(sorted((name(c.geom1), name(c.geom2)))) for c in d.contact[:d.ncon]
                        if "dishwasher" in name(c.geom1) + name(c.geom2) and {name(c.geom1), name(c.geom2)} & dishes
                        or {name(c.geom1), name(c.geom2)} == {"lower_rack", "upper_rack"}})
        log(json.dumps(dict(racks=racks, sim_s=round(d.time - t0), steps=door.steps if door else [], touching=stuck,
                            moved_out_of_place=sorted(before - fine()))))

    if eyes:
        seen = look_over(eyes, ctrl, env, rows, log)
        assign(seen, lay.rack_targets)
        todo = front_first(order(seen, lay.rack_targets), lay.rack_targets)
        env._item_type.update({i.name: i.type for i in seen})
    for rack in ("dishwasher_lower", "dishwasher_upper"):
        if rack not in where.values():
            continue
        if rack == "dishwasher_upper" and "dishwasher_lower" in where.values():
            move_racks("swap")
        here = [i for i in todo if lay.rack_targets[i.name].where == rack]
        for it, after in zip(here, [*here[1:], None]):
            if stand and it.type == "bowl":
                put_bowl(it)
            else:
                put_away(it, None if stand and after is not None and after.type == "bowl" else after)
        if eyes and any(w == rack and n not in rows for n, w in where.items()):  # some are missing: look again
            for it in look_over(eyes, ctrl, env, rows, log):
                if lay.rack_targets[it.name].type == it.type and where[it.name] == rack:
                    env._item_type[it.name] = it.type
                    put_away(it)
    if door and "dishwasher_upper" in where.values():
        move_racks("shut")
    al.keep_awake(m, d, env._item_names)
    ctrl.run(2.0)
    if localize:
        b.eyes.close()
        log(json.dumps(b.summary()))
        env, (m, d) = judge, real
    done, total = Counter(), Counter(i.type for i in lay.items)
    fails = {}
    for it in lay.items:
        r = al.result(env, it.name)
        if stand and it.type == "bowl":
            r.success = bowl_washed(env, it.name)
        r.success = bool(r.success and not rows.get(it.name, {}).get("touched_itself"))
        done[it.type] += r.success
        if not r.success:
            row = rows.get(it.name, dict(stage="never found", ok=False))
            fails[it.name] = row["stage"] + (" (was in place at first)" if row["ok"] else "")
            o, Rr = env.frame_pose(r.target_zone)
            fails[it.name] += (f"; in_rack={r.correct_zone} settled={r.settled} oriented={r.oriented}, at "
                               f"{np.round(Rr.T @ (d.xpos[m.body(it.name).id] - o), 3).tolist()} in the rack, "
                               f"axis {np.round(d.xmat[m.body(it.name).id].reshape(3, 3)[:, 2], 2).tolist()}")
    if save:  # where the cutlery ended up, for sim/design_study/unload_cutlery.py --loaded
        o, Rr = env.frame_pose("lower_rack")
        quat = np.zeros(4)
        at = {}
        for i in lay.items:
            if i.type in al.CUTLERY and i.name not in fails:
                b = m.body(i.name).id
                mujoco.mju_mat2Quat(quat, (Rr.T @ d.xmat[b].reshape(3, 3)).ravel())
                at[i.name] = [(Rr.T @ (d.xpos[b] - o)).tolist(), quat.tolist()]
        Path(save).write_text(json.dumps(at))
    extra = dict(no_room=no_room) if stand else {}
    if scene.BASKET_SORTED:  # of the pieces loaded well: how many are among their kind, and alone in their place
        cells = {i.name: al.basket_cell(env, i.name) for i in lay.items if i.type in al.CUTLERY and i.name not in fails}
        kind = {i.name: i.type for i in lay.items}  # what they really are
        right = [n for n, k in cells.items() if k is not None and scene.basket_kind(k) == kind[n]]
        extra |= dict(cutlery_among_its_kind=len(right), and_alone_in_its_place=sum(list(cells.values()).count(cells[n]) == 1 for n in right),
                     astray=sorted(set(cells) - set(right)))
    extra |= {k: v for k, v in self_check.judge(dict(ok=True, stage="racks")).items() if k == "touched_itself"}  # with no dish in hand
    jammed = [k for k in ("lower", "upper") if racks and abs(racks[k]) > 0.03 and (door or k == "lower")]  # can't be shut then
    return dict(robot=robot, hand=hand, dishwasher=scene.DISHWASHER, seed=seed,
                racks_not_in=jammed, loaded=[sum(done.values()), sum(total.values())],
                by_type={t: [done[t], total[t]] for t in total}, fails=fails, sim_min=round(d.time / 60, 1)) | extra | together_log(), env


def together_log() -> dict:
    """How many drives went together with the arm, and why the others didn't."""
    log = al.together.LOG
    return dict(moved_together=sum("took_s" in e for e in log), not_together=dict(Counter(e["why"] for e in log if "why" in e))) if log else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--hand", help="by default flat_pads with --stand bowl_white; a 12 cm hand without --stand leaves bowls out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--dishwasher", default="real", choices=["simple", "real"])
    ap.add_argument("--handed", action="store_true", help="the simulator hands the robot one dish at a time")
    ap.add_argument("--vision", action="store_true", help="find the dishes with the robot's two cameras (robot/vision)")
    ap.add_argument("--localize", action="store_true",
                    help="the robot isn't told where it and the dishwasher are: it finds out with its head camera (robot/vision/landmarks.py)")
    ap.add_argument("--slide-racks", action="store_true", help="the simulator slides the racks, not the robot")
    ap.add_argument("--save", metavar="FILE", help="write down where the cutlery stands in the basket at the end (one seed)")
    ap.add_argument("--one-at-a-time", action="store_true", help="the base, lift and arm never move at the same time, as before 2027-01-01")
    ap.add_argument("--only", nargs="+", choices=list(al.ITEM_TYPES), help="load only these kinds")
    ap.add_argument("--sorted", action="store_true", help="one kind of cutlery per compartment of the basket")
    ap.add_argument("--wells", action="store_true", help="slotted basket: each compartment split into 2 x 2 wells, one piece in each")
    ap.add_argument("--insert", type=float, default=0.0, metavar="CM", help="raised floor in the basket; with --sorted only under the teaspoons")
    ap.add_argument("--stand", metavar="BOWL", help="bowls of this kind (e.g. bowl_white) go into printed stands in the lower rack (sim/bowl_placement); for --hand flat_pads")
    args = ap.parse_args()
    if args.hand is None:
        args.hand, args.stand = "flat_pads", args.stand or "bowl_white"
    al.together.ON = not args.one_at_a_time
    scene.use_dishwasher(args.dishwasher)
    scene.BASKET_INSERT, scene.BASKET_SORTED, scene.BASKET_WELLS = args.insert / 100, args.sorted, args.wells
    for seed in args.seeds:
        t0 = time.time()
        r, _ = run(args.robot, args.hand, seed, args.hand in ("wide_flat_pads", "wide_250", "wide_low") or args.stand, log=lambda s: print(s, flush=True),
                   push_racks=not args.slide_racks, handed=args.handed, eyes=Eyes(seed=seed) if args.vision else None, localize=args.localize, only=args.only,
                   save=args.save, stand=args.stand)
        print(json.dumps(r | dict(wall_min=round((time.time() - t0) / 60, 1))), flush=True)


if __name__ == "__main__":
    main()
