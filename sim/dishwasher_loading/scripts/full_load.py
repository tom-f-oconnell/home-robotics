"""Load a full mixed load into one dishwasher in a single run, dish after dish.

Every dish is brought to the same spot on the counter when it's its turn (the simulator puts it
there, as a person handing them over would). The robot then loads it among the dishes that are
already in the racks: cutlery and plates in the lower rack, then the chef
knife, glasses, mugs and bowls in the upper one. Plates and cutlery may take another free slot,
and cups may stand further along their row. A dish that is still on the counter is tried again.
Nothing is put right by hand: what falls over in the rack stays that way. Between the two racks
the simulator slides one in and the other out. Dish positions come from the simulator.

    MUJOCO_GL=egl python sim/dishwasher_loading/scripts/full_load.py --robot tall_onepost --hand wide_flat_pads \\
        --dishwasher real --seeds 0 1
"""

from __future__ import annotations

import argparse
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
from unload_full import slide_racks  # noqa: E402

g, scene = al.g, al.scene
FIRST = {"cutlery": 0, "plate": 1}  # lower rack: the plates would be in the way of the basket


def order(lay):
    """Lower rack first; there cutlery, then plates; in the upper rack the back row first."""
    def key(it):
        t = lay.rack_targets[it.name]
        upper = t.where == "dishwasher_upper"
        kind = al.ITEM_TYPES[it.type].kind
        # the chef knife lies flat in front of the glasses, which would be in the hand's way
        return upper, it.type != "chef_knife" if upper else FIRST[kind], -round(t.pos[1], 2), t.pos[0]
    return sorted(lay.items, key=key)


def put(m, d, name, pos, quat):
    j = m.body(name).jntadr[0]
    a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
    d.qpos[a:a + 3], d.qpos[a + 3:a + 7], d.qvel[v:v + 6] = pos, quat, 0
    mujoco.mj_forward(m, d)


def fold(ctrl, tr):
    """Arm back to its ready pose, and the robot back in front of the counter."""
    h = al.variants.home(al.VARIANT)
    g.set_gripper(ctrl, al.SIDE, 0.0)
    al._patient_move(ctrl, np.array([h.get(f"joint_{al.SIDE}{k}", 0.0) for k in range(1, 7)]), 3.0, tr, exact=True)
    g.drive_base(ctrl, *al.START_BASE, clear_y=al.clear_y(), keep_out=al.chassis_blocked)


def run(robot, hand, seed, bowls=True, on_step=None, log=print):
    al.VARIANT, al.GRIPPER, al.PLANNER, al.FREE_SPOTS = robot, hand, True, True
    lay = al.loading_layout(seed)
    if not bowls:
        lay.items = [i for i in lay.items if i.type != "bowl"]
        lay.rack_targets = {i.name: lay.rack_targets[i.name] for i in lay.items}
    al.adjust_targets(lay)
    wait, racks = {}, {}
    for k, it in enumerate(lay.items):  # waiting on the floor, far from the robot
        it.pos, it.quat = np.array([4.0 + 0.4 * (k % 6), -4.0 - 0.4 * (k // 6), 0.02]), np.array([1.0, 0, 0, 0])
        wait[it.name] = it.pos
    todo = order(lay)
    upper = lay.rack_targets[todo[0].name].where == "dishwasher_upper"
    env = al.make_env(lay, upper, al.WRIST_CONTROLLER, sleep=True)
    m, d = env.model, env.data
    ctrl = al.Controller(m, d, on_step=on_step)
    from planning import ArmPlanner

    ctrl.planner = ArmPlanner(ctrl)
    ctrl.run(1.0)
    rows = {}
    for it in todo:
        if (lay.rack_targets[it.name].where == "dishwasher_upper") != upper:
            upper = True
            before = {n: al.result(env, n).success for n in rows}
            racks = slide_racks(ctrl, True)
            name = lambda i: m.body(m.geom_bodyid[i]).name
            dishes = {i.name for i in lay.items}
            stuck = sorted({" on ".join(sorted((name(c.geom1), name(c.geom2)))) for c in d.contact[:d.ncon]
                            if "dishwasher" in name(c.geom1) + name(c.geom2) and {name(c.geom1), name(c.geom2)} & dishes
                            or {name(c.geom1), name(c.geom2)} == {"lower_rack", "upper_rack"}})
            log(json.dumps(dict(racks=racks, touching=stuck, moved_out_of_place=[
                n for n, ok in before.items() if ok and not al.result(env, n).success])))
        roll = al.ITEM_TYPES[it.type].kind == "hollow"
        if it.type in scene.PLATE_ROWS:  # its slot may have been taken by an earlier plate
            tgt = lay.rack_targets[it.name]
            o, Rr = env.frame_pose("lower_rack")
            if any(abs((Rr.T @ (d.xpos[m.body(n).id] - o) - tgt.pos)[:2]).max() < 0.03 for n in rows):
                tgt.pos = (al.free_spots(env, it.name) or [tgt.pos])[0]
        put(m, d, it.name, *al.staged_pose(it.type))
        good = {n for n in rows if al.result(env, n).success}
        t0, notes = time.time(), []
        for attempt in (1, 2):
            ctrl.run(1.0)
            tr = al.Trial(it.name, it.type, planner=ctrl.planner)
            al.load_item(ctrl, env, it, tr, "roll_over" if roll else None)
            notes += [f"-- try {attempt}: {tr.stage}"] + tr.notes[-6:]
            if g.holding(m, d, al.SIDE, it.name) and not tr.success and al.put_back(ctrl, it.name, tr):
                notes.append("no way into the rack found, put back on the counter")
            elif g.holding(m, d, al.SIDE, it.name) and not tr.success:
                notes.append("still in the hand, let go over the floor")
                g.drive_base(ctrl, al.START_BASE[0], -1.5, al.START_BASE[2], clear_y=al.clear_y(), keep_out=al.chassis_blocked)
            g.set_gripper(ctrl, al.SIDE, 0.05)
            fold(ctrl, tr)
            p = d.xpos[m.body(it.name).id]
            on_counter = p[2] > scene.COUNTER_Z - 0.05 and p[1] > -0.12
            if tr.success or not on_counter:
                break
        if not tr.success and not al.result(env, it.name).correct_zone:
            put(m, d, it.name, wait[it.name], [1, 0, 0, 0])  # given up on: taken away, from the counter or the floor
        rows[it.name] = dict(item=it.name, ok=bool(tr.success), stage=tr.stage, tries=attempt)
        spoilt = sorted(n for n in good if not al.result(env, n).success)
        log(json.dumps(dict(robot=robot, hand=hand, seed=seed) | rows[it.name] | dict(
            spoilt=spoilt, notes=[] if tr.success else notes, sim_s=round(d.time), wall_s=round(time.time() - t0))))
    ctrl.run(2.0)
    done, total = Counter(), Counter(i.type for i in lay.items)
    fails = {}
    for it in lay.items:
        r = al.result(env, it.name)
        done[it.type] += r.success
        if not r.success:
            fails[it.name] = rows[it.name]["stage"] + (" (was in place at first)" if rows[it.name]["ok"] else "")
            o, Rr = env.frame_pose(r.target_zone)
            fails[it.name] += (f"; in_rack={r.correct_zone} settled={r.settled} oriented={r.oriented}, at "
                               f"{np.round(Rr.T @ (d.xpos[m.body(it.name).id] - o), 3).tolist()} in the rack, "
                               f"axis {np.round(d.xmat[m.body(it.name).id].reshape(3, 3)[:, 2], 2).tolist()}")
    jammed = racks and abs(racks["lower"]) > 0.03  # then the machine can't be closed and run
    return dict(robot=robot, hand=hand, dishwasher=scene.DISHWASHER, seed=seed,
                lower_rack_jammed=bool(jammed), loaded=[sum(done.values()), sum(total.values())],
                by_type={t: [done[t], total[t]] for t in total}, fails=fails, sim_min=round(d.time / 60, 1)), env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--hand", default="wide_flat_pads", help="with the stock hand, bowls are left out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--dishwasher", default="real", choices=["simple", "real"])
    args = ap.parse_args()
    scene.use_dishwasher(args.dishwasher)
    for seed in args.seeds:
        t0 = time.time()
        r, _ = run(args.robot, args.hand, seed, args.hand == "wide_flat_pads", log=lambda s: print(s, flush=True))
        print(json.dumps(r | dict(wall_min=round((time.time() - t0) / 60, 1))), flush=True)


if __name__ == "__main__":
    main()
