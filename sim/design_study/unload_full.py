"""Unload all plates, bowls, mugs and glasses of a full dishwasher in one go, with one arm on a post.

The method is unload_onepost.py's: the low right arm takes a dish from the rack to the counter,
the high left arm puts it on a shelf. Here it goes on in one scene until nothing more can be
moved, so dishes pile up on the shelves: side plates on the dinner plates and glasses beside them
at 1.55 m, mugs and bowls at 1.83 m. A dish that can't be taken now is tried again when others have gone.

With --cutlery it goes on with unload_cutlery.py: the chef knife from the upper rack to its block,
then the lower rack out again, and the cutlery basket into the drawer's slots.

With --door the dishwasher starts shut and the robot opens it and moves the racks (unload_cycle.py).
Without it, the door starts open and the simulator slides the racks. The simulator always moves the
cutlery drawer. Dish positions come from the simulator, or with --vision from the robot's cameras (see_racks.py,
see_cutlery.py) as long as a dish is in the rack; then from the simulator again.

    MUJOCO_GL=egl python sim/design_study/unload_full.py --robot tall_onepost --seeds 2 3 --door --cutlery
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import unload_cutlery as uc
import unload_cycle
import unload_onepost as uo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot"))
from vision.aim import nod  # noqa: E402
from self_check import judge  # noqa: E402

fs, al, g, scene = uo.fs, uo.al, uo.g, uo.scene
SHELF = {"dinner_plate": "shelf_0_0", "side_plate": "shelf_0_0", "mug": "shelf_1_0", "glass": "shelf_0_1", "bowl": "shelf_1_1"}
SPOTS = (-0.62, -0.95)  # where on the counter dishes change hands; the second if the first is taken


def slide_racks(ctrl, upper, seconds=5.0):
    """Pull one rack out and push the other one in, slowly, with a force on the rack itself."""
    m, d = ctrl.m, ctrl.d
    js = {k: m.joint(f"{k}_rack_slide") for k in ("lower", "upper")}
    goal = {"lower": 0.0 if upper else scene.RACK_OUT_Q, "upper": scene.RACK_OUT_Q if upper else 0.0}
    for k in ("lower", "upper") if upper else ("upper", "lower"):  # never both out
        j = js[k]
        q0 = d.qpos[j.qposadr[0]]
        n = int(seconds / 0.02)
        for i in range(n + 25):
            want = q0 + (goal[k] - q0) * min(1.0, i / n)
            d.qfrc_applied[j.dofadr[0]] = np.clip(4000 * (want - d.qpos[j.qposadr[0]]) - 200 * d.qvel[j.dofadr[0]], -150, 150)
            ctrl.run(0.02)
        d.qfrc_applied[j.dofadr[0]] = 0.0
    return {k: round(float(d.qpos[j.qposadr[0]]), 3) for k, j in js.items()}


def move_racks(ctrl, door, upper):
    """This rack out and the other one in: by the robot if it has a `door`, else by the simulator."""
    if door is None:
        return slide_racks(ctrl, upper)
    door.swap("upper" if upper else "lower")
    return door.steps[-2:]


def on_shelf(m, d, name, shelf):
    z = scene.make_zones()[shelf]
    c = d.xpos[m.body(name).id]
    return bool(np.all(c > z.lo - 0.01) and np.all(c < z.hi) and abs(d.xmat[m.body(name).id][8]) > 0.95)


def upset(b, env, rng):
    """Nothing stands quite where the map has it: the dishwasher a few mm, the knife block and the cutlery tray up
    to some cm and degrees. What stands in them moves along."""
    u = lambda a: rng.uniform(-a, a)  # noqa: E731
    inside = lambda w: [i.name for i in env.layout.items if i.where.startswith(w)]  # noqa: E731
    known = {b.m.body(k).name for k in b.bodies}
    b.within = dict(dishwasher=inside("dishwasher") + [n for n in ("cutlery_basket",) if n in known],
                    knife_block=inside("block"), organiser=inside("slot"))
    # Out from the counter only: pushed in by 3 mm or so, its door catches behind the counter's edge and can't open.
    b.shift_real("dishwasher", u(0.005), -0.0035 + u(0.0035), np.radians(u(0.4)), b.within["dishwasher"])
    b.shift_real("knife_block", u(0.05), u(0.05), np.radians(u(20)), b.within["knife_block"])
    b.shift_real("organiser", u(0.012), u(0.04), np.radians(u(1.5)), b.within["organiser"])


UNSURE = dict(dishwasher=(0.005, 0.005, 0.007), knife_block=(0.03, 0.03, np.radians(12)), organiser=(0.008, 0.025, np.radians(1.2)))
LOOK_FROM = dict(dishwasher=(0.0, None), knife_block=(1.1, -0.45), organiser=(0.6, -1.1))


def find(ctrl, thing, log=None):
    """With --localize: go and see where a thing that shifts about stands now. What stands in it moves along on
    the robot's map."""
    b = ctrl.belief
    if not b or not b.eyes:
        return
    fix = None
    x, y = LOOK_FROM[thing]
    clear = al.clear_y()
    for dx in (0.0, -0.12, 0.12):
        b.since = max(b.since, 1.0)  # look round once more on arrival
        g.drive_base(ctrl, x + dx, clear if y is None else y, np.pi / 2, clear_y=clear, keep_out=al.chassis_blocked)
        along = [n for n in b.within[thing] if np.hypot(*(ctrl.d.xpos[ctrl.m.body(n).id] - ctrl.d.xpos[ctrl.m.body(thing).id])[:2]) < 1.2
                 and (thing != "dishwasher" or abs(ctrl.d.xpos[ctrl.m.body(n).id][0]) < 0.32 and ctrl.d.xpos[ctrl.m.body(n).id][2] < 0.86)]
        up = b.eyes.aim(thing)
        nod(ctrl, up)
        fix = b.eyes.find(thing, along, UNSURE[thing])
        nod(ctrl, 0.0 if up else None)
        if fix and fix.sure:
            break
    g.drive_base(ctrl, x, clear, np.pi / 2, clear_y=None)
    if log:
        log(json.dumps(dict(looked_for=thing, sure=bool(fix and fix.sure), miss_mm_deg=(b.miss(thing) * [1e3, 1e3, 57.3]).round(1).tolist())))


def run(robot, seed, on_step=None, log=print, cutlery=False, door=False, vision=False, localize=False):
    if door:
        unload_cycle.prepare()
    env = uo.build(robot, seed, False, both=True, cutlery=cutlery)
    m, d = real = env.model, env.data
    if localize:  # from here on m and d are what the robot believes; `real` is for the score
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot"))
        import belief
        from vision.landmarks import Eyes

        b = belief.Belief(m, d, seed=seed)
        upset(b, env, np.random.default_rng(4100 + seed))
        m, d = env.model, env.data = b.bm, b.bd
    types = {i.name: i.type for i in env.layout.items if i.type in SHELF}
    racks = {i.name: i.where.endswith("upper") for i in env.layout.items}
    ctrl = al.Controller(m, d, on_step=on_step)
    ctrl.run(1.0)
    if localize:
        b.eyes = Eyes(b, seed)
    if cutlery:  # shut while the robot works at the counter above it
        log(json.dumps(dict(seed=seed, drawer=uc.slide_drawer(ctrl, False))))
    door = unload_cycle.Door(ctrl, robot) if door else None
    if door:
        find(ctrl, "dishwasher", log)
        opened = door.open()
        log(json.dumps(dict(seed=seed, door=door.steps)))
        if not opened:
            return dict(robot=robot, seed=seed, total=[0, len(types)], stop="could not open the dishwasher")
    find(ctrl, "dishwasher", log)
    here = [None]  # the shelf in use
    fs.shelved_bodies = lambda _m: [m.body(n).id for n, t in types.items() if here[0] and n != here[1]
                                    and np.all(d.xpos[m.body(n).id] > here[0].lo - 0.02) and np.all(d.xpos[m.body(n).id] < here[0].hi)]
    here.append(None)
    where = {n: SHELF[t] for n, t in types.items()}
    history, touched = [], {}  # dish -> which parts of the robot touched each other meanwhile
    eyes = None
    if vision:
        from see_racks import RackEyes

        eyes = RackEyes(ctrl, seed)

    def fetch(n, t, again, seen, notes):
        """One dish from the rack over the counter to its shelf. n: its name in the simulator; t: what the robot
        takes it for; seen: where it saw it, or None for its exact place. Returns (out of the rack, on the shelf, stage)."""
        here[0] = None
        taken = [d.xpos[m.body(k).id][0] for k in types if abs(d.xpos[m.body(k).id][2] - scene.COUNTER_Z) < 0.2
                 and d.xpos[m.body(k).id][1] > -0.1]
        spot = next((x for x in SPOTS if all(abs(x - o) > 0.28 for o in taken)), None)
        if spot is None:
            return None, False, "no room left on the counter"
        uo.use_arm("r")
        stage = uo.from_rack(ctrl, env, n, t, notes, seed=again, seen=seen)
        out = stage not in ("plan pick", "grasp")
        ok = False
        if out:
            if stage == "held":
                stage = uo.to_counter(ctrl, env, n, t, notes, x=spot)
            ok = stage == "on counter"
            g.set_gripper(ctrl, "r", 0.05)
        uo.rest(ctrl, robot, "r")
        if ok:
            uo.use_arm("l")
            here[0], here[1] = scene.make_zones()[SHELF[t]], n
            tr = al.Trial(n, t)
            it = next(i for i in env.layout.items if i.name == n)
            ok = False
            if fs.pick(ctrl, env, it, t, tr):
                # no place found among the others: look again, cups also beside the bowls
                for k, s in enumerate([SHELF[t]] * 2 + ([SHELF["bowl"]] if t in ("mug", "glass") else [])):
                    here[0], where[n] = scene.make_zones()[s], s
                    ok = bool(fs.put_on_shelf(ctrl, env, it, t, tr, s, aside=True, seed=k))
                    if ok or not g.holding(m, d, "l", n):
                        break
            stage = "shelf: " + tr.stage
            notes += tr.notes
            if g.holding(m, d, "l", n):  # found no way onto the shelf: give up on it, let go over the floor
                notes.append("still in the hand, dropped on purpose")
                g.drive_base(ctrl, d.qpos[m.joint("base_x").qposadr[0]], -1.4, d.qpos[m.joint("base_yaw").qposadr[0]], clear_y=None)
            g.set_gripper(ctrl, "l", 0.05)
            uo.rest(ctrl, robot, "l")
        return out, ok, stage

    for upper in (False, True):
        if upper:
            log(json.dumps(dict(seed=seed, racks=move_racks(ctrl, door, True))))
            find(ctrl, "dishwasher", log)
        # When cups run out of room they go beside others: the new arms do best with glasses first, the stock
        # arms, which come in level, with mugs first.
        last = "mug" if ctrl.pitch_arm else "glass"
        if eyes:
            by_sight(eyes, upper, last, fetch, types, m, d, history, lambda **k: log(json.dumps(dict(robot=robot, seed=seed) | k)))
            continue
        left = sorted((n for n in types if racks[n] == upper), key=lambda n: types[n] == last)
        for again in range(3):
            for n in list(left):
                t, t0, notes = types[n], time.time(), []
                out, ok, stage = fetch(n, t, again, None, notes)
                if out is None:
                    log(json.dumps(dict(seed=seed, stop=stage)))
                    left = []
                    break
                if out:
                    left.remove(n)
                row = judge(dict(ok=ok, stage=stage), parts=[t])
                if row.get("touched_itself"):
                    touched[n] = row["touched_itself"]
                history.append((n, row["ok"], stage))
                log(json.dumps(dict(robot=robot, seed=seed, item=n, attempt=again, **row, notes=notes,
                                    sim_s=round(d.time), wall_s=round(time.time() - t0))))
            if not left:
                break
    if cutlery:
        here[0] = None
        sc = put_cutlery_away(env, ctrl, robot, seed, log, door, vision, eyes)
    if eyes:
        eyes.close()
    ctrl.run(2.0)
    if localize:
        b.eyes.close()
        log(json.dumps(b.summary()))
        m, d = env.model, env.data = real
        if cutlery:
            sc.model, sc.data = real
    first = {n: on_shelf(m, d, n, where[n]) for n in types}, uc.score(sc) if cutlery else {}
    fs.run_awake(ctrl, 2.0)
    good = {n: on_shelf(m, d, n, where[n]) for n in types}
    good = {n: bool(ok and n not in touched) for n, ok in good.items()}
    small = dict(cutlery=uc.score(sc)) if cutlery else {}
    if rest := judge(dict(ok=True, stage="door, racks and cutlery")).get("touched_itself"):
        small["touched_itself"] = rest
    # did anything only look put away because it was asleep?
    small["changed_awake"] = [n for n in types if good[n] != first[0][n] and n not in touched] + [t for t, v in small.get("cutlery", {}).items() if v != first[1][t]]
    done, total = Counter(), Counter(types.values())
    for n, ok in good.items():
        done[types[n]] += ok
    return dict(robot=robot, seed=seed, total=[sum(good.values()), len(good)], by_type={t: [done[t], total[t]] for t in total},
                missing={n: [h[2] for h in history if h[0] == n] for n, ok in good.items() if not ok}, sim_min=round(d.time / 60, 1)) | small | (dict(door=[sum(s["ok"] for s in door.steps), len(door.steps)]) if door else {})


def by_sight(eyes, upper, last, fetch, types, m, d, history, log):
    """Empty a rack by camera: look at all of it, take a dish, check on the others, and so on. When none are
    left that it can take, look at the whole rack again for any it missed or nudged."""
    at, missed = [], False  # where it has tried already
    tried = lambda f: sum(t == f.type and np.hypot(*(p - f.pos)[:2]) < 0.035 for t, p in at)  # noqa: E731
    for round_ in range(4):
        t0 = time.time()
        found = eyes.look(upper, tipped=round_ > 0)
        real = [n for n in types if in_rack(m, d, n, upper)]
        log(look=round_, upper=upper, found=[[f.type, round(float(f.score), 2)] for f in found], there=len(real), wall_s=round(time.time() - t0),
            unseen=[[n, *(1000 * d.xpos[m.body(n).id]).round().tolist(), *d.xmat[m.body(n).id].reshape(3, 3)[:, 2].round(2).tolist()]
                    for n in real if not any(np.linalg.norm(d.xpos[m.body(n).id] - f.pos) < 0.03 for f in found)])
        took = 0
        while found:
            f = min(found, key=lambda f: (f.type == last, tried(f), -f.score))
            if tried(f) >= 3:  # nothing to be had there
                found = [o for o in found if o is not f]
                continue
            t0, notes = time.time(), []
            # only to follow it in the simulator: which dish it really is
            n = min(types, key=lambda n: np.linalg.norm(d.xpos[m.body(n).id] - f.pos))
            off = d.xpos[m.body(n).id] - f.pos
            seen = eyes.pose(f)
            out, ok, stage = fetch(n, f.type, tried(f), seen, notes)
            at.append((f.type, f.pos.copy()))
            history.append((n, ok, stage))
            log(item=n, taken_for=f.type, sure=round(float(f.score), 2), off_mm=(off * 1000).round(1).tolist(), ok=ok, stage=stage, notes=notes,
                sim_s=round(d.time), wall_s=round(time.time() - t0))
            if out is None:
                return
            took += out
            missed = missed or not out
            found = [o for o in found if o is not f] if out else found
            if found:
                before = {spot_of(o): o.score for o in found}
                again = eyes.look(upper, known=found)
                # one has moved, by a nudge or a missed grip: look at the whole rack
                found = again if len(again) == len(found) and all(
                    o.score > before.get(spot_of(o), 1.0) - 0.08 for o in again) else eyes.look(upper, tipped=missed)
        if not took:
            break


def spot_of(f):
    return f.type, *np.round(f.pos[:2] / 0.03).astype(int).tolist()


def in_rack(m, d, name, upper):
    p, r = d.xpos[m.body(name).id], d.xpos[m.body(f"{'upper' if upper else 'lower'}_rack").id]
    return bool(np.all(np.abs(p - r)[:2] < 0.3) and -0.02 < p[2] - r[2] < 0.25)


def put_cutlery_away(env, ctrl, robot, seed, log, door=None, vision=False, eyes=None):
    """After the dishes: chef knife while the upper rack is still out, then the basket."""
    m, d = ctrl.m, ctrl.d
    sc = uc.Scene(env, ctrl, robot)
    if any(i.type == "chef_knife" for i in env.layout.to_unload):
        find(ctrl, "knife_block", log)
    for i in [i for i in env.layout.to_unload if i.type == "chef_knife"]:
        for _ in range(3 if eyes else 1):  # by camera a miss is worth another look
            t0 = time.time()
            uo.use_arm("r")
            f = None
            if eyes and in_rack(m, d, i.name, True):
                f = next(iter(eyes.look(True, types=("chef_knife",))), None)
                log(json.dumps(dict(robot=robot, seed=seed, item=i.name, seen=f and [round(float(f.score), 2),
                    (1000 * (f.pos - d.xpos[m.body(i.name).id])).round(1).tolist()])))
                if f is None:
                    continue
            steps = uc.knife_to_block(sc, i.name, seen=f and (f.type, *eyes.pose(f)))
            for s in "rl":  # wherever it went wrong, start the next piece with empty hands
                if g.holding(m, d, s, i.name):
                    g.drive_base(ctrl, d.qpos[m.joint("base_x").qposadr[0]], -1.4, d.qpos[m.joint("base_yaw").qposadr[0]], clear_y=None)
                g.set_gripper(ctrl, s, 0.05)
                uo.rest(ctrl, robot, s)
            log(json.dumps(dict(robot=robot, seed=seed, item=i.name, ok=steps[-1][1], steps=steps, sim_s=round(d.time),
                                wall_s=round(time.time() - t0))))
            on_counter = d.xpos[m.body(i.name).id][1] > 0 and abs(d.xpos[m.body(i.name).id][2] - scene.COUNTER_Z) < 0.05
            if steps[-1][1] or not (on_counter or in_rack(m, d, i.name, True)):
                break
    uo.use_arm("r")
    if vision:
        log(json.dumps(dict(seed=seed, racks=move_racks(ctrl, door, False))))
        sc = uc.by_itself(env, ctrl, robot, log=log, seed=seed)
    else:
        log(json.dumps(dict(seed=seed, racks=move_racks(ctrl, door, False), drawer=uc.slide_drawer(ctrl, True))))
        sc = uc.unload_cutlery(env, ctrl, robot, log=log)
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--hand", help="another gripper of robot/aharobot/variants.py, such as wide_250 (18 cm, on 25 cm rails)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2])
    ap.add_argument("--dishwasher", default="simple", choices=["simple", "real"])
    ap.add_argument("--cab-z0", type=float, default=1.55)
    ap.add_argument("--spacing", type=float, default=0.28)
    ap.add_argument("--cutlery", action="store_true", help="also the chef knife and the cutlery basket")
    ap.add_argument("--vision", action="store_true",
                    help="the robot finds the dishes in the racks with its head camera, opens the cutlery drawer, "
                         "and finds cutlery and slots with its wrist camera")
    ap.add_argument("--localize", action="store_true",
                    help="the robot isn't told where it and the furniture are: wheels drift, the dishwasher, knife block and cutlery "
                         "tray stand a little off, and it finds itself and them with its head camera")
    ap.add_argument("--door", action="store_true", help="start shut: the robot opens the door and moves the racks")
    ap.add_argument("--insert", type=float, default=0.0, metavar="CM",
                    help="raise the floor of the cutlery basket by this much, so that teaspoons stick out (3 works well)")
    ap.add_argument("--sorted", action="store_true", help="basket loaded with one kind of cutlery per compartment; "
                    "the robot knows which, and --insert is then only under the teaspoons")
    ap.add_argument("--wells", action="store_true", help="each compartment of the basket split into 2 x 2 wells, one piece in each")
    ap.add_argument("--one-at-a-time", action="store_true", help="the base, lift and arm never move at the same time (slower)")
    args = ap.parse_args()
    al.together.ON = not args.one_at_a_time
    uo.al.GRIPPER = args.hand
    scene.use_dishwasher(args.dishwasher)
    scene.BASKET_INSERT = args.insert / 100
    scene.BASKET_SORTED, scene.BASKET_WELLS = args.sorted, args.wells
    scene.set_cupboard_height(args.cab_z0, args.spacing)
    for seed in args.seeds:
        t0 = time.time()
        r = run(args.robot, seed, log=lambda s: print(s, flush=True), cutlery=args.cutlery, door=args.door, vision=args.vision, localize=args.localize)
        print(json.dumps(r | dict(hand=args.hand or "stock", dishwasher=args.dishwasher, wall_min=round((time.time() - t0) / 60, 1))), flush=True)


if __name__ == "__main__":
    main()
