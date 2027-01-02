"""Start a loaded dishwasher, let it finish, open it again.

    MUJOCO_GL=egl python sim/dishwasher_cycle/run_cycle.py --robot tall_onepost pitch_onepost --seeds 0 1 2
    ... --dishwasher real --video outputs/cycle
    ... --only press        # one step alone, from the state the steps before it should leave
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from cycle import Cycle, let_sleep, run_awake  # noqa: E402
from motions import Controller, Mover, scene, variants, wd  # noqa: E402
from self_check import judge  # noqa: E402

START_BASE = (-0.9, -1.45, np.pi / 2)
ONLY = ("racks", "pod", "lid", "door", "press", "open", "pull", "start")


def build(robot, seed, fill=1.0, dishes=True, base=START_BASE, noslip=10, sleep=True):
    """(model, data, layout, names of the dishes), with the dishwasher open, loaded, both racks out."""
    scene.WORKING = True
    lay = scene.sample_layout(seed, fill)
    # cupboard and drawer stay as they are: only what is in the dishwasher matters here
    lay.items = [i for i in lay.items if i.where.startswith("dishwasher") and dishes]
    m = variants.attach(scene.build_mjcf(lay, gripper=False, removable_basket=True), robot).compile()
    m.opt.noslip_iterations = noslip
    if sleep:
        let_sleep(m)
    d = mujoco.MjData(m)
    d.qpos[m.joint("lower_rack_slide").qposadr[0]] = scene.RACK_OUT_Q  # as the layout has them
    d.qpos[m.joint("door_hinge").qposadr[0]] = np.pi / 2
    d.qpos[m.joint("lid_slide").qposadr[0]] = -wd.LID_TRAVEL
    variants.set_home(m, d, robot, base=base, lift=1.0)
    return m, d, lay


def upset(m, d, lay, racks0):
    """Dishes that fell over or left their rack, against where they stood in it at the start."""
    out = []
    for i in lay.items:
        rack, p0, R0 = racks0[i.name]
        b = m.body(i.name).id
        p = d.xpos[b] - d.xpos[m.body(rack).id]
        # tilt of the dish's axis: a plate rolling along between its tines, or a cup turning on the spot, is fine
        turn = np.degrees(np.arccos(np.clip(abs(d.xmat[b].reshape(3, 3)[:, 2] @ R0[:, 2]), 0, 1)))
        moved = np.abs(p - p0) > [0.05, 0.20 if "plate" in i.type else 0.05, 0.05]
        if moved.any() or (turn > 30 and scene.ITEM_TYPES[i.type].kind != "cutlery"):
            out.append(f"{i.name}: moved {np.round(100 * (p - p0)).astype(int).tolist()} cm, tipped {turn:.0f} degrees")
    return out


def standing(m, d, lay):
    out = {}
    for i in lay.items:
        rack = "lower_rack" if i.where == "dishwasher_lower" else "upper_rack"
        b = m.body(i.name).id
        out[i.name] = (rack, d.xpos[b] - d.xpos[m.body(rack).id], d.xmat[b].reshape(3, 3).copy())
    return out


def shift(b, seed):
    """Nothing stands quite where the robot's map has it: the dishwasher is a few mm off, the bucket and the button up to some cm."""
    rng = np.random.default_rng(6100 + seed)
    u = lambda a: rng.uniform(-a, a)  # noqa: E731
    m = b.m
    inside = [m.body(i).name for r in ("lower", "upper") for i in wd.dishes_in(m, b.d, r)]
    b.shift_real("dishwasher", u(0.005), -0.0035 + u(0.0035), np.radians(u(0.4)), inside)
    b.shift_real("pod_bucket", u(0.05), u(0.05), 0.0, [m.body(i).name for i in b.hidden])
    m.body_pos[m.body("start_button").id][0] += u(0.02)
    mujoco.mj_forward(m, b.d)
    b.refresh()


def run(robot, seed, on_step=None, dishes=True, only=None, say=print, tries=3, plan_seconds=25.0, sleep=True, racks=("upper", "lower"),
        camera=False):
    """camera: the robot has to find everything by itself, see sight.py."""
    from planning import ArmPlanner

    m, d, lay = build(robot, seed, dishes=dishes, sleep=sleep)
    ctrl = Controller(m, d, on_step=on_step)
    ctrl.planner = ArmPlanner(ctrl, seed=seed)
    machine = wd.Machine(m, d)
    machine.attach(ctrl)
    ctrl.run(1.0)  # pods fall into place
    machine.set(**{r: scene.RACK_OUT_Q for r in racks if only in (None, "racks")},
                **({} if only in (None, "racks") else dict(lower=0.0)))
    ctrl.run(0.5)
    sight = None
    if camera:
        from sight import by_camera

        cy, sight = by_camera(m, d, robot, seed, seed, on_step, say, lambda b: shift(b, seed), tries=tries, plan_seconds=plan_seconds)
        ctrl, mv, machine = cy.ctrl, cy.mv, cy.machine.real
    else:
        mv = Mover(ctrl, machine, robot, seed=seed, log=say)
        cy = Cycle(mv, tries=tries, plan_seconds=plan_seconds)
    before = standing(m, d, lay)
    ok = True
    if only is None or only in (*ONLY[:5], "start"):
        if only in ("door", "press", "lid", "start"):  # a pod is already in the cup
            door, sh = m.body("dw_door_body").id, wd.shape()
            a = m.joint("pod_0_free").qposadr[0]
            p = d.xpos[door] + d.xmat[door].reshape(3, 3) @ [0, sh.inner - wd.CUP_DEPTH + wd.POD[2] + 0.001, sh.cup_z]
            d.qpos[a:a + 7] = [*p, 1, 0, 0, 0]
            machine.set(lid_shut=only != "lid", door=0.0 if only == "press" else None)
            ctrl.run(0.3)
        if only is not None and camera:
            cy._look()
        if only is None:
            ok = cy.start()
        elif only == "racks":
            ok = all([cy.step(f"push {r} rack in", cy.push_rack, r) for r in racks])
        else:
            ok = {"pod": lambda: cy.step("pod into cup", cy.pod_into_cup), "lid": lambda: cy.step("shut lid", cy.shut_lid),
                  "door": lambda: cy.step("shut door", cy.shut_door),
                  "start": cy.shut_and_start, "press": lambda: cy.step("press start twice", cy.press_start)}[only]()
    # what counts is how things really are, not what the robot makes of it
    if only in ("pod", "lid", "door", "racks"):
        ok = ok and {"pod": lambda: machine.pod_in_cup() is not None, "lid": lambda: machine.lid_latched, "door": lambda: machine.door_shut,
                     "racks": lambda: min(machine.rack(r) for r in racks) > -0.02}[only]()
    started = ok and machine.state == "running"
    if only in (None, "press", "start"):
        ok = started
    reopened = None
    if (only is None and started) or only in ("open", "pull"):
        if only is None:
            mv.fold()
            cy.machine.finish_wash()
            if cy.sight:
                cy.sight.white_in = False
        else:
            machine.set(door=0.0 if only == "open" else None, lid_shut=False)
            ctrl.run(0.3)
            if camera:
                cy._look()
        if only == "pull":
            reopened = all([cy.step(f"pull {r} rack out", cy.pull_rack, r) for r in racks[::-1]])
        else:
            reopened = cy.step("open door", cy.open_door) if only else cy.reopen(("lower",))
            if reopened and only is None:
                # the upper one next, once the lower one has been emptied: push it back in first
                reopened = cy.step("push lower rack back in", cy.push_rack, "lower") and cy.step(
                    "pull upper rack out", cy.pull_rack, "upper")
        ok = reopened
    run_awake(ctrl, 2.0)
    if only is None:  # still as it should be once everything has come to rest
        ok = ok and machine.rack("upper") < scene.RACK_OUT_Q + 0.03
    fallen = upset(m, d, lay, before) if dishes else []
    if sight:
        sight.close()
    failed = next((s.name for s in cy.steps[::-1] if not s.ok), None)
    return judge(dict(robot=robot, seed=seed, dishwasher=scene.DISHWASHER, ok=bool(ok), started=bool(started), reopened=reopened,
                steps=[dict(name=s.name, ok=s.ok, tries=s.tries, sim_s=s.sim_s, notes=s.notes) for s in cy.steps],
                fallen=fallen, n_dishes=len(lay.items), pod_squeeze_N=round(float(cy.pod_force), 1), machine=machine.log,
                sim_s=round(float(d.time), 1), **(dict(looks=sight.log) if sight else {})), step=failed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", nargs="+", default=["tall_onepost", "pitch_onepost"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--dishwasher", choices=("simple", "real"), default="simple")
    ap.add_argument("--only", choices=ONLY, default=None)
    ap.add_argument("--empty", action="store_true", help="no dishes in the racks (quicker)")
    ap.add_argument("--tries", type=int, default=3, help="attempts per step")
    ap.add_argument("--plan-seconds", type=float, default=25.0)
    ap.add_argument("--video", default=None, help="folder for MP4s")
    ap.add_argument("--out", default=None, help="JSON lines file to add results to")
    ap.add_argument("--no-sleep", action="store_true", help="simulate things at rest too (much slower)")
    ap.add_argument("--camera", action="store_true", help="the robot finds itself, the dishwasher and the pods with its cameras")
    ap.add_argument("--button", choices=("front", "top"), default="front", help="on the front, or on the door's top edge")
    args = ap.parse_args()
    scene.use_dishwasher(args.dishwasher)
    scene.BUTTON = args.button
    for seed in args.seeds:
        for robot in args.robot:
            frames, rend = [], [None, 0]

            def on_step(m, d):
                rend[1] += 1
                if args.video and rend[1] % 250 == 0:  # 2 a second, played at 20: 10 times real speed
                    if rend[0] is None:
                        rend[0] = mujoco.Renderer(m, 480, 640)
                    c = mujoco.MjvCamera()
                    c.lookat[:], c.distance, c.azimuth, c.elevation = (-0.1, -0.45, 0.6), 2.7, 35, -22
                    rend[0].update_scene(d, c)
                    frames.append(rend[0].render())

            t0 = time.time()
            r = run(robot, seed, on_step, not args.empty, args.only, tries=args.tries, plan_seconds=args.plan_seconds, sleep=not args.no_sleep,
                    camera=args.camera)
            r["wall_s"] = round(time.time() - t0)
            print(json.dumps(r), flush=True)
            if args.out:
                with open(args.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
            if frames:
                import imageio

                os.makedirs(args.video, exist_ok=True)
                imageio.mimsave(f"{args.video}/{robot}_{args.dishwasher}_{seed}{'_' + args.only if args.only else ''}.mp4", frames, fps=20)
                rend[0].close()


if __name__ == "__main__":
    main()
