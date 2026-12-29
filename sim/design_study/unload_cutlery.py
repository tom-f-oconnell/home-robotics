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
    args = ap.parse_args()
    scene.use_dishwasher(args.dishwasher)
    scene.set_cupboard_height(1.55, 0.28)
    for seed in args.seeds:
        t0 = time.time()
        env = uo.build(args.robot, seed, False, cutlery=True)
        ctrl = al.Controller(env.model, env.data)
        ctrl.run(1.0)
        sc = unload_cutlery(env, ctrl, args.robot, log=lambda s: print(s, flush=True), tries=args.tries, only=args.only)
        print(json.dumps(dict(robot=args.robot, seed=seed, dishwasher=args.dishwasher, score=score(sc),
                              wall_min=round((time.time() - t0) / 60, 1))), flush=True)


if __name__ == "__main__":
    main()
