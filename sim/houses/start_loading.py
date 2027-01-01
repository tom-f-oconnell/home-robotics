"""Loading the dishwasher (sim/dishwasher_loading), started from where the robot's own camera finds the machine.

    export MUJOCO_GL=egl HOMEBOT_HEAD=oakd
    python sim/houses/start_loading.py tall_onepost 12 --out /tmp/load            # robot, layout of the chore's kitchen
    python sim/houses/start_loading.py tall_onepost 0 --only-line-up             # how good the start is, without loading

One layout per call is best: memory grows with each.

As in start_chore.py the chore runs in its own kitchen, since the houses' dishwashers are models without racks. Handed over is what a map
gives: the robot believes the kitchen is where it isn't, by 7 cm and 2 degrees (1 sigma each). It fits the shape of the dishwasher, open as the chore
starts, to two depth pictures, and from there the chore's own --localize takes it to some mm by the furniture's edges. If the robot isn't sure, it
doesn't start. The dishes are found by camera too.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HOMEBOT_HEAD", "oakd")
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / p) for p in ("sim/dishwasher_loading/scripts", "robot/mapping")]
import full_load as fl  # noqa: E402
import belief  # noqa: E402  (its folder is on the path once full_load is there)
from floor_map import put_right, stereo_offset  # noqa: E402
from shape import Shape  # noqa: E402

MAP = (0.07, 0.07, math.radians(2.0))  # m, m, rad, 1 sigma: how far a map's place for a thing is off, seen from a robot that stands near it
SPOTS = ((0.0, 0.0), (-0.35, 0.0), (0.35, 0.0), (0.0, -0.3))  # to look from, beside the middle of the door and further back


class NotSure(Exception):
    pass


def hand_over(ctrl, log=print) -> dict:
    """Looks for the dishwasher and corrects where the robot thinks it stands in the kitchen."""
    from vision.aim import box, tilt_for, turn_head
    from vision.camera import Camera

    b, al, t0 = ctrl.belief, fl.al, time.time()
    shape = Shape.of_bodies(b.bm, ["dishwasher", "dw_door_body"], d=b.bd, clutter=["lower_rack", "upper_rack"])
    mid = b.bd.xpos[b.bm.body("dishwasher").id].copy()
    cam = Camera(b.bm, "head_cam", seed=b.seed)
    before = b.miss("dishwasher")
    out = dict(before_cm=round(100 * float(np.hypot(*before[:2])), 1), before_deg=round(math.degrees(before[2]), 1))
    b.looking = True  # no fine correction on arrival yet: it is good for some cm only
    try:
        for dx, dy in SPOTS:
            fl.g.drive_base(ctrl, mid[0] + dx, al.clear_y() + dy, np.pi / 2 + math.atan2(dx, 1.5), clear_y=al.clear_y() + dy, keep_out=al.chassis_blocked)
            views, off = [], []
            tilt = tilt_for(b.bm, b.bd, mid + box((-0.3, 0.3), (-0.7, 0.0), (0.1, 0.8)))
            for more in (-0.12, 0.15):
                turn_head(ctrl, 0.0, tilt + more)
                fr = cam.see(b.bd)
                at = np.asarray(fr.pos), np.asarray(fr.R)
                c = stereo_offset(fr.depth, fr.f, at)
                off += [c] if c is not None else []
                views.append((fr.depth, fr.f, at, np.zeros(3), fr.rgb))
            turn_head(ctrl, 0.0, 0.0)
            squint = float(np.median(off)) if off else 0.0
            fit = shape.fit([(put_right(z, squint), *v) for z, *v in views], mid[:2], least=0.2, facing=0.0)  # the map knows which way the kitchen lies
            out |= dict(sure=False, score=round(fit.score, 2), views=out.get("views", 0) + 2)
            if not fit.sure:
                continue
            # the map's dishwasher is right by definition: it is the robot that stands elsewhere
            was = b.at.copy(), b.unsure.copy()
            b.set_base(*belief.compose((*mid[:2], 0.0), belief.compose(belief.inverse(fit.pose), b.at)), "dishwasher's shape")
            b.unsure, b.since = np.array([0.02, 0.02, math.radians(1.5)]), 1.0
            after = b.miss("dishwasher")
            out |= dict(shape_cm=round(100 * float(np.hypot(*after[:2])), 1), shape_deg=round(math.degrees(after[2]), 1))
            if b.eyes(ctrl):  # the edges of all the furniture must agree
                out["sure"] = True
                break
            b.at, b.unsure = was
            b.refresh()
    finally:
        b.looking = False
        cam.close()
    after = b.miss("dishwasher")
    out |= dict(after_mm=round(1000 * float(np.hypot(*after[:2])), 1), after_deg=round(math.degrees(after[2]), 1), wall_s=round(time.time() - t0))
    log(json.dumps(dict(hand_over=out)))
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("robot")
    a.add_argument("seeds", type=int, nargs="+")
    a.add_argument("--out", type=Path, default=Path("outputs/loading_from_map"))
    a.add_argument("--only-line-up", action="store_true")
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fl.scene.use_dishwasher("real")
    belief.Wheels = functools.partial(belief.Wheels, start=MAP)
    find, state = fl.find, {}

    def first_find(ctrl, thing, log=None):
        if not state.get("done"):
            state["done"] = True
            state["start"] = hand_over(ctrl, log or print)
            if not state["start"]["sure"]:
                ctrl.belief.eyes.close()
                raise NotSure
        find(ctrl, thing, log)
        if a.only_line_up:
            m = ctrl.belief.miss("dishwasher")
            state["start"]["then_mm"] = round(1000 * float(np.hypot(*m[:2])), 1)
            ctrl.belief.eyes.close()
            raise StopIteration

    fl.find = first_find
    for seed in a.seeds:
        state.clear()
        t0, lines = time.time(), []
        log = lambda s: (print(s, flush=True), lines.append(s))  # noqa: E731
        try:
            r, _ = fl.run(a.robot, "wide_flat_pads", seed, log=log, eyes=None if a.only_line_up else fl.Eyes(seed=seed), localize=True)
        except NotSure:
            r = dict(started=False)
        except StopIteration:
            r = {}
        r = dict(robot=a.robot, seed=seed) | r | dict(start=state.get("start"), wall_min=round((time.time() - t0) / 60, 1))
        print(json.dumps(r), flush=True)
        if not a.only_line_up:
            (a.out / f"{a.robot}_{seed}.json").write_text(json.dumps(r, indent=1))
            (a.out / f"{a.robot}_{seed}.log").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
