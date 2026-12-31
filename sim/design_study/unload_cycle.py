"""Door and racks for the full unload: the robot opens the shut dishwasher and moves the racks itself.

Wraps sim/dishwasher_cycle for tasks that use this folder's planning. `prepare()` goes before
the scene is built, `Door(ctrl, robot)` after it:

    unload_cycle.prepare()
    ... build the scene and `ctrl` ...
    door = Door(ctrl, robot)     # washed and shut, racks in
    door.open()                  # door open, lower rack out
    door.swap("upper")           # lower rack in, upper rack out
"""

from __future__ import annotations

import sys
from pathlib import Path

import unload_onepost as uo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dishwasher_cycle"))
import cycle  # noqa: E402

fs, g, scene = uo.fs, uo.g, uo.scene
ROLLING = 0.01  # m, rolling friction of plates on the simple racks


def prepare():
    scene.WORKING, scene.BUCKET = True, False


class Door:
    def __init__(self, ctrl, robot, shut=True):
        """shut: start washed and shut with the racks in; else as the scene is, door open."""
        self.ctrl, self.robot, m = ctrl, robot, ctrl.m
        if scene.DISHWASHER == "simple":
            # Its racks are flat trays: plates rolled up to 15 cm when a rack moved. Real racks' wires stop that.
            for b in ("lower_rack", "upper_rack"):
                on = m.geom_bodyid == m.body(b).id
                m.geom_condim[on] = 6
                m.geom_friction[on, 2] = ROLLING
        tolerance, before = m.opt.sleep_tolerance, ctrl.planner
        self.cycle = cycle.for_robot(ctrl, robot)
        self.planner, ctrl.planner = ctrl.planner, before
        # The planner's limits are in wall-clock time. On a busy computer they ran out, and the robot then took
        # an unplanned way into the door. Solving stops at the first way found, so long limits cost little.
        self.planner.timeout, self.cycle.plan_seconds = 10.0, 120.0
        short = self.cycle.mv._planner

        def patient(d2):
            p = short(d2)
            p.timeout = 2.0
            return p
        self.cycle.mv._planner = patient
        m.opt.sleep_tolerance = tolerance
        self.cycle.mv.say = lambda s: None
        if shut:
            self.cycle.machine.set(door=0.0, lower=0.0, upper=0.0)
            self.cycle.machine.finish_wash()
            if ctrl.belief:
                ctrl.belief.take()
            ctrl.run(1.0)

    @property
    def steps(self):
        return [dict(name=s.name, ok=s.ok, tries=s.tries, sim_s=s.sim_s, notes=s.notes) for s in self.cycle.steps]

    def _do(self, *todo) -> bool:
        ctrl, c = self.ctrl, self.cycle
        before, ctrl.planner = ctrl.planner, self.planner  # the arm's way there is planned, here only
        limits = ctrl.m.actuator_ctrlrange.copy()  # the cycle's firm grip widens the gripper's
        try:
            ok = all(c.step(name, *fn) for name, *fn in todo)
        finally:
            ctrl.m.actuator_ctrlrange[:] = limits
            ctrl.planner = before
        g.set_gripper(ctrl, c.side, 0.05)
        uo.use_arm(c.side)
        uo.rest(ctrl, self.robot, c.side)
        return ok

    def open(self, rack="lower") -> bool:
        return self._do(("open door", self.cycle.open_door), (f"pull {rack} rack out", self.cycle.pull_rack, rack))

    def push_in(self, rack) -> bool:
        return self._do((f"push {rack} rack in", self.cycle.push_rack, rack))

    def swap(self, out) -> bool:
        """Push the other rack in and pull this one ("lower" or "upper") out."""
        other = "lower" if out == "upper" else "upper"
        return self._do((f"push {other} rack in", self.cycle.push_rack, other),
                        (f"pull {out} rack out", self.cycle.pull_rack, out))
