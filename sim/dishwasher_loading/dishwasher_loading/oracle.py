"""Scripted expert for loading, reusing the unloading task's floating-gripper expert.

Same caveats as there: grasps are welds and the gripper doesn't collide, so this proves
the scene, the rack poses and the success checks, not that AhaRobot's gripper can do it.
Targets are the stable rack poses the unloading task starts from (layout.rack_targets).
"""

from __future__ import annotations

import numpy as np

from dish_unloading import scene  # noqa: F401  (path set up by env.py)
from dish_unloading.oracle import Oracle

from .env import DishLoadingEnv


class _NoStorage:
    type_to_zone: dict = {}
    conventions: dict = {}


class LoadingOracle(Oracle):
    def __init__(self, env: DishLoadingEnv, **kw):
        super().__init__(env, storage=_NoStorage(), **kw)

    def target_pose(self, name: str):
        env = self.env
        tgt = env.layout.rack_targets[name]
        rack = "lower_rack" if tgt.where == "dishwasher_lower" else "upper_rack"
        o, R = env.frame_pose(rack)
        pos = o + R @ tgt.pos
        return rack, pos, np.asarray(tgt.quat, float)

    def run(self) -> dict:
        env = self.env
        tg = env.layout.rack_targets
        lower = [n for n in env._item_names if tg[n].where == "dishwasher_lower"]
        upper = [n for n in env._item_names if tg[n].where == "dishwasher_upper"]
        # plates from the back row forward, then cutlery (basket is at the front)
        lower.sort(key=lambda n: (n.split("_")[0] not in ("dinner", "side"), -tg[n].pos[1], tg[n].pos[0]))
        for n in lower:
            self.put_away(n)
        self.move_rack("lower_rack", 0.0)
        self.move_rack("upper_rack", scene.RACK_OUT_Q)
        for n in upper:
            self.put_away(n)
        self.move([0.3, -0.7, 1.3])
        self._step(300)
        return env.summary()
