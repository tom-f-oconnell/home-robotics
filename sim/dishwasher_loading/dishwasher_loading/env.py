"""Dishwasher loading: dirty dishes start on the counter, the robot loads the racks.

Built on the unloading task's kitchen (sim/dish_unloading): same dishwasher, racks,
items, floating "assisted grasp" gripper and gymnasium API. Only the episode layout and
the success checks differ.

Each episode takes the unloading task's random dishwasher load for that seed (how many
plates, bowls, mugs, glasses and cutlery) and puts those items on the counter to the left
and right of the dishwasher instead: plates stacked and cutlery lying flat on the left,
bowls nested and mugs and glasses standing on the right. Lower rack pulled out, upper rack pushed in, as in a real kitchen.

Success per item (see `evaluate`):
  * dinner/side plates: in the lower rack, standing on edge (normal within ~30 degrees of
    the rack's x axis) within their row of tines;
  * cutlery: in the lower rack's cutlery basket, within 60 degrees of upright;
  * bowls, mugs, glasses: in the upper rack, opening facing down;
  * chef knife: in the upper rack, lying flat;
  and the item has stopped moving and isn't held.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

_UNLOAD = Path(__file__).resolve().parents[2] / "dish_unloading"
if str(_UNLOAD) not in sys.path:
    sys.path.insert(0, str(_UNLOAD))

from dish_unloading import scene  # noqa: E402
from dish_unloading.env import DishUnloadingEnv, ItemResult  # noqa: E402
from dish_unloading.items import CUTLERY, ITEM_TYPES  # noqa: E402


def loading_layout(seed: int, fill: float = 1.0) -> scene.Layout:
    """Unloading layout for `seed`, with the dishwasher load moved onto the counter.

    The original rack poses are kept in `layout.rack_targets` (name -> PlacedItem): they
    are known-stable poses, used by the scripted expert.
    """
    lay = scene.sample_layout(seed, fill)
    load = [it for it in lay.items if it.where.startswith("dishwasher")]
    targets = {it.name: it for it in load}
    z0 = scene.COUNTER_Z + 0.001
    items = []

    def put(it, pos, quat):
        items.append(scene.PlacedItem(it.name, it.type, np.array(pos, float), np.array(quat, float), "counter"))

    # Plates: a loose stack per type left of the dishwasher (3 cm apart, they settle).
    for t, x in (("dinner_plate", -0.80), ("side_plate", -0.52)):
        for i, it in enumerate([it for it in load if it.type == t]):
            put(it, [x, 0.48, z0 + 0.012 + 0.03 * i], [1, 0, 0, 0])
    # Cutlery lying flat along x, two per row, rows 5.5 cm apart at the front.
    cut = [it for it in load if it.type in CUTLERY or it.type == "chef_knife"]
    for i, it in enumerate(cut):
        put(it, [-0.80 + 0.28 * (i % 2), 0.05 + 0.055 * (i // 2), z0 + 0.012],
            scene.quat_from_axes(x=[1, 0, 0], z=[0, 0, 1]))
    # Bowls nested and cups standing, on the counter right of the drawer.
    for i, it in enumerate([it for it in load if it.type == "bowl"]):
        put(it, [1.08, 0.46, z0 + 0.001 + 0.03 * i], [1, 0, 0, 0])
    for i, it in enumerate([it for it in load if it.type in ("mug", "glass")]):
        put(it, [1.05 + 0.11 * (i % 5), 0.10 + 0.12 * (i // 5), z0 + 0.001], [1, 0, 0, 0])
    lay.items = items
    lay.rack_targets = targets
    return lay


class DishLoadingEnv(DishUnloadingEnv):
    """Gymnasium env for loading. Same action/observation spaces as DishUnloadingEnv."""

    def reset(self, seed: int | None = None, options=None):
        if seed is not None:
            self._seed = seed
        self.layout = loading_layout(self._seed, self.fill)
        self._seed += 1
        xml = scene.build_mjcf(self.layout, self.robot_xml)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        m, d = self.model, self.data
        d.qpos[m.jnt_qposadr[m.joint("lower_rack_slide").id]] = scene.RACK_OUT_Q
        mujoco.mj_forward(m, d)
        self.grasped = None
        self._item_names = [i.name for i in self.layout.items]
        self._item_type = {i.name: i.type for i in self.layout.items}
        self._grasp_bodies = self._item_names + ["lower_rack", "upper_rack", "drawer"]
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.settle(600)
        return self._obs(), {}

    def target_rack(self, item_type: str) -> str:
        kind = ITEM_TYPES[item_type].kind
        if kind == "plate" or item_type in CUTLERY:
            return "lower_rack"
        return "upper_rack"

    def evaluate(self) -> list[ItemResult]:
        m, d = self.model, self.data
        out = []
        racks = {r: self.frame_pose(r) for r in ("lower_rack", "upper_rack")}
        for it in self.layout.items:
            b = m.body(it.name).id
            c = d.xipos[b]
            R = d.xmat[b].reshape(3, 3)
            rack = self.target_rack(it.type)
            o, Rr = racks[rack]
            p = Rr.T @ (c - o)  # centre in rack frame
            inside = abs(p[0]) < scene.RACK_HALF and abs(p[1]) < scene.RACK_HALF and -0.02 < p[2] < 0.30
            kind = ITEM_TYPES[it.type].kind
            if kind == "plate":
                # Standing upright inside its row of tines. Plates lean against the
                # tines, which moves the centre a few cm, so only the row is checked.
                x_first, _ = scene.PLATE_ROWS[it.type]
                in_row = x_first - scene.PLATE_PITCH / 2 < p[0] < x_first + 4.5 * scene.PLATE_PITCH
                correct = inside and in_row
                oriented = abs((Rr.T @ R[:, 2])[0]) > 0.85  # normal within ~30 deg of rack x
            elif it.type in CUTLERY:
                bx, by = scene.BASKET_X, scene.BASKET_Y
                # Its lower end must be in the basket. (Not its centre of mass: a fork's sits near
                # its head, which hangs over the edge of a narrow basket when it leans.)
                low = d.xpos[b] - np.sign(R[2, 0]) * R[:, 0] * ITEM_TYPES[it.type].dims[0] / 2
                q = Rr.T @ (low - o)
                correct = inside and bool(bx[0] <= q[0] <= bx[-1] and by[0] <= q[1] <= by[-1])
                oriented = abs(R[2, 0]) > 0.5  # long axis within 60 degrees of vertical
            elif it.type == "chef_knife":
                correct = inside
                oriented = abs(R[2, 0]) < 0.3
            else:  # bowl, mug, glass: upside down
                correct = inside
                oriented = R[2, 2] < -0.8
            settled = self.is_settled(it.name) and self.grasped != it.name
            out.append(ItemResult(it.name, it.type, rack if correct else None, rack, bool(correct), bool(settled),
                                  bool(oriented), bool(correct and settled and oriented)))
        return out

    def summary(self) -> dict:
        res = self.evaluate()
        return {
            "n_items": len(res),
            "loaded": sum(r.success for r in res),
            "success_rate": float(np.mean([r.success for r in res])) if res else 1.0,
            "all_loaded": all(r.success for r in res),
            "failures": [(r.name, r.zone, r.target_zone, r.settled, r.oriented) for r in res if not r.success],
        }
