"""World queries for the print bed scene, by tool-database id.

On the real robot these answers would come from perception (and be uncertain); here they
come from the simulator, and every check built on them is labelled source="sim_state".
"""

from __future__ import annotations

import mujoco
import numpy as np



class PrintBedWorld:
    def __init__(self, env, tools):
        self.env, self.m, self.d = env, env.model, env.data
        self.tools = tools

    def body(self, item_id: str) -> str:
        if item_id.startswith("print"):
            return item_id
        return self.tools.get(item_id)["sim_body"]

    def bodies(self, item_id: str) -> list[str]:
        """Every simulated body that makes up an item (the steel sheet is two halves)."""
        return [self.body(item_id)] + (["sheet_r"] if item_id == "steel_sheet" else [])

    def loose_objects(self) -> list[str]:
        """Small free objects that may be lying on things (here: the prints)."""
        return self.prints()

    def pose(self, item_id: str):
        b = self.m.body(self.body(item_id)).id
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def seat_pose(self, fixture_id: str):
        """Pose of the sheet frame when it sits correctly on this fixture."""
        assert fixture_id == "heatbed_seat", fixture_id
        return self.env.layout.seat_pose()

    def seat_error(self, item_id: str, fixture_id: str) -> dict:
        """How far an item is from sitting correctly on a fixture: offset in the seat's
        plane (mm), height (mm), turn about the vertical (deg) and tilt (deg)."""
        p, R = self.pose(item_id)
        S, SR = self.seat_pose(fixture_id)
        d, Rr = SR.T @ (p - S), SR.T @ R
        return {"xy_mm": float(np.linalg.norm(d[:2]) * 1000), "height_mm": float(d[2] * 1000),
                "yaw_deg": float(np.degrees(np.arctan2(Rr[1, 0], Rr[0, 0]))),
                "tilt_deg": float(np.degrees(np.arccos(np.clip(Rr[2, 2], -1, 1))))}

    def seated(self, item_id: str, fixture_id: str, xy_mm=2.0, height_mm=1.5, yaw_deg=1.0, tilt_deg=0.5) -> bool:
        e = self.seat_error(item_id, fixture_id)
        return bool(e["xy_mm"] < xy_mm and abs(e["height_mm"]) < height_mm and abs(e["yaw_deg"]) < yaw_deg
                    and e["tilt_deg"] < tilt_deg and self.touching(item_id, fixture_id))

    def container_opening(self, item_id: str):
        """(centre, half_size (2,), R): the opening's centre in the world, its half extents
        along its own x and y, and the container's orientation."""
        it = self.tools.get(item_id)
        p, R = self.pose(item_id)
        o = it["opening"]
        return p + R @ np.array(o["center"], float), np.array(o["half_size"], float), R

    def over_opening(self, point, container_id: str):
        """(inside, offset): whether a world point is above/below the opening's rectangle,
        and its offset from the opening's centre in the container's frame (x, y)."""
        c, hs, R = self.container_opening(container_id)
        loc = (R.T @ (np.asarray(point, float) - c))[:2]
        return bool(np.all(np.abs(loc) < hs)), loc

    def prints(self) -> list[str]:
        return [f"print{i}" for i in range(len(self.env.layout.prints))]

    # ---------------------------------------------------------------- contact queries
    def _bodies(self, item_id):
        return {self.m.body(n).id for n in self.bodies(item_id)}

    def touching(self, a: str, b: str) -> bool:
        A, B = self._bodies(a), self._bodies(b)
        for c in self.d.contact[: self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if c.dist < 0.001 and ((b1 in A and b2 in B) or (b1 in B and b2 in A)):
                return True
        return False

    def resting_on(self, surface_item: str) -> list[str]:
        """Free bodies (not the robot, not the surface itself) touching the surface item."""
        S = self._bodies(surface_item)
        robot_root = self.m.body("base_link").id
        out = set()
        for c in self.d.contact[: self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            for x, y in ((b1, b2), (b2, b1)):
                if x in S and y not in S and self.m.body_rootid[y] != robot_root and self.m.body_jntnum[y] > 0:
                    out.add(self.m.body(y).name)
        # welded prints count too (they may hover a hair above the surface)
        for p in self.prints():
            eid = self.m.equality(f"bond{p[5:]}").id
            if self.d.eq_active[eid]:
                out.add(p)
        return sorted(out)

    def inside(self, body: str, container_id: str) -> bool:
        p = self.d.xpos[self.m.body(body).id]
        over, _ = self.over_opening(p, container_id)
        top = self.container_opening(container_id)[0][2]
        return bool(over and self.pose(container_id)[0][2] < p[2] < top)

    def bond_intact(self) -> bool:
        return any(self.d.eq_active[self.m.equality(f"bond{i}").id] for i in range(len(self.env.layout.prints)))

    def flex_deg(self) -> float:
        return float(np.degrees(self.d.qpos[self.m.joint("sheet_flex").qposadr[0]]))

    def dirt_left(self) -> tuple[int, int]:
        return int(self.env.dirty.sum()), len(self.env.dirty)

    def camera_image(self, cam: str, w=640, h=480):
        r = mujoco.Renderer(self.m, h, w)
        r.update_scene(self.d, cam)
        img = r.render().copy()
        r.close()
        return img
