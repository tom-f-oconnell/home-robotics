"""What a chore tells the hub about the home: the map and the things on it, kept in the home's folder (map.json, objects.json).

In simulation the map and the things come from the scene, as a mapping run would have left them, and so do the photos. Where things are
afterwards is what the robot believes: a thing it holds goes with it, and one it has put down is where it thinks it put it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..home_objects import Home
from .cameras import Cameras
from .drive import Driver
from .files import write
from .maps import Grid
from .zones import Zones, outline_of

EVERY = 1.0  # s (simulated) between looks at where things are
MOVED = 0.03  # m


def link_zone(link, ctrl):
    """The zone that the base is too near to now, or None."""
    return link.zones(*link.pose(ctrl)) if link.zones is not None else None


class Feed:
    def __init__(self, link, ctx, env, chore, photos=True):
        self.link, self.ctx, self.env, self.chore = link, ctx, env, chore
        self.folder = Path(link.home)
        self.home = Home.open(self.folder)
        self.loose = set(ctx.world.loose_objects())
        self.ids, self.at, self._next, self._holding = self._known(), {}, -1.0, set()
        m = env.model
        Grid.of_scene(m, env.data, ctx.robot.base_pose()).save(self.folder / "map.json")
        with self.home._change():
            for i in self._items():
                self._see(i)
        (self.folder / "sim_ids.json").write_text(json.dumps(self.ids))
        if photos:
            self._photos()
        for i, id in self.ids.items():
            root = self._root(i)
            if root is not None:
                link.names[root] = self.home[id].name
        link.called = lambda item: self.home[self.ids[item]].name if item in self.ids else None
        link.dock = tuple(ctx.robot.base_pose())  # a simulated chore starts there
        write(self.folder / "dock.json", {"at": [round(float(v), 3) for v in link.dock]})
        self.outline, self._zones_at, self.zones = outline_of(m, env.data, link.pose(ctx.robot.ctrl)), None, Zones()
        self._read_zones()
        ctx.memory["leave_alone"] = self.leave_alone
        if any(z["kind"] == "keep_dry" for z in self.zones.list):
            ctx.memory["keep_dry"] = lambda p: self.zones.dry(p, 0.06)  # the pad ends up to 5 cm off its plan
        link.drive = Driver(ctx.robot, names=link.names)
        link.cameras = Cameras(m, env.data, link.send, (3, 4) if os.environ.get("HOMEBOT_HEAD") == "oakd" else (9, 16))
        link.send({"home": "changed"})
        link.watchers.append(self)

    def _known(self):
        """The simulated home starts afresh at every run: the same things keep their ids, wherever the last run left them."""
        try:
            ids = json.loads((self.folder / "sim_ids.json").read_text())
            return {i: id for i, id in ids.items() if id in self.home}
        except (OSError, ValueError):
            return {}

    def _items(self):
        w = self.ctx.world
        for i, t in self.ctx.tools.items.items():
            if t.get("kind") != "place" and w.bodies(i) and (not hasattr(w, "known") or w.known(i)):
                yield i

    def _root(self, item):
        b = self.ctx.world.bodies(item)
        return int(self.env.model.body_rootid[self.env.model.body(b[0]).id]) if b else None

    def _shape(self, item):
        """(middle, size, yaw) of it as it lies."""
        P = self.ctx.world.surface_points(item)
        R = self.ctx.world.pose(item)[1]
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        c, s = np.cos(yaw), np.sin(yaw)
        q = P @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        lo, hi = q.min(0), q.max(0)
        mid = (lo + hi) / 2
        return [c * mid[0] - s * mid[1], s * mid[0] + c * mid[1], mid[2]], (hi - lo).tolist(), yaw

    def _see(self, item):
        pos, size, yaw = self._shape(item)
        t = self.home.see(self.ctx.tools.get(item).get("name") or item.replace("_", " "), pos, size, yaw, id=self.ids.get(item))
        self.ids[item], self.at[item] = t.id, np.array(pos)

    def _photos(self):
        """A picture of each thing, from the simulator's own camera beside it."""
        import mujoco

        todo = [i for i in self.ids if i in self.at and not self.home[self.ids[i]].picture]
        if not todo:
            return
        m, d = self.env.model, self.env.data
        opt = mujoco.MjvOption()
        with mujoco.Renderer(m, 240, 240) as r, self.home._change():
            for i in todo:
                t = self.home[self.ids[i]]
                cam = mujoco.MjvCamera()
                cam.lookat[:] = t.pos
                cam.distance, cam.elevation = max(0.35, 1.7 * float(np.linalg.norm(t.size))), -50
                cam.azimuth = float(np.degrees(np.arctan2(t.pos[1], t.pos[0]))) + 20
                r.update_scene(d, cam, opt)
                t.picture = self.home._picture(t.id, r.render())

    def leave_alone(self, item):
        """Because the person said so, or because it lies in a zone."""
        return item in self.ids and (Home.open(self.folder).may_move(self.ids[item], "yes") == "no" or self.zones.holds(self.ctx.world.pose(item)[0]) is not None)

    def _read_zones(self):
        """Also while the chore runs: a zone that the person draws counts from then on."""
        f = self.folder / "zones.json"
        at = f.stat().st_mtime_ns if f.exists() else None
        if at == self._zones_at:
            return
        self._zones_at, self.zones = at, Zones.open(self.folder)
        type(self.ctx.robot).no_go = self.link.zones = self.zones.guard(self.outline)
        inside = link_zone(self.link, self.ctx.robot.ctrl)
        if inside:
            self.link.alert_at(self.ctx.robot.ctrl, "needs you", f"It stands in or too near to \"{inside['name']}\". Push it out, or change the zone", "zone")
        nav = getattr(self.ctx.robot, "navigator", None)
        if nav is not None:
            nav._now = None  # look for ways again

    # ------------------------------------------------------------------ while it runs
    def again(self):
        """The hub is new: it reads the folder by itself."""
        self.link.send({"home": "changed"})

    def __call__(self, link, ctrl):
        t = float(ctrl.d.time)
        if t < self._next:
            return
        self._next = t + EVERY
        self._read_zones()
        held = {id for id in self.ids.values() if self.home[id].name in link.held(ctrl).values()}
        new = [i for i in self._items() if i not in self.ids]
        moved = []
        for i in self.loose & set(self.ids):
            if self.ids[i] in held or (hasattr(self.ctx.world, "known") and not self.ctx.world.known(i)):
                continue
            p = self.ctx.world.pose(i)[0]
            was = getattr(self, "_pos", {}).get(i)
            if was is None or np.linalg.norm(p - was) > MOVED:
                moved.append(i)
                self._pos = {**getattr(self, "_pos", {}), i: p.copy()}
        if new or moved:
            with self.home._change():
                for i in new:
                    self._see(i)
                for i in moved:
                    pos, _, yaw = self._shape(i)
                    self.home.moved(self.ids[i], pos, yaw)
            link.send({"home": "changed"})

    def rest(self, at_once):
        """The chore is over: home to the dock, at once or when somebody says so."""
        from . import go_home

        self.link.phase = "standing"
        self.link.go_home |= at_once
        self.link.task_step = None
        self.link.rest(self.ctx.robot.ctrl, lambda: go_home(self.ctx, self.link))

    def finish(self, report):
        """What the chore couldn't do goes on the list for the person."""
        left = {i for k, v in self.ctx.memory.items() if k.startswith("failed_") for i in v if i in self.ids}
        why = {}
        for s in report["steps"]:
            if not s["ok"] and s["args"].get("item") in left:
                why[s["args"]["item"]] = str(s["failure"] or "")
        for i in left:
            w = why.get(i, "")
            code = "out_of_reach" if "nowhere to stand" in w or "get there" in w or "no clear" in w else ""
            self.home.flag(self.ids[i], self.chore, "" if code else "didn't manage it", code=code)
        self.link.send({"home": "changed"})
