"""A chore without a simulator or a robot: a dot drives round a small made-up flat, picks things up and puts them on the table.

For trying the app, the network and the hub on a computer that has no MuJoCo, such as a fresh Raspberry Pi (`python -m homebot.app --pretend`).
Pause, resume and the rest go through the real Link (homebot/control.py); only the motion and the hands are made up.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .. import control
from ..home_objects import Home
from ..safe_state import StopChore
from .drive import Driver
from .files import write
from .maps import FLOOR, TAKEN, WALL, Grid
from .zones import Zones

DT = 0.02  # s
SPEED, TURN = 0.35, 1.2  # m/s, rad/s
OUTLINE = (-0.585, 0.07, 0.277)  # of the base, m
DOCK = (0.95, 4.3, 0.0)
# a flat of 9 x 6.5 m: (x0, y0, x1, y1)
WALLS = [(0, 0, 9, 0.1), (0, 6.4, 9, 6.5), (0, 0, 0.1, 6.5), (8.9, 0, 9, 6.5),
         (5.2, 0, 5.3, 1.5), (5.2, 2.4, 5.3, 4.2), (5.2, 5.1, 5.3, 6.5),  # living room | kitchen and bedroom, two doors
         (5.2, 3.2, 9, 3.3),  # kitchen | bedroom
         (0, 3.4, 1.0, 3.5), (1.9, 3.4, 3.2, 3.5), (3.1, 3.4, 3.2, 6.5)]  # hall with the dock
FURNITURE = [(0.15, 0.4, 1.0, 2.4), (2.2, 0.9, 3.2, 1.5), (8.3, 0.15, 8.85, 3.1), (5.9, 0.15, 8.3, 0.75), (7.0, 4.2, 8.85, 6.0), (3.3, 5.7, 5.0, 6.35)]
TABLE = (2.7, 1.2)
THINGS = [("sock", 3.9, 2.9, 0.18, 0.08), ("toy brick", 4.4, 1.0, 0.09, 0.05), ("towel", 6.6, 1.9, 0.4, 0.3), ("slipper", 6.1, 5.2, 0.26, 0.1), ("book", 1.7, 2.7, 0.21, 0.14)]


def flat() -> Grid:
    a = np.full((130, 180), FLOOR, np.uint8)
    for boxes, v in ((FURNITURE, TAKEN), (WALLS, WALL)):
        for x0, y0, x1, y1 in boxes:
            a[round(y0 / 0.05): round(y1 / 0.05), round(x0 / 0.05): round(x1 / 0.05)] = v
    return Grid(0.0, 0.0, a)


# The ways between places, by hand: every stretch keeps clear of walls and furniture
NODES = {"dock": (0.95, 4.3), "hall": (1.5, 4.2), "hall_door": (1.45, 2.9), "living": (3.9, 2.2), "table": (3.75, 1.25), "k_door": (5.25, 1.95), "kitchen": (6.4, 1.9),
         "b_way": (4.3, 4.65), "b_door": (5.25, 4.65), "bedroom": (6.1, 4.7)}
WAYS = [("dock", "hall"), ("hall", "hall_door"), ("hall_door", "living"), ("living", "table"), ("living", "k_door"), ("k_door", "kitchen"), ("living", "b_way"), ("b_way", "b_door"), ("b_door", "bedroom")]
NEAR = {"sock": "living", "toy brick": "table", "towel": "kitchen", "slipper": "bedroom", "book": "hall_door"}


def way(a, b):
    todo, seen = [[a]], {a}
    while todo:
        p = todo.pop(0)
        if p[-1] == b:
            return [NODES[n] for n in p[1:]]
        for u, v in WAYS:
            for s, t in ((u, v), (v, u)):
                if s == p[-1] and t not in seen:
                    seen.add(t)
                    todo.append([*p, t])
    raise KeyError(b)


NOWHERE = object()  # no zones


class PretendLink(control.Link):
    """The Link with a made-up robot behind it."""

    def _wheels(self, ctrl):
        return [0, 1, 2]

    def pose(self, ctrl):
        return ctrl.at.copy()

    def speed(self, ctrl):
        return ctrl.d.ctrl * self.scale

    def views(self, ctrl):
        return [[0.05, 0.0, 0.0, 0.89, True]]

    def held(self, ctrl):
        return dict(ctrl.holds)

    def _look_out(self, ctrl):
        self.zones = Zones.open(self.home).guard(OUTLINE) or NOWHERE  # the person may have drawn one just now
        if self.zones is not NOWHERE:
            super()._look_out(ctrl)


def room_round(g: Grid):
    """near(pose), for drive.Driver: how close the dot's outline would be to a wall or a piece of furniture."""
    from scipy.ndimage import distance_transform_edt

    from .drive import ROOM

    far = {n: distance_transform_edt(g.a != v) * g.cell for n, v in (("a wall", WALL), ("the furniture", TAKEN))}
    back, front, half = OUTLINE
    edge = np.array([(x, y) for x in np.linspace(back, front, 12) for y in (-half, half)] + [(x, y) for x in (back, front) for y in np.linspace(-half, half, 10)])

    def near(p):
        c, s = math.cos(p[2]), math.sin(p[2])
        q = edge @ np.array([[c, s], [-s, c]]) + p[:2]
        j, i = (((q[:, k] - o) / g.cell).astype(int).clip(0, g.a.shape[1 - k] - 1) for k, o in ((1, g.y0), (0, g.x0)))
        return {n: d for n, f in far.items() if (d := float(f[j, i].min()) - g.cell) < ROOM}

    return near


class PretendCameras:
    """Pictures drawn from the made-up map, with walls and furniture as plain blocks. The same questions and answers as cameras.Cameras."""

    names = {"head_cam": "Head", "rear_cam": "Rear"}

    def __init__(self, link, g: Grid):
        self.link, self.g, self.n, self.wanted = link, g, 0, None

    def ask(self, cam):
        self.wanted = cam

    def look(self):
        if self.wanted is None:
            return
        import base64

        from .cameras import jpeg

        cam, self.wanted, self.n = self.wanted, None, self.n + 1
        (x, y, yaw), g, w, h = self.link.ctrl.at, self.g, 320, 180
        yaw = yaw + (math.pi if cam == "rear_cam" else 0.0)
        side = np.linspace(1, -1, w) * math.tan(0.89)
        r = np.arange(1, 260) * 0.04  # m, along the middle
        px, py = (o + r[:, None] * (f - side * s) for o, f, s in ((x, math.cos(yaw), math.sin(yaw)), (y, math.sin(yaw), -math.cos(yaw))))
        j, i = ((py - g.y0) / g.cell).astype(int).clip(0, g.a.shape[0] - 1), ((px - g.x0) / g.cell).astype(int).clip(0, g.a.shape[1] - 1)
        hit = g.a[j, i] >= TAKEN
        k = np.where(hit.any(0), hit.argmax(0), len(r) - 1)
        wall, far = g.a[j, i][k, np.arange(w)] == WALL, r[k]
        f, eye = h / 2 / math.tan(math.radians(35)), 1.3  # m: as high as the made-up camera is
        top, low = h / 2 - f * (np.where(wall, 2.4, 0.8) - eye) / far, h / 2 + f * eye / far
        v = np.arange(h)[:, None]
        a = np.where(v[..., None] < h / 2, [232, 236, 240], [206, 190, 168]).repeat(w, 1).astype(float)
        on = (v >= top) & (v < low)
        a[on] = (np.where(wall[:, None], [190, 200, 196], [120, 146, 138])[None].repeat(h, 0) * (0.55 + 0.45 * np.exp(-far / 4))[None, :, None])[on]
        out = {"n": self.n, "cam": cam, "t": round(self.link.ctrl.d.time, 3), "w": w, "h": h, "fovy": 70.0, "pos": [float(x), float(y), eye],
               "mat": [math.sin(yaw), 0, -math.cos(yaw), -math.cos(yaw), 0, -math.sin(yaw), 0, 1, 0], "base": [float(v) for v in self.link.ctrl.at]}
        self.link.send({"picture": out, "jpeg": base64.b64encode(jpeg(a.astype(np.uint8))).decode()})


class Dot:
    """What the Link takes for a Controller."""

    def __init__(self, link, at=DOCK):
        self.link, self.at, self.holds = link, np.array(at, float), {}
        self.m = SimpleNamespace(opt=SimpleNamespace(timestep=DT))
        self.d = SimpleNamespace(time=0.0, ctrl=np.zeros(3))

    def _step(self, last=True):
        v = self.d.ctrl
        self.at += v * DT
        self.at[2] = (self.at[2] + math.pi) % (2 * math.pi) - math.pi
        self.d.time += DT
        self.link._wait_for_the_clock(self.d.time)

    def run(self, seconds):
        for _ in range(int(seconds / DT)):
            self.link.step(self)

    def turn(self, yaw):
        while abs(e := (yaw - self.at[2] + math.pi) % (2 * math.pi) - math.pi) > 0.02:
            self.d.ctrl[2] = math.copysign(min(TURN, abs(e) * 4), e)
            self.link.step(self)
        self.d.ctrl[:] = 0

    def go(self, xy):
        d = np.array(xy, float) - self.at[:2]
        if np.hypot(*d) < 0.02:
            return
        self.turn(math.atan2(d[1], d[0]))
        while (gap := np.hypot(*(d := np.array(xy, float) - self.at[:2]))) > 0.01:
            self.d.ctrl[:2] = d / gap * min(SPEED, 3 * gap)
            self.link.step(self)
        self.d.ctrl[:] = 0


def nearest(p):
    return min(NODES, key=lambda k: np.hypot(*(np.array(NODES[k]) - p[:2])))


def main():
    asked = json.loads(os.environ["HOMEBOT_LINK"])
    link = PretendLink(wh=asked.get("wh", 1000.0), real_time=float(os.environ.get("PRETEND_SPEED", 1)), chore="pretend")
    control._link = link
    folder = link.home = Path(asked["home"])
    link.zones = NOWHERE
    home = Home.open(folder)
    flat().save(folder / "map.json")
    ids = {}
    with home._change():
        home.things.clear(), home.flags.clear(), home.numbers.clear()
        for n, x, y, a, b in THINGS:
            ids[n] = home.see(n, (x, y, 0.02), (a, b, 0.04)).id
        home.see("table", (*TABLE, 0.4), (1.0, 0.6, 0.8))
    call = control.Call(link, asked["socket"], {"chore": "pretend", "pid": os.getpid(), "run": asked.get("run")})
    call.start()
    link.drive = Driver(None, near=room_round(flat()), edge=lambda p: False)
    link.send({"home": "changed"})
    control._call = call
    dot, at = Dot(link), ["dock"]
    dock = dot.at.copy()
    write(folder / "dock.json", {"at": dock.round(3).tolist()})

    link.ctrl, link.cameras = dot, PretendCameras(link, flat())

    def home_again():
        link.task_step = None
        if link.driven:
            at[0] = nearest(dot.at)
        for p in way(at[0], "dock"):
            dot.go(p)
        dot.turn(dock[2])
        return True

    if asked.get("stand by"):
        link.phase = "standing"
        link.rest(dot, home_again)
        call.finish({"bye": True})
        return
    try:
        chore(link, dot, at, home, ids)
        ended = "sent home" if link.go_home else None
        link.go_home = True
    except StopChore as why:
        ended, n = str(why), dot.holds.pop("right", None)
        link.task_step = "Putting down what it holds"
        dot.d.ctrl[:] = 0
        dot.run(2.0)
        if n:
            home.moved(ids[n], (dot.at[0] + 0.4 * math.cos(dot.at[2]), dot.at[1] + 0.4 * math.sin(dot.at[2]), 0.02))
            link.send({"home": "changed"})
        link.alert("note", f"Ended early. {n.capitalize()} on the floor." if n else "Ended early. Its hands were empty.", "put down")
        # the nearest place that the ways are known from
        at[0] = nearest(dot.at)
    link.phase = "standing"
    link.send({"done": {"success": ended is None, "ended": ended}})
    link.rest(dot, home_again)
    call.finish({"bye": True})


def chore(link, dot, at, home, ids):
    for k, (n, *_r) in enumerate(THINGS):
        if link.go_home:  # Dock was pressed
            return
        link.task_step = f"Picking up the {n}, {k + 1} of {len(THINGS)}"
        for p in way(at[0], NEAR[n]):
            dot.go(p)
        at[0] = NEAR[n]
        t = home[ids[n]]
        dot.turn(math.atan2(t.pos[1] - dot.at[1], t.pos[0] - dot.at[0]))
        dot.run(2.0)
        dot.holds["right"] = n
        link.task_step = f"Putting the {n} on the table, {k + 1} of {len(THINGS)}"
        dot.run(1.0)
        for p in way(NEAR[n], "table"):
            dot.go(p)
        at[0] = "table"
        dot.turn(math.pi)
        dot.run(2.0)
        dot.holds.clear()
        home.moved(ids[n], (TABLE[0] - 0.35 + 0.17 * k, TABLE[1], 0.82), on="table-1")
        link.send({"home": "changed"})
    link.task_step = "Making way for the vacuum"
    for p in way(at[0], "dock"):
        dot.go(p)
    at[0] = "dock"
    dot.turn(DOCK[2])
    link.task_step = "Waiting for the vacuum"
    control.vacuum(dot.run)


if __name__ == "__main__":
    sys.exit(main())
