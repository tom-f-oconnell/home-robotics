"""The home's rooms: found on the map, then named and corrected by the person, whose word always wins.

    r = Rooms.open(folder)            # rooms.json
    r.fit(grid)                       # splits a new map, or carries the rooms over to a changed one
    r.rename(3, "Kitchen"); r.merge(3, 5); r.split(3, [[x, y], [x, y]]); r.give(3, [[x, y], ...])     # a line across, or an outline that now belongs to room 3
    r.at(x, y); r.names(); r.packed()

Each room keeps its id for good. Edits are kept as squares of the map, so a boundary is as fine as the map's 5 cm.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .maps import FLOOR, TAKEN, UNSEEN, WALL, Grid, pack, unpack

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[2] / "robot" / "mapping"),) if p not in sys.path]

COLOURS = 8
REVIEW = 0.2  # a room whose floor changed by more than this is shown for review
LEAST = 0.3  # m2: a line that leaves less than this on one side splits nothing
LONGEST = 40  # letters in a name


class Rooms:
    def __init__(self, folder):
        self.folder, self.list, self.grid, self.of, self.next = Path(folder), {}, None, None, 1
        self.back = []  # what Undo goes back to

    @classmethod
    def open(cls, folder):
        from .files import read

        r = cls(folder)
        if s := read(r.folder / "rooms.json"):
            r._set(s)
        return r

    def _set(self, s):
        self.list = {int(q["id"]): dict(q) for q in s["rooms"]}
        self.next = s["next"]
        g = s["map"]
        self.of = unpack(g["runs"], g["w"], g["h"]).astype(int)
        self.grid = (g["x0"], g["y0"], g["cell"])

    def packed(self) -> dict:
        """For the phone, and for rooms.json."""
        h, w = self.of.shape
        x0, y0, cell = self.grid
        rooms = []
        for i, q in sorted(self.list.items()):
            n = int((self.of == i).sum())
            if n:
                rooms.append({**q, "m2": round(n * cell**2, 1), "at": self._middle(i)})
        return {"rooms": rooms, "next": self.next, "map": {"cell": cell, "x0": x0, "y0": y0, "w": w, "h": h, "runs": pack(self.of)}}

    def save(self):
        from .files import write

        write(self.folder / "rooms.json", self.packed())

    def _middle(self, i):
        """Where its name goes: the place farthest from its edge."""
        from scipy.ndimage import distance_transform_edt

        iy, ix = np.nonzero(self.of == i)
        a = np.pad(self.of[iy.min():iy.max() + 1, ix.min():ix.max() + 1] == i, 1)
        y, x = np.unravel_index(distance_transform_edt(a).argmax(), a.shape)
        return [round(self.grid[0] + (ix.min() + x - 0.5) * self.grid[2], 3), round(self.grid[1] + (iy.min() + y - 0.5) * self.grid[2], 3)]

    # ------------------------------------------------------------------ from the map
    def _new(self, by="robot", name=None):
        i, self.next = self.next, self.next + 1
        used = [q["colour"] for q in self.list.values()]
        self.list[i] = {"id": i, "name": name or f"Room {i}", "named": bool(name), "colour": min(range(COLOURS), key=lambda c: (used.count(c), c)), "by": by}
        return i

    @staticmethod
    def found(g: Grid):
        from rooms import split

        # what furniture stands on counts as floor of the room here, so that a room on the phone has no holes
        return split(np.isin(g.a, (FLOOR, TAKEN)), g.a == WALL, g.cell) if (g.a == WALL).any() else (g.a == FLOOR).astype(int)

    def fit(self, g: Grid):
        """Rooms for this map. Known squares keep their room, and only new floor is split by itself. Returns the ids of rooms that changed a lot."""
        fresh = self.found(g)
        if self.of is None or not self.list:
            self.grid, self.of = (g.x0, g.y0, g.cell), np.zeros(g.a.shape, int)
            for k in range(1, fresh.max() + 1):
                self.of[fresh == k] = self._new()
            self.save()
            return []
        was = {i: int((self.of == i).sum()) for i in self.list}
        old = self._onto(g)
        out = np.where(fresh > 0, old, 0)
        for k in range(1, fresh.max() + 1):
            here = fresh == k
            known = np.bincount(out[here], minlength=self.next)
            left = here & (out == 0)
            if not left.any():
                continue
            if known[1:].sum() > 0.1 * here.sum():  # the rest of a room that is known: each square goes with the nearest known one
                from scipy.ndimage import distance_transform_edt

                near = distance_transform_edt(~(here & (out > 0)), return_distances=False, return_indices=True)
                out[left] = out[tuple(near)][left]
            elif left.sum() * g.cell**2 >= LEAST:
                out[left] = self._new()
        self.grid, self.of = (g.x0, g.y0, g.cell), out
        changed = []
        for i in list(self.list):
            n = int((out == i).sum())
            if not n and not self.list[i]["named"]:
                del self.list[i]
            elif was.get(i) and abs(n - was[i]) > REVIEW * was[i]:
                changed.append(i)
        self.save()
        return changed

    def _onto(self, g: Grid):
        """Today's rooms on the squares of another map in the same frame."""
        gx, gy = g.centres()
        ix, iy = np.floor((gx - self.grid[0]) / self.grid[2]).astype(int), np.floor((gy - self.grid[1]) / self.grid[2]).astype(int)
        h, w = self.of.shape
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        return np.where(ok, self.of[iy.clip(0, h - 1), ix.clip(0, w - 1)], 0)

    # ------------------------------------------------------------------ by the person
    def _edit(self):
        self.back = [*self.back, (self.of.copy(), {i: dict(q) for i, q in self.list.items()})][-20:]

    def undo(self):
        if not self.back:
            raise ValueError("There is nothing to undo")
        self.of, self.list = self.back.pop()
        self.save()

    def _room(self, i):
        if int(i) not in self.list:
            raise ValueError("That room is gone")
        return int(i)

    def rename(self, i, name):
        name = " ".join(str(name).split())[:LONGEST]
        if not name:
            raise ValueError("A room needs a name")
        i = self._room(i)
        if any(q["name"].lower() == name.lower() and k != i for k, q in self.list.items()):
            raise ValueError(f"There already is a room called {name}")
        self._edit()
        self.list[i].update(name=name, named=True)
        self.save()

    def merge(self, *ids):
        """Into the one that has a name, else the largest."""
        ids = sorted({self._room(i) for i in ids}, key=lambda i: (not self.list[i]["named"], -(self.of == i).sum()))
        if len(ids) < 2:
            raise ValueError("Pick two rooms")
        from scipy.ndimage import binary_dilation, label

        near = binary_dilation(np.isin(self.of, ids), iterations=3)
        if label(near)[1] > 1:
            raise ValueError("These rooms don't touch")
        self._edit()
        self.of[np.isin(self.of, ids)] = ids[0]
        for i in ids[1:]:
            del self.list[i]
        self.list[ids[0]]["by"] = "you"
        self.save()
        return ids[0]

    def split(self, i, line):
        """Along a line (two points or more), lengthened at both ends until it leaves the room. Returns the new room's id."""
        i = self._room(i)
        p = np.asarray(line, float)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all() or np.hypot(*(p[-1] - p[0])) < 0.05:
            raise ValueError("Draw a line across the room")
        long = lambda a, b: b + (b - a) / max(np.hypot(*(b - a)), 1e-6) * 30.0  # noqa: E731
        import cv2
        from scipy.ndimage import label

        room = self.of == i
        # only as far as the room goes on from where the line was drawn: not through a wall and into another corner of it
        cut = np.zeros(room.shape, np.uint8)
        q = np.vstack([long(p[1], p[0]), p, long(p[-2], p[-1])])
        cv2.polylines(cut, [np.round(self._cells(q) * 16).astype(np.int32)], False, 1, 1, shift=4)
        from scipy.ndimage import distance_transform_edt, generate_binary_structure

        sides, n = label(room & (cut == 0))
        size = np.bincount(sides.ravel(), minlength=n + 1)[1:] * self.grid[2] ** 2
        big = [k + 1 for k in np.argsort(-size) if size[k] >= LEAST]
        if len(big) < 2:
            raise ValueError("The line doesn't cut this room in two")
        # the two largest parts that the drawn line itself lies between; any other part goes with the nearer one
        keep = np.isin(sides, big)
        near = distance_transform_edt(~keep, return_distances=False, return_indices=True)
        side = np.where(room, sides[tuple(near)], 0)
        if len(big) > 2:
            drawn = np.zeros(room.shape, np.uint8)
            cv2.polylines(drawn, [np.round(self._cells(p) * 16).astype(np.int32)], False, 1, 5, shift=4)
            at = np.bincount(side[(drawn > 0) & room], minlength=n + 1)
            one, two = sorted(big, key=lambda k: -at[k])[:2]
            tiled = [one, two]
            while rest := [k for k in big if k not in tiled]:
                k = rest[0]
                edge = np.zeros(n + 1)
                from scipy.ndimage import binary_dilation

                hit = side[binary_dilation(side == k, generate_binary_structure(2, 2), iterations=2) & np.isin(side, [one, two])]
                edge[: n + 1] = np.bincount(hit, minlength=n + 1)
                side[side == k] = one if edge[one] >= edge[two] else two
                tiled.append(k)
        else:
            one, two = big
        if (side == two).sum() > (side == one).sum():
            one, two = two, one
        self._edit()
        new = self._new("you")
        self.of[side == two] = new
        self.list[i]["by"] = "you"
        self.save()
        return new

    def give(self, i, outline):
        """All squares inside the outline now belong to this room: how a boundary is moved."""
        import cv2

        i = self._room(i)
        p = np.asarray(outline, float)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
            raise ValueError("Draw round the part that belongs to this room")
        a = np.zeros(self.of.shape, np.uint8)
        cv2.fillPoly(a, [np.round(self._cells(p) * 16).astype(np.int32)], 1, shift=4)
        take = (a > 0) & (self.of > 0) & (self.of != i)
        if not take.any():
            raise ValueError("There is nothing in it that could change")
        self._edit()
        self.of[take] = i
        for k in [k for k in self.list if not (self.of == k).any()]:
            del self.list[k]
        self.list[i]["by"] = "you"
        self.save()

    def _cells(self, p):
        return (np.asarray(p, float) - self.grid[:2]) / self.grid[2] - 0.5

    # ------------------------------------------------------------------ for the robot
    def at(self, x, y):
        """The room at a place, or None."""
        if self.of is None:
            return None
        ix, iy = int((x - self.grid[0]) // self.grid[2]), int((y - self.grid[1]) // self.grid[2])
        h, w = self.of.shape
        return self.list.get(int(self.of[iy, ix])) if 0 <= ix < w and 0 <= iy < h else None


__all__ = ["Rooms", "UNSEEN"]
