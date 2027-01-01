"""A furnished room with things lying on the floor, a hamper, a toy basket, a shoe mat and a
robot vacuum's dock. Built from sim/rooms (room.py, items.py); only the choice of things and
where they lie is here.

    layout = make_layout(seed)      # layout.xml, layout.entries, layout.room, layout.start, ...
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rooms"))
import items as it  # noqa: E402
from room import make_room  # noqa: E402

HAMPER = dict(half=(0.20, 0.17), height=0.45)
BASKET = dict(half=(0.19, 0.15), height=0.25)
MAT = (0.20, 0.32)  # half sizes: room for a pair side by side, toes to the wall
VAC_RADIUS, VAC_HEIGHT = 0.17, 0.10  # m, an ordinary robot vacuum
KEEP_TOPS = {"coffee_table": "coffee table", "cabinet": "side cabinet", "dining_table": "dining table"}
BASE_KINDS = ("sock_a", "sock_b", "tshirt", "sneaker_l", "sneaker_r", "ball", "paperback", "remote", "toy_brick")
LOOSE_KINDS = ("cat_mouse", "cat_box", "charger", "bottle")  # no organised place

PROXIES = (
    "where things are, and their shapes, come from the simulator, unless the robot goes by its eyes (HOMEBOT_EYES=1, homebot/loose.py). "
    "With eyes, the simulator still says which finger touches what, and keeps the books on which real thing a sighting is",
    "with eyes, the map of the room and its furniture, hamper, basket and mat is exact; the household's list of things (size, colour, "
    "home) has the right sizes and colours",
    "socks and the T-shirt are lumps of soft-jointed blobs, not cloth; the charger's cable is a chain of 3 cm links",
    "the robot vacuum is not driven: the floor a 34 cm wide, 10 cm high disc can reach from its dock is worked out on a "
    "2.5 cm grid, and its start command goes to a stand-in",
    "hamper, basket, mat and furniture can't be pushed over",
    "the base can move sideways, the real one cannot",
)


@dataclass
class Layout:
    seed: int
    room: object
    xml: str
    entries: list
    items: list  # ids on the floor
    start: tuple  # base pose outside the doorway, looking in
    dock: tuple
    placed: dict = field(default_factory=dict)

    def describe(self):
        return {"seed": self.seed, "room_m": [round(self.room.length, 2), round(self.room.width, 2)], "items": self.items,
                "placed": self.placed, "dock": [round(v, 2) for v in self.dock]}


def _standable(room, xy, rmin=0.35, rmax=0.65, n=16):
    """How many directions around a point the robot's base could stand in, facing it."""
    k = 0
    for a in 2 * np.pi * np.arange(n) / n:
        for r in (rmin, (rmin + rmax) / 2, rmax):
            if not room.keep_out(xy[0] + r * math.cos(a), xy[1] + r * math.sin(a), a + math.pi):
                k += 1
                break
    return k


def served_floor(room, start, margin=0.05):
    """The base poses (n, 3) it can drive to from `start` between the furniture, nothing loose
    about: straight along its heading and turning on the spot (the moves of homebot.nav)."""
    from homebot.nav import CELL, HEAD, MOVES

    def ok(n):
        if n not in seen:
            seen[n] = not room.keep_out(n[0] * CELL, n[1] * CELL, HEAD[n[2]], margin)
        return seen[n]

    seen, first = {}, (round(start[0] / CELL), round(start[1] / CELL), 0)
    x0, x1, y1 = -room.length / 2 - 0.75, room.length / 2, room.width / 2
    todo, got = [first], {first}
    while todo:
        i, j, h = todo.pop()
        a, b = MOVES[h]
        for n in ((i + a, j + b, h), (i - a, j - b, h), (i, j, (h + 1) % 16), (i, j, (h - 1) % 16)):
            if n not in got and x0 <= n[0] * CELL <= x1 and abs(n[1] * CELL) <= y1 and ok(n):
                got.add(n)
                todo.append(n)
    return np.array([(i * CELL, j * CELL, HEAD[h]) for i, j, h in got])


def can_serve(poses, xy) -> bool:
    """Whether the right hand can come down on a spot from one of these base poses."""
    dx, dy = xy[0] - poses[:, 0], xy[1] - poses[:, 1]
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    u, v = c * dx + s * dy, -s * dx + c * dy
    return bool(((u > 0.42) & (u < 0.62) & (np.abs(v) < 0.15)).any())


def _wall_spot(room, half, rng, taken, poses=None):
    """A place against a wall for a box of half sizes (along the wall, away from it)."""
    L, W = room.length / 2, room.width / 2
    dy, dw = room.door
    for _ in range(4000):
        side = rng.integers(4)
        if side < 2:  # -y / +y wall
            s = -1 if side == 0 else 1
            xy = (rng.uniform(-L + half[0] + 0.02, L - half[0] - 0.02), s * (W - half[1] - 0.02))
            yaw = 0.0 if s < 0 else math.pi
        else:
            s = -1 if side == 2 else 1
            y = rng.uniform(-W + half[0] + 0.02, W - half[0] - 0.02)
            if s < 0 and abs(y - dy) < dw / 2 + half[0] + 0.05:
                continue
            xy, yaw = (s * (L - half[1] - 0.02), y), -s * -math.pi / 2
        r = math.hypot(*half)
        if not room.free_floor(*xy, radius=min(half) * 0.98, legs=False) or any(math.hypot(xy[0] - q[0], xy[1] - q[1]) < r + q[2] + 0.05 for q in taken):
            continue
        c, s_ = math.cos(yaw), math.sin(yaw)
        corners = np.array([[xy[0] + c * a * half[0] - s_ * b * half[1], xy[1] + s_ * a * half[0] + c * b * half[1]]
                            for a in np.linspace(-1, 1, 5) for b in np.linspace(-1, 1, 5)])
        if not room.free_cells(corners, 0.0, False).all() or _standable(room, xy) < 3 or (poses is not None and not can_serve(poses, xy)):
            continue
        # keep the way in free
        if xy[0] < -L + 0.9 and abs(xy[1] - dy) < 0.75:
            continue
        return xy, yaw, r
    raise RuntimeError("no room along the walls")


def make_layout(seed: int = 0, n_home: int = 6, n_loose: int = 3, anywhere: bool = False) -> Layout:
    """seed picks the room, which things lie about, and where. n_home of them have a home;
    n_loose have none. Things only lie where the robot can get to between the furniture,
    unless `anywhere`: what it can't get to is for a person (see served_share)."""
    for k in range(20):  # a room too tight for the robot to serve is drawn again
        try:
            return _layout(seed, make_room(seed + 1000 * k), n_home, n_loose, anywhere)
        except RuntimeError:
            continue
    raise RuntimeError(f"no usable room for seed {seed}")


def _layout(seed, room, n_home, n_loose, anywhere) -> Layout:
    rng = np.random.default_rng(1000 + seed)
    L = room.length / 2
    extra, entries, taken, placed = [], [], [], {}
    start = (-L - 0.55, room.door[0], 0.0)
    poses = served_floor(room, start)
    for name, label, half, spec, rgba in (("laundry_hamper", "laundry hamper", HAMPER["half"], HAMPER, "0.85 0.8 0.7 0.6"),
                                          ("toy_basket", "toy basket", BASKET["half"], BASKET, "0.5 0.7 0.85 0.6"),
                                          ("shoe_mat", "shoe mat", (MAT[1], MAT[0]), None, "0.3 0.3 0.32 1")):
        xy, yaw, r = _wall_spot(room, half, rng, taken, poses)
        taken.append((*xy, r))
        room.add_footprint(name, xy, half, yaw)
        placed[name] = [round(xy[0], 2), round(xy[1], 2), round(math.degrees(yaw))]
        if spec:
            extra.append(it.container_xml(name, *xy, yaw, spec["half"], spec["height"], rgba))
            entries.append(it.container_entry(name, label, *xy, yaw, spec["half"], spec["height"]))
        else:
            q = f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"
            extra.append(f'<body name="{name}" pos="{xy[0]:.4f} {xy[1]:.4f} 0.004" quat="{q}"><geom type="box" size="{half[0]} {half[1]} 0.004" rgba="{rgba}" friction="1 0.01 0.0001"/></body>')
            entries.append(it.surface_entry(name, label, (*xy, 0.008), half, yaw))
    for s in room.surfaces():
        if s.name in KEEP_TOPS:
            entries.append(it.surface_entry(s.name, KEEP_TOPS[s.name], s.center, s.half, s.yaw))
    dock, _, r = _wall_spot(room, (0.18, 0.18), rng, taken)
    taken.append((*dock, 0.30))
    ids = list(rng.choice(BASE_KINDS, n_home, replace=False)) + list(rng.choice(LOOSE_KINDS, n_loose, replace=False))
    poses = served_floor(room, start)
    if not all(can_serve(poses, placed[n][:2]) for n in ("laundry_hamper", "toy_basket", "shoe_mat")):
        raise RuntimeError(f"layout {seed}: the robot can't get to where things belong")
    spots = []
    for k in ids:
        rad = 0.5 * math.hypot(*it.ITEMS[k].size[:2])
        for _ in range(5000):
            x, y = rng.uniform(-L + 0.1, L - 0.1), rng.uniform(-room.width / 2 + 0.1, room.width / 2 - 0.1)
            if (room.free_floor(x, y, rad + 0.04, legs=False) and all(math.hypot(x - a, y - b) > rad + c + 0.10 for a, b, c in spots)
                    and math.hypot(x - dock[0], y - dock[1]) > rad + 0.35 and _standable(room, (x, y)) >= 3
                    and (anywhere or can_serve(poses, (x, y)))):
                break
        else:
            raise RuntimeError(f"no place for {k}")
        spots.append((x, y, rad))
        extra.append(it.ITEMS[k].body(x, y, rng.uniform(-math.pi, math.pi)))
        entries.append(it.entry(k))
        placed[str(k)] = [round(x, 2), round(y, 2)]
    return Layout(seed, room, room.mjcf("".join(extra)), entries, [str(k) for k in ids], start, dock, placed)


def served_share(room, start) -> float:
    """The share of the floor a robot vacuum could clean where this robot could also pick things up."""
    poses, P = served_floor(room, start), room.cells(0.10)
    P = P[room.free_cells(P, 0.05, legs=True)]
    return float(np.mean([can_serve(poses, p) for p in P]))


def vacuum_reach(room, dock, things, size=0.025, radius=VAC_RADIUS):
    """What a robot vacuum could clean. `things`: {id: (n, 3) points on what lies about};
    points above VAC_HEIGHT don't matter. Returns (share of the open floor it can get its
    middle to and so cover, the ids it would run into). Open floor: all that is reachable with
    nothing lying about."""
    from scipy import ndimage

    nx, ny = int(room.length / size), int(room.width / size)
    pts = np.stack(np.meshgrid((np.arange(nx) + 0.5) * size - room.length / 2, (np.arange(ny) + 0.5) * size - room.width / 2,
                               indexing="ij"), -1).reshape(-1, 2)
    free = room.free_cells(pts, radius, legs=True).reshape(nx, ny)
    # the dock stands at the wall; start from the nearest free cell
    disc = np.hypot(*np.meshgrid(*[np.arange(-int(radius / size), int(radius / size) + 1)] * 2)) <= radius / size

    def cover(ok):
        lab, _ = ndimage.label(ok)
        cand = np.flatnonzero(ok.ravel())
        if not len(cand):
            return ok & False, ok & False
        k = cand[np.argmin(np.hypot(*(pts[cand] - np.asarray(dock[:2])).T))]
        mid = lab == lab.ravel()[k]
        return mid, ndimage.binary_dilation(mid, disc)

    _, all_floor = cover(free)
    ok, hit = free.copy(), []
    for name, p in things.items():
        low = np.asarray(p)[np.asarray(p)[:, 2] < VAC_HEIGHT][:, :2]
        if not len(low):
            continue
        near = np.min(np.hypot(pts[:, None, 0] - low[None, ::4, 0], pts[:, None, 1] - low[None, ::4, 1]), 1).reshape(nx, ny) < radius
        if (near & free).any():
            hit.append(name)
        ok &= ~near
    _, done = cover(ok)
    return float((done & all_floor).sum() / max(all_floor.sum(), 1)), hit
