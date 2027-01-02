"""A room with furniture, for any task that happens on the floor (no task in here).

    from room import make_room
    room = make_room(seed=0)                     # walls, sofa, coffee table, dining table, chairs, cabinet
    xml = room.mjcf(extra_worldbody="<body ...>")  # add your own things; attach the robot to this
    room.add_footprint("toy_basket", (x, y), (hx, hy), yaw)   # and tell the room where they stand
    robot = AhaRobotSim(m, d, keep_out=room.keep_out)

World frame: the floor is z = 0, the room's middle is the origin, x runs along its length.
The way out is an open doorway in the wall at x = -length/2.

Every piece of furniture is one static body of its own (named as in room.furniture), made
of boxes, so 3-D questions ("does this stick hit the table?") can be answered from
room.boxes() without a simulator. Flat tops are in room.surfaces().

Sizes are ordinary furniture sizes, not measured in anyone's home.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# The robot's base in its own frame (x forward, origin midway between the driven front
# wheels), from variants.footprint(): the same for every variant on that base, and bigger with the cover ($HOMEBOT_COVER).
sys.path.append(str(Path(__file__).resolve().parents[2] / "robot/aharobot"))
import variants  # noqa: E402

CHASSIS = variants.base_extent() if variants.cover_outline() else ((variants.CHASSIS[0][0] - 0.002, variants.CHASSIS[0][1] + 0.001), (variants.CHASSIS[1][0] - 0.001, variants.CHASSIS[1][1] + 0.001))
WALL_H = 1.0  # m: as far as walls are drawn, so that one can look in
ROOM_H = 2.4  # m: as far as they go, unseen: arms and posts reach above WALL_H
DOOR_H = 2.03  # m: height of the doorway (80 in)
WALL_T = 0.05
DOOR_W = float(os.environ.get("HOMEBOT_DOOR_WIDTH", 1.0))  # m: 0.76 to 0.81 (30 to 32 in) is common in homes
FELT = 0.3  # friction of felt pads under chair legs on a hard floor (a guess, not measured)


@dataclass
class Box:
    """A box in the world: centre, half sizes, turn about the vertical."""

    owner: str
    center: np.ndarray
    half: np.ndarray
    yaw: float = 0.0


@dataclass
class Surface:
    """A flat top things can stand on. `center` is on the top face."""

    name: str
    center: np.ndarray
    half: np.ndarray  # (hx, hy)
    yaw: float

    @property
    def height(self) -> float:
        return float(self.center[2])


@dataclass
class Furniture:
    name: str
    xy: tuple
    yaw: float
    parts: list  # [(centre in its own frame, half sizes, rgba)]
    size: tuple  # (hx, hy) half sizes of its outline on the floor
    tops: list = field(default_factory=list)  # [(centre, (hx, hy))] in its own frame

    def to_world(self, p) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([self.xy[0] + c * p[0] - s * p[1], self.xy[1] + s * p[0] + c * p[1], p[2]])


WOOD, DARK, CLOTH, WHITE = "0.72 0.55 0.38 1", "0.35 0.26 0.2 1", "0.45 0.52 0.6 1", "0.88 0.88 0.86 1"


def _table(name, xy, yaw, length, width, height, leg=0.025, inset=0.03, top=0.025, rgba=WOOD):
    hx, hy = length / 2, width / 2
    parts = [((0, 0, height - top / 2), (hx, hy, top / 2), rgba)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(((sx * (hx - inset - leg), sy * (hy - inset - leg), (height - top) / 2),
                          (leg, leg, (height - top) / 2), rgba))
    return Furniture(name, xy, yaw, parts, (hx, hy), [((0, 0, height), (hx, hy))])


def _chair(name, xy, yaw):
    """Its back is on its own -x side."""
    f = _table(name, xy, yaw, 0.42, 0.42, 0.45, leg=0.018, inset=0.0, rgba=DARK)
    f.parts.append(((-0.20, 0, 0.67), (0.012, 0.20, 0.22), DARK))
    return f


def _sofa(name, xy, yaw, length=1.8):
    """Its back is on its own +y side; it reaches down to 3 cm above the floor."""
    parts = [((0, 0, 0.23), (length / 2, 0.42, 0.20), CLOTH), ((0, 0.34, 0.60), (length / 2, 0.08, 0.20), CLOTH)]
    parts += [((s * (length / 2 - 0.08), 0, 0.52), (0.08, 0.42, 0.09), CLOTH) for s in (-1, 1)]
    return Furniture(name, xy, yaw, parts, (length / 2, 0.42), [((0, -0.08, 0.43), (length / 2 - 0.16, 0.34))])


def _cabinet(name, xy, yaw, length=0.9, depth=0.38, height=0.80):
    return Furniture(name, xy, yaw, [((0, 0, height / 2), (length / 2, depth / 2, height / 2), WHITE)],
                     (length / 2, depth / 2), [((0, 0, height), (length / 2, depth / 2))])


def _overlap(c1, h1, y1, c2, h2, y2) -> bool:
    """Whether two turned rectangles overlap (separating axes)."""
    dx, dy = c2[0] - c1[0], c2[1] - c1[1]
    ax = [(math.cos(y), math.sin(y)) for y in (y1, y1 + math.pi / 2)]
    bx = [(math.cos(y), math.sin(y)) for y in (y2, y2 + math.pi / 2)]
    for u in ax + bx:
        ra = sum(h * abs(u[0] * v[0] + u[1] * v[1]) for h, v in zip(h1, ax))
        rb = sum(h * abs(u[0] * v[0] + u[1] * v[1]) for h, v in zip(h2, bx))
        if abs(dx * u[0] + dy * u[1]) >= ra + rb:
            return False
    return True


@dataclass
class Room:
    seed: int | None
    length: float  # x
    width: float  # y
    door: tuple  # (y centre, width) of the doorway in the wall at x = -length/2
    furniture: list
    extra: dict = field(default_factory=dict)  # name -> (xy, (hx, hy), yaw), things a task adds
    floor_photo: str | None = None  # floors.lay_floor sets these; None: plain boards, nothing on them
    floor_tile: float = 1.5
    coverings: list = field(default_factory=list)  # carpets, rugs and mats

    def soft(self, pts, more: float = 0.0) -> np.ndarray:
        """Which points (n, 2) lie on a carpet, rug or mat, or within `more` metres of one."""
        pts = np.asarray(pts, float)
        return np.any([np.zeros(len(pts), bool), *(c.holds(pts, more) for c in self.coverings)], axis=0)

    # ---------------------------------------------------------------- geometry
    def boxes(self, walls: bool = True) -> list[Box]:
        out = [Box(f.name, f.to_world(c), np.array(h, float), f.yaw) for f in self.furniture for c, h, _ in f.parts]
        return out + (self.walls() if walls else [])

    def walls(self) -> list[Box]:
        L, W, h, t = self.length / 2, self.width / 2, WALL_H / 2, WALL_T / 2
        dy, dw = self.door
        out = [Box("wall_right", np.array([0, -W - t, h]), np.array([L + 2 * t, t, h])),
               Box("wall_left", np.array([0, W + t, h]), np.array([L + 2 * t, t, h])),
               Box("wall_far", np.array([L + t, 0, h]), np.array([t, W, h]))]
        for name, lo, hi in (("wall_door_a", -W, dy - dw / 2), ("wall_door_b", dy + dw / 2, W)):
            if hi - lo > 0.01:
                out.append(Box(name, np.array([-L - t, (lo + hi) / 2, h]), np.array([t, (hi - lo) / 2, h])))
        return out

    def surfaces(self) -> list[Surface]:
        return [Surface(f.name, f.to_world(c), np.array(h, float), f.yaw) for f in self.furniture for c, h in f.tops]

    def add_footprint(self, name: str, xy, half, yaw: float = 0.0):
        """Something a task put on the floor that the base must not run into."""
        self.extra[name] = (tuple(xy), tuple(half), float(yaw))

    def move(self, name: str, xy, yaw: float):
        """A piece of furniture now stands somewhere else (see mjcf(movable=...))."""
        f = next(f for f in self.furniture if f.name == name)
        f.xy, f.yaw, self._fp = (float(xy[0]), float(xy[1])), float(yaw), None

    def without(self, *names) -> "Room":
        """The same room with some pieces of furniture taken away."""
        return Room(self.seed, self.length, self.width, self.door, [f for f in self.furniture if f.name not in names], dict(self.extra))

    def footprints(self, legs: bool = False) -> dict:
        """{name: [(xy, (hx, hy), yaw), ...]}: what stands on the floor. By default the
        whole outline of each piece (the robot cannot go under a table). legs=True: only
        what comes lower than 12 cm, so table legs and not table tops (a robot vacuum, or
        a mop's head, can go under)."""
        out = {}
        for f in self.furniture:
            if legs:
                out[f.name] = [(tuple(f.to_world(c)[:2]), tuple(h[:2]), f.yaw) for c, h, _ in f.parts if c[2] - h[2] < 0.12]
            else:
                out[f.name] = [(tuple(f.xy), f.size, f.yaw)]
        for n, v in self.extra.items():
            out[n] = [v]
        return out

    def keep_out(self, x, y, yaw, margin: float = 0.03, outline=CHASSIS, only_walls: bool = False) -> bool:
        """True if the robot's chassis at base pose (x, y, yaw) comes within `margin` of
        furniture, a wall or an extra footprint. Being out in the doorway is allowed.
        outline: another rectangle in the base's frame, e.g. something it carries. only_walls: for what is
        held higher than any furniture here."""
        (x0, x1), (y0, y1) = outline
        c, s = math.cos(yaw), math.sin(yaw)
        lx, ly = (x0 + x1) / 2, (y0 + y1) / 2
        ctr = (x + c * lx - s * ly, y + s * lx + c * ly)
        half = ((x1 - x0) / 2 + margin, (y1 - y0) / 2 + margin)
        if getattr(self, "_fp", None) is None or self._fp_n != len(self.extra):
            self._fp = [r for rs in self.footprints().values() for r in rs]
            self._fp += [(tuple(b.center[:2]), tuple(b.half[:2]), 0.0) for b in self.walls()]
            self._fp_n = len(self.extra)
        reach = math.hypot(*half)
        if only_walls:
            return any(_overlap(ctr, half, yaw, tuple(b.center[:2]), tuple(b.half[:2]), b.yaw) for b in self.walls())
        return any(_overlap(ctr, half, yaw, *r) for r in self._fp
                   if math.hypot(r[0][0] - ctr[0], r[0][1] - ctr[1]) < reach + math.hypot(*r[1]))

    def free_floor(self, x, y, radius: float = 0.0, legs: bool = True) -> bool:
        """Whether a disc on the floor touches nothing. legs=True counts floor under a
        table as free, legs=False does not."""
        return bool(self.free_cells(np.array([[x, y]], float), radius, legs)[0])

    def free_cells(self, pts, radius: float = 0.0, legs: bool = True) -> np.ndarray:
        """free_floor for many points (n, 2) at once."""
        pts = np.asarray(pts, float)
        ok = (np.abs(pts[:, 0]) <= self.length / 2 - radius) & (np.abs(pts[:, 1]) <= self.width / 2 - radius)
        for rs in self.footprints(legs).values():
            for xy, h, yaw in rs:
                d = pts - xy
                c, s = math.cos(yaw), math.sin(yaw)
                loc = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]
                ok &= np.hypot(*np.maximum(np.abs(loc) - h, 0).T) > radius - 1e-9 if radius else ~np.all(np.abs(loc) <= h, 1)
        return ok

    def cells(self, size: float = 0.05) -> np.ndarray:
        """Centres (n, 2) of a square grid over the whole floor, furniture included."""
        xs = np.arange(-self.length / 2 + size / 2, self.length / 2, size)
        ys = np.arange(-self.width / 2 + size / 2, self.width / 2, size)
        return np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)

    # ---------------------------------------------------------------- MuJoCo
    def mjcf(self, extra_worldbody: str = "", extra_top: str = "", timestep: float = 0.002, noslip: int = 10,
             cone: str = "elliptic", floor_friction: float = 0.8, offscreen=(1280, 960), movable: dict | None = None) -> str:
        """The room as MuJoCo XML, without a robot. extra_worldbody goes inside <worldbody>,
        extra_top beside it (assets, equalities, actuators, sensors). movable: {name: kg} of
        furniture that can be moved, sliding over the floor on felt pads (friction FELT)."""
        def v(p):
            return " ".join(f"{float(x):.4f}" for x in p)

        def q(yaw):
            return f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"

        out = []
        for f in self.furniture:
            kg = (movable or {}).get(f.name)
            if kg:
                vol = sum(h[0] * h[1] * h[2] for _, h, _ in f.parts)
                extra = [f' mass="{kg * h[0] * h[1] * h[2] / vol:.4f}"' + (f' friction="{FELT} 0.005 0.0001" priority="1"' if c[2] - h[2] < 0.01 else "")
                         for c, h, _ in f.parts]
                geoms = "".join(f'<geom type="box" pos="{v(c)}" size="{v(h)}" rgba="{rgba}"{e}/>' for (c, h, rgba), e in zip(f.parts, extra))
                out.append(f'<body name="{f.name}" pos="{f.xy[0]:.4f} {f.xy[1]:.4f} 0.0005" quat="{q(f.yaw)}"><freejoint/>{geoms}</body>')
                continue
            geoms = "".join(f'<geom type="box" pos="{v(c)}" size="{v(h)}" rgba="{rgba}"/>' for c, h, rgba in f.parts)
            out.append(f'<body name="{f.name}" pos="{f.xy[0]:.4f} {f.xy[1]:.4f} 0" quat="{q(f.yaw)}">{geoms}</body>')
        unseen = 'rgba="0 0 0 0"'  # solid all the same; neither drawn nor seen by the robot's cameras
        for b in self.walls():
            top = (*b.half[:2], (ROOM_H - WALL_H) / 2)
            out.append(f'<body name="{b.owner}" pos="{v(b.center)}"><geom type="box" size="{v(b.half)}" rgba="0.93 0.92 0.88 1"/>'
                       f'<geom name="{b.owner}_top" type="box" pos="0 0 {ROOM_H / 2:.4f}" size="{v(top)}" {unseen}/></body>')
        out.append(f'<body name="wall_over_door" pos="{-self.length / 2 - WALL_T / 2:.4f} {self.door[0]:.4f} {(ROOM_H + DOOR_H) / 2:.4f}">'
                   f'<geom type="box" size="{v((WALL_T / 2, self.door[1] / 2, (ROOM_H - DOOR_H) / 2))}" {unseen}/></body>')
        L, W = self.length / 2, self.width / 2
        far = 1.15 * max(L, W * 1.3)
        looks, lying = "", ""
        if self.floor_photo or self.coverings:
            import floors

            looks, lying = floors.mjcf(self)
        return f"""<mujoco model="room">
<option timestep="{timestep}" integrator="implicitfast" cone="{cone}" impratio="10" noslip_iterations="{noslip}"/>
<visual><global offwidth="{offscreen[0]}" offheight="{offscreen[1]}"/><quality shadowsize="4096"/>
<headlight ambient="0.35 0.35 0.35" diffuse="0.35 0.35 0.35" specular="0 0 0"/></visual>
<asset><texture name="boards" type="2d" builtin="checker" rgb1="0.80 0.70 0.57" rgb2="0.77 0.67 0.54" width="256" height="256"/>
<material name="boards" texture="boards" texrepeat="6 2" texuniform="true" reflectance="0.03"/>{looks}</asset>
{extra_top}
<worldbody>
<light pos="0 0 3.5" dir="0 0 -1" diffuse="0.5 0.5 0.5" castshadow="true"/>
<light pos="{-L} {-W} 3" dir="0.5 0.5 -1" diffuse="0.25 0.25 0.25" castshadow="false"/>
<geom name="floor" type="plane" size="{L + 3} {W + 3} 0.1" material="{self.floor_photo or "boards"}" friction="{floor_friction} 0.005 0.0001"/>{lying}
<camera name="overview" pos="{-L - 0.2:.3f} {-W - 1.1:.3f} {far + 0.9:.3f}" xyaxes="0.80 -0.60 0 0.42 0.56 0.714" fovy="55"/>
<camera name="top" pos="0 0 {2.2 * far:.3f}" xyaxes="1 0 0 0 1 0" fovy="50"/>
{"".join(out)}
{extra_worldbody}
</worldbody></mujoco>"""


def make_room(seed: int | None = 0, chairs: int = 2, length: float | None = None, width: float | None = None) -> Room:
    """A living and dining room. The seed varies its size and where things stand; seed=None
    is the plain version. The sofa backs onto the +y wall with the coffee table in front of
    it, the cabinet stands on the -y wall, the dining table and its chairs at the far end.
    An aisle wide enough for the robot (>= 75 cm) stays free between the big pieces."""
    r = np.random.default_rng(seed)
    u = (lambda a, b: float(r.uniform(a, b))) if seed is not None else (lambda a, b: (a + b) / 2)
    for _ in range(500):
        L, W = length or u(4.2, 5.0), width or u(3.4, 4.0)
        door = (u(-0.6, 0.2), DOOR_W)
        sofa_x = u(-0.75, -0.35)
        sofa = _sofa("sofa", (sofa_x, W / 2 - 0.45), 0.0)
        coffee = _table("coffee_table", (sofa_x + u(-0.15, 0.15), W / 2 - 0.87 - u(0.32, 0.42) - 0.25), u(-0.12, 0.12),
                        u(0.8, 1.0), 0.5, u(0.40, 0.45))
        cab = _cabinet("cabinet", (u(-0.9, 0.3), -W / 2 + 0.20), 0.0)
        tl = u(1.1, 1.4)
        table = _table("dining_table", (L / 2 - 0.85 - u(0, 0.2), u(-0.35, 0.15)), math.pi / 2 + u(-0.08, 0.08), tl, 0.75, 0.74, leg=0.03)
        fur = [sofa, coffee, cab, table]
        spots = [(-0.25, -0.42, math.pi / 2), (0.25, 0.42, -math.pi / 2), (0.28, -0.42, math.pi / 2), (-0.28, 0.42, -math.pi / 2)]
        for i, (a, b, t) in enumerate(spots[:chairs]):  # pushed in, seat half under the table
            p = table.to_world((a * tl / 1.2, b + math.copysign(u(0.0, 0.08), b), 0))
            fur.append(_chair(f"chair_{i}", (float(p[0]), float(p[1])), table.yaw + t))
        gap = (coffee.xy[1] - 0.31) - (cab.xy[1] + 0.19)
        if gap > 0.95 and table.xy[0] - 0.6 - (coffee.xy[0] + 0.55) > 0.5:
            break
    return Room(seed, L, W, door, fur)
