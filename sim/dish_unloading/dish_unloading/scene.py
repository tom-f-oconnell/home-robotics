"""Kitchen scene for dishwasher unloading, built as MJCF from primitives.

World frame: +y points from the robot toward the wall, +z is up. The counter front
is at y = 0, the wall at y = 0.65, and the counter top at z = 0.90.

Fixtures, left to right (x):
  * dishwasher under the counter, x in [-0.30, 0.30], door open flat, two racks
    on slide joints (lower rack pulled out at the start, upper rack pushed in)
  * cutlery drawer, x in [0.45, 0.95], pulled open, with a 5-slot organiser
  * wall cupboard above the counter, x in [0.40, 1.20], 3 shelves x 2 bays
  * knife block on the counter at x = 1.35

Each episode shuffles which shelf holds which kind of dish and which organiser
slot holds which kind of cutlery, puts a few "exemplar" items in each of those
spots, and fills the dishwasher at random. The robot has to work out where
things go by looking at the exemplars.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import real_dishwasher, working_dishwasher
from .items import CUPBOARD_TYPES, CUTLERY, ITEM_TYPES, asset_xml, item_xml

# ---- layout constants -------------------------------------------------------
COUNTER_Z = 0.90
WALL_Y = 0.65

DW_X = (-0.30, 0.30)
DW_DOOR_TOP = 0.10
RACK_IN_Y = 0.30  # rack body y when pushed in
RACK_OUT_Q = -0.60  # slide qpos when pulled out
LOWER_RACK_Z = 0.14
UPPER_RACK_Z = 0.50
RACK_HALF = 0.27
DOOR_FRONT_Y = -0.62  # far edge of the open door
RACK_WALL = 0.06  # height of the rack walls
RACK_FLOOR = 0.004  # top of the rack floor, rack frame z

# Where things go in the racks (rack frames). Plates stand in slots along x, facing x.
PLATE_ROWS = {"dinner_plate": (-0.22, 0.0), "side_plate": (0.07, 0.13)}  # first slot x, row y
PLATE_PITCH = 0.045
BASKET_X = (0.05, 0.15, 0.25)  # cutlery basket walls
BASKET_Y = (-0.25, -0.15, -0.05)
# Set these before sampling a layout:
BASKET_INSERT = 0.0  # m: a block on the basket's floor that lifts the cutlery, so that teaspoons stick out
BASKET_SORTED = False  # True: loaded with one kind per compartment, and the insert only under the teaspoons
BASKET_WELLS = False  # True: each compartment split into 2 x 2 wells with one piece in each, as slotted baskets do
UPPER_SPOTS = {"bowl": (-0.17, (-0.18, 0.0, 0.18)), "mug": (0.0, (-0.20, -0.08, 0.04)),
               "glass": (0.15, (-0.20, -0.10, 0.0))}  # y, xs
CHEF_KNIFE_SPOT = ((0.19, 0.07), (0, 1, 0))  # x, y and the way the blade points

DISHWASHER = "simple"
# True: the door, the detergent lid and a start button move (working_dishwasher.py), and there
# is a bucket of pods on the counter. False: the door is a fixed open slab, as before.
WORKING = False
BUCKET = True  # with WORKING: the bucket of pods
BUTTON = "front"  # with WORKING: where the start button is, "front" or "top" (the door's top edge)
_SIMPLE = {k: v for k, v in globals().items() if k in (
    "DW_DOOR_TOP", "RACK_IN_Y", "RACK_OUT_Q", "LOWER_RACK_Z", "UPPER_RACK_Z", "DOOR_FRONT_Y", "RACK_WALL", "RACK_FLOOR",
    "PLATE_ROWS", "PLATE_PITCH", "BASKET_X", "BASKET_Y", "UPPER_SPOTS", "CHEF_KNIFE_SPOT")}
# Rack positions in the "real" machine: the drawing's, with the racks moved for the
# 0.86 m height, and pulled out until their back edge clears the counter front.
_REAL = dict(
    DW_DOOR_TOP=real_dishwasher.DOOR_TOP, RACK_IN_Y=0.287, RACK_OUT_Q=-0.54, LOWER_RACK_Z=0.225, UPPER_RACK_Z=0.525,
    DOOR_FRONT_Y=real_dishwasher.DOOR_FRONT_Y, RACK_WALL=0.134, RACK_FLOOR=0.002,
    PLATE_ROWS={"dinner_plate": (-0.1278, 0.085), "side_plate": (-0.0991, -0.125)}, PLATE_PITCH=0.0574,
    BASKET_X=(-0.246, -0.150), BASKET_Y=(-0.160, -0.0675, 0.025, 0.1175, 0.210),
    UPPER_SPOTS={"bowl": (-0.135, (-0.16, 0.0, 0.16)), "mug": (-0.01, (-0.18, -0.06, 0.06)),
                 "glass": (0.165, (-0.18, -0.07, 0.04))},
    CHEF_KNIFE_SPOT=((0.0, 0.072), (1, 0, 0)))


def use_dishwasher(kind: str) -> None:
    """Pick the dishwasher: "simple" (boxes, the default) or "real" (a traced RoboCasa
    model, see real_dishwasher.py). Call it before building a scene."""
    global DISHWASHER
    globals().update({"simple": _SIMPLE, "real": _REAL}[kind])
    DISHWASHER = kind


def rack_floor_top() -> float:
    """Height of the surface dishes rest on in a rack, above the rack frame origin."""
    if DISHWASHER == "simple" and WIRE_RACKS:
        return WIRE_R
    return RACK_FLOOR

CAB_X = (0.40, 0.80, 1.20)  # bay edges
CAB_Y = (0.30, WALL_Y)
CAB_Z = (1.40, 1.62, 1.84, 2.06)  # shelf board tops / ceiling
BOARD = 0.012


def set_cupboard_height(z0: float, spacing: float | None = None) -> None:
    """Move the wall cupboard so its bottom shelf floor is at `z0` (m), keeping the
    shelf spacing (or using `spacing`). For trying Tom's measured kitchen; call it
    before building a scene."""
    global CAB_Z
    sp = spacing if spacing is not None else CAB_Z[1] - CAB_Z[0]
    CAB_Z = tuple(round(z0 + k * sp, 4) for k in range(4))


def set_counter_height(z: float) -> None:
    """Move the counter top to `z` (m), with the drawer and knife block that sit in and
    on it. Call it before building a scene; the wall cupboard is set separately."""
    global COUNTER_Z, DRAWER_Z, BLOCK_POS
    dz = z - COUNTER_Z
    COUNTER_Z = round(z, 4)
    DRAWER_Z = round(DRAWER_Z + dz, 4)
    BLOCK_POS = BLOCK_POS + np.array([0.0, 0.0, dz])

DRAWER_X = (0.45, 0.95)
DRAWER_Z = 0.72  # floor of drawer box
DRAWER_CLOSED_Y = 0.30
DRAWER_OPEN_Q = -0.45
N_SLOTS = 5
SLOT_W = 0.092
SLOT_Y = (-0.17, 0.17)  # in drawer frame
SLOT_FLOOR = 0.012  # organiser floor top, drawer frame z

BLOCK_POS = np.array([1.35, 0.42, COUNTER_Z])
BLOCK_SLOTS_X = (-0.035, 0.0, 0.035)
BLOCK_H = 0.21


def _f(v) -> str:
    return " ".join(f"{x:.5g}" for x in np.atleast_1d(v))


def _box(name, lo, hi, cls="fixture", rgba=None):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c, s = (lo + hi) / 2, (hi - lo) / 2
    rgba_s = f' rgba="{rgba}"' if rgba else ""
    nm = f' name="{name}"' if name else ""
    return f'<geom{nm} class="{cls}" type="box" pos="{_f(c)}" size="{_f(s)}"{rgba_s}/>'


def quat_from_axes(x=None, z=None) -> np.ndarray:
    """Quaternion of a frame whose local x (and/or z) axes are given in world."""
    import mujoco

    if x is not None and z is not None:
        x = np.asarray(x, float) / np.linalg.norm(x)
        z = np.asarray(z, float)
        z = z - x * (z @ x)
        z /= np.linalg.norm(z)
        y = np.cross(z, x)
    elif z is not None:
        z = np.asarray(z, float) / np.linalg.norm(z)
        ref = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
        x = ref - z * (ref @ z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
    else:
        raise ValueError
    R = np.stack([x, y, z], axis=1)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


# ---- zones -------------------------------------------------------------------
@dataclass
class Zone:
    """An axis-aligned box where items of one kind are kept.

    `frame` is the body the box is fixed to ("world", "organiser" or "knife_block"); lo/hi are in
    that body's frame.
    """

    name: str
    frame: str
    lo: np.ndarray
    hi: np.ndarray
    group: str  # "shelf", "organiser", "knife_block"


def make_zones() -> dict[str, Zone]:
    zones: dict[str, Zone] = {}
    for lvl in range(3):
        for bay in range(2):
            lo = np.array([CAB_X[bay] + BOARD, CAB_Y[0], CAB_Z[lvl]])
            hi = np.array([CAB_X[bay + 1] - BOARD, CAB_Y[1] - BOARD, CAB_Z[lvl + 1] - BOARD])
            zones[f"shelf_{lvl}_{bay}"] = Zone(f"shelf_{lvl}_{bay}", "world", lo, hi, "shelf")
    x0 = -N_SLOTS * SLOT_W / 2
    for k in range(N_SLOTS):
        lo = np.array([x0 + k * SLOT_W, SLOT_Y[0], SLOT_FLOOR - 0.005])
        hi = np.array([x0 + (k + 1) * SLOT_W, SLOT_Y[1], 0.11])
        zones[f"slot_{k}"] = Zone(f"slot_{k}", "organiser", lo, hi, "organiser")
    for k, sx in enumerate(BLOCK_SLOTS_X):
        lo = np.array([sx - 0.012, -0.04, 0.0])
        hi = np.array([sx + 0.012, 0.04, BLOCK_H + 0.15])
        zones[f"block_{k}"] = Zone(f"block_{k}", "knife_block", lo, hi, "knife_block")
    return zones


def shelf_spots(zone: Zone, item_type: str) -> list[tuple[float, float]]:
    """Grid of standing spots for mugs or glasses on a shelf, back row first."""
    spec = ITEM_TYPES[item_type]
    r = spec.dims[1] + (0.018 if spec.handle else 0.012)
    xs = np.arange(zone.lo[0] + r + 0.005, zone.hi[0] - r + 1e-6, 2 * r)
    ys = np.arange(zone.hi[1] - r - 0.005, zone.lo[1] + r, -2 * r)
    return [(float(x), float(y)) for y in ys for x in xs]


# ---- episode layout ---------------------------------------------------------
@dataclass
class PlacedItem:
    name: str
    type: str
    pos: np.ndarray
    quat: np.ndarray
    where: str  # "dishwasher_lower", "dishwasher_upper", or a zone name


@dataclass
class Layout:
    """Everything random about one episode. Ground truth, hidden from the policy."""

    seed: int
    type_to_zone: dict[str, str]  # ground truth storage map (knife block: "block")
    # per zone, the convention its exemplars follow:
    #   shelves: opening "up"/"down" for hollow items
    #   organiser: head direction "+y"/"-y" in drawer frame (+y is toward the wall)
    conventions: dict[str, str]
    items: list[PlacedItem] = field(default_factory=list)

    @property
    def to_unload(self) -> list[PlacedItem]:
        return [i for i in self.items if i.where.startswith("dishwasher")]

    @property
    def exemplars(self) -> list[PlacedItem]:
        return [i for i in self.items if not i.where.startswith("dishwasher")]


def sample_layout(seed: int, fill: float = 1.0) -> Layout:
    """Random storage map, exemplars and dishwasher load.

    `fill` scales how full the dishwasher is (0..1).
    """
    rng = np.random.default_rng(seed)
    shelves = [f"shelf_{l}_{b}" for l in range(3) for b in range(2)]
    rng.shuffle(shelves)
    slots = [f"slot_{k}" for k in range(N_SLOTS)]
    rng.shuffle(slots)
    type_to_zone = dict(zip(CUPBOARD_TYPES, shelves))
    type_to_zone.update(dict(zip(CUTLERY, slots)))
    type_to_zone["chef_knife"] = "block"

    conventions: dict[str, str] = {}
    for t in ("bowl", "mug", "glass"):
        # bowls are almost always stored opening up; cups and glasses vary
        p_up = 0.9 if t == "bowl" else 0.5
        conventions[type_to_zone[t]] = "up" if rng.random() < p_up else "down"
    drawer_dir = "+y" if rng.random() < 0.5 else "-y"
    for t in CUTLERY:
        # mostly one direction for the whole drawer, sometimes a slot differs
        d = drawer_dir if rng.random() < 0.8 else ("-y" if drawer_dir == "+y" else "+y")
        conventions[type_to_zone[t]] = d

    lay = Layout(seed, type_to_zone, conventions)
    zones = make_zones()
    counts: dict[str, int] = {}

    def add(t, pos, quat, where):
        k = counts.get(t, 0)
        counts[t] = k + 1
        lay.items.append(PlacedItem(f"{t}_{k}", t, np.asarray(pos, float), np.asarray(quat, float), where))

    # exemplars on shelves (world frame)
    for t in CUPBOARD_TYPES:
        z = zones[type_to_zone[t]]
        cx = (z.lo[0] + z.hi[0]) / 2
        cy = (z.lo[1] + z.hi[1]) / 2 + 0.02
        spec = ITEM_TYPES[t]
        if spec.kind == "plate":
            n = int(rng.integers(2, 4))
            for i in range(n):
                add(t, [cx, cy, z.lo[2] + spec.dims[1] * (i + 0.5) + 0.001 * i], [1, 0, 0, 0], z.name)
        elif t == "bowl":
            n = 2
            up = conventions[z.name] == "up"
            for i in range(n):
                zz = z.lo[2] + 0.001 + i * 0.022 + (0 if up else spec.dims[2])
                add(t, [cx, cy, zz], [1, 0, 0, 0] if up else [0, 1, 0, 0], z.name)
        else:
            up = conventions[z.name] == "up"
            for x, y in shelf_spots(z, t)[:2]:
                zz = z.lo[2] + 0.001 + (0 if up else spec.dims[2])
                add(t, [x, y, zz], [1, 0, 0, 0] if up else [0, 1, 0, 0], z.name)

    # exemplars in organiser (drawer frame; converted to world when building)
    for t in CUTLERY:
        z = zones[type_to_zone[t]]
        cx = (z.lo[0] + z.hi[0]) / 2
        head = np.array([0, 1.0, 0]) if conventions[z.name] == "+y" else np.array([0, -1.0, 0])
        for i in range(2):
            pos = [cx + (i - 0.5) * 0.018, 0.0, SLOT_FLOOR + 0.006 + 0.007 * i]
            add(t, pos, quat_from_axes(x=head, z=[0, 0, 1]), z.name)

    # one chef knife already in the block
    add("chef_knife", BLOCK_POS + [BLOCK_SLOTS_X[0], 0, 0.035 + ITEM_TYPES["chef_knife"].dims[0] / 2 + 0.003],
        quat_from_axes(x=[0, 0, -1], z=[1, 0, 0]), "block_0")

    # ---- dishwasher load (rack frames) ----
    def n_of(lo, hi):
        hi = max(lo, int(round(lo + (hi - lo) * fill)))
        return int(rng.integers(lo, hi + 1))

    # lower rack: dinner plates on the left, side plates right-back, basket right-front
    for t, xs, yc in ((t, *xy) for t, xy in PLATE_ROWS.items()):
        r = ITEM_TYPES[t].dims[0]
        free = list(range(5))
        rng.shuffle(free)
        for k in sorted(free[: n_of(1, 4)]):
            add(t, [xs + PLATE_PITCH * k, yc, RACK_FLOOR + r + 0.002], quat_from_axes(z=[1, 0, 0]), "dishwasher_lower")
    compartments = [((x0 + x1) / 2, (y0 + y1) / 2) for x0, x1, y0, y1 in basket_cells()]
    pieces = []
    for t in CUTLERY:
        pieces += [t] * n_of(1, 3)
    rng.shuffle(pieces)
    for i, t in enumerate(pieces[:12]):
        cell, j = (CUTLERY.index(t), pieces[:i].count(t)) if BASKET_SORTED else (i % 4, i // 4)
        if BASKET_WELLS:
            cell, j = 4 * cell + j, 0
        cx, cy = compartments[cell]
        L = ITEM_TYPES[t].dims[0]
        up = rng.random() < 0.5  # head up or head down
        off = np.array([(-0.022, 0.0, 0.022)[j], (0.02, -0.02, 0.0)[j]])
        if BASKET_WELLS:
            off = np.zeros(2)
        pos = [cx + off[0], cy + off[1], RACK_FLOOR + 0.006 + basket_raise(cell) + L / 2 + 0.002]
        # lean ~12 degrees toward the back of the compartment, as cutlery does
        lean = np.deg2rad(4 if BASKET_WELLS else 12)
        x_axis = np.array([0, np.sin(lean), np.cos(lean)]) * (1 if up else -1)
        x_axis[1] = abs(x_axis[1])
        pos[2] -= L / 2 * (1 - np.cos(lean))
        add(t, pos, quat_from_axes(x=x_axis, z=[0, np.cos(lean), -np.sin(lean)]), "dishwasher_lower")

    # upper rack: hollow items upside down, chef knife lying flat
    for t, (y, xs) in UPPER_SPOTS.items():
        h = ITEM_TYPES[t].dims[2]
        idx = list(range(3))
        rng.shuffle(idx)
        for k in sorted(idx[: n_of(1, 3)]):
            add(t, [xs[k], y, RACK_FLOOR + h + 0.002], [0, 1, 0, 0], "dishwasher_upper")
    if rng.random() < 0.5 + 0.5 * fill:
        (kx, ky), blade = CHEF_KNIFE_SPOT
        add("chef_knife", [kx, ky, RACK_FLOOR + 0.008],
            quat_from_axes(x=blade, z=[0, 0, 1]), "dishwasher_upper")
    return lay


# ---- MJCF -------------------------------------------------------------------
def _cupboard_xml() -> str:
    g = []
    x0, x1 = CAB_X[0], CAB_X[2]
    y0, y1 = CAB_Y
    z0, z1 = CAB_Z[0], CAB_Z[3]
    wood = "0.55 0.42 0.30 1"
    g.append(_box(None, [x0, y1 - BOARD, z0], [x1, y1, z1], rgba=wood))  # back
    g.append(_box(None, [x0, y0, z0 - BOARD], [x1, y1, z0], rgba=wood))  # bottom
    for zz in CAB_Z[1:]:
        g.append(_box(None, [x0, y0, zz - BOARD], [x1, y1, zz], rgba=wood))
    for xx in CAB_X:
        g.append(_box(None, [xx - BOARD / 2 if xx not in (x0, x1) else (xx if xx == x0 else xx - BOARD),
                             y0, z0], [xx + BOARD / 2 if xx not in (x0, x1) else (xx + BOARD if xx == x0 else xx),
                                       y1, z1], rgba=wood))
    return "".join(g)


def basket_cells() -> list:
    """The basket's compartments, or with BASKET_WELLS the four wells of each in turn: (x0, x1, y0, y1) in its own frame."""
    cells = [(x0, x1, y0, y1) for y0, y1 in zip(BASKET_Y[:-1], BASKET_Y[1:]) for x0, x1 in zip(BASKET_X[:-1], BASKET_X[1:])]
    if not BASKET_WELLS:
        return cells
    half = lambda a, b: ((a, (a + b) / 2), ((a + b) / 2, b))  # noqa: E731
    return [(*x, *y) for x0, x1, y0, y1 in cells for y in half(y0, y1) for x in half(x0, x1)]


def basket_kind(cell: int) -> str | None:
    """The kind of cutlery loaded in a compartment, if the basket is sorted."""
    return CUTLERY[cell // 4 if BASKET_WELLS else cell] if BASKET_SORTED else None


def basket_raise(cell: int) -> float:
    """How far the insert raises the floor of a compartment."""
    return BASKET_INSERT if basket_kind(cell) in (None, "teaspoon") else 0.0


def basket_geoms(mass: float = 0.0) -> list[str]:
    """Cutlery basket (2x2 compartments, or 1x4 in the real dishwasher), in lower-rack coordinates. With `mass`, the
    geoms carry it (for the removable, free-body version)."""
    g = []
    bx, by, bh, t = (BASKET_X[0], BASKET_X[-1]), (BASKET_Y[0], BASKET_Y[-1]), 0.11, 0.004
    g.append(_box("basket_floor", [bx[0], by[0], 0.004], [bx[1], by[1], 0.010], rgba="0.3 0.3 0.35 1"))
    for k, (x0, x1, y0, y1) in enumerate(basket_cells()):
        if BASKET_WELLS and k % 4 == 0:  # thin walls through the middle of the compartment
            X, Y = basket_cells()[k + 3][1], basket_cells()[k + 3][3]
            g.append(_box(None, [x1 - 0.001, y0, 0.004], [x1 + 0.001, Y, bh], rgba="0.3 0.3 0.35 0.6"))
            g.append(_box(None, [x0, y1 - 0.001, 0.004], [X, y1 + 0.001, bh], rgba="0.3 0.3 0.35 0.6"))
        if basket_raise(k):
            g.append(_box(None, [x0, y0, 0.010], [x1, y1, 0.010 + basket_raise(k)], rgba="0.8 0.8 0.8 1"))
    for xx in BASKET_X:
        nm = "basket_wall_right" if xx == bx[1] else None
        g.append(_box(nm, [xx - t, by[0], 0.004], [xx + t, by[1], bh], rgba="0.3 0.3 0.35 0.6"))
    for yy in BASKET_Y:
        g.append(_box(None, [bx[0], yy - t, 0.004], [bx[1], yy + t, bh], rgba="0.3 0.3 0.35 0.6"))
    if mass and DISHWASHER == "real":
        # no room beside this narrow basket: a tab standing on its middle divider
        cx, cy = (bx[0] + bx[1]) / 2, (by[0] + by[1]) / 2
        g.append(_box("basket_handle", [cx - 0.004, cy - 0.02, bh - 0.04], [cx + 0.004, cy + 0.02, bh + 0.07],
                      rgba="0.3 0.3 0.35 1"))
    elif mass:
        # handle tab on the outside of the right wall, rising above it, like the
        # handle of a real removable basket
        g.append(_box(None, [bx[1] + t, -0.17, bh - 0.012], [bx[1] + 0.026, -0.13, bh], rgba="0.3 0.3 0.35 1"))
        g.append(_box("basket_handle", [bx[1] + 0.020, -0.17, bh - 0.04], [bx[1] + 0.028, -0.13, bh + 0.07],
                      rgba="0.3 0.3 0.35 1"))
    if mass:
        # rubber feet along the two bottom edges it tips over (x sides)
        for xx in (bx[0], bx[1] - 0.012):
            g.append(_box(None, [xx, by[0], 0.0], [xx + 0.012, by[1], 0.004], rgba="0.1 0.1 0.1 1")
                     .replace("/>", ' friction="1.5 0.01 0.001"/>', 1))
    m = f' mass="{mass / len(g):.4g}"' if mass else ""
    return [x.replace("/>", f"{m}/>", 1) for x in g]


# Rack bases: a solid plate (default), or open wire like a real rack (set WIRE_RACKS = True
# before building the scene): wires running front to back every WIRE_PITCH, cross wires
# every 6 cm, and in the upper rack a row of tines for bowls to lean on. Real racks are
# open, so a finger can go down between the wires under an upside-down bowl's rim.
WIRE_RACKS = False
WIRE_PITCH = 0.025
WIRE_R = 0.0025  # thinner let a glass with a narrow foot tip into a gap
BOWL_TINE_Y = -0.065  # upper rack, rack frame: just behind the front row of bowls


def _rack_base_xml(name: str, h: float, wire: str) -> str:
    if not WIRE_RACKS:
        return _box(f"{name}_base", [-h, -h, -0.004], [h, h, 0.004], rgba=wire)
    g = []
    n = int(2 * h / WIRE_PITCH)
    for i in range(n + 1):
        x = -h + i * (2 * h / n)
        g.append(f'<geom class="fixture" type="capsule" fromto="{x:.4f} {-h} 0 {x:.4f} {h} 0" '
                 f'size="{WIRE_R}" rgba="{wire}"/>')
    for y in np.arange(-h, h + 1e-9, 0.06):
        g.append(f'<geom class="fixture" type="capsule" fromto="{-h} {y:.4f} -0.003 {h} {y:.4f} -0.003" '
                 f'size="{WIRE_R}" rgba="{wire}"/>')
    if name == "upper_rack":
        for x in np.arange(-h + 0.03, h - 0.02, 0.04):
            g.append(f'<geom class="fixture" type="capsule" fromto="{x:.4f} {BOWL_TINE_Y} 0 {x:.4f} '
                     f'{BOWL_TINE_Y + 0.02} 0.07" size="0.002" rgba="{wire}"/>')
    return "".join(g)


def _rack_xml(name: str, z: float, q0: float, lower: bool, basket: bool = True) -> str:
    wire = "0.6 0.62 0.68 1"
    h = RACK_HALF
    g = [
        f'<body name="{name}" pos="0 {RACK_IN_Y} {z}">',
        f'<joint name="{name}_slide" type="slide" axis="0 1 0" range="{RACK_OUT_Q - 0.02} 0" '
        f'damping="40" armature="0.5" frictionloss="{working_dishwasher.RACK_FRICTION if WORKING else 25}" ref="0"/>',
    ]
    if DISHWASHER == "real":
        g += [real_dishwasher.rack_xml(name, wire)] + (basket_geoms() if lower and basket else [])
        return "".join(g) + "</body>"
    g += [
        _rack_base_xml(name, h, wire),
        _box(None, [-h, -h, 0], [-h + 0.006, h, 0.06], rgba=wire),
        _box(None, [h - 0.006, -h, 0], [h, h, 0.06], rgba=wire),
        _box(None, [-h, h - 0.006, 0], [h, h, 0.06], rgba=wire),
        _box(None, [-h, -h, 0], [h, -h + 0.006, 0.04], rgba=wire),
        # handle at the front
        _box(f"{name}_handle", [-0.08, -h - 0.03, 0.04], [0.08, -h - 0.02, 0.05], rgba=wire),
        _box(None, [-0.08, -h - 0.03, 0.0], [-0.07, -h, 0.05], rgba=wire),
        _box(None, [0.07, -h - 0.03, 0.0], [0.08, -h, 0.05], rgba=wire),
    ]
    if lower:
        # tines between plate slots
        for xs, yc, ys in ((-0.22, 0.0, (-0.09, 0.0, 0.09)), (0.07, 0.13, (0.06, 0.13, 0.20))):
            for k in range(6):
                x = xs + 0.045 * k - 0.0225
                for y in ys:
                    g.append(f'<geom class="fixture" type="capsule" fromto="{x} {y} 0 {x} {y} 0.11" '
                             f'size="0.003" rgba="{wire}"/>')
        if basket:
            g += basket_geoms()
    g.append("</body>")
    return "".join(g)


def dishwasher_xml(pos=(0.0, 0.0, 0.0), removable_basket: bool = False) -> str:
    """Dishwasher with open door and two racks on slide joints (lower_rack_slide,
    upper_rack_slide; qpos RACK_OUT_Q = pulled out, 0 = pushed in), as an MJCF
    body to drop into any <worldbody>. Front of the tub at y = 0 in its own frame,
    door opening toward -y. Needs the "fixture" default class (see build_mjcf).
    Rack geoms: plate tines in the lower rack, cutlery basket front-right."""
    return f'<body name="dishwasher" pos="{_f(pos)}">' + _dishwasher_geoms(removable_basket) + "</body>"


def _dishwasher_geoms(removable_basket: bool = False) -> str:
    racks = (_rack_xml("lower_rack", LOWER_RACK_Z, RACK_OUT_Q, True, basket=not removable_basket)
             + _rack_xml("upper_rack", UPPER_RACK_Z, 0.0, False))
    if DISHWASHER == "real":
        return real_dishwasher.shell_xml(_box, door=not WORKING) + (working_dishwasher.door_xml() if WORKING else "") + racks
    steel = "0.75 0.76 0.78 1"
    x0, x1 = DW_X
    g = [
        _box("dw_left", [x0 - 0.02, 0.0, 0.02], [x0, 0.62, 0.86], rgba=steel),
        _box("dw_right", [x1, 0.0, 0.02], [x1 + 0.02, 0.62, 0.86], rgba=steel),
        _box("dw_back", [x0, 0.60, 0.02], [x1, 0.62, 0.86], rgba=steel),
        _box("dw_floor", [x0, 0.0, 0.02], [x1, 0.60, 0.08], rgba=steel),
        _box("dw_top", [x0, 0.0, 0.84], [x1, 0.60, 0.86], rgba=steel),
        working_dishwasher.door_xml() if WORKING else
        _box("dw_door", [x0, -0.62, 0.06], [x1, 0.0, DW_DOOR_TOP], rgba="0.2 0.2 0.22 1"),
        racks,
    ]
    return "".join(g)


def _drawer_xml() -> str:
    wood = "0.62 0.48 0.34 1"
    org = "0.85 0.82 0.75 1"
    w = (DRAWER_X[1] - DRAWER_X[0]) / 2
    cx = (DRAWER_X[0] + DRAWER_X[1]) / 2
    t = 0.012
    g = [
        f'<body name="drawer" pos="{cx} {DRAWER_CLOSED_Y} {DRAWER_Z}">',
        f'<joint name="drawer_slide" type="slide" axis="0 1 0" range="{DRAWER_OPEN_Q - 0.02} 0" damping="30" frictionloss="40"/>',
        _box("drawer_floor", [-w, -0.25, -t], [w, 0.25, 0], rgba=wood),
        _box(None, [-w, -0.25, 0], [-w + t, 0.25, 0.12], rgba=wood),
        _box(None, [w - t, -0.25, 0], [w, 0.25, 0.12], rgba=wood),
        _box(None, [-w, 0.25 - t, 0], [w, 0.25, 0.12], rgba=wood),
        _box("drawer_front", [-w - 0.003, -0.27, -0.02], [w + 0.003, -0.25, 0.135], rgba=wood),
        _box("drawer_handle", [-0.08, -0.30, 0.07], [0.08, -0.285, 0.085], rgba="0.3 0.3 0.3 1"),
        _box(None, [-0.08, -0.29, 0.07], [-0.07, -0.27, 0.085], rgba="0.3 0.3 0.3 1"),
        _box(None, [0.07, -0.29, 0.07], [0.08, -0.27, 0.085], rgba="0.3 0.3 0.3 1"),
    ]
    # organiser tray: a body of its own, so that it can sit elsewhere in the drawer
    g.append('<body name="organiser">')
    x0 = -N_SLOTS * SLOT_W / 2
    g.append(_box("organiser_floor", [x0, SLOT_Y[0] - 0.005, 0], [-x0, SLOT_Y[1] + 0.005, SLOT_FLOOR], rgba=org))
    for k in range(N_SLOTS + 1):
        xx = x0 + k * SLOT_W
        g.append(_box(None, [xx - 0.003, SLOT_Y[0] - 0.005, 0], [xx + 0.003, SLOT_Y[1] + 0.005, 0.055], rgba=org))
    for yy in (SLOT_Y[0] - 0.005, SLOT_Y[1] + 0.005):
        g.append(_box(None, [x0, yy - 0.003, 0], [-x0, yy + 0.003, 0.055], rgba=org))
    g.append("</body></body>")
    return "".join(g)


def _knife_block_xml() -> str:
    wood = "0.45 0.30 0.18 1"
    p = BLOCK_POS
    g = [f'<body name="knife_block" pos="{_f(p)}">']
    g.append(_box(None, [-0.065, -0.05, 0], [0.065, 0.05, 0.035], rgba=wood))  # base
    g.append(_box(None, [-0.065, -0.05, 0.035], [0.065, -0.03, BLOCK_H], rgba=wood))
    g.append(_box(None, [-0.065, 0.03, 0.035], [0.065, 0.05, BLOCK_H], rgba=wood))
    edges = [-0.065]
    for sx in BLOCK_SLOTS_X:
        edges += [sx - 0.008, sx + 0.008]
    edges.append(0.065)
    for a, b in zip(edges[0::2], edges[1::2]):
        g.append(_box(None, [a, -0.03, 0.035], [b, 0.03, BLOCK_H], rgba=wood))
    g.append("</body>")
    return "".join(g)


# Opt-in sink (off by default, so the unloading scene is unchanged): an undermount basin
# left of the counter's usual end, with a square drain opening about the size of a 3.5 in
# (8.9 cm) kitchen drain and a shallow recess below it standing in for the strainer basket.
SINK = False
SINK_X = (-1.55, -1.10)
SINK_Y = (0.10, 0.50)
SINK_DEPTH = 0.20
DRAIN_HALF = 0.042
DRAIN_DEPTH = 0.04
SINK_FLOOR_Z = COUNTER_Z - SINK_DEPTH
DRAIN_C = np.array([(SINK_X[0] + SINK_X[1]) / 2, (SINK_Y[0] + SINK_Y[1]) / 2, SINK_FLOOR_Z])


def _sink_xml(top, carc) -> str:
    x0, x1 = SINK_X
    y0, y1 = SINK_Y
    zt, zf, t = COUNTER_Z, SINK_FLOOR_Z, 0.01
    cx, cy, h = DRAIN_C[0], DRAIN_C[1], DRAIN_HALF
    steel = "0.75 0.77 0.80 1"
    g = [
        # counter top around the cut-out
        _box("counter_top_sink_l", [-1.7, 0.0, zt - 0.04], [x0, WALL_Y, zt], rgba=top),
        _box("counter_top_sink_r", [x1, 0.0, zt - 0.04], [-1.0, WALL_Y, zt], rgba=top),
        _box("counter_top_sink_f", [x0, 0.0, zt - 0.04], [x1, y0, zt], rgba=top),
        _box("counter_top_sink_b", [x0, y1, zt - 0.04], [x1, WALL_Y, zt], rgba=top),
        # basin walls
        _box("sink_wall_f", [x0, y0 - t, zf], [x1, y0, zt - 0.04], rgba=steel),
        _box("sink_wall_b", [x0, y1, zf], [x1, y1 + t, zt - 0.04], rgba=steel),
        _box("sink_wall_l", [x0 - t, y0, zf], [x0, y1, zt - 0.04], rgba=steel),
        _box("sink_wall_r", [x1, y0, zf], [x1 + t, y1, zt - 0.04], rgba=steel),
        # floor around the drain opening
        _box("sink_floor_f", [x0, y0, zf - t], [x1, cy - h, zf], rgba=steel),
        _box("sink_floor_b", [x0, cy + h, zf - t], [x1, y1, zf], rgba=steel),
        _box("sink_floor_l", [x0, cy - h, zf - t], [cx - h, cy + h, zf], rgba=steel),
        _box("sink_floor_r", [cx + h, cy - h, zf - t], [x1, cy + h, zf], rgba=steel),
        # drain recess (strainer basket floor)
        _box("sink_drain", [cx - h, cy - h, zf - DRAIN_DEPTH - t], [cx + h, cy + h, zf - DRAIN_DEPTH], rgba="0.4 0.4 0.42 1"),
        _box(None, [-1.7, 0.0, 0.0], [-1.0, WALL_Y, zf - DRAIN_DEPTH - 0.05], rgba=carc),
        _box(None, [-1.7, WALL_Y, 0.0], [-1.0, WALL_Y + 0.02, 2.4], rgba="0.9 0.88 0.84 1"),
    ]
    return "".join(g)


def _counter_xml() -> str:
    top = "0.82 0.80 0.76 1"
    carc = "0.93 0.93 0.90 1"
    g = [
        _box("counter_top", [-1.0, 0.0, COUNTER_Z - 0.04], [1.7, WALL_Y, COUNTER_Z], rgba=top),
        _sink_xml(top, carc) if SINK else "",
        _box(None, [-1.0, 0.0, 0.0], [DW_X[0] - 0.02, WALL_Y, COUNTER_Z - 0.04], rgba=carc),
        _box(None, [DW_X[1] + 0.02, 0.0, 0.0], [DRAWER_X[0] - 0.005, WALL_Y, COUNTER_Z - 0.04], rgba=carc),
        _box(None, [DRAWER_X[0], 0.0, 0.0], [DRAWER_X[1], WALL_Y, DRAWER_Z - 0.03], rgba=carc),
        _box(None, [DRAWER_X[1] + 0.005, 0.0, 0.0], [1.7, WALL_Y, COUNTER_Z - 0.04], rgba=carc),
        _box("wall", [-1.0, WALL_Y, 0.0], [1.7, WALL_Y + 0.02, 2.4], rgba="0.9 0.88 0.84 1"),
    ]
    return "".join(g)


def _gripper_xml(start) -> str:
    """A floating parallel gripper moved by a mocap body.

    Its geoms do not collide: grasps are done by the "assisted grasp" weld in
    env.py. This is a stand-in until the AhaRobot model is ready.
    """
    c = "0.2 0.6 0.3 1"
    return (
        f'<body name="gripper" mocap="true" pos="{_f(start)}">'
        f'<geom class="ghost" type="box" size="0.04 0.012 0.02" pos="0 0 0.05" rgba="{c}"/>'
        f'<geom class="ghost" type="box" size="0.006 0.008 0.03" pos="-0.03 0 0.005" rgba="{c}"/>'
        f'<geom class="ghost" type="box" size="0.006 0.008 0.03" pos="0.03 0 0.005" rgba="{c}"/>'
        f'<site name="tcp" pos="0 0 0" size="0.005"/>'
        "</body>"
    )


def _cameras_xml() -> str:
    # name, position, look-at point
    cams = [
        ("overview", [0.35, -2.0, 2.0], [0.35, 0.2, 1.0]),
        ("dishwasher_cam", [0.0, -1.0, 1.25], [0.0, -0.2, 0.25]),
        ("cupboard_cam", [0.80, -0.75, 1.78], [0.80, 0.50, 1.73]),
        ("drawer_cam", [0.70, -0.17, 1.45], [0.70, -0.15, 0.72]),
        ("block_cam", [1.35, 0.05, 1.35], [1.35, 0.42, 0.95]),
    ]
    out = []
    for name, pos, target in cams:
        pos, target = np.asarray(pos, float), np.asarray(target, float)
        fwd = target - pos
        fwd /= np.linalg.norm(fwd)
        # camera looks along -z; keep x horizontal
        right = np.cross(fwd, [0, 0, 1.0])
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        out.append(f'<camera name="{name}" pos="{_f(pos)}" xyaxes="{_f(right)} {_f(up)}" fovy="55"/>')
    return "".join(out)


def drawer_world_pose(drawer_q: float = DRAWER_OPEN_Q):
    cx = (DRAWER_X[0] + DRAWER_X[1]) / 2
    return np.array([cx, DRAWER_CLOSED_Y + drawer_q, DRAWER_Z])


def rack_world_origin(rack: str, q: float) -> np.ndarray:
    z = LOWER_RACK_Z if rack == "lower" else UPPER_RACK_Z
    return np.array([0.0, RACK_IN_Y + q, z])


def build_mjcf(layout: Layout, robot_xml: str = "", gripper: bool = True,
               removable_basket: bool = False) -> str:
    """Full MJCF for one episode. Items start in their layout poses, with the lower
    rack and the drawer pulled out (set by `initial_qpos` in env.py)."""
    items = []
    drawer0 = drawer_world_pose()
    lower0 = rack_world_origin("lower", RACK_OUT_Q)
    upper0 = rack_world_origin("upper", 0.0)
    for it in layout.items:
        pos = it.pos
        if it.where.startswith("slot_"):
            pos = pos + drawer0
        elif it.where == "dishwasher_lower":
            pos = pos + lower0
        elif it.where == "dishwasher_upper":
            pos = pos + upper0
        items.append(item_xml(it.name, it.type, pos, it.quat))
    if removable_basket:
        # a real basket lifts out; here a free body resting in the pulled-out lower rack
        items.append(f'<body name="cutlery_basket" pos="{_f(lower0 + [0, 0, 0.001])}">'
                     '<freejoint name="cutlery_basket_free"/>' + "".join(basket_geoms(0.3)) + "</body>")
    welds = "".join(
        f'<weld name="grasp_{it.name}" body1="gripper" body2="{it.name}" active="false" '
        f'solref="0.01 1"/>' for it in layout.items
    ) if gripper else ""
    welds += (
        '<weld name="grasp_lower_rack" body1="gripper" body2="lower_rack" active="false" solref="0.01 1"/>'
        '<weld name="grasp_upper_rack" body1="gripper" body2="upper_rack" active="false" solref="0.01 1"/>'
        '<weld name="grasp_drawer" body1="gripper" body2="drawer" active="false" solref="0.01 1"/>'
    ) if gripper else ""
    return f"""<mujoco model="dish_unloading">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="5" noslip_iterations="0"/>
  <size memory="200M"/>
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="2048"/></visual>
  <default>
    <default class="fixture"><geom contype="1" conaffinity="1" friction="0.8 0.01 0.001"/></default>
    <default class="item"><geom contype="1" conaffinity="1" friction="0.9 0.01 0.001" condim="4"
      solref="0.004 1" solimp="0.95 0.99 0.001"/></default>
    <default class="ghost"><geom contype="0" conaffinity="0" group="1"/></default>
  </default>
  <asset>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.6 0.58 0.55" rgb2="0.5 0.48 0.45" width="256" height="256"/>
    <material name="floor" texture="floor" texrepeat="8 8"/>
    {asset_xml()}{real_dishwasher.assets_xml(WORKING) if DISHWASHER == "real" else ""}
  </asset>
  <worldbody>
    <light pos="0.4 -1.5 2.6" dir="0 0.6 -0.8" diffuse="0.7 0.7 0.7" castshadow="true"/>
    <light pos="0.4 0.0 2.3" dir="0 0 -1" diffuse="0.4 0.4 0.4" castshadow="false"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor" class="fixture"/>
    {_counter_xml()}
    {dishwasher_xml(removable_basket=removable_basket)}
    {_drawer_xml()}
    {_cupboard_xml()}
    {_knife_block_xml()}
    {_cameras_xml()}
    {_gripper_xml([0.0, -0.7, 1.2]) if gripper else ""}
    {"".join(items)}
    {working_dishwasher.bucket_xml(seed=layout.seed) if WORKING and BUCKET else ""}
    {robot_xml}
  </worldbody>
  <equality>{welds}</equality>
</mujoco>"""
