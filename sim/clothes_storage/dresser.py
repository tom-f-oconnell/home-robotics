"""A dresser with folded clothes in its drawers, a side table with one folded garment to put
away, and optionally the robot.

World frame: the dresser's closed front is the plane y = 0, the robot stands at y < 0, and
drawers slide towards it. A drawer's own frame has its origin at the middle of its floor
when closed, x to the right, y to the back.

Each episode (`random_home(seed)`) decides what lives where. A Region is one column of a
drawer: a garment type, how it is kept, and which way it faces:

  flat    lying in stacks; `facing` is where the neat folded edge points: front, back,
          left or right (front = towards the person at the dresser)
  filed   standing in a row, folded edge up, one behind the other from the back of the drawer

Garments already in the drawers are single soft-contact blocks. The one the robot carries is
a chain of thin plates with loose hinges, so it hangs and drapes, but can't come unfolded
(carry_bench.py looks at that separately). A light band across the top marks the end
opposite the folded edge, as a collar or waistband does on a real garment.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "robot" / "aharobot"))
import variants  # noqa: E402

# m
IN_W, IN_D, WALL_H, T = 0.74, 0.40, 0.15, 0.012  # drawer inside: width, depth, wall height; board thickness
FLOORS = (0.80, 0.58, 0.36, 0.14)  # height of each drawer's floor, top drawer first
OPEN = 0.40  # how far a drawer slides out (full-extension slides)
DIVIDER_H = 0.10  # dividers between the sections of a drawer, where home.divided
Y_IN = 0.02  # closed: the inside starts this far behind the front
TABLE_X, TABLE_W, TABLE_D, TABLE_Z = -0.95, 0.70, 0.50, 0.75  # the side table
OVERHANG = 0.06  # how far the folded edge sticks out over the table's front edge (less for short ones)
TABLE_Y = 0.10  # the table's front edge
# A table with a pull-out shelf instead (World(shelf=True)): right under a thin top, pulled out while clothes are folded, so
# that they lie across both. Then it's pushed in until the fold's edge sticks out over it. A bar on each front corner to hold it by.
SHELF_D, SHELF_T, SHELF_STEP, SHELF_KG, SHELF_N, SHELF_MU = 0.26, 0.005, 0.003, 1.0, 4.0, 0.4  # how far out, thickness, step down, mass, sliding friction, cloth on it
SHELF_BAR, SHELF_BAR_X = 0.035, 0.28  # the bars are this far in front of it, and left and right of the middle
HANDLE_OUT = 0.045  # handle bar in front of the drawer
HANDLE_X = 0.18  # handles are this far left and right of the middle
FACING = {"front": 0.0, "right": np.pi / 2, "back": np.pi, "left": -np.pi / 2}  # turn about z

# type: flat form (width along the folded edge, length away from it, thickness), filed form
# (width, height standing, thickness), mass. For adult sizes: men's large tops, 32 x 34 trousers, low-cut ankle socks for shoe sizes 8 to 12.
# Estimated from typical flat sizes, not measured: T-shirt 56 x 73 cm, sides in and then in thirds; trousers 113 cm long,
# one leg on the other and then in quarters; a pair of 24 cm socks folded over once.
TYPES = {
    "tshirt": ((0.28, 0.25, 0.025), (0.28, 0.125, 0.050), 0.19),
    "trousers": ((0.28, 0.29, 0.040), (0.28, 0.145, 0.065), 0.55),
    "sweater": ((0.30, 0.28, 0.050), (0.30, 0.140, 0.085), 0.50),
    "underwear": ((0.15, 0.13, 0.016), (0.15, 0.080, 0.028), 0.08),
    "socks": ((0.09, 0.12, 0.020), (0.09, 0.090, 0.028), 0.045),
}
COLORS = [(0.15, 0.25, 0.5), (0.6, 0.15, 0.15), (0.2, 0.2, 0.22), (0.25, 0.45, 0.3), (0.45, 0.35, 0.55), (0.75, 0.45, 0.2), (0.35, 0.5, 0.6)]
BAND = (0.93, 0.92, 0.88)


@dataclass
class Region:
    drawer: int
    x: tuple  # the column, in the drawer's frame
    type: str
    style: str  # flat or filed
    facing: str  # flat only; filed is always folded edge up


@dataclass
class Item:
    name: str
    type: str
    style: str
    size: tuple  # width, length or height, thickness
    pos: np.ndarray  # drawer frame, middle of the block
    yaw: float
    region: int
    rgb: tuple


@dataclass
class Home:
    regions: list
    items: list = field(default_factory=list)


def turned_size(size, facing):
    """Footprint (x, y) of a flat garment."""
    w, l, _ = size
    return (w, l) if facing in ("front", "back") else (l, w)


def random_home(seed: int, arranged: bool = False, top: str | None = None) -> Home:
    """arranged: the way that suits the robot with a tray. Everything lies flat with its folded edge to the front, what is small lies
    in the top drawer beside the T-shirts, trousers and sweaters have the middle of a drawer each below it, and the bottom drawer isn't used.
    top: the drawer of this kind changes places with the top one, for what is thick: nothing is above it there to lean on."""
    rng = np.random.default_rng(seed)
    home = Home([])
    types = [str(t) for t in rng.permutation(list(TYPES))]
    drawers = list(rng.permutation(len(FLOORS)))
    # 5 types over 4 drawers: one shared drawer at least; some drawers stay empty
    share = [types[:2], types[2:3], types[3:]] if rng.random() < 0.5 else [types[:1], types[1:3], types[3:4], types[4:]]
    if arranged:
        drawers = [0, *(1 + rng.permutation(2))]
        share = [[str(t) for t in rng.permutation(["socks", "underwear", "tshirt"])], ["trousers"], ["sweater"]]
    for dr, ts in zip(drawers, share):
        x = -IN_W / 2
        spare = IN_W
        cols = []
        for t in ts:
            flat, filed, _ = TYPES[t]
            style = "filed" if not arranged and rng.random() < 0.35 else "flat"
            facing = str(rng.choice(["front", "front"] if arranged else ["front", "back", "left", "right"])) if style == "flat" else "up"
            w = filed[0] if style == "filed" else turned_size(flat, facing)[0]
            cols.append((t, style, facing, w))
            spare -= w + 0.05
        for t, style, facing, w in cols:
            x += spare * rng.uniform(0.4, 0.6) if arranged and len(cols) == 1 else rng.uniform(0.2, 0.8) * spare / len(cols) * 0.5
            home.regions.append(Region(int(dr), (x, x + w + 0.05), t, style, facing))
            x += w + 0.05 + 0.2 * spare / len(cols)
    n = 0
    for k, r in enumerate(home.regions):
        flat, filed, _ = TYPES[r.type]
        cx = (r.x[0] + r.x[1]) / 2
        if r.style == "filed":
            w, h, t = filed
            room = int((IN_D - 0.02) / (t + 0.006))
            for i in range(int(rng.integers(2, max(3, room - 1)))):
                y = IN_D / 2 - 0.008 - t / 2 - i * (t + 0.006)
                home.items.append(Item(f"c{n}", r.type, "filed", filed, np.array([cx + rng.normal(0, 0.004), y, h / 2 + 0.001]),
                                       rng.normal(0, 0.02), k, COLORS[rng.integers(len(COLORS))]))
                n += 1
        else:
            fx, fy = turned_size(flat, r.facing)
            piles = int((IN_D - 0.02) // (fy + 0.01))
            high = max(1, int(0.105 // flat[2]))  # leaves room for one more under the rim
            for p in range(piles):
                lo = 1 if p == 0 else 0
                for i in range(int(rng.integers(lo, min(high, 4)))):
                    y = IN_D / 2 - 0.01 - fy / 2 - p * (fy + 0.012)
                    home.items.append(Item(f"c{n}", r.type, "flat", flat,
                                           np.array([cx + rng.normal(0, 0.005), y + rng.normal(0, 0.003), (i + 0.5) * flat[2] + 0.001 * (i + 1)]),
                                           FACING[r.facing] + rng.normal(0, 0.04), k, COLORS[rng.integers(len(COLORS))]))
                    n += 1
    if top:
        k = next(r.drawer for r in home.regions if r.type == top)
        for r in home.regions:
            r.drawer = {0: k, k: 0}.get(r.drawer, r.drawer)
    return home


# ----------------------------------------------------------------------------------- MJCF
def _box(name, size, pos, rgba, extra=""):
    s, p = " ".join(f"{v / 2:.5f}" for v in size), " ".join(f"{v:.5f}" for v in pos)
    return f'<geom {f"name={chr(34)}{name}{chr(34)}" if name else ""} type="box" size="{s}" pos="{p}" rgba="{" ".join(map(str, rgba))}" {extra}/>'


SOFT = 'condim="4" friction="0.6 0.005 0.001" solref="0.012 1" solimp="0.8 0.95 0.004"'  # cloth: gives a little
WOOD, FRONT = (0.62, 0.47, 0.32, 1), (0.80, 0.77, 0.70, 1)


def block_xml(it: Item, mass: float) -> str:
    """A garment already in a drawer (positions are filled in by World.reset)."""
    w, l, t = it.size
    rgba = (*it.rgb, 1)
    if it.style == "flat":  # folded edge at -y of the block
        look = _box(None, (w * 0.96, 0.025, 0.002), (0, l / 2 - 0.022, t / 2), (*BAND, 1), 'contype="0" conaffinity="0" mass="0"')
        body = _box(f"{it.name}_g", (w, l, t), (0, 0, 0), rgba, f'mass="{mass}" {SOFT}')
    else:  # standing: width x, thickness y, height z
        look = ""
        body = _box(f"{it.name}_g", (w, t, l), (0, 0, 0), rgba, f'mass="{mass}" {SOFT}')
    return f'<body name="{it.name}" pos="0 0 5"><freejoint name="{it.name}_free"/>{body}{look}</body>'


SEGMENTS = 7
LIMP = {}  # kind -> hinge stiffness of a piece that isn't folded (drop_in.py)
BY_MIDDLE = set()  # kinds held by the middle of the piece, so that half of it hangs down on each side of the hand


def carried_xml(kind: str, style: str, held: str = "spine", rgb=(0.1, 0.45, 0.45)) -> str:
    """The garment to put away, body "garment": plates along its length, the held edge first.
    The body frame sits at the middle of the first plate; -y is towards the held edge.
    held: which edge sticks out over the table for the hand, "spine" (the folded edge) or
    "open" (the end with the band, opposite it)."""
    size = TYPES[kind][0 if style == "flat" else 1]
    w, l, t = size
    mass = TYPES[kind][2]
    s = l / SEGMENTS
    stiff = LIMP.get(kind, 0.02) if style == "flat" else 0.10  # N*m/rad per hinge; est., a filed bundle is thicker

    if kind in BY_MIDDLE:  # the middle plate is as thick as both halves, which lie on each other.
        # The halves don't touch each other (conaffinity 0): stiff plates side by side brace each other and stand up like a wall, cloth doesn't
        def half(i, n, z):
            hinge = f'<joint name="garment_h{i}" type="hinge" axis="1 0 0" pos="0 {-s / 2:.5f} 0" stiffness="{stiff}" damping="{min(stiff, 0.004)}" range="-1.6 1.6" limited="true"/>'
            return (f'<body name="garment_{i}" pos="0 {s:.5f} {z}">' + hinge
                    + _box(f"garment_g{i}", (w, s * 0.98, t), (0, 0, 0), (*rgb, 1), f'mass="{mass / SEGMENTS:.5f}" conaffinity="0" {SOFT}')
                    + (half(i + 1, n - 1, 0) if n > 1 else "") + "</body>")
        n = SEGMENTS // 2
        return ('<body name="garment" pos="0 0 5"><freejoint name="garment_free"/>'
                + _box("garment_g0", (w, s * 0.98, 2 * t), (0, 0, 0), (*rgb, 1), f'mass="{mass / SEGMENTS:.5f}" {SOFT}')
                + half(1, n, 0.52 * t) + half(1 + n, n, -0.52 * t) + "</body>")

    def seg(i):
        name = "garment" if i == 0 else f"garment_{i}"
        out = f'<body name="{name}" pos="0 {0 if i == 0 else s:.5f} {5 if i == 0 else 0}">'
        out += '<freejoint name="garment_free"/>' if i == 0 else (
            f'<joint name="garment_h{i}" type="hinge" axis="1 0 0" pos="0 {-s / 2:.5f} 0" stiffness="{stiff}" damping="0.004" range="-1.6 1.6" limited="true"/>')
        out += _box(f"garment_g{i}", (w, s * 0.98, t), (0, 0, 0), (*rgb, 1), f'mass="{mass / SEGMENTS:.5f}" {SOFT}')
        if i == (SEGMENTS - 1 if held == "spine" else 0):
            out += _box(None, (w * 0.96, 0.6 * s, 0.002), (0, 0, t / 2), (*BAND, 1), 'contype="0" conaffinity="0" mass="0"')
        if i < SEGMENTS - 1:
            out += seg(i + 1)
        return out + "</body>"

    return seg(0)


def shelf_xml():
    """Origin: middle of its front edge, top side, pulled out."""
    w = TABLE_W - 0.02
    g = [_box("shelf_g", (w, SHELF_D + 0.15, SHELF_T), (0, (SHELF_D + 0.15) / 2, -SHELF_T / 2), (0.75, 0.66, 0.54, 1),
              f'mass="{SHELF_KG}" condim="4" priority="1" friction="{SHELF_MU} 0.005 0.001"')]
    for h, sx in (("r", 1), ("l", -1)):
        x = sx * SHELF_BAR_X
        g.append(_box(f"shelf_bar_{h}", (0.12, 0.010, 0.012), (x, -SHELF_BAR, -SHELF_T / 2), (0.25, 0.25, 0.27, 1), 'mass="0.04" friction="1 0.01 0.001"'))
        for e in (-0.056, 0.056):
            g.append(_box(None, (0.008, SHELF_BAR, 0.004), (x + e, -SHELF_BAR / 2, -SHELF_T / 2), (0.25, 0.25, 0.27, 1), 'mass="0.01"'))
    return (f'<body name="shelf" pos="{TABLE_X} {TABLE_Y - SHELF_D} {TABLE_Z - SHELF_STEP}"><joint name="shelf" type="slide" axis="0 1 0" range="0 {SHELF_D}" '
            f'limited="true" damping="6" frictionloss="{SHELF_N}"/>{"".join(g)}</body>')


# The tray a garment is folded on: a light 4 mm board, a flat bar as handle, and at its end an upright fin between two
# posts that the hand takes from above. The posts bear on the edges of the fingers, so the grip needn't hold the load's lever by friction.
TRAY_T, TRAY_LONG, TRAY_MU = 0.004, 0.48, 0.2  # thickness; far end to the middle of the fin; friction with cloth (a slick coating, a guess)
TRAY_PAST, TRAY_BEYOND = 0.03, 0.015  # it reaches this far past the fold's near edge, and stops this short of the far one (more than that folds under)
FIN_H, FIN_GRIP, FIN_ROOM, FIN_T = 0.075, 0.048, 0.023, 0.04  # height; where it's gripped; between the posts (the fingers are 2 cm wide; posts 6 cm apart let the tray rock by 24 degrees); thickness: the gripper's motor presses harder the further it is from closed


FUNNEL, FLARE = 0.02, np.radians(25)
FIN_OUT = 0.09  # m the fin is in front of the table; any further and the empty tray tips off it
FIN_LEAN = {False: np.radians(22), True: np.radians(14)}  # its top leans towards the drawer, so that the hand needn't lean back when
# the loaded tray sags: more for the stock arm, whose wrist can't lean back at all, than for the pitch arm (True)


# Printed markers on the handle, for the camera: TAGS of them, one behind the other on a white card, as an ArUco dictionary has them.
TAGS, TAG, TAG_STEP, CARD_W = 3, 0.038, 0.046, 0.05  # how many; side of the black square; from one to the next; width of the card


# Two small ones on the strip of the tray in front of the fold, left and right (numbers TAGS and TAGS + 1): from a low camera the grip hides
# those on the handle. Far apart, they also show how the tray is turned.
RIM_TAG, RIM_CARD = 0.024, 0.029


def rim_cards(size):
    """Middles of the two cards in the tray's frame. size: width and depth of the tray's board."""
    return [np.array([sx * (size[0] / 2 - 0.004 - RIM_CARD / 2), -size[1] + RIM_CARD / 2 + 0.0005, TRAY_T + 0.001]) for sx in (-1, 1)]


def card_y(depth):
    """Middle of the card in the tray's frame. depth: of the tray's board."""
    return -depth - 0.003 - TAGS * TAG_STEP / 2


# And two on the face of the grip that looks at the robot (the next two numbers): a fold that lies askew can hide all the others.
FACE_TAG, FACE_CARD = 0.036, 0.043


def face_cards(lean):
    """(middles of the two cards, their axes) in the tray's frame: the picture's right, up, and out of the card."""
    c, s = np.cos(lean), np.sin(lean)
    turn = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])  # the grip leans away from the robot
    at = np.array([0, -TRAY_LONG, TRAY_T + FIN_GRIP])
    mid = [at + turn @ [sx * FACE_CARD / 2, -FIN_ROOM / 2 - 0.0125, 0.004 + FIN_H / 2 - FIN_GRIP] for sx in (-1, 1)]
    return mid, turn @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])


def tag_corners(size, lean):
    """size: width and depth of the tray's board; lean: of its grip. marker number -> its four corners in the tray's frame, in the order cv2.aruco finds them."""
    depth = size[1]
    out, h = {}, TAG / 2
    for i in range(TAGS):
        y = card_y(depth) + (TAGS / 2 - 0.5 - i) * TAG_STEP
        out[i] = np.array([[-h, y + h, 0], [h, y + h, 0], [h, y - h, 0], [-h, y - h, 0]]) + [0, 0, 0.009]
    h = RIM_TAG / 2
    for i, c in enumerate(rim_cards(size)):
        out[TAGS + i] = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]]) + c
    h = FACE_TAG / 2
    mid, R = face_cards(lean)
    for i, c in enumerate(mid):
        out[TAGS + 2 + i] = np.array([[-h, h, 0.0005], [h, h, 0.0005], [h, -h, 0.0005], [-h, -h, 0.0005]]) @ R.T + c
    return out


def card_picture(px=8):
    """The card as printed, row 0 at the far end. px: pixels per cell of a marker."""
    import cv2

    side = 6 * px
    sheet = np.full((round(TAGS * TAG_STEP / TAG * side), round(CARD_W / TAG * side)), 255, np.uint8)
    for i in range(TAGS):
        im = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), i, side)
        v, u = round(((i + 0.5) * TAG_STEP / TAG - 0.5) * side), (sheet.shape[1] - side) // 2
        sheet[v:v + side, u:u + side] = im
    return np.repeat(sheet[..., None], 3, -1)


def small_card(i, tag, card, px=8):
    """A card with the one marker number i as printed."""
    import cv2

    side = 6 * px
    n = round(card / tag * side / 2) * 2
    sheet = np.full((n, n), 255, np.uint8)
    e = (n - side) // 2
    sheet[e:e + side, e:e + side] = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), i, side)
    return np.repeat(sheet[..., None], 3, -1)


def tray_xml(size, lean):
    """Origin: middle of its far edge, underside; the handle points to -y. size: footprint of the garment as it lies in the drawer."""
    depth = size[1] - TRAY_BEYOND + TRAY_PAST
    grey, dark = (0.86, 0.86, 0.82, 1), (0.25, 0.25, 0.27, 1)
    cloth = f'condim="4" priority="1" friction="{TRAY_MU} 0.005 0.001"'
    hard = 'condim="4" friction="1 0.01 0.001"'
    bar = TRAY_LONG + 0.05 - depth + 0.02
    g = [_box("tray_g", (size[0] - 0.01, depth, TRAY_T), (0, -depth / 2, TRAY_T / 2), grey, f'mass="{1.5 * size[0] * depth:.3f}" {cloth}'),
         _box("tray_bar", (0.04, bar, 0.008), (0, -depth + 0.02 - bar / 2, 0.004), dark, f'mass="{0.35 * bar:.3f}" friction="0.4 0.005 0.001"'),
         _box("tray_card", (CARD_W, TAGS * TAG_STEP, 0.001), (0, card_y(depth), 0.0085), (1, 1, 1, 1), 'contype="0" conaffinity="0" mass="0"')]
    for i, c in enumerate(rim_cards((size[0] - 0.01, depth))):
        g.append(_box(f"tray_rim{i}", (RIM_CARD, RIM_CARD, 0.001), c - [0, 0, 0.0005], (1, 1, 1, 1), 'contype="0" conaffinity="0" mass="0"'))
    mid, _ = face_cards(lean)
    a = (np.pi / 2 - lean) / 2
    for i, c in enumerate(mid):
        g.append(_box(f"tray_face{i}", (FACE_CARD, FACE_CARD, 0.001), c, (1, 1, 1, 1), f'contype="0" conaffinity="0" mass="0" quat="{np.cos(a):.6f} {np.sin(a):.6f} 0 0"'))
    # the fin and its posts, turned about where the hand grips
    q = f'quat="{np.cos(lean / 2):.6f} {-np.sin(lean / 2):.6f} 0 0"'
    turn = np.array([[np.cos(lean), np.sin(lean)], [-np.sin(lean), np.cos(lean)]])
    parts = [("tray_fin", (FIN_T, FIN_ROOM + 0.01, FIN_H), 0.0, f'mass="0.03" {hard} {q}')]
    parts += [(None, (FIN_T + 0.05, 0.012, FIN_H), e * (FIN_ROOM + 0.012) / 2, f'mass="0.01" condim="4" friction="0.4 0.005 0.001" {q}') for e in (-1, 1)]
    # above them the posts flare out, a funnel for the fingers
    parts += [(None, (FIN_T + 0.05, 0.006, FUNNEL), e * (FIN_ROOM / 2 + 0.003 + FUNNEL / 2 * np.sin(FLARE)), f'mass="0.004" condim="4" friction="0.4 0.005 0.001" '
               f'quat="{np.cos((lean + e * FLARE) / 2):.6f} {-np.sin((lean + e * FLARE) / 2):.6f} 0 0"') for e in (-1, 1)]
    for i, (name, dims, y, more) in enumerate(parts):
        dy, dz = turn @ [y, 0.004 + (FIN_H / 2 if i < 3 else FIN_H + FUNNEL / 2 * np.cos(FLARE)) - FIN_GRIP]
        g.append(_box(name, dims, (0, -TRAY_LONG + dy, TRAY_T + FIN_GRIP + dz), dark, more))
    return f'<body name="tray" pos="0 0 6"><freejoint name="tray_free"/>{"".join(g)}</body>'


def scene_xml(home: Home, kind: str | None, style: str = "flat", held: str = "spine", shelf: bool = False, tray=None) -> str:
    b = []
    d_out = IN_D + 2 * T
    x_out = IN_W / 2 + 2 * T + 0.004
    back = Y_IN + IN_D + 2 * T + 0.01
    top = FLOORS[0] + WALL_H + 0.03
    for sx in (-1, 1):
        b.append(_box(f"side{sx}", (T, back - 0.022, top - 0.05), (sx * (x_out + T / 2), (back + 0.022) / 2, (top + 0.05) / 2), WOOD))
    b.append(_box("back", (2 * x_out, T, top - 0.05), (0, back + T / 2, (top + 0.05) / 2), WOOD))
    b.append(_box("top", (2 * x_out + 2 * T, back, T), (0, back / 2, top + T / 2), WOOD))
    for i, z in enumerate(FLOORS):
        g = [_box(f"d{i}_floor", (IN_W + 2 * T, d_out, T), (0, 0, -T / 2), WOOD, 'mass="1.5" friction="0.4 0.01 0.001"')]
        for sx in (-1, 1):
            g.append(_box(f"d{i}_wall{sx}", (T, d_out, WALL_H), (sx * (IN_W + T) / 2, 0, WALL_H / 2), WOOD, 'mass="0.3"'))
        g.append(_box(f"d{i}_back", (IN_W, T, WALL_H), (0, (IN_D + T) / 2, WALL_H / 2), WOOD, 'mass="0.3"'))
        yf = -(IN_D + T) / 2
        g.append(_box(f"d{i}_front", (2 * x_out, T, WALL_H + 0.045), (0, yf - 0.004, WALL_H / 2 - 0.008), FRONT, 'mass="0.8"'))
        for h, hx in (("r", HANDLE_X), ("l", -HANDLE_X)):
            yh = yf - 0.004 - T / 2
            g.append(_box(f"d{i}_handle_{h}", (0.10, 0.010, 0.012), (hx, yh - HANDLE_OUT, 0.09), (0.25, 0.25, 0.27, 1), 'mass="0.05" friction="1 0.01 0.001"'))
            for e in (-0.045, 0.045):
                g.append(_box(None, (0.008, HANDLE_OUT, 0.008), (hx + e, yh - HANDLE_OUT / 2, 0.09), (0.25, 0.25, 0.27, 1), 'mass="0.01"'))
        if getattr(home, "divided", False) and (ends := sorted(x.x for x in home.regions if x.drawer == i)):
            g += [_box(f"d{i}_divider{n}", (0.004, IN_D, DIVIDER_H), ((a[1] + c[0]) / 2, 0, DIVIDER_H / 2), WOOD, 'mass="0.05"') for n, (a, c) in enumerate(zip(ends, ends[1:]))]
        b.append(f'<body name="drawer{i}" pos="0 {Y_IN + IN_D / 2:.4f} {z}"><joint name="drawer{i}" type="slide" axis="0 -1 0" '
                 f'range="0 {OPEN}" limited="true" damping="6" frictionloss="4"/>{"".join(g)}</body>')
    b.append(_box("table", (TABLE_W, TABLE_D, 0.03), (TABLE_X, TABLE_Y + TABLE_D / 2, TABLE_Z - 0.015), (0.70, 0.60, 0.48, 1), SOFT))
    for sx in (-1, 1):
        b.append(_box(None, (0.03, TABLE_D - 0.1, TABLE_Z - 0.03), (TABLE_X + sx * (TABLE_W / 2 - 0.02), TABLE_Y + TABLE_D / 2, (TABLE_Z - 0.03) / 2), (0.6, 0.5, 0.4, 1)))
    if shelf:
        b.append(shelf_xml())
    if tray:
        b.append(tray_xml(turned_size(TYPES[kind][0], tray[0]), tray[1]))
    b += [block_xml(it, TYPES[it.type][2]) for it in home.items]
    if kind:
        b.append(carried_xml(kind, style, held))
    return f'''<mujoco><option integrator="implicitfast" timestep="0.002" cone="elliptic" impratio="10" noslip_iterations="10"/>
<visual><global offwidth="1280" offheight="960"/><headlight ambient="0.35 0.35 0.35" diffuse="0.45 0.45 0.45" specular="0 0 0"/></visual>
<worldbody><light pos="-0.5 -2 2.6" dir="0.2 0.7 -0.7" diffuse="0.45 0.45 0.45" specular="0 0 0"/>
<geom name="floor" type="plane" size="4 4 0.1" rgba="0.78 0.76 0.73 1"/>
<geom name="wall" type="box" size="2.5 0.01 1.3" pos="0 0.62 1.3" rgba="0.88 0.88 0.85 1"/>
<camera name="view" pos="-1.75 -2.0 1.95" xyaxes="0.80 -0.60 0 0.30 0.40 0.866"/>
<camera name="drawer_view" pos="0 -0.95 1.75" xyaxes="1 0 0 0 0.80 0.60"/>
{"".join(b)}</worldbody>{'<contact><exclude body1="world" body2="shelf"/></contact>' if shelf else ''}</mujoco>'''


class World:
    """The scene with the robot in it. `kind` is the garment staged on the table (or None)."""

    def __init__(self, seed=0, robot: str | None = "tall", kind: str | None = None, home: Home | None = None,
                 held: str = "spine", gripper: str | None = None, lies: tuple | None = None, shelf: bool = False, tray: str | None = None):
        """`lies` (x, y, yaw): the garment lies on the table as folding left it, its near edge y inside the
        table's front edge, instead of sticking out over that edge ready to be gripped. `shelf`: the table has a pull-out shelf, out at first; y < 0 is then on it."""
        self.lies, self.shelf, self.tray = lies, shelf, tray  # tray: the way the garment has to face in the drawer; it lies on the tray like that
        self.home = home or random_home(seed)
        self.kind, self.robot, self.held = kind, robot, held
        self.gripper = gripper or (variants.ROBOTS[robot].gripper if robot else None)
        self.truth = next((r for r in self.home.regions if r.type == kind), None)
        self.style = self.truth.style if self.truth else "flat"
        self.fin_lean = FIN_LEAN[bool(robot) and robot.startswith("pitch")]
        xml = scene_xml(self.home, kind, self.style, held, shelf, (tray, self.fin_lean) if tray else None)
        spec = variants.attach(xml, robot, gripper=self.gripper) if robot else mujoco.MjSpec.from_string(xml)
        if tray:
            for name, im in [("tray_card", card_picture())] + [(f"tray_rim{i}", small_card(TAGS + i, RIM_TAG, RIM_CARD)) for i in (0, 1)] + [
                    (f"tray_face{i}", small_card(TAGS + 2 + i, FACE_TAG, FACE_CARD)) for i in (0, 1)]:
                t = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=im.shape[1], height=im.shape[0], nchannel=3)
                t.data = im.tobytes()
                mat = spec.add_material(name=name, specular=0, shininess=0)
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
                spec.geom(name).material = name
        spec.memory = 64 * 2 ** 20  # bytes: a full dresser has some 500 contacts, more than MuJoCo sets aside by itself
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.reset()

    def reset(self, base=(-0.2, -1.3, np.pi / 2)):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        if self.robot:
            variants.set_home(m, d, self.robot, base=base)
        for it in self.home.items:
            p, R = self.drawer_pose(self.home.regions[it.region].drawer)
            self._put(f"{it.name}_free", p + it.pos, it.yaw)
        if self.kind:
            w, l, t = TYPES[self.kind][0 if self.style == "flat" else 1]
            y = TABLE_Y - min(OVERHANG, 0.4 * l) + l / SEGMENTS / 2
            if self.tray:
                self._stage_on_tray(w, l, t)
                mujoco.mj_forward(m, d)
                return
            x, yaw = TABLE_X, 0.0
            if self.lies:
                x, yaw = x + self.lies[0], self.lies[2]
                mid = np.array([x, TABLE_Y + self.lies[1] + l / 2])  # turned about the middle of the garment
                x, y = mid + (l / 2 - l / SEGMENTS / 2) * np.array([np.sin(yaw), -np.cos(yaw)])
            self._put("garment_free", [x, y, TABLE_Z + t / 2 + 0.002], yaw)
        mujoco.mj_forward(m, d)

    def _stage_on_tray(self, w, l, t):
        """The tray on the table with its fin over the front edge's near side, the fold on it (lies: how far off its place)."""
        ox, oy, turn = self.lies or (0.0, 0.0, 0.0)
        depth = turned_size((w, l, t), self.tray)[1]
        end = np.array([TABLE_X, TABLE_Y + TRAY_LONG - FIN_OUT])
        self._put("tray_free", [*end, TABLE_Z + 0.001], 0.0)
        yaw = FACING[self.tray] + turn
        mid = end + [ox, TRAY_BEYOND - depth / 2 + oy]
        x, y = mid + (l / 2 - l / SEGMENTS / 2) * np.array([np.sin(yaw), -np.cos(yaw)])
        self._put("garment_free", [x, y, TABLE_Z + TRAY_T + t / 2 + 0.003], yaw)

    def _put(self, joint, pos, yaw):
        a = self.m.joint(joint).qposadr[0]
        self.d.qpos[a: a + 7] = [*pos, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def drawer_pose(self, i):
        """Where the drawer's frame is now (position, 3x3 axes)."""
        q = self.d.qpos[self.m.joint(f"drawer{i}").qposadr[0]]
        return np.array([0, Y_IN + IN_D / 2 - q, FLOORS[i]]), np.eye(3)

    def open_now(self, i, amount=OPEN):
        """Slide a drawer to `amount` with what's in it, without the robot (for looking)."""
        m, d = self.m, self.d
        a = m.joint(f"drawer{i}").qposadr[0]
        dy = d.qpos[a] - amount
        d.qpos[a] = amount
        for it in self.home.items:
            if self.home.regions[it.region].drawer == i:
                d.qpos[m.joint(f"{it.name}_free").qposadr[0] + 1] += dy
        mujoco.mj_forward(m, d)
