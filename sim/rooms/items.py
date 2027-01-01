"""Loose household things that end up on a floor, for any scene (no task in here).

    from items import ITEMS, entry
    xml = "".join(ITEMS[k].body(x, y, yaw) for ...)     # MuJoCo bodies, free to move
    tools = [entry(k) for k in ...]                     # house tool list entries

Sizes and weights are ordinary ones, not measured. What is simplified:
* cloth (socks, a T-shirt) is a lump of soft-jointed blobs, not cloth: it bends and has the
  right size and weight, but doesn't unfold, drape or snag;
* the charger's cable is a chain of 3 cm links;
* a shoe is a sole, a toe cap and three heel walls.

`home` in an entry says where the thing belongs: {"in": container id}, {"on": surface id}, or
None for things that have no organised place and go back where they were found.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

SOFT = 'solref="0.01 1" condim="4" friction="1.0 0.01 0.001"'
HARD = 'condim="4" friction="0.7 0.01 0.001"'


@dataclass
class Item:
    id: str
    name: str
    mass: float  # kg
    size: tuple  # m, as it lies on the floor
    home: dict | None
    inner: Callable  # (name) -> geoms and child bodies of the body
    z: float  # height of the body's origin above what it lies on
    uses: str = ""
    rgb: tuple = (0.5, 0.5, 0.5)  # its main colour, as someone would put it on the household's list
    limp: bool = False  # cloth, a cable: never lies twice the same
    length: float | None = None  # m, of a cable
    hollow: bool = False  # an open box

    def body(self, x, y, yaw=0.0, z=0.0) -> str:
        return (f'<body name="{self.id}" pos="{x:.4f} {y:.4f} {z + self.z + 0.002:.4f}" '
                f'quat="{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"><freejoint name="{self.id}_free"/>'
                f'{self.inner(self.id)}</body>')


def _blobs(layout, rgba, mass, size, damping=0.004, stiffness=0.01):
    """A lump of cloth: a middle blob with others hung on it by soft ball joints."""
    def inner(n):
        m = mass / (len(layout) + 1)
        shape = f'type="ellipsoid" size="{size[0]} {size[1]} {size[2]}" rgba="{rgba}" mass="{m:.4f}" {SOFT}'
        out = f'<geom name="{n}_0" {shape}/>'
        for i, (dx, dy) in enumerate(layout, 1):
            a = math.atan2(dy, dx)
            out += (f'<body name="{n}_b{i}" pos="{dx / 2} {dy / 2} 0"><joint name="{n}_j{i}" type="ball" damping="{damping}" stiffness="{stiffness}"/>'
                    f'<geom name="{n}_{i}" {shape} pos="{dx / 2} {dy / 2} 0" quat="{math.cos(a / 2):.5f} 0 0 {math.sin(a / 2):.5f}"/></body>')
        return out
    return inner


def _sock(rgba):
    def inner(n):  # four links in a gentle curve
        # flat sides: cloth bunches up against the fingers, where a rounded lump would roll out of them
        g = f'type="box" size="0.022 0.028 0.012" rgba="{rgba}" mass="0.007" {SOFT}'
        out, end = f'<geom name="{n}_0" {g}/>', ""
        for i in range(1, 4):
            a = 0.30
            out += (f'<body name="{n}_b{i}" pos="0.045 0 0" quat="{math.cos(a / 2):.5f} 0 0 {math.sin(a / 2):.5f}">'
                    f'<joint name="{n}_j{i}" type="ball" damping="0.002" stiffness="0.004"/><geom name="{n}_{i}" {g}/>')
            end += "</body>"
        return out + end
    return inner


def _shoe(rgba):
    def inner(n):
        w = f'type="box" rgba="{rgba}" {HARD}'
        return (f'<geom name="{n}_sole" type="box" size="0.14 0.045 0.0125" pos="0 0 0.0125" rgba="0.95 0.95 0.93 1" mass="0.16" {HARD}/>'
                f'<geom name="{n}_toe" type="ellipsoid" size="0.075 0.043 0.045" pos="0.062 0 0.035" rgba="{rgba}" mass="0.08" {HARD}/>'
                f'<geom name="{n}_side_a" {w} size="0.055 0.004 0.028" pos="-0.075 0.036 0.052" mass="0.03"/>'
                f'<geom name="{n}_side_b" {w} size="0.055 0.004 0.028" pos="-0.075 -0.036 0.052" mass="0.03"/>'
                f'<geom name="{n}_heel" {w} size="0.004 0.032 0.034" pos="-0.130 0 0.058" mass="0.02"/>')
    return inner


def _charger(n):
    link = f'type="capsule" fromto="0 0 0 0.03 0 0" size="0.003" rgba="0.92 0.92 0.92 1" mass="0.0012" {HARD}'
    out = f'<geom name="{n}_brick" type="box" size="0.03 0.03 0.015" rgba="0.95 0.95 0.95 1" mass="0.10" {HARD}/>'
    end = ""
    for i in range(20):  # 60 cm, loosely coiled
        a = 0.0 if i < 2 else 0.42
        x = 0.031 if i == 0 else 0.03
        out += (f'<body name="{n}_c{i}" pos="{x} 0 {-0.010 if i == 0 else 0}" quat="{math.cos(a / 2):.5f} 0 0 {math.sin(a / 2):.5f}">'
                f'<joint name="{n}_j{i}" type="ball" damping="0.0004" stiffness="0.0006"/><geom name="{n}_{i}" {link}/>')
        end += "</body>"
    return out + end


def _cat_box(n):
    c = f'type="box" rgba="0.72 0.53 0.33 1" {HARD}'
    x, y, h, t = 0.15, 0.11, 0.055, 0.002
    return (f'<geom name="{n}_floor" {c} size="{x} {y} {t}" pos="0 0 {t}" mass="0.05"/>'
            f'<geom name="{n}_a" {c} size="{x} {t} {h}" pos="0 {y - t} {h}" mass="0.02"/><geom name="{n}_b" {c} size="{x} {t} {h}" pos="0 {t - y} {h}" mass="0.02"/>'
            f'<geom name="{n}_c" {c} size="{t} {y} {h}" pos="{x - t} 0 {h}" mass="0.015"/><geom name="{n}_d" {c} size="{t} {y} {h}" pos="{t - x} 0 {h}" mass="0.015"/>')


def _one(geom):
    return lambda n: f'<geom name="{n}_0" {geom}/>'


def _mouse(n):
    return (f'<geom name="{n}_0" type="ellipsoid" size="0.040 0.021 0.018" rgba="0.55 0.55 0.6 1" mass="0.015" {SOFT}/>'
            f'<geom name="{n}_nose" type="sphere" size="0.007" pos="0.040 0 0" rgba="0.9 0.5 0.5 1" mass="0.001" {SOFT}/>')


_LAUNDRY, _SHOES, _TOYS, _TABLE = {"in": "laundry_hamper"}, {"on": "shoe_mat"}, {"in": "toy_basket"}, {"on": "coffee_table"}
ITEMS = {i.id: i for i in (
    Item("sock_a", "sock", 0.028, (0.20, 0.09, 0.026), _LAUNDRY, _sock("0.15 0.2 0.45 1"), 0.013, rgb=(0.15, 0.2, 0.45), limp=True),
    Item("sock_b", "sock", 0.028, (0.20, 0.09, 0.026), _LAUNDRY, _sock("0.75 0.2 0.2 1"), 0.013, rgb=(0.75, 0.2, 0.2), limp=True),
    Item("tshirt", "crumpled T-shirt", 0.16, (0.26, 0.24, 0.05), _LAUNDRY,
         _blobs([(0.09, 0), (0.028, 0.086), (-0.073, 0.053), (-0.073, -0.053), (0.028, -0.086)], "0.2 0.55 0.45 1", 0.16, (0.055, 0.045, 0.024)), 0.024, rgb=(0.2, 0.55, 0.45), limp=True),
    Item("sneaker_l", "left sneaker", 0.32, (0.28, 0.09, 0.092), _SHOES, _shoe("0.25 0.3 0.4 1"), 0.0, rgb=(0.25, 0.3, 0.4)),
    Item("sneaker_r", "right sneaker", 0.32, (0.28, 0.09, 0.092), _SHOES, _shoe("0.25 0.3 0.4 1"), 0.0, rgb=(0.25, 0.3, 0.4)),
    Item("ball", "rubber ball", 0.06, (0.065, 0.065, 0.065), _TOYS,
         _one('type="sphere" size="0.0325" rgba="0.95 0.5 0.1 1" mass="0.06" condim="6" friction="1.0 0.01 0.002"'), 0.0325, rgb=(0.95, 0.5, 0.1)),
    Item("toy_brick", "wooden toy brick", 0.12, (0.10, 0.05, 0.04), _TOYS,
         _one(f'type="box" size="0.05 0.025 0.02" rgba="0.85 0.75 0.2 1" mass="0.12" {HARD}'), 0.02, rgb=(0.85, 0.75, 0.2)),
    Item("paperback", "paperback book", 0.20, (0.175, 0.106, 0.025), _TABLE,
         _one(f'type="box" size="0.0875 0.053 0.0125" rgba="0.6 0.15 0.3 1" mass="0.20" {HARD}'), 0.0125, rgb=(0.6, 0.15, 0.3)),
    Item("remote", "TV remote", 0.10, (0.17, 0.045, 0.020), _TABLE,
         _one(f'type="box" size="0.085 0.0225 0.010" rgba="0.1 0.1 0.1 1" mass="0.10" {HARD}'), 0.010, rgb=(0.1, 0.1, 0.1)),
    Item("cat_mouse", "cat's toy mouse", 0.016, (0.085, 0.042, 0.036), None, _mouse, 0.018, "cat toy", rgb=(0.55, 0.55, 0.6)),
    Item("cat_box", "cardboard box the cat sits in", 0.12, (0.30, 0.22, 0.11), None, _cat_box, 0.0, "cat's box", rgb=(0.72, 0.53, 0.33), hollow=True),
    Item("charger", "phone charger with its cable", 0.124, (0.25, 0.20, 0.03), None, _charger, 0.015, "charging", rgb=(0.95, 0.95, 0.95), limp=True, length=0.6),
    Item("bottle", "full water bottle, lying down", 0.55, (0.20, 0.066, 0.066), None,
         _one(f'type="cylinder" size="0.033 0.10" quat="0.7071 0 0.7071 0" rgba="0.3 0.6 0.85 0.8" mass="0.55" condim="6" friction="0.8 0.01 0.002"'), 0.033, rgb=(0.3, 0.6, 0.85)),
)}


def entry(item_id: str) -> dict:
    """The house tool list entry of an item (see homebot/data/house_tools.yaml)."""
    it = ITEMS[item_id]
    return {"id": it.id, "name": it.name, "kind": "loose", "size_m": list(it.size), "mass_kg": it.mass, "home": it.home,
            "looks": {"rgb": [round(255 * v) for v in it.rgb], "limp": it.limp, "length": it.length, "hollow": it.hollow},
            "location": {"frame": "world", "known": False}, "uses": [it.uses or it.name], "sim_body": it.id}


# ------------------------------------------------------------------ where things belong
def container_xml(name, x, y, yaw, half=(0.2, 0.16), height=0.45, rgba="0.85 0.8 0.7 1", t=0.006, z=0.0) -> str:
    """An open box standing at (x, y): hamper, toy basket, tub. Static."""
    hx, hy = half
    g = f'type="box" rgba="{rgba}" friction="0.6 0.005 0.0001"'
    return (f'<body name="{name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}">'
            f'<geom name="{name}_floor" {g} size="{hx} {hy} {t}" pos="0 0 {t}"/>'
            f'<geom name="{name}_a" {g} size="{hx} {t} {height / 2}" pos="0 {hy - t} {height / 2}"/>'
            f'<geom name="{name}_b" {g} size="{hx} {t} {height / 2}" pos="0 {t - hy} {height / 2}"/>'
            f'<geom name="{name}_c" {g} size="{t} {hy} {height / 2}" pos="{hx - t} 0 {height / 2}"/>'
            f'<geom name="{name}_d" {g} size="{t} {hy} {height / 2}" pos="{t - hx} 0 {height / 2}"/></body>')


def container_entry(name, label, x, y, yaw, half, height, t=0.006, z=0.0) -> dict:
    return {"id": name, "name": label, "kind": "container", "sim_body": name, "uses": [label],
            "location": {"frame": "world", "pos": [x, y, z], "yaw_deg": math.degrees(yaw), "known": True},
            "opening": {"center": [0.0, 0.0, height], "half_size": [half[0] - 2 * t, half[1] - 2 * t]}}


def surface_entry(name, label, center, half, yaw) -> dict:
    """A flat top (from room.surfaces(), or a mat) as a house tool entry. `top` is in the world frame."""
    return {"id": name, "name": label, "kind": "surface", "sim_body": name, "uses": [label],
            "location": {"frame": "world", "pos": [float(v) for v in center], "yaw_deg": math.degrees(yaw), "known": True},
            "top": {"center": [float(v) for v in center], "half_size": [float(v) for v in half], "yaw": float(yaw)}}
