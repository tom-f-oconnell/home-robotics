"""Dishes and cutlery, built from MuJoCo primitives.

Every item is a free body. Hollow items (bowls, mugs, glasses) are rings of thin
boxes on a base disc, so they can nest and stack, which a convex mesh cannot.

Item frames:
  * plates and hollow items: +z is the normal of the eating surface / the opening
    direction. A mug standing normally has +z pointing up.
  * cutlery and knives: +x points from the handle to the head (tines, bowl of the
    spoon, blade tip). +z is the normal of the flat face.

Sizes and masses are typical for ordinary home tableware.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ItemSpec:
    kind: str  # "plate", "hollow", "cutlery"
    mass: float  # kg
    rgba: str
    # plate: radius, thickness. hollow: base radius, top radius, height, wall
    # thickness. cutlery: total length, handle width, head width, head length.
    dims: tuple
    handle: bool = False  # mugs


ITEM_TYPES: dict[str, ItemSpec] = {
    "dinner_plate": ItemSpec("plate", 0.55, "0.95 0.95 0.92 1", (0.135, 0.018)),
    "side_plate": ItemSpec("plate", 0.32, "0.85 0.90 0.97 1", (0.100, 0.016)),
    "bowl": ItemSpec("hollow", 0.32, "0.92 0.85 0.75 1", (0.035, 0.075, 0.065, 0.004)),
    "mug": ItemSpec("hollow", 0.33, "0.75 0.25 0.25 1", (0.040, 0.040, 0.095, 0.004), handle=True),
    "glass": ItemSpec("hollow", 0.22, "0.70 0.85 0.90 0.6", (0.031, 0.036, 0.120, 0.003)),
    "fork": ItemSpec("cutlery", 0.045, "0.75 0.75 0.78 1", (0.190, 0.014, 0.024, 0.060)),
    "table_knife": ItemSpec("cutlery", 0.060, "0.70 0.70 0.74 1", (0.220, 0.014, 0.020, 0.110)),
    "spoon": ItemSpec("cutlery", 0.045, "0.80 0.80 0.82 1", (0.190, 0.014, 0.040, 0.065)),
    "teaspoon": ItemSpec("cutlery", 0.022, "0.82 0.78 0.70 1", (0.140, 0.010, 0.028, 0.045)),
    "chef_knife": ItemSpec("cutlery", 0.200, "0.25 0.25 0.28 1", (0.320, 0.024, 0.045, 0.200)),
}

CUTLERY = ("fork", "table_knife", "spoon", "teaspoon")
CUPBOARD_TYPES = ("dinner_plate", "side_plate", "bowl", "mug", "glass")

# Item types drawn from a mesh instead of primitives: {type: metadata}. Empty by default;
# scanned.use(...) fills it with scans of real dishes.
MESHES: dict[str, dict] = {}


def asset_xml() -> str:
    """Meshes and materials for the types in MESHES, for the scene's <asset>."""
    out = []
    for t, meta in MESHES.items():
        f = meta["folder"]
        out.append(f'<mesh name="dish_{t}" file="{f}/visual.obj"/>')
        if meta["texture"]:
            out.append(f'<texture name="dish_{t}" type="2d" file="{f}/texture.png"/>'
                       f'<material name="dish_{t}" texture="dish_{t}" specular="0.5" shininess="0.5"/>')
        else:
            out.append(f'<material name="dish_{t}" rgba="{ITEM_TYPES[t].rgba}" specular="0.8" shininess="0.9"/>')
        out += [f'<mesh name="dish_{t}_{i}" file="{f}/col_{i}.obj"/>' for i in range(len(meta["share"]))]
    return "".join(out)


def _mesh_geoms(item_type: str) -> list[str]:
    """One drawn mesh and its hidden collision pieces, weighted by their volume."""
    mass = ITEM_TYPES[item_type].mass
    return [f'<geom type="mesh" mesh="dish_{item_type}" material="dish_{item_type}" contype="0" conaffinity="0" '
            'group="2" mass="0"/>'] + [
        f'<geom class="item" type="mesh" mesh="dish_{item_type}_{i}" group="3" mass="{mass * s:.5g}"/>'
        for i, s in enumerate(MESHES[item_type]["share"])]


def _quat_from_mat(R: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


def _fmt(v) -> str:
    return " ".join(f"{x:.5g}" for x in v)


def item_xml(name: str, item_type: str, pos, quat) -> str:
    """MJCF for one item as a free body. Every geom that collides gets class "item"."""
    spec = ITEM_TYPES[item_type]
    if item_type in MESHES:
        return (f'<body name="{name}" pos="{_fmt(pos)}" quat="{_fmt(quat)}"><freejoint name="{name}_free"/>'
                + "".join(_mesh_geoms(item_type)) + "</body>")
    geoms: list[str] = []
    if spec.kind == "plate":
        r, t = spec.dims
        geoms.append(f'<geom type="cylinder" size="{r} {t / 2}"/>')
    elif spec.kind == "hollow":
        geoms += _hollow_geoms(spec)
    else:
        geoms += _cutlery_geoms(item_type, spec)
    n = len(geoms)
    m = spec.mass / n
    geoms = [
        g.replace("<geom ", f'<geom class="item" mass="{m:.5g}" rgba="{spec.rgba}" ', 1)
        for g in geoms
    ]
    body = (
        f'<body name="{name}" pos="{_fmt(pos)}" quat="{_fmt(quat)}">'
        f'<freejoint name="{name}_free"/>' + "".join(geoms) + "</body>"
    )
    return body


def _hollow_geoms(spec: ItemSpec) -> list[str]:
    rb, rt, h, w = spec.dims
    out = [f'<geom type="cylinder" size="{rb} {w}" pos="0 0 {w}"/>']
    n = 14
    slant = np.hypot(rt - rb, h)
    tilt = np.arctan2(rt - rb, h)  # outward lean of the wall
    up = np.array([0.0, 0.0, 1.0])
    # A wall that opens out needs wider pieces higher up. One box over the full height left gaps
    # of 7 mm at a bowl's rim, and a finger's edge got caught in them.
    bands = max(1, round((rt - rb) / 0.013))
    for j in range(bands):
        rlo, rhi = (rb + (rt - rb) * x / bands for x in (j, j + 1))
        rmid = (rlo + rhi) / 2
        half_width = np.pi * rmid / n * 1.08
        if bands > 1:  # wide enough to meet at the top, with the corners no further out than before
            rmid *= (1 + np.cos(np.pi / n)) / 2
            half_width = rhi * np.tan(np.pi / n)
        for k in range(n):
            a = 2 * np.pi * k / n
            radial = np.array([np.cos(a), np.sin(a), 0.0])
            tangent = np.array([-np.sin(a), np.cos(a), 0.0])
            # wall axis leans outward by `tilt`
            axis = np.cos(tilt) * up + np.sin(tilt) * radial
            normal = np.cross(tangent, axis)
            R = np.stack([normal, tangent, axis], axis=1)
            q = _quat_from_mat(R)
            c = rmid * radial + np.array([0, 0, h * (j + 0.5) / bands])
            out.append(
                f'<geom type="box" size="{w / 2:.5g} {half_width:.5g} {slant / 2 / bands:.5g}" '
                f'pos="{_fmt(c)}" quat="{_fmt(q)}"/>'
            )
    if spec.handle:
        out.append(f'<geom type="box" size="0.022 0.006 0.030" pos="{rt + 0.018} 0 {h * 0.5}"/>')
    return out


def _cutlery_geoms(item_type: str, spec: ItemSpec) -> list[str]:
    L, wh, wd, lh = spec.dims
    t = 0.0025 if item_type != "chef_knife" else 0.004
    handle_len = L - lh
    x0 = -L / 2
    out = [
        # handle, from x0 to x0 + handle_len
        f'<geom type="box" size="{handle_len / 2} {wh / 2} {t * 1.6}" pos="{x0 + handle_len / 2} 0 0"/>'
    ]
    hx = x0 + handle_len + lh / 2
    if item_type == "spoon" or item_type == "teaspoon":
        out.append(f'<geom type="ellipsoid" size="{lh / 2} {wd / 2} {t * 2.5}" pos="{hx} 0 0"/>')
    elif item_type == "fork":
        out.append(f'<geom type="box" size="{lh * 0.2} {wd / 2} {t}" pos="{hx - lh * 0.3} 0 0"/>')
        for dy in (-0.75, -0.25, 0.25, 0.75):
            out.append(
                f'<geom type="box" size="{lh * 0.32} {wd * 0.08} {t}" '
                f'pos="{hx + lh * 0.18} {dy * wd / 2} 0"/>'
            )
    else:  # knives: blade
        out.append(f'<geom type="box" size="{lh / 2} {wd / 2} {t}" pos="{hx} {(wd - wh) / 2 * 0} 0"/>')
    return out
