"""Small MJCF helpers for household things."""

from __future__ import annotations

import numpy as np


def v(*p) -> str:
    return " ".join(f"{float(x):.5g}" for x in (p[0] if len(p) == 1 and np.ndim(p[0]) else p))


def cup_geoms(name: str, r_out: float, height: float, wall: float = 0.003, floor: float = 0.004, n: int = 16, mass: float = 0.1,
              rgba="0.8 0.8 0.8 1", friction="1 0.01 0.001", extra: str = "") -> str:
    """A round open container standing on the body's origin: a floor disc and n flat wall
    pieces, so that loose things stay in it and flat fingers can hold it. Two of the flats
    face +x and -x. Its inside is a prism with inscribed radius r_out - wall."""
    mid, half_w = r_out - wall / 2, r_out * np.tan(np.pi / n)
    out = [f'<geom name="{name}_floor" type="cylinder" size="{r_out:.5g} {floor / 2:.5g}" pos="0 0 {floor / 2:.5g}" mass="{mass * 0.3:.5g}" '
           f'rgba="{rgba}" friction="{friction}" {extra}/>']
    for k in range(n):
        a = 2 * np.pi * k / n
        out.append(f'<geom name="{name}_wall{k}" type="box" size="{wall / 2:.5g} {half_w:.5g} {height / 2:.5g}" '
                   f'pos="{v(mid * np.cos(a), mid * np.sin(a), height / 2)}" euler="0 0 {np.degrees(a):.5g}" mass="{mass * 0.7 / n:.5g}" '
                   f'rgba="{rgba}" friction="{friction}" {extra}/>')
    return "\n".join(out)
