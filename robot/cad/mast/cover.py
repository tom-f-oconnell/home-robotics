"""The cover as flat panels, and whether everything inside it has room. Concept sizes: the panels' edges, springs and switch mounts aren't drawn.

    python -m robot.cad.mast.cover     # what is nearest to the cover, and the doors and aisles it needs, 20 s

Skirts move in by 15 mm when something touches them, and a switch closes after 3 mm. The roof is a gable; over the struts
it has a steep hump, so that there is nowhere flat to sit and no gap under a strut.
"""

from __future__ import annotations

import math

import numpy as np

from . import sizes as S


def panels():
    """{name: [corners in mm]} for pictures; both sides."""
    line = S.OUTLINE
    out = {}
    (x1, y1), (xr, yr) = line[0], line[-1]
    for s, n in ((1, "left"), (-1, "right")):
        for k, (a, b) in enumerate(zip(line[:-1], line[1:])):
            out[f"skirt {n} {k + 1}"] = [(a[0], s * a[1], S.SKIRT_Z0), (b[0], s * b[1], S.SKIRT_Z0), (b[0], s * b[1], S.EAVES), (a[0], s * a[1], S.EAVES)]
        pts = [(S.ROOF_FRONT, y1), line[1], line[2]]
        for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
            out[f"roof {n} {k + 1}"] = [(a[0], s * a[1], S.EAVES), (b[0], s * b[1], S.EAVES), (b[0], 0, S.RIDGE), (a[0], 0, S.RIDGE)]
        out[f"lid {n}"] = [(x1, s * 75, S.LID_Z), (x1, s * y1, S.LID_Z), (S.ROOF_FRONT, s * y1, S.LID_Z), (S.ROOF_FRONT, s * 75, S.LID_Z)]
    out["skirt front"] = [(x1, -y1, S.SKIRT_Z0), (x1, y1, S.SKIRT_Z0), (x1, y1, S.EAVES), (x1, -y1, S.EAVES)]
    out["skirt back"] = [(xr, -yr, S.SKIRT_Z0), (xr, yr, S.SKIRT_Z0), (xr, yr, S.EAVES), (xr, -yr, S.EAVES)]
    out["gable back"] = [(xr, -yr, S.EAVES), (xr, yr, S.EAVES), (xr, 0, S.RIDGE)]
    a, b = np.array(S.STRUT_TOP), np.array(S.STRUT_FOOT)
    up = np.array([0, 16.0, 16.0])
    hit = a + (b - a) * 0.62  # a little after the strut has gone through the roof
    flip = np.array([1, -1, 1])
    out["hump top"] = [tuple(a + up), tuple(hit + up), tuple((hit + up) * flip), tuple((a + up) * flip)]
    for s, n in ((flip * flip, "left"), (flip, "right")):
        low = a + up
        out[f"hump {n}"] = [tuple((a + up) * s), tuple((hit + up) * s), (low[0], s[1] * low[1], roof_z(low[0], low[1]))]
    return out


def half_width(x):
    """Inside of the skirt at x."""
    line = S.OUTLINE
    if x >= line[1][0]:
        return line[0][1]
    (xa, ya), (xb, yb) = line[1:]
    return ya + (yb - ya) * (xa - x) / (xa - xb)


def roof_z(x, y):
    w = half_width(x)
    return S.EAVES + (S.RIDGE - S.EAVES) * max(0.0, 1 - abs(y) / w)


def room():
    """[(mm of room, name, "skirt" or "roof")], nearest first; a skirt pushed in all the way. Only what stands still or swings under the cover."""
    from ..rear_axle import build as axle
    from . import build

    vertices = lambda s: [tuple(v) for v in s.vertices()]  # noqa: E731
    things = [(i.name, i.shape) for i in build.parts(plates_on=4) if i.group not in ("carriage", "head") and i.name not in build.THROUGH_ROOF]
    out = []
    for name, shape in things:
        out.append(_near(name, vertices(shape)))
    a = axle.parts()["axle"]
    for deg in (-axle.SWING, axle.SWING):
        for i in axle.tilted([p for p in a if p.kind != "caster"], deg):
            out.append(_near(i.name, vertices(i.shape)))
    r = math.hypot(axle.CASTER_TRAIL + axle.CASTER_R, axle.CASTER_W / 2)  # a caster may point anywhere
    ring = [(axle.AXIS_X + r * math.cos(t), axle.CASTER_Y + r * math.sin(t), axle.CASTER_R) for t in np.linspace(0, 2 * math.pi, 73)]
    out.append(_near("casters, any way round", ring))
    return sorted(out)


def _near(name, pts):
    best = (1e9, name, "")
    xr = S.OUTLINE[-1][0]
    (xa, ya), (xb, yb) = S.OUTLINE[1:]
    n = np.array([-(ya - yb), xa - xb]) / math.hypot(ya - yb, xa - xb)  # outwards from the slanted corner
    for x, y, z in pts:
        y = abs(y)
        d = min(S.OUTLINE[0][0] - x, S.OUTLINE[0][1] - y, x - xr, -(np.array([x - xa, y - ya]) @ n)) - S.SKIRT_T - S.GIVE
        best = min(best, (round(float(d), 1), name, "skirt"))
        if x < S.ROOF_FRONT:
            best = min(best, (round(float(roof_z(x, y) - z), 1), name, "roof"))
    return best


def turning():
    """(width, length, circle it turns in) with the cover, mm."""
    far = max(math.hypot(x, y) for x, y in S.OUTLINE)
    return 2 * S.OUTLINE[0][1], S.OUTLINE[0][0] - S.OUTLINE[-1][0], 2 * far


def main():
    for d, name, what in room()[:8]:
        print(f"{d:6.1f} mm from the {what}: {name}")
    w, length, circle = turning()
    print(f"{w:.0f} x {length:.0f} mm, turns in a circle of {circle:.0f} mm; door with 2 cm of air each side: {w + 40:.0f} mm")


if __name__ == "__main__":
    main()
