"""The safety parts as plain shapes, for pictures and for fitting other parts round them: cover, switches, strips, light, cameras, boxes.

    from robot.cad.safety import parts
    for p in parts(): ...      # rear_axle=False: for the stock casters; Part(name, on, lo, hi, kind, note)

Metres. `on` is the body of robot/aharobot the part is fixed to. For "base_link", x is forward and y left, from the point between the driven
wheels; lo and hi are two corners. For an arm's link they are corners in the base's directions with the robot in its ready pose and the lift at 0,
so add the lift's height to z. Skirts and roof panels are flat pieces given by their corners instead (lo and hi are then only their extent). "panel": clear plastic sheet or painted hardboard, draw it see-through.
Concept sizes: nothing is drawn for making yet.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aharobot"))
import variants as v  # noqa: E402

T = 0.004  # sheet thickness
GAP, EAVES, RIDGE, ROOF_FRONT = v.COVER_GAP, v.ROOF_EAVES, v.ROOF_RIDGE, v.ROOF_FRONT
GIVE = 0.015  # how far a skirt moves in when something touches it; its switch closes after 3 mm
LIFT_BOTTOM = 0.06  # the right lift stops this much above its lowest point, to clear the lid under it


@dataclass(frozen=True)
class Part:
    name: str
    on: str
    lo: tuple
    hi: tuple
    kind: str  # panel, switch, strip, flap, light, camera, box, mount
    note: str = ""
    corners: tuple = ()  # for a sloped panel


def parts(rear_axle: bool = True) -> list[Part]:
    line = v.COVER_OUTLINE_AXLE if rear_axle else v.COVER_OUTLINE
    (x1, y1), x0 = line[0], line[-1][0]
    out = []

    def box(name, lo, hi, kind, note="", on="base_link"):
        out.append(Part(name, on, tuple(round(v, 4) for v in lo), tuple(round(v, 4) for v in hi), kind, note))

    def flat(name, corners, kind, note=""):
        lo, hi = (tuple(round(f(c[k] for c in corners), 4) for k in range(3)) for f in (min, max))
        out.append(Part(name, "base_link", lo, hi, kind, note, tuple(corners)))

    # the skirt, each piece on sprung mounts so that it can move in by GIVE; side pieces run front to back
    ring = [(f"{n} {k + 1}", (a[0], s * a[1]), (b[0], s * b[1])) for s, n in ((1, "left"), (-1, "right")) for k, (a, b) in enumerate(zip(line[:-1], line[1:]))]
    ring += [("front", (x1, -y1), (x1, y1)), ("back", (x0, -line[-1][1]), (x0, line[-1][1]))]
    for name, a, b in ring:
        flat(f"skirt {name}", (a + (GAP,), b + (GAP,), b + (EAVES,), a + (EAVES,)), "panel", "gives 15 mm")
        flat(f"flap {name}", (a + (0.006,), b + (0.006,), b + (GAP,), a + (GAP,)), "flap", "soft rubber, keeps a tail out")
    # 13 switches with a spring mount each, on the frame's rails (z 0.147 to 0.177) and facing the skirts
    def switch(name, at, axis):
        half = [0.006, 0.006, 0.006]
        half[axis] = 0.011
        box(f"switch {name}", [a - h for a, h in zip(at, half)], [a + h for a, h in zip(at, half)], "switch", "closes after 3 mm")
    for k, y in enumerate((-0.19, 0.0, 0.19)):
        switch(f"front {k + 1}", (x1 - T - 0.014, y, 0.162), 0)
        switch(f"back {k + 1}", (x0 + T + 0.014, y, 0.162), 0)
    for k, (x, y) in enumerate(((-0.05, y1), ((line[0][0] + line[1][0]) / 2 - 0.10, y1), (line[-2][0] + 0.0725, line[-2][1]))):
        switch(f"left {k + 1}", (x, y - T - 0.014, 0.162), 1)
        switch(f"right {k + 1}", (x, -y + T + 0.014, 0.162), 1)
    switch("back top", (x0 + T + 0.014, 0.0, 0.345), 0)  # a cat facing the back touches it with its head at about 23 cm, above the skirt
    # the roof: a gable over the back, 45 to 49 degrees
    eaves = [(ROOF_FRONT, y1)] + [p for p in line if p[0] < ROOF_FRONT]
    for name, s in (("left", 1), ("right", -1)):  # one flat piece per stretch of the outline
        top = [(x, 0.0, RIDGE) for x, _ in eaves]
        for k, (a, b) in enumerate(zip(eaves[:-1], eaves[1:])):
            for half, c in (("a", ((a[0], s * a[1], EAVES), (b[0], s * b[1], EAVES), top[k])), ("b", ((b[0], s * b[1], EAVES), top[k + 1], top[k]))):
                flat(f"roof {name} {k + 1}{half}", c, "panel", "the roof lifts off for the battery")
    flat("gable back", ((x0, -line[-1][1], EAVES), (x0, line[-1][1], EAVES), (x0, 0.0, RIDGE)), "panel", "one piece with the back skirt, moves in with it; air slots up to 8 mm wide, too narrow for a paw")
    flat("gable front", ((ROOF_FRONT, -y1, EAVES), (ROOF_FRONT, y1, EAVES), (ROOF_FRONT, 0.0, RIDGE)), "panel", "cut out round the column and its brace")
    for s, name in ((1, "left"), (-1, "right")):
        a, b = sorted((s * 0.085, s * (y1 - GIVE - T)))
        box(f"lid {name}", (ROOF_FRONT, a, 0.179), (x1 - GIVE - T, b, 0.183), "panel", "flat, over the front wheel")
    # strips under the arms: a plate in soft foam with a switch
    for s, side, z in ((-1, "r", 0.13), (1, "l", 0.58)):
        on = f"link_{side}"
        for name, link, (xa, xb), (ya, yb) in (("carriage", 1, (-0.08, 0.0), (0.065, 0.135)), ("upper arm", 2, (-0.03, 0.03), (0.16, 0.44)), ("forearm", 3, (0.07, 0.21), (0.19, 0.42))):
            a, b = sorted((s * ya, s * yb))
            box(f"strip {side} {name}", (xa, a, z - 0.015), (xb, b, z), "strip", "gives 12 mm", on + str(link))
    # cameras, light, boxes
    box("front camera", (x1, -0.015, 0.155), (x1 + 0.012, 0.015, 0.185), "camera", "base_cam, through the front skirt; 60 degrees up and down")
    box("rear camera", (x0 - 0.012, -0.015, 0.385), (x0, 0.015, 0.415), "camera", "rear_cam, on the back gable, on a wedge that tilts it 35 degrees down; 60 degrees up and down")
    box("light and buzzer", (-0.095, -0.025, 1.70), (-0.045 - 0.02, 0.025, 1.86), "light", "red, amber, green; on the back of the column, seen from every side above the arms")
    box("stop button", (-0.10, -0.03, 1.02), (-0.066, 0.03, 1.08), "box", "on the back of the column, within an adult's reach")
    box("switch controller (ESP32)", (-0.46, -0.16, 0.265), (-0.4, -0.1, 0.287), "box", "")
    box("lift relays, resistors", (-0.525, 0.055, 0.235), (-0.405, 0.125, 0.29), "box", "one pair per lift, next to the lifts' drivers")
    box("current sensor and shunt", (-0.5, 0.13, 0.235), (-0.42, 0.18, 0.262), "box", "in the battery's minus lead; move it with the battery")
    return out


if __name__ == "__main__":
    for p in parts():
        print(f"{p.kind:7} {p.name:28} {p.on:10} {p.lo} {p.hi}  {p.note}")
