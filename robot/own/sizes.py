"""The shared sizes of our own robot (sizes.toml), ready to use.

    python robot/own/sizes.py      # what they add up to, and whether they fit together

    import sizes
    sizes.arm.upper                # a number in mm, as in the file
    sizes.shoulder("l")            # places that follow from several of them
"""

import tomllib
from pathlib import Path
from types import SimpleNamespace

FILE = Path(__file__).with_name("sizes.toml")
RAW = tomllib.loads(FILE.read_text())
OWNERS = ("base", "arms", "hands", "model")
globals().update({part: SimpleNamespace(**{k: e["v"] for k, e in row.items()}) for part, row in RAW.items()})


def side(s):
    return {"l": 1, "r": -1}[s]


def post(s):
    """How far the arm stands above its carriage."""
    return arm.post_height if s == "l" else 0.0  # noqa: F821


def arm_face(s):
    """y of the plate that the arm is screwed to."""
    return side(s) * (base.carriage_face_y + arm.sensor_out + (arm.post_thick if s == "l" else 0.0))  # noqa: F821


def shoulder(s, lift=0.0):
    """(x, y, z) of the shoulder's axis, in the middle of the upper arm's height."""
    return base.mast_x, arm_face(s) + side(s) * arm.shoulder_out, base.carriage_z0 + arm.plane_dz + post(s) + lift  # noqa: F821


def on_carriage(s):
    """kg that the lift carries, without its own carriage."""
    m = mass  # noqa: F821
    return m.sensor_mount + m.bracket + m.upper_arm + m.forearm + m.wrist_4 + m.wrist_5 + m.hand + (m.post if s == "l" else 0.0)


def problems():
    out = [f"{p}.{k}: by = {e.get('by')!r}" for p, row in RAW.items() for k, e in row.items() if e.get("by") not in OWNERS or not e.get("why")]
    low = shoulder("r")[2] - arm.wrist_drop - hand.tcp_z  # noqa: F821
    if low > -10:
        out.append(f"the right hand, pointing down, ends {low:.0f} mm above the floor")
    # raised from 2.3 and 3.2 when arms and hands were drawn. What that costs: tipping and the lift's fall without power, robot/cad/arm/README.md
    for s, most in (("r", 2.7), ("l", 3.6)):
        if on_carriage(s) > most:
            out.append(f"{on_carriage(s):.2f} kg on the {s} carriage, more than {most}")
    return out


if __name__ == "__main__":
    for s, name in (("r", "right"), ("l", "left")):
        x, y, z = shoulder(s)
        reach = arm.upper + arm.fore + hand.tcp_z  # noqa: F821
        print(f"{name}: shoulder at x {x:.0f}, y {y:.1f}, z {z:.0f} to {z + base.lift_travel:.0f} mm; reaches {reach:.0f} mm level; {on_carriage(s):.2f} kg on the carriage")  # noqa: F821
    print("\n".join(problems()) or "fits together")
