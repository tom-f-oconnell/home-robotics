"""What slower speed limits near the cat cost in chore time, from recorded runs.

    python sim/safety/pace.py run1.npz ...      # files that a Recorder wrote

Every stretch of a recorded run is made longer by as much as its fastest limited part is over its limit:

watched  the cat is in view and far enough away: no limit but the run's own
unseen   nobody knows where the cat is: hands below LOW at most TOUCH, base at most BASE

and prints how far away the cat has to be for "watched", for each rate of looks.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / p) for p in ("robot/aharobot", ".")]
warnings.filterwarnings("ignore")

CAT, BODY = 3.0, 0.33  # m/s a cat may set off with; m from its middle to its nose and what the hand measures in front
LATE = 0.20  # s from the picture to the motors, besides the time between looks
ARM_BRAKE, BASE_BRAKE = 3.0, 1.5  # m/s2
TOUCH = 0.25  # m/s: a hand or forearm pushes a cat with 20 N at most (swing.py), an arm coming down with 8 N (pinch.py, with the strip)
BASE = 0.20  # m/s: docs/safety.md, with the sprung skirt
OUT = 0.10  # m/s for the base while a hand is low and out in front of the skirt
START = 0.30  # m after every stop that the base creeps at OUT, for a cat in a blind spot beside or behind it
LOW = 0.75  # m: a hand below this can meet a cat on the floor


def far_enough(v, looks, brake):
    """How far (m) the cat has to be for something that moves at v (m/s) to have stopped before it can arrive."""
    return BODY + CAT * (LATE + 1 / looks + v / brake)


class Recorder:
    """on_step hook for any chore of any robot here: where the hands and the base are, 10 times a second. save(path) at the end."""

    def __init__(self, hz=10.0):
        self.hz, self.rows = hz, []

    def __call__(self, m, d):
        if d.time >= len(self.rows) / self.hz:
            base = [d.qpos[m.joint(j).qposadr[0]] for j in ("base_x", "base_y", "base_yaw")]
            self.rows.append(np.r_[d.site("r_tcp").xpos, d.site("l_tcp").xpos, base])

    def save(self, path):
        np.savez_compressed(path, rows=np.array(self.rows), hz=self.hz)


def load(path):
    """Speeds of the hands and the base's edge, heights of the hands, whether a low hand is out beyond the skirt."""
    f = np.load(path)
    r, hz = f["rows"], float(f["hz"])
    hands, base = r[:, :6].reshape(-1, 2, 3), r[:, 6:]
    v = np.linalg.norm(np.diff(hands, axis=0), axis=2) * hz
    db = np.diff(base, axis=0) * hz
    edge = np.hypot(db[:, 0], db[:, 1]) + 0.45 * np.abs(db[:, 2])
    c, s = np.cos(base[1:, 2]), np.sin(base[1:, 2])
    rel = hands[1:, :, :2] - base[1:, None, :2]
    x, y = c[:, None] * rel[..., 0] + s[:, None] * rel[..., 1], -s[:, None] * rel[..., 0] + c[:, None] * rel[..., 1]
    z = hands[1:, :, 2]
    out = ((z < LOW) & ((x > 0.10) | (np.abs(y) > 0.30))).any(1)
    return v, z, out, edge, hz


def stretch(hand_v, hand_z, out, base_v, unseen=True):
    """How many times as long a stretch takes."""
    k = np.ones(len(base_v))
    if unseen:
        for v, z in zip(hand_v.T, hand_z.T):
            k = np.maximum(k, np.where(z < LOW, v / TOUCH, 1.0))
        k = np.maximum(k, base_v / np.where(out, OUT, BASE))
    return k


def starts(edge, hz, rest=1.0):
    """How often the base sets off after standing for `rest` seconds."""
    still, n = rest * hz, 0
    for v in edge:
        if v > 0.02:
            n += still >= rest * hz
            still = 0
        else:
            still += 1
    return n


if __name__ == "__main__":
    for looks in (2, 5, 10):
        print(f"{looks:2} looks/s: cat at least {far_enough(0.5, looks, ARM_BRAKE):.1f} m from a hand at 0.5 m/s, "
              f"{far_enough(0.2, looks, BASE_BRAKE):.1f} m from the base at 0.2 m/s, {far_enough(0.5, looks, BASE_BRAKE):.1f} m at 0.5 m/s")
    for path in sys.argv[1:]:
        v, z, out, edge, hz = load(path)
        k = stretch(v, z, out, edge)
        extra = starts(edge, hz) * START * (1 / OUT - 1 / BASE) / 60
        moving = (v.max(1) > 0.02) | (edge > 0.02)
        print(f"{Path(path).stem}: {len(k) / hz / 60:.1f} min, cat never seen: {k.sum() / hz / 60 + extra:.1f} min ({100 * (k.mean() - 1 + extra * 60 * hz / len(k)):.0f}% more, of it {extra:.1f} min for setting off gently); "
              f"a hand below {LOW} m {100 * ((z < LOW).any(1) & moving).mean():.0f}% of the time, over {TOUCH} m/s {100 * ((z < LOW) & (v > TOUCH)).any(1).mean():.0f}%; "
              f"base over {BASE} m/s {100 * (edge > BASE).mean():.0f}%, with a hand out {100 * (out & (edge > OUT)).mean():.0f}%")
