"""Which parts of the robot move at the same time, and how much of a chore each combination takes.

    python robot/aharobot/activity.py OUT.json SCRIPT.py [the script's own arguments]

Runs the script as usual and watches every Controller in it. What counts is what really moves (joint
speeds), not what is asked for. "still" includes waiting for fingers to close and things to settle.
"""

from __future__ import annotations

import json
import runpy
import sys
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# faster than this counts as moving: base m/s and rad/s, lift m/s, arm joints rad/s, fingers m/s
LIMIT = dict(base=(0.02, 0.05), lift=0.01, arm=0.06, grip=0.004)


class Activity:
    """Call it with (m, d) after every step."""

    def __init__(self, m, every=10):
        self.every, self.n, self.seconds = every, 0, Counter()
        v = lambda j: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]  # noqa: E731
        self.base = [v(j) for j in ("base_x", "base_y", "base_yaw")]
        self.lift = [v(f"joint_{s}1") for s in "rl"]
        self.arm = [v(f"joint_{s}{k}") for s in "rl" for k in "23456"]
        self.grip = [v(f"joint_{s}7r") for s in "rl"]

    def __call__(self, m, d):
        self.n += 1
        if self.n % self.every:
            return
        q = np.abs(d.qvel)
        on = [n for n, yes in (("base", np.hypot(*d.qvel[self.base[:2]]) > LIMIT["base"][0] or q[self.base[2]] > LIMIT["base"][1]),
                               ("lift", q[self.lift].max() > LIMIT["lift"]), ("arm", q[self.arm].max() > LIMIT["arm"]),
                               ("grip", q[self.grip].max() > LIMIT["grip"])) if yes]
        self.seconds["+".join(on) or "still"] += self.every * m.opt.timestep

    def summary(self) -> dict:
        total = sum(self.seconds.values())
        together = sum(s for k, s in self.seconds.items() if "+" in k and k.replace("+grip", "").count("+"))
        base_too = sum(s for k, s in self.seconds.items() if "base+" in k and k != "base+grip")
        return dict(total_s=round(total, 1), two_or_more_of_base_lift_arm=round(together / max(total, 1e-9), 3),
                    base_with_lift_or_arm=round(base_too / max(total, 1e-9), 3),
                    seconds={k: round(s, 1) for k, s in self.seconds.most_common()})


def main():
    out, script, sys.argv = Path(sys.argv[1]), sys.argv[2], sys.argv[2:]
    sys.path.insert(0, str(Path(script).resolve().parent))
    from aharobot_utils import Controller

    seen, advance = {}, Controller._advance

    def watched(self, *a, **k):
        advance(self, *a, **k)
        m, d = (self.m, self.d) if self.belief is None else (self.belief.m, self.belief.d)
        if id(d) not in seen:
            seen[id(d)] = (Activity(m), d)
        seen[id(d)][0](m, d)

    Controller._advance = watched
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        out.write_text(json.dumps([a.summary() for a, _ in seen.values()], indent=1))


if __name__ == "__main__":
    main()
