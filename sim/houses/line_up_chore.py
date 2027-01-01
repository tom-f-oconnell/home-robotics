"""The same as line_up.py, on the box that the litter chore works on (sim/litter_box). Its hood is see-through: depth looks through it.

    python sim/houses/line_up_chore.py [--robots tall_onepost pitch_onepost]

Each robot looks from five places before the box, then from two with the box turned round, so that it sees the back.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (REPO / "sim/houses", REPO / "robot/mapping", REPO / "robot", REPO) if str(p) not in sys.path]
import homebot.scenes  # noqa: E402,F401  (before the scene itself, which it loads too)
from arrive import looks  # noqa: E402
from shape import Shape  # noqa: E402
from sim_base import SimBase  # noqa: E402
from slam import compose, inverse, wrap  # noqa: E402


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--robots", nargs="+", default=["tall_onepost", "pitch_onepost"])
    a = a.parse_args()
    spec = importlib.util.spec_from_file_location("litter_scene", REPO / "sim/litter_box/scene.py")
    scene = sys.modules["litter_scene"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scene)
    for robot in a.robots:
        _, env, _ = scene.setup(0, run_dir=f"/tmp/line_up_{robot}", robot=robot)
        m, d = env.model, env.data
        shape = Shape.of_bodies(m, ["litter_pan", "litter_lid"], front=(0, -1), opening=(0.10, 0.135, 0.30))
        k = m.body("litter_pan").id
        R, p = d.xmat[k].reshape(3, 3), d.xpos[k].copy()
        box = np.array([p[0], p[1], math.atan2(R[1, 0], R[0, 0])])
        b = SimBase(SimpleNamespace(m=m, d=d, robot=robot, things=[]), np.zeros(3), seed=1)
        rng, good = np.random.default_rng(2), []
        for side, back in ((0, 0), (30, 0), (-30, 0), (60, 0), (0, 0), (0, 1), (30, 1)):
            real = box + [0, 0, math.pi * back]
            for j in ("litter_pan", "litter_lid"):
                q = m.joint(j).qposadr[0] + 3
                d.qpos[q: q + 4] = [math.cos(real[2] / 2), 0, 0, math.sin(real[2] / 2)]
            r, w = rng.uniform(0.9, 1.3), box[2] + math.radians(side - 90)
            at = np.array([box[0] + r * math.cos(w), box[1] + r * math.sin(w), w + math.pi])
            b.true, b.odom = at, np.zeros(3)
            b._place(at)
            true = compose(inverse(at), real)
            fit = shape.fit(looks(b, b.odom, true), true[:2] + np.clip(rng.normal(0, 0.07, 2), -0.17, 0.17))
            cm, deg = 100 * math.hypot(*(fit.pose - true)[:2]), abs(math.degrees(wrap(fit.pose[2] - true[2])))
            good.append((fit.sure, cm < 3 and deg < 8))
            print(f"{robot} {side:4d} deg from {'behind' if back else 'the front'}: {cm:.1f} cm {deg:.1f} deg, {'sure' if fit.sure else 'not sure'}", flush=True)
        print(f"{robot}: sure {sum(s for s, _ in good)} of {len(good)}; of those {sum(s and g for s, g in good)} within 3 cm and 8 degrees")


if __name__ == "__main__":
    main()
