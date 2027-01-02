"""Does a loaded tray make the robot tip, and how hard would a jug pull on the arm?

    python sim/carrying_tray/tipping.py

Static, from the model's masses and the wheels' places, as in design_study/tip_over.py (30 kg of battery and
computer low in the base; see "light" there for a base without it).
"""

import sys
import warnings
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "design_study"))
warnings.filterwarnings("ignore")
import tip_over as t  # noqa: E402
from tip_over import variants  # noqa: E402

JUG = 5.14
TRAY = variants.TRAY_Z
# name, [(kg, place)], jug in the left hand
CASES = [
    ("empty tray", [], False),
    ("full jug in the wing", [(JUG, (-0.062, 0.253, TRAY + 0.12))], False),
    ("10 kg of laundry on the back, jug in the wing", [(10, (-0.35, 0, TRAY + 0.18)), (JUG, (-0.062, 0.253, TRAY + 0.12))], False),
    ("20 kg in the wing", [(20, (-0.062, 0.253, TRAY + 0.15))], False),
    ("full jug held out ahead, tray empty", [], True),
]


def main():
    for ballast in (30.0, 10.0):
        print(f"\n{ballast:g} kg of battery and computer in the base")
        print(f"{'robot':22}{'case':48}{'to tipping: ahead':>18}{'side':>8}{'braking limit':>15}{'cornering limit':>17}")
        for name in ("tall_onepost_tray", "pitch_onepost_tray"):
            m = variants.make_spec(name).compile()
            d = mujoco.MjData(m)
            for case, load, hold in CASES:
                variants.set_home(m, d, name, lift=0.6)
                if hold:
                    t.stretch(m, d, name)
                    mujoco.mj_forward(m, d)
                    load = [(JUG, d.site("l_tcp").xpos - [0, 0, 0.15])]
                mujoco.mj_forward(m, d)
                load = load + [(ballast, (-0.25, 0, 0.25))]
                M = m.body_subtreemass[0]
                c = (d.subtree_com[0] * M + sum(k * np.array(p) for k, p in load)) / (M + sum(k for k, _ in load))
                fwd, side = t.margins(c)
                print(f"{name:22}{case:48}{100 * fwd:15.0f} cm{100 * side:5.0f} cm{t.G * -c[0] / c[2]:10.1f} m/s2{t.G * side / c[2]:12.1f} m/s2")
    print("\nMoment at the shoulder at the published 1.5 kg, arm stretched out:")
    for name in ("tall_onepost_tray", "pitch_onepost_tray"):
        m = variants.make_spec(name).compile()
        d = mujoco.MjData(m)
        variants.set_home(m, d, name, lift=0.6)
        t.stretch(m, d, name)
        mujoco.mj_forward(m, d)
        r = np.hypot(*(d.site("l_tcp").xpos - d.body("link_l1").xpos)[:2])
        print(f"  {name}: {r:.2f} m, {1.5 * t.G * r:.1f} N m; a {JUG} kg jug makes as much at {100 * 1.5 * r / JUG:.0f} cm, a 2.5 kg one at {100 * 1.5 * r / 2.5:.0f} cm")


if __name__ == "__main__":
    main()
