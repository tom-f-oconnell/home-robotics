"""When does each robot tip? Static, from the model's masses and wheel positions.

Drive wheels at x = 0, y = +-0.217 m; casters about 0.51 m behind. "Light" is the URDF's
base (17 kg, no battery or computer); "loaded" adds 30 kg at 0.25 m height over the
chassis, an assumed place for the paper's battery, computer and power station (its total is 51 kg).

    python sim/design_study/tip_over.py
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot" / "aharobot"))
import variants  # noqa: E402

FEET = np.array([[0, 0.217], [0, -0.217], [-0.51, -0.20], [-0.51, 0.20]])
G = 9.81
CASES = [("stock", {}), ("tall_stock_gripper", {}), ("tall_stock_gripper", dict(lift_extra=0.65)),
         ("tall_riser", {}), ("tall_riser", dict(riser=0.45)), ("pitch", {}), ("pitch_riser", {}), ("pitch_riser", dict(riser=0.45)),
         ("tall_onepost", {}), ("pitch_onepost", {})]


def margins(c, side="xy"):
    """Distance (m) from the centre of mass to the nearest front/back and side edge."""
    half = np.interp(c[0], [-0.51, 0], [0.20, 0.217])
    return min(-c[0], c[0] + 0.51), half - abs(c[1])


def stretch(m, d, name):
    """Both arms as far ahead as they go, by coordinate search over the joints."""
    for s in "rl":
        js = [f"joint_{s}{k}" for k in (2, 3, 4, 5)]
        for _ in range(4):
            for j in js:
                best = (-9, 0)
                for q in np.linspace(*m.joint(j).range, 90):
                    d.joint(j).qpos = q
                    mujoco.mj_kinematics(m, d)
                    best = max(best, (d.site(f"{s}_tcp").xpos[0], q))
                d.joint(j).qpos = best[1]


def main():
    print(f"{'robot':32}{'base':8}{'pose':22}{'CoM height':>11}{'forward':>9}{'side':>7}{'brake':>8}{'push*':>8}")
    for name, opt in CASES:
        m = variants.make_spec(name, **opt).compile()
        d = mujoco.MjData(m)
        top = m.joint("joint_r1").range[1]
        for extra in (0.0, 30.0):
            for pose, lift in (("driving, lifts low", 0.3), ("reaching, lifts high", top)):
                variants.set_home(m, d, name, lift=lift)
                load = 0.0
                if lift == top:  # both arms straight ahead, 1.5 kg in each hand
                    stretch(m, d, name)
                    load = 1.5
                mujoco.mj_forward(m, d)
                M = m.body_subtreemass[0]
                c = d.subtree_com[0] * M + extra * np.array([-0.25, 0, 0.25])
                M += extra
                reach = 0
                if load:
                    for s in "rl":
                        p = d.site(f"{s}_tcp").xpos
                        reach = max(reach, p[0])
                        c += load * p
                        M += load
                c /= M
                fwd, side = margins(c)
                # push at 1.5 m height, sideways, that starts to tip it
                print(f"{name + (' ' + ', '.join(f'{k} {v}' for k, v in opt.items())):32}{'loaded' if extra else 'light':8}{pose:22}{c[2]:9.2f} m"
                      f"{100 * fwd:6.0f} cm{100 * side:4.0f} cm{G * -c[0] / c[2]:5.1f} m/s2{M * G * side / 1.5:4.0f} N"
                      + (f"  hands {reach:.2f} m ahead" if load else ""))
    print("* sideways, at 1.5 m height")


if __name__ == "__main__":
    main()
