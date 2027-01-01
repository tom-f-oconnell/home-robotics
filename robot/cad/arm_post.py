"""Is the 45 cm post under the left arm strong and stiff enough?   python -m robot.cad.arm_post   (5 s)

The post stands on the lift carriage and carries the arm, whose joints all turn about vertical axes. So the arm's weight
bends the post, and only sideways pushes and quick sideways moves twist it. Worst pose: arm stretched out, 1.5 kg in the
hand. Static, by beam formulas; the bracket isn't designed and the post's ends count as rigid.

The thin profile's section isn't published. It is modelled as 1.3 mm skin, diagonal webs and a centre box, with and
without closed corners ("low" and "high"). That gives 0.82 to 0.88 kg/m. A listing of the same brand's 700 mm pair says
2.73 lb, which is 0.88 kg/m if it is the weight of both.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aharobot"))
import variants  # noqa: E402

LENGTH, PAYLOAD, G = 0.45, 1.5, 9.81
E_MOD, SHEAR = 70e9, 26e9
SHOULDER = 6.8  # N m, the most the shoulder motor gives
CRASH = 200.0  # N, guess: both wheel motors pushing the stretched hand against a wall


def tube(a, t):
    """(bending I, torsion J) of a square tube, cm4; a and t in mm."""
    return (a ** 4 - (a - 2 * t) ** 4) / 12 / 1e4, (a - t) ** 3 * t / 1e4


# name: (I cm4, J cm4, half width mm, yield MPa)
POSTS = {
    "uxcell 4040, 1.3 mm, low": (5.8, 0.21, 20, 145),
    "uxcell 4040, 1.3 mm, high": (5.85, 0.65, 20, 145),
    "item 8 40x40 light": (9.0, 1.36, 20, 195),  # item24.com
    # side by side, 60 mm apart, 6063; the twist leaves out that their spacing helps (about a tenth)
    "two square tubes, 1 x 1/8 in": (2 * tube(25.4, 3.05)[0], 2 * tube(25.4, 3.05)[1], 12.7, 145),
    "square tube, 1-3/4 x 1/8 in": (*tube(44.45, 3.175), 22.2, 240),
}


def load():
    """(bending moment N m, moment of inertia about the post kg m2, hand's distance m) at the worst pose found."""
    m = variants.make_spec("tall_onepost", cover=False).compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, "tall_onepost", lift=0.5)
    arm = [m.body("link_l2").id]
    arm += [i for i in range(m.nbody) if i > arm[0] and m.body_rootid[i] == m.body_rootid[arm[0]] and _under(m, i, arm[0])]
    geom = m.geom("l_riser").id
    worst = (0, 0, 0)
    for l3 in np.linspace(*m.joint("joint_l3").range, 25):
        for l4 in np.linspace(*m.joint("joint_l4").range, 49):
            d.joint("joint_l3").qpos, d.joint("joint_l4").qpos = l3, l4
            mujoco.mj_kinematics(m, d)
            post = d.geom_xpos[geom][:2]
            items = [(m.body_mass[i], d.xipos[i][:2] - post) for i in arm] + [(PAYLOAD, d.site("l_tcp").xpos[:2] - post)]
            moment = G * np.linalg.norm(sum(k * r for k, r in items))
            if moment > worst[0]:
                worst = (moment, sum(k * r @ r for k, r in items), np.linalg.norm(items[-1][1]))
    return worst


def _under(m, i, top):
    while i and i != top:
        i = m.body_parentid[i]
    return i == top


def numbers(name, moment, inertia, reach):
    I, J, half, limit = POSTS[name]
    twist = SHEAR * J * 1e-8 / LENGTH  # N m per rad
    stress = lambda M: M * half * 1e-3 / (I * 1e-8) / 1e6  # noqa: E731
    return {"stress": stress(moment), "crash stress": stress(moment + CRASH * LENGTH), "yield": limit,
            "sag mm": moment * LENGTH / (E_MOD * I * 1e-8) * reach * 1000, "sway Hz": np.sqrt(twist / inertia) / 2 / np.pi,
            "shoved sideways mm": SHOULDER / twist * reach * 1000}


def lip_stress(moment, wall, spacing=0.08, arm=4.0, length=30.0):
    """MPa in the slot's lips where one T-nut pulls on them, for two screws `spacing` m apart; wall, arm and length in mm.
    The nut's leverage on the lip and the length of lip that helps are guesses."""
    return moment / spacing / 2 * arm / (length * wall ** 2 / 6)


def main():
    at = load()
    print(f"bending {at[0]:.1f} N m, inertia {at[1]:.2f} kg m2, hand {at[2] * 100:.0f} cm from the post")
    for name in POSTS:
        print(f"{name:30}", ", ".join(f"{k} {v:.1f}" for k, v in numbers(name, *at).items()))
    for what, M in (("holding", at[0]), ("jolt, twice that", 2 * at[0]), ("hand driven into a wall", at[0] + CRASH * LENGTH)):
        print(f"1.3 mm slot lips, {what}: {lip_stress(M, 1.3):.0f} MPa; yields at about 145")


if __name__ == "__main__":
    main()
