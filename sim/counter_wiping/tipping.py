"""Works out how the right arm lifts the rag tub off the tray by its handle, carries it level to the front of the robot and tips it out.

    python sim/counter_wiping/tipping.py        # writes homebot/data/tip_tub.json; about 5 minutes

The tub always stands at the same place on the robot, so this needs doing once: again if the tub, its place, the arm or the hand changes. Of all ways
that keep one arm shape and stay clear of the robot, it takes the one that turns the joints least."""

import itertools
import json
import os
import sys
from pathlib import Path

os.environ["HOMEBOT_ROBOT"] = "tall_onepost_tray"
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "sim")]
import numpy as np  # noqa: E402

from homebot import skills  # noqa: E402
from homebot.robot import rot_about, tcp_frame  # noqa: E402
from homebot.scenes import SCENES  # noqa: E402
from household.cloth import TAB_TCP, USED_H  # noqa: E402

AT_Z, TILT = 0.80, 130  # m: how high the tub is held over the hamper (rim at 0.5 m); degrees


def main():
    skills.load_candidates()
    ctx, env, _ = SCENES["counter_wiping"].setup(0, None)
    r, d = ctx.robot, env.data
    tub = d.body("used_rags")
    p0, R0 = tub.xpos.copy(), tub.xmat.reshape(3, 3).copy()
    bx, by, yaw = r.base_pose()
    Rb, pb, tcp = rot_about([0, 0, 1], yaw), np.array([bx, by, 0.0]), R0 @ np.array(TAB_TCP)
    kw, found = dict(ignore=["used_rags"], step=0.03, joint_step=0.5), []
    for turn in (1, -1):
        F, at = tcp_frame(np.array([0, 0, -1.0]), turn * R0[:, 1]), p0 + tcp
        g = r.arm_line("right", [(at, F), (at + [0, 0, 0.03], F), (at + [0, 0, 0.30], F)], tries=40, self_gap=0.006, **kw)
        for (x, y), psi in itertools.product(itertools.product((0.38, 0.48), (-0.38, -0.25, -0.10)), (0, 40, -40, 80, -80, 120, -120)) if g else ():
            T, Rz = pb + Rb @ [x, y, AT_Z], rot_about([0, 0, 1], np.radians(psi))
            up = (T + Rz @ tcp, Rz @ F)
            c = r.arm_line("right", [(at + [0, 0, 0.30], F), up], seed=g[2][-1], self_gap=0.012, **kw)
            for a in range(0, 360, 30) if c else ():
                Q = rot_about(rot_about([0, 0, 1], np.radians(a)) @ [1.0, 0, 0], np.radians(TILT))
                t = r.arm_line("right", [up, (T + Q @ Rz @ tcp, Q @ Rz @ F)], seed=c[1][-1], self_gap=0.012, **kw)
                if t:
                    way = [g[0][0], g[1][-1], g[2][-1], *c[1], *t[1]]
                    mouth = Rb.T @ (T + Q @ [0, 0, USED_H] + 0.08 * np.array([0, 0, -1.0]) + 0.5 * USED_H * Q[:, 2] * [1, 1, 0] - pb)
                    found.append((sum(np.abs(q - p)[1:].max() for p, q in zip(way, way[1:])), way[:3], c[1], t[1], mouth))
    cost, grasp, carry, tilt, mouth = min(found, key=lambda f: f[0])
    row = lambda Q: [[round(float(a), 4) for a in q] for q in Q]  # noqa: E731
    out = {"about": "The right arm's joint values for tipping out the rag tub, from sim/counter_wiping/tipping.py. out_at: where the rags fall out, in the robot's frame (m)",
           "out_at": row([mouth])[0], "grasp": row(grasp), "carry": row(carry), "tilt": row(tilt)}
    (REPO / "homebot/data/tip_tub.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(len(found), "ways; took", round(cost, 2), "rad, out at", out["out_at"])


if __name__ == "__main__":
    main()
