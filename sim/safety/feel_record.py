"""Records what the lifts feel during a chore, for lift_feel.py --chore.

    MUJOCO_GL=egl python sim/safety/feel_record.py OUT.npz sim/design_study/unload_onepost.py --robot tall_onepost --seeds 0
    MUJOCO_GL=egl python sim/safety/feel_record.py OUT.npz homebot.run clear_floor --seeds 0
"""

import os
import runpy
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "robot" / "aharobot")]
import aharobot_utils as au  # noqa: E402

EVERY = 0.01  # s
out, rows, real, main_data = sys.argv[1], {"r": [], "l": []}, au.Controller._advance, []


def advance(self, last=True):
    real(self, last)
    m, d = self.m, self.d
    if not main_data:
        main_data.append(d)
    if d is not main_data[0] or rows["r"] and d.time - rows["r"][-1][0] < EVERY - 1e-9:
        return
    ma = np.zeros(m.nv)
    mujoco.mj_mulM(m, d, ma, d.qacc)
    for s in "rl":
        v = self.dadr[s][0]
        weight = m.body_subtreemass[m.jnt_bodyid[self.jids[s][0]]] * 9.81
        grav = d.qfrc_bias[v] - (0 if d.qfrc_bias[v] > 0.5 * weight else -weight) - weight  # what moving adds to the weight
        j = [self.dadr[s][i] for i in (1, 2)]  # shoulder and elbow: N·m its own movement asks for, N·m from touching things
        rows[s].append((d.time, d.qvel[v], d.qacc[v], d.qfrc_constraint[v], ma[v] + grav, d.qfrc_actuator[v], *(ma[j] + d.qfrc_bias[j]), *d.qfrc_constraint[j]))


def save():
    np.savez_compressed(out, **{s: np.array(r) for s, r in rows.items()})


def leave(code, real_exit=os._exit):
    save()  # some scripts end this way to skip the clean-up
    real_exit(code)


au.Controller._advance, os._exit = advance, leave
what, sys.argv = sys.argv[2], sys.argv[2:]
try:
    if what.endswith(".py"):
        sys.path.insert(0, str(Path(what).resolve().parent))
        runpy.run_path(what, run_name="__main__")
    else:
        runpy.run_module(what, run_name="__main__")
finally:
    save()
