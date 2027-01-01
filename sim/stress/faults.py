"""Make the simulated world differ from what a chore was written for, without touching the chore's code.

    python sim/stress/faults.py '{"grip": 0.5, "weight": 2}' sim/hand_washing/wash.py 0 --robot tall_onepost     # or -m homebot.run ...

runs the script with every model it builds changed. The robot isn't told: its plans, squeeze and speeds stay as they are.

    grip      friction of the fingers' pads (the chores assume 1.5)
    squeeze   greatest force of a finger, N (40), where the chore doesn't set a lower one itself
    surface   friction of everything else, as a multiple of what the chore assumes
    weight    mass of every loose thing, as a multiple
    mount     how wrong the robot is about where its cameras sit, as a multiple (usual: 3 mm and 0.3 degrees, 1 sigma per axis)
    noise     the cameras' grain, texture and false reflections, as a multiple
    wheels    how wrong the wheels are about the way driven, as a multiple
    joints    how far each arm joint is from where its encoder says, degrees, 1 sigma; drawn once per run, by seed.
              Only in chores by camera, where the robot has a map of its own that can be wrong
"""

from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
USUAL = dict(grip=1.5, squeeze=40.0, surface=1.0, weight=1.0, mount=1.0, noise=1.0, wheels=1.0, joints=0.0)
FINGERS = [f"link_{s}7{e}" for s in "rl" for e in "lr"]


def spoil(m, f):
    """Change a compiled model. Does nothing to one without the robot's fingers."""
    import mujoco
    import numpy as np

    names = {m.body(b).name: b for b in range(m.nbody)}
    if not all(n in names for n in FINGERS):
        return m
    finger = np.isin(m.geom_bodyid, [names[n] for n in FINGERS])
    robot = m.body_rootid[names["link_r7l"]]
    if f["grip"] != USUAL["grip"]:
        k = f["grip"] / USUAL["grip"]
        m.geom_friction[finger] *= k
        # parts made to be gripped that outrank the pads (a rubber sleeve, a ridge) are only as good as the pads on them
        m.geom_friction[(m.geom_priority >= 2) & (m.geom_friction[:, 0] > 1.5)] *= k
    if f["surface"] != 1:
        other = ~finger & (m.body_rootid[m.geom_bodyid] != robot) & (m.geom_friction[:, 0] <= 1.5)
        m.geom_friction[other] *= f["surface"]
    if f["squeeze"] != USUAL["squeeze"]:
        for s in "rl":
            a = m.actuator(f"{s}_gripper").id
            lim = min(f["squeeze"], m.actuator_forcerange[a, 1])
            m.actuator_forcerange[a] = -lim, lim
    if f["weight"] != 1:
        free = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
        loose = np.array([int(m.body_rootid[b]) in free and m.body_rootid[b] != robot for b in range(m.nbody)])
        m.body_mass[loose] *= f["weight"]
        m.body_inertia[loose] *= f["weight"]
        mujoco.mj_setConst(m, mujoco.MjData(m))  # the sums over each tree, and the solver's scales
    return m


def _bend(m, sd, seed):
    """Turn each arm joint's zero in the real model by a fixed error; the lift's isn't changed."""
    import mujoco
    import numpy as np

    rng = np.random.default_rng([9900, seed])
    q, out = np.zeros(4), np.zeros(4)
    for s in "rl":
        for k in range(2, 7):
            j = m.joint(f"joint_{s}{k}").id
            b = int(m.jnt_bodyid[j])
            # the joint's centre must stay in place: these joints sit at their body's origin
            assert np.allclose(m.jnt_pos[j], 0), m.joint(j).name
            mujoco.mju_axisAngle2Quat(q, m.jnt_axis[j], np.radians(sd) * rng.standard_normal())
            mujoco.mju_mulQuat(out, m.body_quat[b].copy(), q)
            m.body_quat[b] = out


def install(given: dict):
    unknown = set(given) - set(USUAL)
    if unknown:
        raise SystemExit(f"no such fault: {sorted(unknown)}")
    f = USUAL | given
    import mujoco

    sys.path[:0] = [p for p in (str(ROOT / "robot"), str(ROOT / "robot" / "aharobot")) if p not in sys.path]
    compile_ = mujoco.MjSpec.compile
    mujoco.MjSpec.compile = lambda self, *a, **k: spoil(compile_(self, *a, **k), f)

    import belief
    from vision import camera

    w, c, p = belief.Wheels, camera.Mounting, camera.CameraPair
    if f["wheels"] != 1:
        k, init_w = f["wheels"], w.__init__

        def wheels(self, *a, **kw):
            init_w(self, *a, **kw)
            self.scale, self.turn, self.slip, self.slip_turn, self.pivot = (k * x for x in (self.scale, self.turn, self.slip, self.slip_turn, self.pivot))

        w.__init__ = wheels
    if f["mount"] != 1:
        k_m, init_c = f["mount"], c.__init__

        def mounting(self, *a, **kw):
            init_c(self, *a, **kw)
            self.pos, self.rot = k_m * self.pos, k_m * self.rot

        c.__init__ = mounting
    if f["noise"] != 1:
        k_n, init_p = f["noise"], p.__init__

        def pair(self, *a, **kw):
            init_p(self, *a, **kw)
            self.noise, self.exposure = k_n * self.noise, k_n * self.exposure
            self.texture = {n: k_n * v for n, v in self.texture.items()}
            self.reflect = {n: k_n * v for n, v in self.reflect.items()}

        p.__init__ = pair
    if f["joints"]:
        init_b = belief.Belief.__init__

        def believing(self, m, d, *a, **kw):
            init_b(self, m, d, *a, **kw)  # the robot's copy is made here, before the real arm is bent
            _bend(self.m, f["joints"], self.seed)
            mujoco.mj_forward(self.m, self.d)

        belief.Belief.__init__ = believing

    if f["surface"] != 1:  # the loading script sets how plates slide on each other after the model is built
        sys.path.insert(0, str(ROOT / "sim" / "dishwasher_loading"))
        from dishwasher_loading import aharobot_loading as al

        al.GLAZE *= f["surface"]


if __name__ == "__main__":
    install(json.loads(sys.argv[1]))
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])
    if sys.argv[2] == "-m":  # a module of this repository
        sys.path[0] = str(ROOT)
        sys.argv = sys.argv[3:]
        runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
        raise SystemExit
    script = Path(sys.argv[2]).resolve()
    sys.argv = [str(script), *sys.argv[3:]]
    sys.path[0] = str(script.parent)
    runpy.run_path(str(script), run_name="__main__")
