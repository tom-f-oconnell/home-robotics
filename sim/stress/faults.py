"""Make the simulated world differ from what a chore was written for, without touching the chore's code.

    python sim/stress/faults.py '{"grip": 0.5, "weight": 2}' sim/hand_washing/wash.py 0 --robot tall_onepost     # or -m homebot.run ...

runs the script with every model it builds changed. The robot isn't told: its plans, squeeze and speeds stay as they are.

    grip      friction of the fingers' pads (the chores assume 1.5)
    press     greatest force of each finger, N (20), where the chore doesn't set a lower one itself. The model's 40 N is the motor's: it
              is shared by the two fingers, so each presses with half of it
    firm      1: the fingers press with that force on thin things too. Without it, the chores that only command them shut (loading and
              unloading dishes) press by a spring of 2 N per mm of half thickness: 2.4 N a finger on a 5 mm rim
    surface   friction of everything else, as a multiple of what the chore assumes
    weight    mass of every loose thing, as a multiple
    mount     how wrong the robot is about where its cameras sit, as a multiple (usual: 3 mm and 0.3 degrees, 1 sigma per axis)
    noise     the cameras' grain, texture and false reflections, as a multiple
    wheels    how wrong the wheels are about the way driven, as a multiple
    joints    how far each arm joint is from where its encoder says, degrees, 1 sigma; drawn once per run, by seed.
              Only in chores by camera, where the robot has a map of its own that can be wrong
    play      degrees from one side to the other of each gearbox (0), only for chores by camera. The joint's sensor is taken not to see it
    sag       mm the hand hangs lower with the arm stretched sideways because its mount gives (0); forwards a third of that
    preload   1: the two servos of each shoulder and elbow are set against each other, which leaves those joints 0.05 degrees of the play
    calibrated  1: the robot first finds out about all that by itself (robot/vision/arm_calibration.py), then does the chore
    clutter   how many strange things stand about on the counters (can, box, sponge, bottle, jar), at least 4 cm from everything
              the chore uses. The robot isn't told. Spots differ by $STRESS_SEED
    latch     pull that opens the dishwasher's door, as a multiple (usual: 44 to 50 N at the handle)
    pads      1: flat 3 x 5 cm pads on the fingers (variants.GRIPPERS, flat_pads), where the chore doesn't choose a hand itself
    groove    N: a shallow groove across the flat pads for a bar of N mm radius, with pads=1
    steep     how steep that groove's sides are, degrees (30)
    light     a room's light with a real camera's noise (robot/vision/lighting.py), such as evening; usual: even light that is always enough
"""

from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco is imported
ROOT = Path(__file__).resolve().parents[2]
USUAL = dict(grip=1.5, press=20.0, firm=0, surface=1.0, weight=1.0, mount=1.0, noise=1.0, wheels=1.0, joints=0.0, clutter=0, latch=1.0, pads=0, groove=0, steep=30, play=0.0, sag=0.0, preload=0, calibrated=0, light="")
FINGERS = [f"link_{s}7{e}" for s in "rl" for e in "lr"]


THINGS = (("cylinder", (0.033, 0.055), 0.35, "0.75 0.2 0.15 1"), ("box", (0.045, 0.02, 0.07), 0.2, "0.9 0.75 0.25 1"), ("box", (0.05, 0.035, 0.014), 0.02, "0.95 0.85 0.2 1"),
          ("cylinder", (0.032, 0.10), 0.5, "0.25 0.5 0.75 1"), ("cylinder", (0.04, 0.045), 0.3, "0.5 0.35 0.25 1"))  # shape, half sizes, kg


def litter(spec, n, compile_):
    """Put n loose things on the counters of a scene that has the robot in it."""
    import mujoco
    import numpy as np

    m = compile_(spec)
    if not any(m.body(b).name == FINGERS[0] for b in range(m.nbody)):
        return
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    top = d.geom_xpos[:, 2] + m.geom_size[:, 2]
    flat = [i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX and 0.85 < top[i] < 0.96 and m.geom_bodyid[i] >= 0
            and m.body_weldid[m.geom_bodyid[i]] == 0 and abs(d.geom_xmat[i][8]) > 0.99 and min(m.geom_size[i][:2]) > 0.05]
    if not flat:
        return
    other = [i for i in range(m.ngeom) if i not in flat and m.geom_contype[i] | m.geom_conaffinity[i] and m.geom_type[i] != mujoco.mjtGeom.mjGEOM_PLANE]
    lo, hi = np.full((len(other), 2), np.inf), np.full((len(other), 2), -np.inf)
    for k, i in enumerate(other):  # the box round each thing that is in the way at counter height
        R, c, h = d.geom_xmat[i].reshape(3, 3), m.geom_aabb[i][:3], m.geom_aabb[i][3:]
        mid, half = d.geom_xpos[i] + R @ c, np.abs(R) @ h
        if mid[2] + half[2] > 0.90 and mid[2] - half[2] < 1.15:
            lo[k], hi[k] = (mid - half)[:2], (mid + half)[:2]
    rng = np.random.default_rng([6600, int(os.environ.get("STRESS_SEED", 0))])
    area = np.array([np.prod(m.geom_size[i][:2]) for i in flat])
    put = []
    for _ in range(4000):
        if len(put) == n:
            break
        i = flat[rng.choice(len(flat), p=area / area.sum())]
        r = 0.055
        p = d.geom_xpos[i][:2] + rng.uniform(-1, 1, 2) * (m.geom_size[i][:2] - r)
        gap = np.maximum(np.maximum(lo - p, p - hi), 0)
        if len(other) and np.hypot(*gap.T).min() < r + 0.04 or any(np.hypot(*(p - q)) < 2 * r for q in put):
            continue
        shape, half, kg, rgba = THINGS[len(put) % len(THINGS)]
        b = spec.worldbody.add_body(name=f"clutter_{len(put)}", pos=[*p, top[i] + half[-1] + 0.001])
        b.add_freejoint()
        b.add_geom(type=dict(box=mujoco.mjtGeom.mjGEOM_BOX, cylinder=mujoco.mjtGeom.mjGEOM_CYLINDER)[shape], size=[*half, 0][:3], mass=kg,
                   rgba=[float(x) for x in rgba.split()], friction=[0.6, 0.005, 0.0001])
        put.append(p)
    print("clutter at", [tuple(q.round(2).tolist()) for q in put], flush=True)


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
    if f["press"] != USUAL["press"] or f["firm"]:
        for s in "rl":
            a = m.actuator(f"{s}_gripper").id
            lim = m.actuator_forcerange[a, 1]
            lim = 2 * f["press"] if lim == 2 * USUAL["press"] else min(2 * f["press"], lim)
            m.actuator_forcerange[a] = -lim, lim
            if f["press"] > USUAL["press"]:  # the scripts aim a fixed way past shut: a stronger motor must be as much stiffer to press harder
                k = f["press"] / USUAL["press"]
                j = [m.joint(f"joint_{s}7{x}").id for x in "rl"]
                m.jnt_actfrcrange[j] = -lim, lim
                m.actuator_gainprm[a, 0] *= k
                m.actuator_biasprm[a, 1] *= k
                m.actuator_biasprm[a, 2] *= np.sqrt(k)
            if f["firm"]:  # full force 2 mm before shut, for things down to 4 mm
                k = max(1.0, lim / 0.002 / m.actuator_gainprm[a, 0])
                m.actuator_gainprm[a, 0] *= k
                m.actuator_biasprm[a, 1] *= k
                m.actuator_biasprm[a, 2] *= np.sqrt(k)
    if f["weight"] != 1:
        free = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
        loose = np.array([int(m.body_rootid[b]) in free and m.body_rootid[b] != robot for b in range(m.nbody)])
        m.body_mass[loose] *= f["weight"]
        m.body_inertia[loose] *= f["weight"]
        mujoco.mj_setConst(m, mujoco.MjData(m))  # the sums over each tree, and the solver's scales
    return m


class Hidden:
    """What the real arms have and the robot isn't told: joint zeros a little off, play in the gearboxes, a mount that gives. The lift's
    zero is right."""

    def __init__(self, m, d, f, seed):
        import mujoco
        import numpy as np
        from vision.arm_calibration import Arm, lean, shift_ends

        self.m, self.d, self.n, rng = m, d, 0, np.random.default_rng([9900, seed])
        self.arms, self.zero = [Arm(m, s) for s in "rl"], [np.radians(f["joints"]) * rng.standard_normal(5) for _ in "rl"]
        for a in self.arms:  # the joint's centre must stay in place: these joints sit at their body's origin
            assert np.allclose(m.jnt_pos[a.j[1:]], 0)
        for a, z in zip(self.arms, self.zero):
            shift_ends(m, a, z)
        self.h = np.full(5, np.radians(f["play"]) / 2)
        if f["preload"]:
            self.h[:2] = np.minimum(self.h[:2], np.radians(0.05) / 2)
        self.to = [d.qpos[a.adr[1:]] + self.h * rng.uniform(-1, 1, 5) for a in self.arms]  # where the gears have left each link
        far = []
        for a in self.arms:  # N*m with the arm straight out to its side, and how far out the hand is then
            q = np.zeros((64, 6))
            q[:, 1:3] = np.stack(np.meshgrid(*[np.linspace(-1.5, 1.5, 8)] * 2), -1).reshape(-1, 2)
            p, _, pull = a.hand(q, np.zeros(10))
            k = np.abs(p[:, 1]).argmax()
            far.append(f["sag"] / 1000 / (abs(pull[k, 0]) * abs(p[k, 1] - a.pos[0][1])))
        self.give = [np.array([g, g / 3]) for g in far]  # rad per N*m, about the base's x and y
        self._quat, self._mul = mujoco.mju_axisAngle2Quat, mujoco.mju_mulQuat
        self._lean = lean
        self.update()

    def update(self):
        import numpy as np

        q, out = np.zeros(4), np.zeros(4)
        for k, a in enumerate(self.arms):
            at = self.d.qpos[a.adr]
            self.to[k] = np.clip(self.to[k], at[1:] - self.h, at[1:] + self.h)  # the link stays until the gears push it
            e = self.zero[k] + self.to[k] - at[1:]
            for i in range(1, 5):
                self._quat(q, a.axis[i + 1], e[i])
                self._mul(out, a.quat[i + 1], q)
                self.m.body_quat[a.b[i + 1]] = out
            self._lean(self.m, a, np.r_[self.give[k] * a.pull(at)[0, :2], 0], e[0])

    def step(self):
        self.n += 1
        if self.n % 5 == 0:
            self.update()


def _calibrate(f, seed):
    """Let the same hidden robot calibrate itself, in a process of its own. Returns the file."""
    import hashlib
    import subprocess
    import tempfile

    given = {k: v for k, v in f.items() if k in ("joints", "play", "sag", "preload", "mount", "noise")}
    code = [(ROOT / "robot" / "vision" / "arm_calibration.py").read_bytes(), Path(__file__).read_bytes()]
    sys.path.insert(0, str(ROOT / "robot" / "aharobot"))
    import variants

    spec = variants.make_spec(os.environ.get("HOMEBOT_ROBOT", "tall_onepost"))  # any change to the robot needs a new one
    spec.compile()
    code.append(spec.to_xml().encode())
    key = hashlib.sha1(json.dumps([given, seed, os.environ.get("HOMEBOT_ROBOT")]).encode() + b"".join(code)).hexdigest()[:12]
    out = Path(tempfile.gettempdir()) / "arm_calibrations" / f"{key}.json"
    if out.exists():  # the same robot has been through it for another chore
        print("calibration: as before,", {k: v for k, v in json.loads(out.read_text()).items() if k in ("check_mm", "true_mm")}, flush=True)
        return out
    r = subprocess.run([sys.executable, __file__, json.dumps(given), str(ROOT / "robot" / "vision" / "arm_calibration.py"), "--seed", str(seed),
                        "--robot", os.environ.get("HOMEBOT_ROBOT", "tall_onepost"), "--out", str(out)], capture_output=True, text=True,
                       env={"MUJOCO_GL": "egl"} | {k: v for k, v in os.environ.items() if k != "HOMEBOT_LIGHT"})
    print("calibration:", r.stdout.strip()[-600:], r.stderr.strip()[-300:] if r.returncode else "", flush=True)
    return out if out.exists() else None


def _groove(spec, r, steep):
    """Two sloping sides on each flat pad that a bar of radius r (m), held at the TCP, rests between."""
    import mujoco
    import numpy as np

    c, s = np.cos(steep), np.sin(steep)
    for hand in "rl":
        for f, sgn in (("r", 1), ("l", -1)):
            pad = spec.geom(f"{hand}_pad_{f}")
            for k, way in (("far", 1), ("near", -1)):
                g = spec.body(f"link_{hand}7{f}").add_geom()
                g.name, g.type, g.size = f"{hand}_groove_{f}_{k}", mujoco.mjtGeom.mjGEOM_BOX, [0.003, 0.015, 0.001]
                centre = -sgn * (r + 0.0003)  # the bar's, along the opening direction
                n, t = np.array([way * s, sgn * c]), np.array([way * c, -sgn * s])
                at = np.array([0, centre]) + (r + 0.001) * n + 0.001 * t
                g.pos = [at[0], pad.pos[1], at[1]]
                turn = np.arctan2(-t[1], t[0])  # about the finger's y, so that the box's x lies along the slope
                g.quat = [np.cos(turn / 2), 0, np.sin(turn / 2), 0]
                g.friction, g.condim, g.priority, g.solref, g.solimp = pad.friction, pad.condim, pad.priority, pad.solref, pad.solimp
                g.rgba, g.mass = pad.rgba, 0.0005


def install(given: dict):
    unknown = set(given) - set(USUAL)
    if unknown:
        raise SystemExit(f"no such fault: {sorted(unknown)}")
    f = USUAL | given
    if f["light"]:
        os.environ["HOMEBOT_LIGHT"] = f["light"]
    import mujoco

    sys.path[:0] = [p for p in (str(ROOT / "robot"), str(ROOT / "robot" / "aharobot")) if p not in sys.path]
    compile_ = mujoco.MjSpec.compile

    def compiled(self, *a, **k):
        if f["clutter"] and "clutter_0" not in {b.name for b in self.bodies}:
            litter(self, int(f["clutter"]), compile_)
        return spoil(compile_(self, *a, **k), f)

    mujoco.MjSpec.compile = compiled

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
    if f["joints"] or f["play"] or f["sag"] or f["calibrated"]:
        init_b, step_b = belief.Belief.__init__, belief.Belief.step

        def believing(self, m, d, *a, **kw):
            init_b(self, m, d, *a, **kw)  # the robot's copy is made here, before the real arm is bent
            self.hidden = Hidden(self.m, self.d, f, self.seed)
            if f["calibrated"]:
                from vision import arm_calibration as ac

                got = _calibrate(f, self.seed)
                if got:
                    ac.use(ac.load(got), self)
            mujoco.mj_forward(self.m, self.d)

        def stepping(self, last=True):
            if f["play"] or f["sag"]:
                self.hidden.step()
            return step_b(self, last)

        belief.Belief.__init__, belief.Belief.step = believing, stepping

    if f["pads"]:
        import numpy as np
        import variants

        spec = variants.make_spec

        def padded(robot="stock", lift_extra=None, gripper=None, *a, **k):
            made = spec(robot, lift_extra, gripper or "flat_pads", *a, **k)
            if f["groove"]:
                _groove(made, f["groove"] / 1000, np.radians(f["steep"]))
            return made

        variants.make_spec = padded
    if f["latch"] != 1:
        sys.path.insert(0, str(ROOT / "sim" / "dish_unloading"))
        from dish_unloading import working_dishwasher

        working_dishwasher.LATCH_OPEN *= f["latch"]
    if f["clutter"]:  # a robot with a map of its own hasn't got these on it
        init_h = belief.Belief.refresh

        def refresh(self):
            if hasattr(self, "known"):
                for k, b in enumerate(self.bodies):
                    if self.known[k] and self.m.body(b).name.startswith("clutter_"):
                        self.hide(k)
            init_h(self)

        belief.Belief.refresh = refresh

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
