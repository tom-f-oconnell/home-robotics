"""Moving parts for the dishwasher: a hinged door with a latch, a detergent cup with a
sliding lid that clicks shut, and a start button; plus an open bucket of rigid pods.

Off by default, so other tasks keep their fixed open door. Turn it on before building a scene:

    scene.use_dishwasher("real")          # or "simple", the default
    scene.WORKING = True
    m = scene_with_aharobot(scene.build_mjcf(layout, gripper=False), variant="tall_onepost")
    machine = Machine(m, d)
    machine.attach(ctrl)                  # latch, lid and button follow every simulation step

Names (both dishwashers): joints door_hinge (0 closed, pi/2 open flat), lid_slide (0 shut,
-LID_TRAVEL open), start_button (0 out, BUTTON_TRAVEL in); bodies dw_door_body, pod_lid,
start_button; geoms dw_handle. The door body's frame sits on the hinge, z up along the closed door.

ASSUMED, not measured on a real machine: every force and mass below, the lid being the sliding
kind (some machines have a flap instead). The start button is on the front, or with
scene.BUTTON = "top" hidden on the door's top edge (as on the machine the realistic drawing comes
from): then it is pressed with the door ajar, which has to be shut within CLOSE_WITHIN seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import real_dishwasher as real

DOOR_MASS = 6.0  # kg
DOOR_SPRINGS = 0.75  # share of the door's weight its springs carry
DOOR_FRICTION = 5.5  # N*m: about what is left of the weight, so the door stays where it is let go
LATCH_CLOSE = 20.0  # N*m to push past the latch: about 33 N near the top
LATCH_OPEN = 25.0  # N*m to pull it open again: about 40 N at the handle
LATCH_AT, LATCH_FROM = np.radians(1.2), np.radians(3.5)  # the latch grabs below the first, resists up to the second

RACK_ON_DOOR = 12.0  # N*m: a pulled-out lower rack stands with its wheels on the door and presses it flat
RACK_FRICTION = 15.0  # N to keep a rack rolling (the fixed-door scenes use 25, so that racks stay put when bumped)

CUP_X, CUP_Z, CUP_DEPTH = 0.031, 0.026, 0.026  # half width, half length, depth of the main-wash cup
LID_TRAVEL = 0.058
LID_SPRING = 3.0  # N, always pushing the lid open
LID_CLICK = 15.0  # N to push it past its catch, over the last 3 mm
LID_HOLD = 60.0  # N it then holds with, until the machine lets go of it
RIDGE_H = 0.008  # height of the ridge a finger pushes

BUTTON_TRAVEL = 0.004
BUTTON_ON, BUTTON_OFF = 0.0025, 0.0015  # pressed past the first, released below the second
CLOSE_WITHIN = 4.0  # s to shut the door after pressing a top-edge button (as Bosch's and Whirlpool's manuals say)
TOP_OUT = 0.0045  # m such a button stands out of the edge
MIN_GAP, MAX_GAP = 0.15, 5.0  # s between letting go and the second press for it to count as two

POD = (0.021, 0.019, 0.0095)  # half sizes: 42 x 38 x 19 mm
POD_MASS = 0.018
BUCKET_R, BUCKET_H = 0.12, 0.12  # inside radius, height
BUCKET_POS = (-0.60, 0.20)  # x, y on the counter
N_PODS = 40


@dataclass(frozen=True)
class Shape:
    """Where things are on the door, in the door body's frame (y toward the tub, z up from the hinge)."""

    hinge: tuple  # y, z in the world
    height: float
    front: float  # y of the outer face
    inner: float  # y of the surface around the detergent cup
    cup_z: float
    handle: tuple  # y, z of the bar's axis, its half length and radius
    button: tuple  # x, y, z in the WORLD with the door shut; y is the button's face
    push_x: tuple  # where to push the door from outside or underneath, away from the handle
    lift: tuple  # y, z of the lowest thing near the far edge at push_x: where to lift it


SIMPLE = Shape(hinge=(0.0, 0.10), height=0.62, front=-0.04, inner=-0.004, cup_z=0.33,
               handle=(-0.08, 0.56, 0.15, 0.007), button=(0.20, -0.052, 0.79), push_x=(0.23, -0.23, 0.26, -0.26),
               lift=(-0.04, 0.605))


def _real_shape() -> Shape:
    def z(mesh_z):
        return (mesh_z - real.HINGE_MESH[1]) * real.HEIGHT_SCALE

    top = z(real.MESH_TOP_Z)
    return Shape(hinge=real.HINGE, height=top, front=0.0, inner=0.0813, cup_z=0.36,
                 handle=(-0.0239, z(0.373), 0.284, 0.0125), button=(0.20, -0.088, real.HINGE[1] + z(0.447)),
                 push_x=(0.0, 0.1, -0.1, 0.2, -0.2), lift=(-0.0364, z(0.373)))


REAL = _real_shape()
BUTTON_X = 0.20


def button_on_top() -> bool:
    from . import scene

    return scene.BUTTON == "top"


def top_button(q: float) -> tuple[np.ndarray, np.ndarray]:
    """World position of the top-edge button's face with the door at angle q, and the way it faces."""
    s = shape()
    return door_point(q, *_top_button_at(s)), np.array([0.0, -np.sin(q), np.cos(q)])


def _top_button_at(s) -> tuple:
    return BUTTON_X, (s.front + min(s.inner, s.front + 0.04)) / 2, s.height + TOP_OUT


def shape() -> Shape:
    from . import scene

    return REAL if scene.DISHWASHER == "real" else SIMPLE


def door_point(q: float, x: float, y: float, z: float, s: Shape | None = None) -> np.ndarray:
    """World position of a point given in the door's frame, with the door at angle q."""
    s = s or shape()
    c, n = np.cos(q), np.sin(q)
    return np.array([x, s.hinge[0] + c * y - n * z, s.hinge[1] + n * y + c * z])


# ------------------------------------------------------------------------------- MJCF
def _around_hole(box, x, y, z, hx, hz, cz, name, rgba, mass):
    """Four boxes filling x (half width) by z (range), y (range), but for the cup's hole."""
    return [box(f"{name}_l", [-x, y[0], z[0]], [-hx, y[1], z[1]], rgba, mass),
            box(f"{name}_r", [hx, y[0], z[0]], [x, y[1], z[1]], rgba, mass),
            box(f"{name}_lo", [-hx, y[0], z[0]], [hx, y[1], cz - hz], rgba, mass),
            box(f"{name}_hi", [-hx, y[0], cz + hz], [hx, y[1], z[1]], rgba, mass)]


def door_xml() -> str:
    """The door with cup, lid and (real machine) button, as a child of the dishwasher body. Built open,
    with the lid open, so that a scene starts that way like the ones with the fixed door."""
    from . import scene

    s, is_real = shape(), scene.DISHWASHER == "real"
    drawn = is_real and bool(real.visual_files())
    steel, dark, grey, light = "0.75 0.76 0.78 1", "0.2 0.2 0.22 1", "0.55 0.56 0.58 1", "0.85 0.86 0.88 1"

    def box(name, lo, hi, rgba, mass, hide=False):
        g = scene._box(name, lo, hi, rgba=rgba)
        return g.replace("/>", f' mass="{mass}"' + (' group="3"/>' if hide else "/>"))

    g = [f'<body name="dw_door_body" pos="0 {s.hinge[0]} {s.hinge[1]}" euler="{np.pi / 2} 0 0" gravcomp="{DOOR_SPRINGS}">'
         f'<joint name="door_hinge" type="hinge" axis="1 0 0" range="0 {np.pi / 2:.5f}" ref="{np.pi / 2}" damping="1.5" '
         f'armature="0.05" frictionloss="{DOOR_FRICTION}"/>']
    m = DOOR_MASS
    hole = (CUP_X, CUP_Z, s.cup_z)
    hy, hz, hl, hr = s.handle
    if is_real:
        pan, floor = 0.0611, s.inner - CUP_DEPTH
        g.append(box("dw_door", [-0.32, s.front, 0.0], [0.32, 0.040, s.height], dark, 0.5 * m, drawn))
        g.append(box("dw_cup_floor", [-0.28, 0.040, 0.04], [0.28, floor, 0.69], grey, 0.2 * m, drawn))
        # the flat middle of the inside, drawn here because the cup is let into it
        g += _around_hole(box, 0.232, (floor, pan), (0.133, 0.549), *hole, "dw_pan", grey, 0.02 * m)
        for n, x0, x1, z0, z1 in (("l", -0.28, -0.232, 0.069, 0.565), ("r", 0.232, 0.28, 0.069, 0.565),
                                  ("lo", -0.232, 0.232, 0.069, 0.133), ("hi", -0.232, 0.232, 0.549, 0.565)):
            y1 = s.inner if n != "lo" else pan
            g.append(box(f"dw_rim_{n}", [x0, floor, z0], [x1, y1, z1], grey, 0.02 * m, drawn))
        g += _around_hole(box, 0.075, (pan, s.inner), (s.cup_z - 0.105, s.cup_z + 0.055), *hole, "dw_dispenser", light, 0.01)
        g.append(box("dw_cup_bottom", [-CUP_X, floor - 0.001, s.cup_z - CUP_Z], [CUP_X, floor + 0.0002, s.cup_z + CUP_Z],
                     light, 0.01))
        if drawn:
            pos = f'0 {real.SHIFT_Y - s.hinge[0]:.5f} {real.TOP_Z - real.MESH_TOP_Z * real.HEIGHT_SCALE - s.hinge[1]:.5f}'
            g += [f'<geom class="ghost" type="mesh" mesh="dw_{k}_mesh" material="dw_mat" mass="0" pos="{pos}"/>'
                  for k in ("door", "button")]
    else:
        floor = s.inner - CUP_DEPTH
        g.append(box("dw_door", [-0.30, s.front, 0.0], [0.30, floor, s.height], steel, 0.6 * m))
        g += _around_hole(box, 0.30, (floor, s.inner), (0.0, s.height), *hole, "dw_liner", dark, 0.09 * m)
        g += [box(f"dw_handle_post{k}", [x - 0.006, hy, hz - 0.006], [x + 0.006, s.front, hz + 0.006], dark, 0.02)
              for k, x in enumerate((-hl + 0.01, hl - 0.01))]
    g.append(f'<geom name="dw_handle" class="fixture" type="capsule" fromto="{-hl} {hy} {hz} {hl} {hy} {hz}" '
             f'size="{hr}" mass="0.2" rgba="{dark}"' + (' group="3"/>' if drawn else "/>"))
    # the lid lies on the surface and slides over the cup, away from the hinge
    y = s.inner + 0.0004
    lx, lz = CUP_X + 0.003, CUP_Z + 0.004
    g.append(f'<body name="pod_lid" pos="0 {y} {s.cup_z - LID_TRAVEL}">'
             f'<joint name="lid_slide" type="slide" axis="0 0 1" range="{-LID_TRAVEL} 0" ref="{-LID_TRAVEL}" damping="4" armature="0.05" '
             f'frictionloss="0.5" solreflimit="0.004 1" solimplimit="0.98 0.999 0.0005"/>'
             + box("pod_lid_plate", [-lx, 0, -lz], [lx, 0.0025, lz], "0.25 0.45 0.75 1", 0.015)
             + box("pod_lid_ridge", [-0.022, 0.0025, lz - 0.006], [0.022, 0.0025 + RIDGE_H, lz - 0.001],
                   "0.15 0.3 0.6 1", 0.005) + "</body>")
    if button_on_top():
        g.append(_button_xml(_top_button_at(s), "0 0 -1"))
    elif is_real:
        g.append(_button_xml(np.array(s.button) - [0, *s.hinge]))
    g.append("</body>")
    if not is_real:  # its control panel is a fixed strip above the door
        g.append(scene._box("dw_panel", [-0.30, s.front, 0.727], [0.30, -0.002, 0.86], rgba=steel))
        if not button_on_top():
            g.append(_button_xml(s.button))
    return "".join(g)


def _button_xml(face, axis="0 1 0") -> str:
    x, y, z = face
    end = " ".join(str(0.007 * float(a)) for a in axis.split())
    k = 600.0
    return (f'<body name="start_button" pos="{x} {y} {z}">'
            f'<joint name="start_button" type="slide" axis="{axis}" range="0 {BUTTON_TRAVEL}" stiffness="{k}" '
            f'springref="-0.003" damping="3" armature="0.02"/>'
            f'<geom name="start_button" class="fixture" type="cylinder" fromto="0 0 0 {end}" size="0.013" '
            f'mass="0.01" rgba="0.1 0.6 0.25 1"/></body>')


def bucket_xml(pos=None, n: int = N_PODS, seed: int = 0) -> str:
    """An open bucket (a free body, it can be knocked over) with n rigid pods dropped into it."""
    from . import scene

    rng = np.random.default_rng(seed)
    x, y = BUCKET_POS if pos is None else pos
    z = scene.COUNTER_Z + 0.001
    t, k = 0.0015, 16
    r = BUCKET_R + t
    half = r * np.tan(np.pi / k) + 0.001
    col = "0.95 0.55 0.15 0.55"
    g = [f'<body name="pod_bucket" pos="{x} {y} {z}"><freejoint name="pod_bucket_free"/>'
         f'<geom name="bucket_floor" class="item" type="cylinder" size="{r} {t}" pos="0 0 {t}" mass="0.1" rgba="{col}"/>']
    for i in range(k):
        a = 2 * np.pi * i / k
        g.append(f'<geom class="item" type="box" size="{t} {half:.5f} {BUCKET_H / 2}" mass="0.012" rgba="{col}" '
                 f'pos="{r * np.cos(a):.5f} {r * np.sin(a):.5f} {BUCKET_H / 2 + t}" euler="0 0 {a:.5f}"/>')
    g.append("</body>")
    for i in range(n):  # layers of 5, well apart, then they fall
        a, rr = 2 * np.pi * (i % 5) / 5 + 0.4 * (i // 5), 0.065
        q = rng.normal(size=4) * [1, 0.25, 0.25, 1]
        q /= np.linalg.norm(q)
        g.append(f'<body name="pod_{i}" pos="{x + rr * np.cos(a):.4f} {y + rr * np.sin(a):.4f} {z + 0.04 + 0.05 * (i // 5):.4f}" '
                 f'quat="{scene._f(q)}"><freejoint name="pod_{i}_free"/>'
                 f'<geom class="item" type="box" size="{scene._f(POD)}" mass="{POD_MASS}" friction="0.6 0.005 0.0005" '
                 f'rgba="{("0.2 0.45 0.9 1", "0.95 0.95 0.97 1", "0.2 0.75 0.5 1")[i % 3]}"/></body>')
    return "".join(g)


def door_mesh_without_pan(path: str) -> str:
    """The door's drawing less the flat middle of its inside, where the cup is let in."""
    from pathlib import Path

    out = Path(path).with_name("door_open_pan.obj")
    if out.exists():
        return str(out)
    lines = Path(path).read_text().splitlines()
    v = np.array([[float(a) for a in ln.split()[1:4]] for ln in lines if ln.startswith("v ")])
    keep = []
    for ln in lines:
        if ln.startswith("f "):
            p = v[[int(t.split("/")[0]) - 1 for t in ln.split()[1:]]]
            if (np.abs(p[:, 1] + 0.2434) < 5e-4).all() and (np.abs(p[:, 0]) < 0.235).all() and (np.abs(p[:, 2]) < 0.262).all():
                continue
        keep.append(ln)
    tmp = out.with_suffix(f".{np.random.default_rng().integers(1 << 30)}.part")
    tmp.write_text("\n".join(keep) + "\n")
    tmp.replace(out)
    return str(out)


# ------------------------------------------------------------------------------ logic
@dataclass
class Machine:
    """What the machine itself does: door latch, lid catch, button presses, running or not.

    `update` runs after every simulation step; `attach(ctrl)` sees to that."""

    m: mujoco.MjModel
    d: mujoco.MjData
    state: str = "off"  # "off", "awake" (one press), "shut me" (top button: started, door still open), "running", "finished"
    lid_latched: bool = False
    presses: list = field(default_factory=list)  # times of the presses
    log: list = field(default_factory=list)  # (time, what happened)
    _down: bool = False
    _released: float = -np.inf

    def __post_init__(self):
        m = self.m
        self.q = {n: m.joint(n).qposadr[0] for n in ("door_hinge", "lid_slide", "start_button", "lower_rack_slide",
                                                     "upper_rack_slide")}
        self.v = {n: m.joint(n).dofadr[0] for n in ("door_hinge", "lid_slide")}
        self.pods = [b for b in range(m.nbody) if m.body(b).name.startswith("pod_") and m.body(b).name[4:].isdigit()]
        self._was_shut = self.door_shut
        self.update()

    def attach(self, ctrl):
        before = ctrl.on_step

        def step(m, d):
            self.update()
            if before:
                before(m, d)

        ctrl.on_step = step
        return self

    # ---- what a sensor in the machine, or an eye, could tell
    def angle(self) -> float:
        return float(self.d.qpos[self.q["door_hinge"]])

    @property
    def door_shut(self) -> bool:
        return self.angle() < np.radians(0.6)

    def rack(self, name: str) -> float:
        """Slide position of "lower" or "upper": 0 in, scene.RACK_OUT_Q out."""
        return float(self.d.qpos[self.q[f"{name}_rack_slide"]])

    def pod_in_cup(self) -> str | None:
        """Name of a pod lying inside the cup, below the lid, or None."""
        s, d = shape(), self.d
        b = self.m.body("dw_door_body").id
        R = d.xmat[b].reshape(3, 3)
        for p in self.pods:
            x, y, z = R.T @ (d.xpos[p] - d.xpos[b])
            top = y + np.abs(R.T @ d.xmat[p].reshape(3, 3))[1] @ POD
            if abs(x) < CUP_X and abs(z - s.cup_z) < CUP_Z and top < s.inner + 0.001:
                return self.m.body(p).name
        return None

    # ---- physics that isn't in the model file
    def update(self):
        d = self.d
        q = self.angle()
        # latch: resists between LATCH_FROM and LATCH_AT, pulls shut below that
        if q < LATCH_AT:
            tau = -LATCH_OPEN * min(1.0, 0.4 + 0.6 * q / (0.5 * LATCH_AT))
        elif q < LATCH_FROM:
            tau = LATCH_CLOSE * np.sin(np.pi * (q - LATCH_AT) / (LATCH_FROM - LATCH_AT))
        else:
            tau = 0.0
        if q > np.radians(80):  # the simulated rack hangs on its slide, so its weight is added here
            from . import scene

            tau += RACK_ON_DOOR * np.clip(self.rack("lower") / scene.RACK_OUT_Q, 0, 1)
        d.qfrc_applied[self.v["door_hinge"]] = tau
        lid = float(d.qpos[self.q["lid_slide"]])
        if not self.lid_latched and lid > -0.0006:
            self.lid_latched = True
            self._note("lid clicked shut" + ("" if self.pod_in_cup() else " (no pod inside)"))
        d.qfrc_applied[self.v["lid_slide"]] = LID_HOLD if self.lid_latched else -(LID_CLICK if lid > -0.003 else LID_SPRING)
        if self.door_shut != self._was_shut:
            self._was_shut = self.door_shut
            self._note("door latched" if self.door_shut else "door opened")
            if not self.door_shut and self.state in ("running", "awake"):
                self.state = "off"
        self._button()

    def _button(self):
        p, t = float(self.d.qpos[self.q["start_button"]]), self.d.time
        if self._down and p < BUTTON_OFF:
            self._down, self._released = False, t
        elif not self._down and p > BUTTON_ON:
            self._down = True
            gap = t - self._released
            if self.presses and gap < MIN_GAP:
                self._note("button bounced, not counted")
                return
            self.presses.append(t)
            if self.state == "awake" and gap <= MAX_GAP:
                if button_on_top():
                    self.state = "shut me"
                    self._note(f"second press after {gap:.2f} s: waiting for the door")
                elif self.door_shut:
                    self.state = "running"
                    self._note(f"second press after {gap:.2f} s: running")
                else:
                    self.state = "off"
                    self._note("second press with the door open: not started")
            elif self.state not in ("running", "shut me"):
                self.state = "awake"
                self._note("first press")
        if self.state == "shut me":
            if self.door_shut:
                self.state = "running"
                self._note(f"door shut {t - self.presses[-1]:.1f} s after the second press: running")
            elif t - self.presses[-1] > CLOSE_WITHIN:
                self.state = "off"
                self._note("door not shut in time: not started")
        if self.state == "awake" and not self._down and t - self._released > MAX_GAP:
            self.state = "off"
            self._note("no second press in time: off again")

    def _note(self, what):
        self.log.append((round(float(self.d.time), 2), what))

    # ---- jumps in time
    def set(self, door: float | None = None, lower: float | None = None, upper: float | None = None,
            lid_shut: bool | None = None):
        """Put parts somewhere at once. Dishes standing in a rack move with it."""
        m, d = self.m, self.d
        for name, q in (("lower", lower), ("upper", upper)):
            if q is not None:
                move_rack(m, d, name, q, dishes_in(m, d, name))
        if door is not None:
            d.qpos[self.q["door_hinge"]] = door
        if lid_shut is not None:
            d.qpos[self.q["lid_slide"]] = 0.0 if lid_shut else -LID_TRAVEL
            self.lid_latched = lid_shut
        mujoco.mj_forward(m, d)
        self._was_shut = self.door_shut
        self.update()

    def finish_wash(self):
        """The end of a run: the pod is used up and its lid has sprung open."""
        m, d = self.m, self.d
        pod = self.pod_in_cup()
        if pod:
            a = m.joint(f"{pod}_free").qposadr[0]
            d.qpos[a:a + 3] = [3.0, 3.0, POD[2]]
            d.qvel[m.joint(f"{pod}_free").dofadr[0]:][:6] = 0
        self.set(lid_shut=False)
        self.state = "finished"
        self._note("run finished, lid open")


def dishes_in(m, d, rack: str) -> list[int]:
    """Free bodies (dishes, the loose cutlery basket) standing in a rack."""
    b = m.body(f"{rack}_rack").id
    out = []
    for i in range(1, m.nbody):
        j = m.body_jntadr[i]
        if j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            p = d.xipos[i] - d.xpos[b]
            if abs(p[0]) < 0.28 and abs(p[1]) < 0.28 and -0.02 < p[2] < 0.30:
                out.append(i)
    return out


def move_rack(m, d, rack: str, q: float, dishes) -> None:
    """Set a rack's slide position in d.qpos, and the given dishes with it (no mj_forward)."""
    a = m.joint(f"{rack}_rack_slide").qposadr[0]
    dy = q - d.qpos[a]
    d.qpos[a] = q
    for i in dishes:
        d.qpos[m.jnt_qposadr[m.body_jntadr[i]] + 1] += dy
