"""A pull-tab food can that can be opened and emptied, for any scene.

    import food_can
    can = food_can.can("cat_food", "3oz", pos=(0.4, 0.2, 0.93), yaw=0.3)
    xml = f"<mujoco><asset>{can.assets}</asset><worldbody>{can.body}</worldbody>{can.extra}</mujoco>"
    env.hooks.append(food_can.CanPhysics(m, can, spoon="spoon_tip"))   # call it after every physics step

Joint ranges are in degrees, MuJoCo's default (no <compiler angle="radian"/> in the scene).

The can's own frame: origin at the middle of its bottom, z up. The tab's nose is at the -x side of
the lid and its ring reaches towards +x, so the lid peels from -x to +x.

What is modelled, and how:
  tab    a rigid ring on a hinge at its nose. Lifting it takes `pop_n` at the ring until it has turned
         POP_ANGLE, when the score line breaks.
  lid    six strips joined by stiffly bending hinges. Each strip is welded to the can until the pull on
         the lid passes `tear_n`. So the lid comes off strip by strip, and only if somebody pulls hard enough.
  food   eight wedges, each stuck to the can until a spoon has gone round past it near the bottom.
         A wedge the spoon missed stays in the can when it is turned over.
The lid's strips weigh 4 g each (the real lid is lighter), because MuJoCo's welds give way under load
in proportion to how light the parts are. Real pate is one soft lump that shears; the wedges only answer "did the spoon go everywhere, and did
everything come out". Sizes: diameters 2.5 and 3.34 inches as listed for pet food can covers by
Chewy; heights are assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

SIZES = {  # outer radius, height (m), food (kg), tab length (m)
    "3oz": dict(r=0.032, h=0.038, food=0.085, tab=0.024),
    "5.5oz": dict(r=0.0425, h=0.040, food=0.156, tab=0.027),
}
WALL, FACETS, STRIPS, WEDGES = 0.002, 16, 6, 8
RIM = 0.0012  # m the rolled seam sticks out beyond the wall
SUNK = 0.003  # m the lid lies below the top of the rim
TAB_GAP = 0.002  # m under the ring's far end (ASSUMED; too thin for a robot's fingertip, enough for a hook's toe)
TAB_T = 0.0015
RIVET = 0.007  # m from the inner wall to the tab's hinge
POP_ANGLE = math.radians(35)
# Opening forces. Measured: 49.5 +- 10.3 N at most to raise the ring of an 8.5 cm can (Wenk et al. 2016, ZHAW).
# A patent (WO2009002715A2) gives standard ends about 4 lb (18 N) to pop and 10 lb (44 N) to pull.
POP_N, TEAR_N = 50.0, 45.0
BEND_NM = 0.08  # N m to bend the lid across its middle: yield stress x width x thickness^2 / 4, for 0.2 mm steel
CURL = math.radians(20)  # the tear only runs on once the torn part has been lifted this far


@dataclass
class Can:
    name: str
    size: str
    body: str
    assets: str
    extra: str
    pop_n: float
    tear_n: float
    strips: list = field(default_factory=list)
    food: list = field(default_factory=list)

    @property
    def dim(self):
        return SIZES[self.size]

    @property
    def tab(self):
        return f"{self.name}_tab"

    @property
    def lid(self):
        return self.strips[0]

    @property
    def inner_r(self):
        return self.dim["r"] - RIM - WALL

    @property
    def ring_x(self):
        """x of the middle of the ring's far bar, in the can's frame, tab flat."""
        return -self.inner_r + RIVET + self.dim["tab"]

    @property
    def panel_z(self):
        return self.dim["h"] - SUNK


def _q(yaw):
    return f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"


def can(name="cat_food", size="3oz", pos=(0, 0, 0), yaw=0.0, pop_n=POP_N, tear_n=TEAR_N, rgba="0.75 0.35 0.3 1") -> Can:
    dim = SIZES[size]
    R, h = dim["r"], dim["h"]
    ro = R - RIM
    ri = ro - WALL
    P = f'pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" quat="{_q(yaw)}"'
    c, s = math.cos(yaw), math.sin(yaw)

    def at(x, y, z):
        return f"{pos[0] + c * x - s * y:.5f} {pos[1] + s * x + c * y:.5f} {pos[2] + z:.5f}"

    steel = 'friction="0.6 0.005 0.0001" solref="0.004 1"'
    g = [f'<geom type="cylinder" size="{ri + .001:.5f} 0.0006" pos="0 0 0.0006" mass="0.008" {steel} rgba="0.8 0.8 0.82 1"/>']
    for i in range(FACETS):
        a = 2 * math.pi * i / FACETS
        half = math.tan(math.pi / FACETS)
        ca, sa = math.cos(a), math.sin(a)
        g.append(f'<geom type="box" size="{WALL / 2} {ro * half:.5f} {h / 2 - .001:.5f}" pos="{(ro - WALL / 2) * ca:.5f} {(ro - WALL / 2) * sa:.5f} {h / 2 - .001:.5f}" '
                 f'quat="{_q(a)}" mass="0.0008" {steel} rgba="{rgba}"/>')
        g.append(f'<geom name="{name}_rim{i}" type="box" size="{(WALL + RIM) / 2} {R * half:.5f} 0.0012" pos="{(R - (WALL + RIM) / 2) * ca:.5f} {(R - (WALL + RIM) / 2) * sa:.5f} {h - .0012:.5f}" '
                 f'quat="{_q(a)}" mass="0.0005" {steel} rgba="0.82 0.82 0.84 1"/>')
    out = [f'<body name="{name}" {P}><freejoint/>{"".join(g)}</body>']
    assets, extra, ex = [], [], []

    # food
    rf, z0, z1 = ri - 0.001, 0.0015, h - 0.009
    food = []
    for i in range(WEDGES):
        a0, a1 = 2 * math.pi * i / WEDGES + 0.012, 2 * math.pi * (i + 1) / WEDGES - 0.012
        am = (a0 + a1) / 2
        pts = [(0.0012 * math.cos(am), 0.0012 * math.sin(am))] + [(rf * math.cos(a), rf * math.sin(a)) for a in np.linspace(a0, a1, 4)]
        cx, cy = 0.6 * rf * math.cos(am), 0.6 * rf * math.sin(am)
        zm = (z0 + z1) / 2
        v = " ".join(f"{x - cx:.5f} {y - cy:.5f} {z - zm:.5f}" for z in (z0, z1) for x, y in pts)
        n = f"{name}_food{i}"
        food.append(n)
        assets.append(f'<mesh name="{n}" vertex="{v}"/>')
        out.append(f'<body name="{n}" pos="{at(cx, cy, zm)}" quat="{_q(yaw)}"><freejoint/>'
                   f'<geom name="{n}" type="mesh" mesh="{n}" mass="{dim["food"] / WEDGES:.5f}" friction="0.5 0.01 0.001" solref="0.01 1" '
                   f'contype="1" conaffinity="1" rgba="0.55 0.33 0.22 1"/></body>')
        extra.append(f'<weld name="stick_{n}" body1="{name}" body2="{n}" solref="0.004 1"/>')

    # lid: strip 0 is the root, the rest hang on it one after the other
    rl = ri - 0.0006
    edges = np.linspace(-rl, rl, STRIPS + 1)
    zl = h - SUNK
    strips = [f"{name}_lid{i}" for i in range(STRIPS)]
    x_rivet = -ri + RIVET
    L = dim["tab"]
    zt = TAB_GAP + TAB_T / 2
    tabg = 'friction="0.5 0.005 0.0001" solref="0.003 1" rgba="0.9 0.9 0.92 1"'
    tab = (f'<body name="{name}_tab" pos="{x_rivet - (edges[0] + edges[1]) / 2:.5f} 0 0.0004">'
           f'<joint name="{name}_tab" type="hinge" axis="0 -1 0" range="0 170" limited="true" damping="0.002" armature="6e-5" frictionloss="{pop_n * L:.4f}" solreffriction="0.004 1" solimpfriction="0.998 0.9995 0.001"/>'
           f'<geom name="{name}_ring_end" conaffinity="5" type="capsule" size="0.0014 0.0085" quat="0.707107 0.707107 0 0" pos="{L:.5f} 0 {TAB_GAP + .0014:.5f}" solimp="0.99 0.999 0.0005" mass="0.0008" {tabg}/>'
           f'<geom type="box" size="0.003 0.008 {TAB_T / 2}" pos="0.003 0 0.001" mass="0.001" {tabg}/>'
           + "".join(f'<geom type="box" size="{L / 2:.5f} 0.0013 {TAB_T / 2}" pos="{L / 2:.5f} {sy * .0088:.5f} {zt:.5f}" mass="0.0005" {tabg}/>' for sy in (-1, 1))
           + '</body>')
    body = ""
    for i in reversed(range(STRIPS)):
        xm, hx = (edges[i] + edges[i + 1]) / 2, (edges[i + 1] - edges[i]) / 2
        hy = math.sqrt(max(rl**2 - max(abs(edges[i]), abs(edges[i + 1])) ** 2, 0)) * 0.6 + math.sqrt(max(rl**2 - min(abs(edges[i]), abs(edges[i + 1])) ** 2, 0)) * 0.4
        # only the slice is seen, a round lid without seams: gaps between boxes would show a camera which way it peels
        cut = np.linspace(edges[i], edges[i + 1], 9)
        half = np.sqrt(np.maximum(rl**2 - cut**2, 1e-8))
        v = " ".join(f"{x - xm:.5f} {sy * w:.5f} {z}" for x, w in zip(cut, half) for sy in (-1, 1) for z in (-0.0004, 0.0004))
        assets.append(f'<mesh name="{strips[i]}" vertex="{v}"/>')
        geom = (f'<geom name="{strips[i]}" type="box" size="{hx - .0003:.5f} {hy:.5f} 0.0004" mass="0.004" friction="0.4 0.005 0.0001" solref="0.004 1" group="3"/>'
                f'<geom type="mesh" mesh="{strips[i]}" contype="0" conaffinity="0" mass="0" rgba="0.86 0.86 0.88 1"/>')
        if i == 0:
            head = f'<body name="{strips[0]}" pos="{at(xm, 0, zl)}" quat="{_q(yaw)}"><freejoint/>'
            body = head + geom + tab + body + "</body>"
        else:
            xp = (edges[i - 1] + edges[i]) / 2
            body = (f'<body name="{strips[i]}" pos="{xm - xp:.5f} 0 0"><joint name="{strips[i]}" type="hinge" axis="0 -1 0" pos="{-hx:.5f} 0 0" '
                    f'range="-8 80" limited="true" damping="0.002" armature="4e-6" frictionloss="{BEND_NM}" solreflimit="0.004 1" solimplimit="0.99 0.999 0.01"/>' + geom + body + "</body>")
    out.append(body)
    for i, st in enumerate(strips):
        extra.append(f'<weld name="score_{st}" body1="{name}" body2="{st}" solref="0.004 1" solimp="0.998 0.9995 0.0005"/>')
        ex.append(f'<exclude body1="{name}" body2="{st}"/><exclude body1="{name}_tab" body2="{st}"/>')
    ex.append(f'<exclude body1="{name}" body2="{name}_tab"/>')
    # neighbours in the lid chain that don't share a joint may touch when it curls; their joints keep them apart
    ex += [f'<exclude body1="{a}" body2="{b}"/>' for i, a in enumerate(strips) for b in strips[i + 1:]]
    return Can(name, size, "".join(out), "".join(assets), f'<equality>{"".join(extra)}</equality><contact>{"".join(ex)}</contact>',
               pop_n, tear_n, strips, food)


class CanPhysics:
    """What the simulator cannot do by itself: the score line breaking, and the food letting go where a
    spoon has been. Call it after every physics step."""

    HOLD_S = 0.010  # the pull has to last this long, so that a single stiff step doesn't tear the lid

    def __init__(self, m, c: Can, spoon: str | None = None, spoon_r=0.004, drag_n=4.0):
        self.c = c
        self.eq = [m.equality(f"score_{s}").id for s in c.strips]
        self.stick = {f: m.equality(f"stick_{f}").id for f in c.food}
        self.can, self.lid = m.body(c.name).id, [m.body(s).id for s in c.strips]
        self.tab_q, self.tab_dof = m.joint(c.tab).qposadr[0], m.joint(c.tab).dofadr[0]
        self.bend_q = [m.joint(s).qposadr[0] for s in c.strips[1:]]
        self.site = m.site(spoon).id if spoon else None
        self.spoon_r, self.drag = spoon_r, drag_n
        self.over = 0.0
        self.swept = np.zeros(3 * WEDGES, bool)
        self.popped_s = self.open_s = None
        self.peak_tab_n = 0.0  # largest pull on the score line so far
        self.log = []
        self._last = None

    @property
    def popped(self):
        return self.popped_s is not None

    @property
    def opened(self):
        return self.open_s is not None

    def attached(self, d):
        return [i for i, e in enumerate(self.eq) if d.eq_active[e]]

    def _pull(self, d):
        """The force with which the lid pulls on the can (N): all the strips still attached, together."""
        n, f = d.nefc, np.zeros(3)
        for e in self.eq:
            rows = np.flatnonzero((d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[:n] == e))
            if len(rows):
                f += d.efc_force[rows[:3]]
        return float(np.linalg.norm(f))

    def __call__(self, m, d):
        dt = m.opt.timestep
        if not self.popped:
            if d.qpos[self.tab_q] > POP_ANGLE:
                self.popped_s = float(d.time)
                m.dof_frictionloss[self.tab_dof] = 0.03 * self.c.pop_n * self.c.dim["tab"]
                self.log.append((round(float(d.time), 3), "popped"))
        elif not self.opened:
            i = self.attached(d)[0]  # the lid tears from the tab's side on
            f = self._pull(d)
            self.peak_tab_n = max(self.peak_tab_n, f)
            lifted = i == 0 or d.qpos[self.bend_q[i - 1]] > CURL
            self.over = self.over + dt if f > self.c.tear_n and lifted else 0.0
            if self.over >= self.HOLD_S:
                self.over = 0.0
                d.eq_active[self.eq[i]] = 0
                self.log.append((round(float(d.time), 3), f"strip {i} tore at {f:.0f} N"))
                if i == len(self.eq) - 1:
                    self.open_s = float(d.time)
        if self.site is not None:
            self._spoon(m, d)

    def _spoon(self, m, d):
        b = int(m.site_bodyid[self.site])
        d.xfrc_applied[b, :3] = 0.0
        R = d.xmat[self.can].reshape(3, 3)
        p = d.site_xpos[self.site].copy()
        loc = R.T @ (p - d.xpos[self.can])
        r = math.hypot(loc[0], loc[1])
        inside = self.opened and r < self.c.inner_r and 0 < loc[2] < self.c.dim["h"] - 0.006
        v = None if self._last is None else (p - self._last) / m.opt.timestep
        self._last = p
        if not inside:
            return
        k = int((math.atan2(loc[1], loc[0]) % (2 * math.pi)) / (2 * math.pi) * 3 * WEDGES) % (3 * WEDGES)
        w = k // 3
        if d.eq_active[self.stick[self.c.food[w]]] and v is not None:
            n = np.linalg.norm(v)
            if n > 0.005:  # stiff paste pushes back
                d.xfrc_applied[b, :3] = -self.drag * v / n * min(1.0, n / 0.02)
        if loc[2] < 0.012 and r > self.c.inner_r - self.spoon_r - 0.005:
            self.swept[k] = True
            if self.swept[3 * w:3 * w + 3].all() and d.eq_active[self.stick[self.c.food[w]]]:
                d.eq_active[self.stick[self.c.food[w]]] = 0
                self.log.append((round(float(d.time), 3), f"food {w} loose"))

    def loose(self, d):
        return [f for f, e in self.stick.items() if not d.eq_active[e]]


def item(c: Can, pos, yaw, label="can of wet cat food") -> dict:
    """Its entry for the house tool list. The tab's direction is part of the pose: a camera above sees it."""
    d = c.dim
    grip = dict(approach=[0, 0, -1], opening=[1, 0, 0])
    # `side`: the can is round, so slide_out reads its approach as a direction in the room
    return dict(id=c.name, name=label, kind="container", sim_body=c.name, size_m=[2 * d["r"], 2 * d["r"], d["h"]], mass_kg=d["food"] + 0.03,
                location=dict(place="counter", pos=list(pos), yaw_deg=math.degrees(yaw), known=True),
                grasp_points=dict(top=dict(pos=[0, 0, 0.025], **grip), side=dict(pos=[0, 0, d["h"] / 2], approach=[0, 1, 0], opening=[1, 0, 0])),
                mouth=dict(pos=[0, 0, d["h"]], radius=d["r"]), opening=dict(center=[0, 0, d["h"]], half_size=[c.inner_r, c.inner_r]), inner_radius=c.inner_r,
                tab=dict(ring=[c.ring_x, 0, c.panel_z], length=d["tab"], gap=TAB_GAP, peels_towards=[1, 0, 0]),
                uses=["feed the cat"], limits=["The lid's edge is sharp once it is off."])
