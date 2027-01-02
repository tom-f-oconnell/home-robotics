"""A kitchen counter with a sink, things standing about on it, a box of fresh rags, and a hamper for the used ones."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "sim", REPO / "sim" / "rooms", REPO / "robot", REPO / "robot" / "aharobot"):
    sys.path.insert(0, str(p))

import items as rooms  # noqa: E402  (sim/rooms/items.py)
from homebot.core import Check  # noqa: E402
from homebot.home_objects import Home  # noqa: E402
from homebot.simple_env import OPTION, Rect, SimpleEnv, common_checks, make_context  # noqa: E402
from household import cloth, sink, sink_wash  # noqa: E402
from household.shapes import cup_geoms, v  # noqa: E402

PROXIES = (
    "a rag is a stiff fold between the fingers with two loose ends of flat links: no creasing, stretching or slipping cloth (sim/household/cloth.py)",
    "water is counted, not simulated as a fluid: how much a rag holds, leaves behind and lets go is assumed",
    "dirt is not simulated: a spot counts as wiped once the rag was pressed over it",
    "things on the counter are plain shapes of ordinary sizes and weights",
)
N_RAGS = 4
CABINET = 0.02  # m: the cabinet's front lies this far behind the top's edge. The base and its cover are low: they would meet the cabinet, not the top
STAND = (0.050, 0.13)  # m, half: the stand for the box of fresh rags
RAGS = tuple(f"rag_{i + 1}" for i in range(N_RAGS))
SIDE = dict(left=(-1.2, -sink.SINK_X), right=(sink.SINK_X, 1.2))  # the two stretches of counter beside the sink
ENDS = dict(left=-1.2, right=1.2)
CELL = 0.005
F_MIN = 2.0  # N: lighter than this doesn't count as wiping (on 9 cm2 that is 2 kPa)
FILM = 5.0  # g/m2 left behind by a rag with its own weight of water in it, in proportion to how wet it is. ASSUMED

# id: (name, kg, size (x, y, z), shape, colour, kind). kind: loose = moves about; else the reason why it stays
THINGS = {
    "mug": ("mug", 0.33, (0.082, 0.082, 0.095), "cup", "0.85 0.3 0.25 1", "loose"),
    "salt": ("salt shaker", 0.12, (0.045, 0.045, 0.09), "cylinder", "0.9 0.9 0.95 1", "loose"),
    "pepper": ("pepper mill", 0.20, (0.052, 0.052, 0.14), "cylinder", "0.25 0.15 0.1 1", "loose"),
    "oil": ("olive oil bottle", 0.75, (0.066, 0.066, 0.24), "cylinder", "0.45 0.5 0.15 1", "loose"),
    "spice_tin": ("spice tin", 0.10, (0.07, 0.05, 0.08), "box", "0.8 0.55 0.15 1", "loose"),
    "toaster": ("toaster", 1.5, (0.28, 0.17, 0.19), "box", "0.7 0.7 0.73 1", "hot_or_plugged_in"),
    "knife_block": ("knife block", 2.6, (0.11, 0.17, 0.23), "box", "0.5 0.33 0.18 1", "too_heavy"),
}


def layout(seed: int) -> dict:
    """Seed 0 is the plain one. The fixed things stand at the back, the loose ones anywhere on the free counter."""
    rng = np.random.default_rng(seed)
    j = (lambda s: 0.0) if seed == 0 else (lambda s: float(rng.uniform(-s, s)))
    lever = 1 if seed % 2 == 0 else -1
    box = [lever * (1.285 + j(0.01)), 0.27 + j(0.04), sink.TOP]  # on a narrow stand beside the counter: on the counter it kept 6% of it from being wiped
    at = {"toaster": [-lever * (0.95 + j(0.06)), 0.50 + j(0.02), j(0.1)], "knife_block": [lever * (0.50 + j(0.05)), 0.51 + j(0.02), j(0.1)]}
    if seed == 0:
        at |= {"mug": [-0.55, 0.20, 0.0], "salt": [0.80, 0.40, 0.0], "pepper": [0.72, 0.42, 0.0], "oil": [-0.45, 0.45, 0.0], "spice_tin": [0.60, 0.18, 0.3]}
    else:
        for k in ("oil", "mug", "pepper", "salt", "spice_tin"):
            for _ in range(500):
                x = float(rng.uniform(0.38, 1.08) * rng.choice((-1, 1)))
                p = [x, float(rng.uniform(0.10, 0.48)), float(rng.uniform(-np.pi, np.pi))]
                gap = lambda q, a: np.hypot(p[0] - q[0], p[1] - q[1]) - max(THINGS[a][2][:2]) / 2 - max(THINGS[k][2][:2]) / 2  # noqa: E731,B023
                if all(gap(q, a) > 0.045 for a, q in at.items()) and not (abs(x - lever * 1.13) < 0.14) and np.hypot(x + lever * sink_wash.SOAP_X, p[1] - sink_wash.SOAP_Y) > 0.13:
                    at[k] = p
                    break
    return dict(lever_side=lever, soap_side=-lever, rag_box=box, at=at, start=[j(0.4), -1.1 + j(0.15), np.pi / 2 + j(0.4)], hamper=[-2.1, -0.6, 0.0])


def _thing(k, x, y, yaw):
    name, kg, size, shape, rgba, kind = THINGS[k]
    look = f'rgba="{rgba}" friction="0.6 0.005 0.0001" condim="4"'
    h = size[2]
    if shape == "cup":
        g = cup_geoms(k, size[0] / 2, h, wall=0.004, floor=0.006, n=12, mass=kg, rgba=rgba, friction="0.6 0.005 0.0001")
    elif shape == "cylinder":
        g = f'<geom name="{k}_g" type="cylinder" size="{size[0] / 2} {h / 2}" pos="0 0 {h / 2}" mass="{kg}" {look}/>'
    else:
        g = f'<geom name="{k}_g" type="box" size="{v(np.array(size) / 2)}" pos="0 0 {h / 2}" mass="{kg}" {look}/>'
    free = f'<freejoint name="{k}_free"/>' if kind == "loose" else ""
    return f'<body name="{k}" pos="{x:.4f} {y:.4f} {sink.TOP + (0.0005 if free else 0)}" quat="{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}">{free}{g}</body>'


def build(lay, more="") -> str:
    b, h = lay["rag_box"], lay["hamper"]
    return f"""<mujoco model="counter_wiping">
<compiler angle="degree"/>{OPTION}
<size memory="300M"/>
<visual><global offwidth="1280" offheight="960"/><headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/><quality shadowsize="4096"/></visual>
<asset><texture name="floor" type="2d" builtin="checker" rgb1="0.72 0.62 0.5" rgb2="0.69 0.59 0.47" width="200" height="200"/>
<material name="floor" texture="floor" texrepeat="12 12"/></asset>
<worldbody>
<light pos="0 -1.5 3" dir="0 0.4 -1" diffuse="0.5 0.5 0.5"/>
<geom name="floor" type="plane" size="5 5 0.1" material="floor" friction="1 0.01 0.001"/>
<geom name="wall" type="box" size="2.2 0.03 1.2" pos="0 {sink.DEPTH + 0.03} 1.2" rgba="0.9 0.9 0.87 1"/>
{sink.counter(lever_side=lay["lever_side"])}
<body name="counter_inside">{cloth.solid_front(-1.2, -sink.SINK_X, sink.TOP, sink.DEPTH, "inside_left")}{cloth.solid_front(sink.SINK_X, 1.2, sink.TOP, sink.DEPTH, "inside_right")}
{cloth.solid_front(-sink.SINK_X, sink.SINK_X, sink.TOP, sink.SINK_Y[0], "inside_front")}</body>
<geom name="rag_stand" type="box" size="{v(STAND[0], STAND[1], b[2] / 2)}" pos="{v(b[0], b[1], b[2] / 2)}" rgba="0.75 0.72 0.66 1"/>
{cloth.box("rag_box", b, 0.0, N_RAGS, rgb=sink_wash.GREEN)}
{"".join(cloth.rag(r, cloth.in_slot(b, 0.0, N_RAGS, i), rgba=cloth.COLOURS["soap" if i % 2 == 0 else "water"]) for i, r in enumerate(RAGS))}
{"".join(_thing(k, *p) for k, p in lay["at"].items())}
{sink_wash.soap_bottle(lay["soap_side"], lay["soap_side"] * sink_wash.SOAP_X, sink_wash.SOAP_Y)}
{rooms.container_xml("laundry_hamper", h[0], h[1], h[2], (0.20, 0.17), 0.50)}
{more}
<body name="view" pos="0 0.3 0.9"/>
<camera name="overview" pos="-1.4 -2.0 2.1" mode="targetbody" target="view" fovy="55"/>
<camera name="above" pos="0 0.1 2.6" mode="targetbody" target="view" fovy="58"/>
<camera name="sink_cam" pos="-0.55 -0.45 1.45" mode="targetbody" target="sink_view" fovy="45"/><body name="sink_view" pos="0 0.33 1.05"/>
</worldbody><contact>{cloth.no_self_contact(RAGS)}</contact></mujoco>"""


class Tally:
    """Which spots of the counter were wiped, by which rag, how hard it was pressed, and how much water was left. A hook."""

    def __init__(self, env, kinds, every=5):
        m = env.model
        self.m, self.d, self.every, self.k, self.env = m, env.data, every, 0, env
        self.x = np.arange(-1.2 + CELL / 2, 1.2, CELL)
        self.y = np.arange(CELL / 2, sink.DEPTH, CELL)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")
        self.top = ~((np.abs(self.X) < sink.SINK_X) & (self.Y > sink.SINK_Y[0]) & (self.Y < sink.SINK_Y[1]))  # the sink is no counter
        self.wiped = {k: np.zeros(self.X.shape, bool) for k in kinds}
        self.film = np.zeros(self.X.shape)  # g/m2 left
        self.kinds, self.z = kinds, sink.TOP
        self.kind_of = {}  # rag -> which pass it does, set when it is made wet
        self.rag_of = {m.body(b).id: r for r in RAGS for b in cloth.links(r)}
        self.pressed = {m.geom(f"{r}_bunch").id for r in RAGS}  # the part under the fingertips
        self.counter = {i for i in range(m.ngeom) if m.geom_bodyid[i] == m.body("counter").id}
        self.finger = {m.body(f"link_{s}7{f}").id: s for s in "rl" for f in "rl"}
        self.force, self.pressed_s, self.area = [], 0.0, {k: 0.0 for k in kinds}
        self.now = {}  # rag -> N pressing now

    def held_by(self, r):
        h = self.env.props.get("held") or {}
        return next((s for s, it in h.items() if it == r), None)

    def __call__(self, m, d):
        self.k += 1
        if self.k % self.every:
            return
        got, f6 = {}, np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 not in self.counter and g2 not in self.counter:
                continue
            o = g2 if g1 in self.counter else g1
            b = m.geom_bodyid[o]
            if o not in self.pressed or abs(c.frame[2]) < 0.7 or c.pos[2] < self.z - 0.01:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            F, P = got.get(self.rag_of[b], (0.0, []))
            got[self.rag_of[b]] = (F + f6[0], P + [(c.pos[:2].copy(), f6[0])])
        self.now = {r: F for r, (F, _) in got.items()}
        for r, (F, P) in got.items():
            kind = self.kind_of.get(r)
            if F < F_MIN or kind is None:
                continue
            R = d.xmat[m.body(r).id].reshape(3, 3)
            w = R[:2, 0] / max(np.linalg.norm(R[:2, 0]), 1e-6)  # along a fingertip's width
            u = np.array([-w[1], w[0]])  # the way the fingers open
            mid = d.xpos[m.body(r).id][:2]  # the fingers hold it in its middle
            a, b = min(q @ u for q, _ in P), max(q @ u for q, _ in P)  # as far as it touches
            dx, dy = self.X - mid[0], self.Y - mid[1]
            at = self.X * u[0] + self.Y * u[1]
            on = (np.abs(dx * w[0] + dy * w[1]) < cloth.PRESSED_W / 2) & (at > a - 0.005) & (at < b + 0.005)  # the roll, squeezed by 2 mm, lies flat on 1 cm
            on &= self.top
            new = on & ~self.wiped[kind]
            self.wiped[kind] |= on
            self.force.append(F)
            self.pressed_s += m.opt.timestep * self.every
            if new.any():
                water = self.env.props["rags"]
                want = FILM * water.damp(r)[1]
                a = new.sum() * CELL**2
                left = water.take(r, want * a)
                self.film[new] = left / a  # the later rag's film takes the place of the earlier one's

    def share(self, kind, region=None):
        r = self.top if region is None else self.top & region
        return float(self.wiped[kind][r].mean())

    def under(self, m, d):
        """Cells that something fixed stands on: nobody can wipe there."""
        out = np.zeros(self.X.shape, bool)
        for k in ("rag_box", *(t for t, q in THINGS.items() if q[5] != "loose")):
            b = m.body(k).id
            p, R = d.xpos[b], d.xmat[b].reshape(3, 3)
            half = (cloth.WIDTH / 2 + 0.009, N_RAGS * cloth.PITCH / 2) if k == "rag_box" else np.array(THINGS[k][2][:2]) / 2
            a = (self.X - p[0]) * R[0, 0] + (self.Y - p[1]) * R[1, 0]
            b_ = (self.X - p[0]) * R[0, 1] + (self.Y - p[1]) * R[1, 1]
            out |= (np.abs(a) < half[0]) & (np.abs(b_) < half[1])
        p = d.xpos[m.body("soap_bottle").id]
        return out | (np.hypot(self.X - p[0], self.Y - p[1]) < 0.032)


def setup(seed, run_dir=None, extra=None):
    """extra: more furniture in the same room, as sim/dusting/damp.py has it: dict(xml, footprints, entries, loose, start)."""
    lay, extra = layout(seed), extra or {}
    env = SimpleEnv(build(lay, extra.get("xml", "")), start=lay["start"], seed=seed, robot_parts=[cloth.used_tub], footprints=[Rect((0, 1.0 + CABINET / 2), (1.2, 1.0 - CABINET / 2)), Rect((0, 1.63), (2.2, 1.0)), Rect(lay["hamper"][:2], (0.20, 0.17)), Rect(lay["rag_box"][:2], STAND), *extra.get("footprints", ())])
    q = env.model.joint("tap_lever").qposadr[0]

    def flow():
        f = np.clip((env.data.qpos[q] - 0.05) / (sink.LEVER_MAX - 0.05), 0, 1)
        return float(f * sink.FLOW_MAX)

    cloth.Grip(env, RAGS)
    cloth.meets_room(env.model, "base_link", blocks=[f"{p}_{s}" for p in ("counter", "cabinet") for s in ("left", "right", "front")])
    w = cloth.Water(env, RAGS, outlet=sink.OUTLET, flow=flow, sink_z=sink.TOP - sink.SINK_DEPTH)
    cloth.Soap(env, w, "soap_pump", [-lay["soap_side"] * 0.065, 0.0, -0.045])
    w.in_sink = lambda p: abs(p[0]) < sink.SINK_X and sink.SINK_Y[0] < p[1] < sink.SINK_Y[1]
    t = env.props["tally"] = Tally(env, ("soap", "water"))
    env.hooks.append(t)
    tops = [dict(id=f"counter_{s}", name=f"kitchen counter, {s} of the sink", kind="surface", sim_body="counter", uses=["put things on"],
                 location=dict(place="kitchen", pos=[0, 0, 0], known=True), on_same_top=[f"counter_{o}" for o in SIDE if o != s],
                 top=dict(center=[(a + b) / 2, sink.DEPTH / 2, sink.TOP], half_size=[(b - a) / 2, sink.DEPTH / 2], yaw=0.0,
                          fronts=[(-sink.SINK_X, 0.0, sink.SINK_Y[0]) if s == "left" else (0.0, sink.SINK_X, sink.SINK_Y[0])])) for s, (a, b) in SIDE.items()]
    h = lay["hamper"]
    entries = [rooms.container_entry("laundry_hamper", "laundry hamper", *h[:2], h[2], (0.20, 0.17), 0.50)]
    entries += [cloth.item(r, location=dict(place="rag box", pos=cloth.in_slot(lay["rag_box"], 0.0, N_RAGS, i), yaw_deg=0.0, known=True)) for i, r in enumerate(RAGS)]
    for k, (name, kg, size, _, rgba, kind) in THINGS.items():
        e = dict(id=k, name=name, kind="loose" if kind == "loose" else "fixture", size_m=list(size), mass_kg=kg, sim_body=k, uses=[name],
                 location=dict(frame="world", known=True, pos=[*lay["at"][k][:2], sink.TOP], yaw_deg=float(np.degrees(lay["at"][k][2]))),
                 looks=dict(rgb=[round(255 * float(c)) for c in rgba.split()[:3]], limp=False, length=None, hollow=k == "mug"))
        if THINGS[k][3] != "box":
            e["round"] = True
        if kind != "loose":
            e["stays"] = kind
        entries.append(e)
    entries.append(dict(id="rag_box", name="box of fresh rags", kind="fixture", sim_body="rag_box", stays="fixed", size_m=[cloth.WIDTH + 0.018, N_RAGS * cloth.PITCH, cloth.BOX_H],
                        location=dict(known=True, pos=lay["rag_box"], yaw_deg=0.0), rags=list(RAGS), uses=["fresh rags"]))
    entries.append(dict(id="used_rags", name="tub for used rags on the robot's tray", kind="fixture", sim_body="used_rags", stays="fixed", size_m=[2 * cloth.USED_HALF[0], 2 * cloth.USED_HALF[1], cloth.USED_H],
                        location=dict(known=True, pos=[0, 0, 0]), holds=cloth.USED_N, uses=["used rags until they go into the hamper"]))
    side, sw = lay["soap_side"], sink_wash
    entries.append(dict(id="soap_bottle", name="pump bottle of dish soap", kind="fixture", sim_body="soap_bottle", stays="fixed", size_m=[0.064, 0.064, sw.PUMP_H],
                        location=dict(known=True, pos=[side * sw.SOAP_X, sw.SOAP_Y, sink.TOP]), spout=[-side * 0.065, 0.0, sw.PUMP_H - 0.045], pump_h=sw.PUMP_H, pump_travel=sw.PUMP_TRAVEL, uses=["a squirt of soap"]))
    loose = [k for k, q in THINGS.items() if q[5] == "loose"] + list(extra.get("loose", ()))
    entries += extra.get("entries", ())
    ctx = make_context(env, sink.items(lay["lever_side"]) + tops + entries, run_dir, cameras=("overview", "above", "sink_cam"), video_cams=("overview", "above", "sink_cam"),
                       loose=loose, layout=lay, tracked=loose)
    env.props["held"] = ctx.memory.setdefault("held", {})
    ctx.world.joint_deg = ctx.truth.joint_deg = lambda item: float(np.degrees(env.data.qpos[env.model.joint(ctx.tools.get(item)["sim_joint"]).qposadr[0]]))
    env.robot.wait(0.5)
    ctx.memory["home"] = Home(Path(run_dir) / "home" if run_dir else tempfile.mkdtemp(prefix="home_"))  # the household's map: what was wiped around is flagged there
    ctx.memory["stood_at"] = {k: (ctx.truth.pose(k)[0].copy(), ctx.truth.pose(k)[1].copy()) for k in loose}  # for the final check only
    if env.belief is not None:
        _by_camera(ctx, env, seed, loose)
    return ctx, env, ctx.rec


def _looks_like(rgba):
    """A test for pixels of a thing of this colour, in light or in shade: by its hue if it has one, else by how dark or how neutral it is."""
    import cv2

    lab = lambda x: cv2.cvtColor(np.asarray(x, np.float32) / 255, cv2.COLOR_RGB2LAB)  # noqa: E731
    L, *ab = lab(255 * np.array([[[float(q) for q in rgba.split()[:3]]]]))[0, 0]
    ab, strong = np.array(ab), np.hypot(*ab)

    def colour(rgb):
        q = lab(rgb)
        c = np.hypot(q[..., 1], q[..., 2])
        if L < 25:  # nearly black
            return q[..., 0] < 22
        if strong > 20:
            along = (q[..., 1] * ab[0] + q[..., 2] * ab[1]) / strong
            return (along > 0.45 * strong) & (along > 0.94 * c) & (q[..., 0] < L + 15)
        return (np.hypot(q[..., 1] - ab[0], q[..., 2] - ab[1]) < 4.5) & (q[..., 0] > 0.55 * L)

    return colour


def _again(w, find):
    """What the robot's own arms hide of a thing depends on where it is: fit it again from where it was found, until it stays put. Then
    from close by its edges, which say more exactly how far away it is than a patch of colour does, if they can be made out and agree with it. From
    1.8 m they moved a mug that the colour had within 1 mm (0.04 in) by 26 mm (1 in)."""
    def fn(frames, item, guess):
        got = find(frames, item, guess)
        for _ in range(4):
            if got is None or np.linalg.norm(got[0] - guess[0]) < 0.003:
                break
            guess = got
            got = find(frames, item, guess)
        if got is None:
            return None
        w.place(item, *got)  # the edges are compared with the robot's map
        near = np.linalg.norm(got[0] - frames[0].pos) < 1.0
        edges = w._by_shape(frames[0], item, got, (0.02, 0.02, np.radians(6))) if near else None
        if edges is not None and np.linalg.norm(edges[0] - got[0]) > 0.012:
            edges = None
        find.log.append("edges" if edges is not None else "no edges")
        return edges or got

    fn.size, fn.log = find.size, find.log
    return fn


def _by_camera(ctx, env, seed, loose):
    """The robot starts from a map that is some cm out: the rag box and the soap by 1.5 cm, loose things by 3 cm. Then it has to look."""
    from homebot import looking
    from homebot.eyes import ColourFinder

    w, lay = ctx.world, ctx.memory["layout"]
    w.joint_deg = lambda item: float(np.degrees(w.b.joint[ctx.tools.get(item)["sim_joint"]]))  # where its own hand left it
    rng = np.random.default_rng([seed, 7])
    for k in loose:
        w.place(k, *ctx.memory["stood_at"][k])
        w.mislay(k)
    green_box = sink_wash.find_tub(w, "rag_box", lambda: [b for r in RAGS if r not in ctx.memory.get("rags_out", ()) for b in cloth.links(r)])
    slot = {r: np.array(cloth.in_slot([0, 0, 0], 0.0, N_RAGS, i)) for i, r in enumerate(RAGS)}

    def rag_by_its_box(frames, item, guess):
        """Cloth has no outline to go by, the box has: a rag still in it stands in its slot."""
        if item not in slot or item in ctx.memory.get("rags_out", ()):
            return None
        got = green_box(frames, "rag_box", w.pose("rag_box"))
        if got is None:
            return None
        looking._place(ctx, "rag_box", *got)
        p, R = w.pose("rag_box")
        return p + R @ slot[item], R

    rag_by_its_box.size = green_box.size
    for k in loose:  # too few edges to go by when they stand 5 cm off, but the household's list says what colour they are
        w.finders[k] = _again(w, ColourFinder(w, k, _looks_like(THINGS[k][4]), most_px=6.0, reach=0.16))
    for name in ("rag_box", "soap_bottle"):
        w.b.believe(name, *(np.array((0.015, 0.015, 0.03)) * rng.standard_normal(3)))
    p, R = w.pose("rag_box")
    for r in RAGS:
        w.place(r, p + R @ slot[r], R)
        w.finders[r] = rag_by_its_box


# ------------------------------------------------------------------ final checks
def _covered(kind):
    def fn(ctx):
        t = ctx.memory["env"].props["tally"]
        free = ~t.under(t.m, t.d)
        a = {"share_of_free_counter": round(t.share(kind, free), 3), "share_of_all": round(t.share(kind), 3)}
        return Check(f"wiped_{kind}", a["share_of_free_counter"] >= 0.75, a, 0.75, "sim_state", "counter that nothing fixed stands on, pressed with 2 N (0.4 lbf) or more",
                     real_robot="a wipeable marker or UV powder on the counter, and a picture before and after")
    return fn


def _back(ctx):
    out = {}
    for k, (p, R) in ctx.memory["stood_at"].items():
        q, Q = ctx.truth.pose(k)
        out[k] = dict(mm=round(1e3 * float(np.linalg.norm(q - p))), upright=bool(Q[2, 2] > 0.95))
    return Check("things_back", all(o["mm"] < 30 and o["upright"] for o in out.values()), out, 30, "sim_state", "distance from where each loose thing stood, and standing", real_robot="head camera")


def _water(ctx):
    w = ctx.memory["env"].props["rags"]
    return Check("no_drips", w.dripped["elsewhere"] < 2.0, {k: round(x, 1) for k, x in w.dripped.items()}, 2.0, "sim_state", "ml that fell outside the sink", real_robot="camera: no puddles")


def _rags(ctx):
    w = ctx.memory["env"].props["rags"]
    used = [r for r in RAGS if w.ml(r) > 0]
    where = {r: bool(ctx.truth.inside(r, "laundry_hamper")) for r in used}
    return Check("used_rags_in_hamper", bool(used) and all(where.values()), where, "all", "sim_state", real_robot="head camera looks into the hamper")


def _tap(ctx):
    a = float(np.degrees(ctx.memory["env"].data.joint("tap_lever").qpos[0]))
    return Check("tap_shut", a < 3, round(a, 1), 3, "sim_state", real_robot="camera: no stream under the outlet")


CHECKS = {"wiped_soap": _covered("soap"), "wiped_water": _covered("water"), "things_back": _back, "no_drips": _water, "used_rags_in_hamper": _rags, "tap_shut": _tap, **common_checks()}
