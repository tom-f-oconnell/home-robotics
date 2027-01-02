"""Small cleaning rags: a box of fresh ones, water in them, and a tub on the robot for the used ones. MJCF text plus the count of water.

A rag is a 30 x 30 cm (12 x 12 in) microfiber cloth, folded lengthwise into a strip 7.5 cm wide and four layers thick, then doubled
over. It stands in a slot of its box with the fold up. The hand comes down over the fold, pinches it, and that is also how it wipes:
only the fold between the fingertips presses on a surface, the two loose ends trail beside it.

Rag frame: origin in the middle of the part that is gripped, z up towards the fold's ridge, x along the strip's width, y through it
(the fingers open along y). LOOSE: z of the lower edge, where the two ends hang on.

What is simulated: the gripped part is a block with a soft roll under it, the cloth that bunches up
under the fingertips and does the wiping; each loose end is three flat links that swing and twist. Water sits in each link; the tap
fills the one it falls on, what a link can't hold runs on to the next and off the end, and it evens out along the strip.
What isn't: cloth that stretches, creases or slips through the fingers, suds, dirt coming off or going back on."""

from __future__ import annotations

import mujoco
import numpy as np

from .shapes import v

DRY_G = 27.0  # 30 x 30 cm at 300 g/m2, an ordinary weight for cleaning cloths
WIDTH, GRIP_H, GRIP_T, LINK, LINKS, T = 0.075, 0.040, 0.008, 0.036, 3, 0.004
LOOSE = -GRIP_H / 2
GRIP_W = 0.040  # m: the part between the fingers; what sticks out on both sides of it folds away and is only drawn
BUNCH_R, DROP = 0.007, 0.004  # the cloth bunched up under the fingertips: a soft roll this thick, its middle this far under the gripped part. ASSUMED
HEIGHT = GRIP_H + LINK * LINKS  # as it hangs
HOLDS = 4.0  # g of water per g of cloth before it drips. ASSUMED (makers claim up to 7 or 8 when soaked)
PRESSED = 1.5  # g/g it still holds while fingers or a hand press on it: above this, pressing makes it drip. ASSUMED
EVEN_S = 4.0  # s for water to even out between neighbouring links. ASSUMED
HARD = 'solref="0.008 1"'
SQUASH = 'priority="1" solref="-1250 -12" solimp="0.95 0.95 0.001"'  # the roll has two contacts: about 2.5 N per mm. ASSUMED
LIMP = 'solref="0.02 1"'  # the loose ends; slippery too, or as stiff plates they would catch on the top and prop the hand up
MU_GRIP = 1.0  # cloth in the fingers' rubber pads. ASSUMED
TIGHT = 'solref="0.006 1" solimp="0.98 0.995 0.0005"'
MU = 0.5  # wet cloth on a counter. ASSUMED
SPREAD = 0.003  # m: how far beyond a fingertip's sides the folded rag still presses
ROOM_BIT, LOOSE_BIT = 2, 4  # the soft roll and the loose ends, see meets_room
PRESSED_W = 0.020 + 2 * SPREAD  # m wiped by one stroke outwards
COLOURS = {"soap": "0.25 0.55 0.85 1", "water": "0.95 0.8 0.35 1", "plain": "0.75 0.75 0.78 1"}


def rag(name, pos, yaw=0.0, rgba=COLOURS["plain"]) -> str:
    """A rag hanging from its fold, free to move; pos is its origin."""
    kg = DRY_G / 1000
    share = kg / (2 * GRIP_H + 2 * LINKS * LINK)  # per metre of strip
    soft = f'rgba="{rgba}" friction="{MU} 0.005 0.0001" {HARD} condim="4"'
    grip = soft.replace(f'friction="{MU}', f'friction="{MU_GRIP}').replace(HARD, TIGHT)  # not inside the f-strings below: Python 3.11 can't read that
    loose = soft.replace(f'friction="{MU}', 'priority="1" friction="0.15').replace(HARD, LIMP)
    look = f'rgba="{rgba}" contype="0" conaffinity="0" mass="0" group="1"'
    out = [f'<geom name="{name}_grip" type="box" size="{v(GRIP_W / 2, GRIP_T / 2, GRIP_H / 2 - 0.0015)}" pos="0 0 0.0015" mass="{share * 2 * GRIP_H:.5g}" {grip}/>']
    out.append(f'<geom name="{name}_bunch" type="capsule" size="{BUNCH_R} {PRESSED_W / 2 - BUNCH_R / 2}" pos="{v(0, 0, LOOSE - DROP)}" quat="0.7071068 0 0.7071068 0" mass="0" '
               f'contype="{ROOM_BIT}" conaffinity="0" {soft.replace(HARD, SQUASH)}/>')
    for s in (-1, 1):  # the strip's edges, beyond the fingers
        e = (WIDTH - GRIP_W) / 4
        out.append(f'<geom type="box" size="{v(e, GRIP_T / 2 - 0.0005, GRIP_H / 2 - 0.004)}" pos="{v(s * (GRIP_W / 2 + e), 0, 0.004)}" {look}/>')
    for s, side in ((1, "a"), (-1, "b")):
        end = ""
        for k in range(LINKS):
            at = v(0, s * T / 2, LOOSE) if k == 0 else v(0, 0, -LINK)
            out.append(f'<body name="{name}_{side}{k}" pos="{at}">')
            if k == 0:
                out.append(f'<joint name="{name}_{side}{k}t" type="hinge" axis="0 0 1" range="-35 35" limited="true" damping="0.0006" armature="2e-6"/>')
            out.append(f'<joint name="{name}_{side}{k}" type="hinge" axis="1 0 0" range="{-160 if k == 0 else -115} {160 if k == 0 else 115}" limited="true" damping="0.0006" armature="2e-6" '
                       f'stiffness="0.0008" springref="{s * 12 if k == 0 else 0}"/>'
                       f'<geom name="{name}_{side}{k}" type="box" size="{v(WIDTH / 2, T / 2, LINK / 2 - 0.001)}" pos="{v(0, 0, -LINK / 2)}" mass="{share * LINK:.5g}" contype="{LOOSE_BIT}" conaffinity="0" {loose}/>')
            end += "</body>"
        out.append(end)
    a = yaw / 2
    return f'<body name="{name}" pos="{v(pos)}" quat="{np.cos(a):.6f} 0 0 {np.sin(a):.6f}"><freejoint name="{name}_free"/>{"".join(out)}</body>'


def solid_front(x0, x1, top, depth, name) -> str:
    """A counter as the loose ends of rags meet it: one solid block in place of the parts it is made of (meets_room, blocks). As stiff plates they
    slip under the overhang of the top and ride along jammed between it and the cabinet, which pulled a rag out of the fingers once. Cloth would bend
    over the edge."""
    za, zb = top - 0.15, top
    return (f'<geom name="{name}" type="box" size="{v((x1 - x0) / 2, depth / 2, (zb - za) / 2)}" pos="{v((x0 + x1) / 2, depth / 2, (za + zb) / 2)}" '
            f'contype="0" conaffinity="{LOOSE_BIT}" group="4" mass="0"/>')


def links(name) -> list[str]:
    return [name] + [f"{name}_{s}{k}" for s in "ab" for k in range(LINKS)]


def meets_room(m, robot_root, also=("used_rags",), blocks=()):
    """Lets the soft roll and the loose ends of every rag touch everything but the robot (body robot_root and what hangs on it). Real loose ends give
    way; as stiff plates they would get jammed between a finger and the top. blocks: geoms that the loose ends pass through, as a solid_front stands in for them."""
    rob = m.body_rootid[m.body(robot_root).id]
    also = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, a) for a in also}  # parts on the robot that rags go into
    for g in range(m.ngeom):
        if m.geom_contype[g] in (ROOM_BIT, LOOSE_BIT) or m.geom(g).name.endswith("_grip"):
            continue  # another rag: loose ends pass through each other. As stiff plates they hook into each other in a heap
        if m.geom_contype[g] and m.body_rootid[m.geom_bodyid[g]] != rob or m.geom_bodyid[g] in also and m.geom_contype[g]:
            bits = ROOM_BIT if m.geom(g).name in blocks else ROOM_BIT | LOOSE_BIT
            m.geom_conaffinity[g] |= bits
            m.body_conaffinity[m.geom_bodyid[g]] |= bits  # MuJoCo looks here first


def no_self_contact(names) -> str:
    """For the scene's <contact>: a rag's own parts pass through each other."""
    out = []
    for n in names:
        L = links(n)
        out += [f'<exclude body1="{a}" body2="{b}"/>' for i, a in enumerate(L) for b in L[i + 1:]]
    return "".join(out)


# ------------------------------------------------------------------ where they are kept
PITCH, SLOT, WALL, FLOOR = 0.062, 0.016, 0.003, 0.004  # m between rags (a fingertip goes down on each side), gap of a slot, walls
BOX_H = LINK * LINKS + FLOOR - 0.014  # the fingers close above the walls


def box(name, pos, yaw, n, rgb="0.55 0.45 0.35") -> str:
    """A box with n slots, each holding one rag by its loose ends. Fixed: it is weighted or stands on rubber feet."""
    w = f'rgba="{rgb} 1" friction="0.3 0.005 0.0001"'
    hx, L = WIDTH / 2 + 0.006, n * PITCH
    g = [f'<geom name="{name}_floor" type="box" size="{v(hx + WALL, L / 2, FLOOR / 2)}" pos="0 0 {FLOOR / 2}" {w}/>']
    for s in (-1, 1):
        g.append(f'<geom name="{name}_end{s}" type="box" size="{v(WALL / 2, L / 2, BOX_H / 2)}" pos="{v(s * (hx + WALL / 2), 0, BOX_H / 2)}" {w}/>')
    for k in range(n):
        for s in (-1, 1):
            g.append(f'<geom name="{name}_w{k}{s}" type="box" size="{v(hx, WALL / 2, BOX_H / 2)}" pos="{v(0, slot_y(n, k) + s * (SLOT + WALL) / 2, BOX_H / 2)}" {w}/>')
    a = yaw / 2
    return f'<body name="{name}" pos="{v(pos)}" quat="{np.cos(a):.6f} 0 0 {np.sin(a):.6f}">{"".join(g)}</body>'


def slot_y(n, k):
    return (k - (n - 1) / 2) * PITCH


def in_slot(pos, yaw, n, k):
    """Origin of the rag standing in slot k."""
    y = slot_y(n, k)
    return [pos[0] - np.sin(yaw) * y, pos[1] + np.cos(yaw) * y, pos[2] + FLOOR + HEIGHT - GRIP_H / 2 + 0.002]


USED_AT = (-0.002, -0.211, 0.330)  # m, base frame: at the front of the tray's right wing (robot/aharobot/variants.py), which has an edge all round
USED_HALF, USED_H = (0.060, 0.057), 0.075  # m, outside
TAB = (0.018, 0.004, 0.0175)  # m, half: a flat handle standing on the tub's outer wall, for the gripper
TAB_TCP = (0.0, -(USED_HALF[1] - TAB[1]), USED_H + 0.022)  # where the point between the fingertips goes, in the tub's frame
USED_N = 2


def used_tub(spec):
    """An open, tight tub on the robot's tray for used rags, so that drips stay in it. 12 x 11.5 x 7.5 cm (4.7 x 4.5 x 3 in) with a handle on its outer
    wall: the robot tips it out over the hamper. Until the gripper has it, it is held in its place (ASSUMED: two magnets under it, or a snug recess).
    Reaching in for the rags was tried first, in tubs of four shapes: one that lay flat or leaned on a wall was often missed. Pass to SimpleEnv as
    robot_parts=[used_tub]. seat() holds and frees it."""
    body = spec.body("base_link").add_body(name="used_rags", pos=list(USED_AT))
    for n, ax in (("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1])):
        body.add_joint(name=f"used_rags_{n}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax)
    body.add_joint(name="used_rags_turn", type=mujoco.mjtJoint.mjJNT_BALL)
    t, (x, y), h = 0.0025, USED_HALF, USED_H

    def wall(name, size, pos, friction=0.4, mass=0.02):
        body.add_geom(name=f"used_{name}", type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=[0.45, 0.6, 0.55, 1], friction=[friction, 0.005, 0.0001], mass=mass)

    wall("floor", [x, y, t / 2], [0, 0, t / 2])
    for s in (-1, 1):
        wall(f"x{s}", [t / 2, y, h / 2], [s * (x - t / 2), 0, h / 2])
        wall(f"y{s}", [x, t / 2, h / 2], [0, s * (y - t / 2), h / 2])
    wall("tab", TAB, [0, -(y - TAB[1]), h + TAB[2]], friction=1.0, mass=0.01)
    e = spec.add_equality(name="used_rags_seat", type=mujoco.mjtEq.mjEQ_WELD, name1="base_link", name2="used_rags", objtype=mujoco.mjtObj.mjOBJ_BODY)
    e.solref = [0.006, 1]
    e.data[:3] = 0


def seat(m, d, on: bool):
    """Hold the tub in its place on the tray, or let the hand take it."""
    d.eq_active[m.equality("used_rags_seat").id] = on


def item(name, **more) -> dict:
    return dict(id=name, name="microfiber rag", kind="tool", sim_body=name, size_m=[GRIP_W, GRIP_T, GRIP_H], mass_kg=DRY_G / 1000,
                grasp_points=dict(top=dict(pos=[-0.006, 0, LOOSE + 0.003 + 0.015], approach=[0, 0, -1], opening=[0, 1, 0])),  # fingertips 3 mm above its lower edge
                uses=["wipe or dust a surface, dry or damp"], limits=["Machine wash, no fabric softener: it clogs the fibres."], **more)


class Water:
    """How much water each rag holds, link by link. A hook: it adds itself to env.hooks and to env.props["rags"]."""

    def __init__(self, env, names, outlet=None, flow=None, sink_z=0.71, every=5):
        """outlet: where the tap's water comes out. flow(): ml/s right now."""
        m = env.model
        self.m, self.d, self.names, self.outlet, self.flow, self.sink_z, self.every, self.k = m, env.data, list(names), outlet, flow, sink_z, every, 0
        self.ids = {n: [m.body(b).id for b in links(n)] for n in names}
        self.dry = {n: DRY_G * np.array([2 * GRIP_H] + [LINK] * (2 * LINKS)) / (2 * GRIP_H + 2 * LINKS * LINK) for n in names}
        self.g = {n: np.zeros(1 + 2 * LINKS) for n in names}
        self.m0 = {n: (m.body_mass[i].copy(), m.body_inertia[i].copy()) for n, i in self.ids.items()}
        self.soap = {n: 0.0 for n in names}  # ml
        self.dripped = {"sink": 0.0, "elsewhere": 0.0}
        self.drips = []  # (time, x, y, ml) outside the sink
        self.tap_used = 0.0
        self.in_sink = lambda p: True
        self.hand_wet = 0.0  # ml that fell on the hand higher than 55 mm above the fingertips
        env.hooks.append(self)
        env.props["rags"] = self

    def ml(self, n):
        return float(self.g[n].sum())

    def damp(self, n):
        """g of water per g of cloth, over the whole rag and in the part that wipes."""
        return float(self.g[n].sum() / DRY_G), float(self.g[n][0] / self.dry[n][0])

    def drop(self, n, ml, at):
        if ml <= 0:
            return
        if self.in_sink(at):
            self.dripped["sink"] += ml
        else:
            self.dripped["elsewhere"] += ml
            self.drips.append((round(float(self.d.time), 1), *np.round(at[:2], 3).tolist(), round(float(ml), 2)))

    def take(self, n, ml):
        """Water leaves the part that wipes (onto a surface). Returns how much there was to give."""
        got = min(ml, self.g[n][0])
        self.g[n][0] -= got
        return got

    def _hit(self, n, outlet=None):
        """Which link the stream falls on first, if any."""
        o, best = np.asarray(self.outlet if outlet is None else outlet), None
        for j, b in enumerate(self.ids[n]):
            p, R = self.d.xpos[b], self.d.xmat[b].reshape(3, 3)
            h = np.array([WIDTH / 2, (GRIP_T if j == 0 else T) / 2 + 0.003, (GRIP_H if j == 0 else LINK) / 2])
            c = p if j == 0 else p - R[:, 2] * LINK / 2
            a, e = R.T @ (o - c), R.T @ np.array([0, 0, -1.0])
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (-h - a) / e, (h - a) / e
            lo, hi = np.nanmax(np.minimum(t1, t2)), np.nanmin(np.maximum(t1, t2))
            if lo <= hi and hi > 0 and (best is None or lo < best[0]) and o[2] - lo > self.sink_z:
                best = (lo, j)
        return None if best is None else best[1]

    def __call__(self, m, d):
        self.k += 1
        if self.k % self.every:
            return
        dt = m.opt.timestep * self.every
        q = self.flow() * dt if self.flow is not None else 0.0
        self.tap_used += q
        for n in self.names:
            g, dry = self.g[n], self.dry[n]
            if q > 0:
                j = self._hit(n)
                if j is not None:
                    g[j] += q
            elif g.sum() == 0:
                continue
            # running on: from the fold down each end, and off it
            over = max(0.0, g[0] - HOLDS * dry[0])
            g[0] -= over
            for s in (0, 1):
                run = over / 2
                for k in range(LINKS):
                    j = 1 + s * LINKS + k
                    g[j] += run
                    run = max(0.0, g[j] - HOLDS * dry[j])
                    g[j] -= run
                b = self.ids[n][s * LINKS + LINKS]
                self.drop(n, run, d.xpos[b] - d.xmat[b].reshape(3, 3)[:, 2] * LINK)
            w = g / dry
            for s in (0, 1):  # evening out
                chain = [0] + [1 + s * LINKS + k for k in range(LINKS)]
                for a, b in zip(chain, chain[1:]):
                    f = (w[a] - w[b]) * min(dry[a], dry[b]) * dt / EVEN_S
                    g[a] -= f
                    g[b] += f
            if self.k % (20 * self.every) == 0:
                mass, inertia = self.m0[n]
                f = 1 + g / dry
                m.body_mass[self.ids[n]] = mass * f
                m.body_inertia[self.ids[n]] = inertia * f[:, None]


class Soap:
    """A pump bottle's soap: each press gives SQUIRT ml, onto the rag that hangs under the spout, or past it. A hook."""

    SQUIRT = 1.0  # ml, half of what a kitchen soap pump gives in a full stroke. ASSUMED

    def __init__(self, env, water, pump, spout):
        """pump: name of its joint. spout: where the soap leaves it, in the pump's body frame."""
        j = env.model.joint(pump)
        self.q, self.body, self.spout, self.water, self.down, self.missed = j.qposadr[0], j.bodyid[0], np.array(spout), water, False, 0.0
        env.hooks.append(self)
        env.props["soap"] = self

    def __call__(self, m, d):
        p = d.qpos[self.q]
        if p > 0.010 and not self.down:
            self.down, w = True, self.water
            at = d.xpos[self.body] + d.xmat[self.body].reshape(3, 3) @ self.spout
            n = next((n for n in w.names if w._hit(n, at) is not None), None)
            if n is None:
                self.missed += self.SQUIRT
            else:
                w.soap[n] += self.SQUIRT
        elif p < 0.004:
            self.down = False


class Grip:
    """Takes out a fault of the simulator. Its friction has no memory: each shake lets a light thing creep a little through closed fingers, here
    1 mm in two strokes, at a hundredth of the pull that real friction would hold. So while both fingers of a hand press on a rag's fold and the
    pull on it stays under HOLD of what friction (MU_GRIP) can take, the fold is put back where it was between them. A harder pull moves it. A hook."""

    HOLD = 0.9

    def __init__(self, env, names, every=5):
        m = env.model
        self.m, self.d, self.every, self.k = m, env.data, every, 0
        self.rags = {m.body(n).id: m.joint(f"{n}_free") for n in names}
        self.hands = {m.body(f"link_{s}7{f}").id: (s, f) for s in "rl" for f in "rl"}
        self.site = {s: m.site(f"{s}_tcp").id for s in "rl"}
        self.at = {}  # (rag, hand) -> where the rag is in the hand
        self.slips = 0  # times it was let slide
        env.hooks.append(self)

    def __call__(self, m, d):
        self.k += 1
        if self.k % self.every:
            return
        press, pull, f6 = {}, {}, np.zeros(6)
        for i in range(d.ncon):
            b = m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]
            rag, tip = (b[0], b[1]) if b[0] in self.rags else (b[1], b[0])
            if rag in self.rags and tip in self.hands:
                mujoco.mj_contactForce(m, d, i, f6)
                s, f = self.hands[tip]
                press.setdefault((rag, s), {"r": 0.0, "l": 0.0})[f] += f6[0]
                k = (rag, s)
                pull[k] = pull.get(k, 0.0) + (-1 if tip == b[1] else 1) * d.contact[i].frame.reshape(3, 3)[1:].T @ f6[1:3]
        for k in list(self.at):
            if k not in press:
                del self.at[k]
        for k, n in press.items():
            rag, s = k
            if min(n.values()) < 3.0:
                self.at.pop(k, None)
                continue
            p, R = d.site_xpos[self.site[s]], d.site_xmat[self.site[s]].reshape(3, 3)
            q = self.rags[rag].qposadr[0]
            now = R.T @ (d.xpos[rag] - p)  # not qpos, which is already one step ahead of the hand's pose
            if k not in self.at or np.linalg.norm(pull[k]) > self.HOLD * MU_GRIP * sum(n.values()):
                self.slips += k in self.at
                self.at[k] = now.copy()
                continue
            fix = self.at[k] - now
            fix[1] = 0.0  # across, the fingers themselves set it
            self.at[k][1] = now[1]
            d.qpos[q:q + 3] += R @ np.clip(fix, -0.0002, 0.0002)
