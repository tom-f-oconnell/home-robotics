"""A covered litter box: pan with litter, lid with a handle on top, sifting scoop on a stand.

    parts = litter_box.mjcf(layout)          # body text
    bed = litter_box.LitterBed(m, d, n)      # hook: call bed(m, d) after every physics step

Litter is millions of grains, too many to simulate one by one. What stands in for it:

  * Clumps are real rigid bodies. In the bed they float at the depth they were buried at and
    resist being pushed like something stuck in sand (see `drag`).
  * The bed pushes back on every part of the scoop below its surface, by the usual rule for a
    slow plough in dry grains: force = K * density * g * depth * frontal area, against the motion.
  * A scoop that comes up through the bed lifts the litter above it, up to its own depth. That
    litter is a weight on the scoop that drains through the slots, faster while it is shaken.
    The two drain rates are guesses. While it is there it also holds a clump lying in it back
    from sliding, with up to half its weight.
  * 160 loose grains, 8 mm across (bigger than real ones), lie on the bed. They are real bodies,
    so they show whether grains fall through the slots, and what gets spilled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

PAN = (0.50, 0.40, 0.13)  # outside x, y, rim height (m)
WALL = 0.006
FLOOR_T = 0.008
SURFACE = 0.068  # height of the litter's surface: 6 cm of litter
LID_H = 0.25  # of the lid's walls, above the rim
HANDLE_Z = LID_H + 0.055  # middle of the lid's handle bar above the lid's lower edge
RHO, G = 950.0, 9.81  # litter, kg/m3
K_PLOUGH = 5.0  # passive pressure coefficient of loose dry grains pushed sideways (about 3 to 8)
K_LUMP = 10.0  # the same for a clump: a narrow thing drags a wedge of grains wider than itself along (about 2 times)
GRAIN_R = 0.004
N_GRAINS = 160

# scoop frame: origin where the hand holds the handle, x towards the tip, z up; the basket's
# floor is parallel to x
SCOOP_BACK, SCOOP_LEN, SCOOP_W = 0.135, 0.135, 0.125  # basket's back edge, length and width
SCOOP_Z = -0.050  # basket floor below the grip
SCOOP_WALL = 0.032
TINES = 10
TINE_R = 0.0016
SCOOP_TIP = SCOOP_BACK + SCOOP_LEN
HAND_PITCH = 30.0  # deg: the hand's approach is this far below the scoop's own x axis
STAND_H = 0.10

PROXIES = (
    "litter: a drag law and a draining weight stand in for the bed; only 160 loose 8 mm grains are bodies",
    "litter: how fast loose litter drains through the scoop (0.9 s, or 0.25 s while shaken) is a guess",
    "clumps are firm lumps that do not break, smear or stick to the pan or the scoop",
    "no dust, smell or damp; the scoop leaves no furrow in the bed",
    "the lid lifts straight off (side clips, if there are any, are already open)",
)


@dataclass
class Layout:
    box: tuple = (0.0, 0.0, 0.0)  # x, y, yaw
    lid_spot: tuple = (-0.70, -0.05, 0.0)
    stand: tuple = (0.95, -0.02, math.pi / 2)  # the scoop's stand: its +x is where the scoop points
    clumps: list = field(default_factory=list)  # (x, y in the pan, z of centre, half sizes (3), yaw)


def make_clumps(rng, n=4):
    """Clumps in the pan, 9 cm or more apart, 7 cm or more from its walls, buried to different depths."""
    out = []
    while len(out) < n:
        x, y = rng.uniform(-PAN[0] / 2 + 0.075, PAN[0] / 2 - 0.075), rng.uniform(-PAN[1] / 2 + 0.075, PAN[1] / 2 - 0.075)
        if any(math.hypot(x - c[0], y - c[1]) < 0.09 for c in out):
            continue
        a = rng.uniform(0.013, 0.027)
        half = (a, a * rng.uniform(0.7, 1.0), a * rng.uniform(0.6, 0.8))
        lo = FLOOR_T + half[2] + 0.004
        out.append((x, y, rng.uniform(lo, max(lo, SURFACE - 0.2 * half[2])), half, rng.uniform(0, math.pi)))
    return out


def _pose(x, y, z, yaw):
    return f'pos="{x:.4f} {y:.4f} {z:.4f}" euler="0 0 {math.degrees(yaw):.3f}"'


def _box(name, half, pos, rgba, mass, extra=""):
    return (f'<geom name="{name}" type="box" size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" pos="{pos[0]:.4f} {pos[1]:.4f} '
            f'{pos[2]:.4f}" rgba="{rgba}" mass="{mass}" {extra}/>')


def _shell(name, z0, h, rgba, mass, gap=None):
    """Four walls. gap = (half width, height): an entrance in the front (-y) wall."""
    x, y = PAN[0] / 2, PAN[1] / 2
    zc = z0 + h / 2
    g = [_box(f"{name}_w", (WALL / 2, y, h / 2), (-x + WALL / 2, 0, zc), rgba, mass / 4),
         _box(f"{name}_e", (WALL / 2, y, h / 2), (x - WALL / 2, 0, zc), rgba, mass / 4),
         _box(f"{name}_n", (x, WALL / 2, h / 2), (0, y - WALL / 2, zc), rgba, mass / 4)]
    if gap is None:
        return g + [_box(f"{name}_s", (x, WALL / 2, h / 2), (0, -y + WALL / 2, zc), rgba, mass / 4)]
    gw, gh = gap
    side = (x - gw) / 2
    return g + [_box(f"{name}_s1", (side, WALL / 2, h / 2), (-gw - side, -y + WALL / 2, zc), rgba, mass / 10),
                _box(f"{name}_s2", (side, WALL / 2, h / 2), (gw + side, -y + WALL / 2, zc), rgba, mass / 10),
                _box(f"{name}_s3", (gw, WALL / 2, (h - gh) / 2), (0, -y + WALL / 2, z0 + gh + (h - gh) / 2), rgba, mass / 20)]


def _scoop_geoms():
    grey = "0.15 0.45 0.75 1"
    g = [_box("scoop_handle", (0.075, 0.011, 0.015), (0.005, 0, 0), grey, 0.035, 'friction="1 0.01 0.0005" condim="4"'),
         _box("scoop_neck", (0.034, 0.010, 0.006), (SCOOP_BACK - 0.028, 0, SCOOP_Z / 2 - 0.004), grey, 0.012,),
         _box("scoop_back", (0.002, SCOOP_W / 2, SCOOP_WALL / 2), (SCOOP_BACK, 0, SCOOP_Z + SCOOP_WALL / 2), grey, 0.012)]
    mid = SCOOP_BACK + SCOOP_LEN / 2
    for s in (-1, 1):
        g.append(_box(f"scoop_side{s}", (SCOOP_LEN / 2, 0.0015, SCOOP_WALL / 2), (mid, s * SCOOP_W / 2, SCOOP_Z + SCOOP_WALL / 2), grey, 0.008))
    for k, y in enumerate(np.linspace(-SCOOP_W / 2, SCOOP_W / 2, TINES + 2)[1:-1]):
        g.append(f'<geom name="scoop_tine{k}" type="capsule" size="{TINE_R}" fromto="{SCOOP_BACK} {y:.4f} {SCOOP_Z} {SCOOP_TIP} {y:.4f} {SCOOP_Z}" '
                 f'rgba="{grey}" mass="0.003" friction="0.35 0.005 0.0001"/>')
    g.append(f'<geom name="scoop_lip" type="capsule" size="{TINE_R}" fromto="{SCOOP_TIP} {-SCOOP_W / 2} {SCOOP_Z} {SCOOP_TIP} {SCOOP_W / 2} {SCOOP_Z}" '
             f'rgba="{grey}" mass="0.003" friction="0.35 0.005 0.0001"/>')
    return g


def scoop_home(lay: Layout):
    """(pos, yaw) of the scoop's frame on its stand."""
    x, y, yaw = lay.stand
    back = SCOOP_BACK + SCOOP_LEN / 2
    return (np.array([x - back * math.cos(yaw), y - back * math.sin(yaw), STAND_H - SCOOP_Z + TINE_R + 0.0005]), yaw)


def mjcf(lay: Layout, rng, grains=N_GRAINS) -> str:
    pan, lid, sand = "0.75 0.75 0.78 1", "0.88 0.86 0.80 0.45", "0.80 0.76 0.68 1"
    bx, by, byaw = lay.box
    out = [f'<body name="litter_pan" {_pose(bx, by, 0.0005, byaw)}><freejoint name="litter_pan"/>',
           _box("pan_floor", (PAN[0] / 2, PAN[1] / 2, FLOOR_T / 2), (0, 0, FLOOR_T / 2), pan, 0.6),
           *_shell("pan", 0.0, PAN[2], pan, 0.8),
           # the bed: carries the litter's weight, and holds up loose grains only (contact bit 2)
           _box("litter_bed", (PAN[0] / 2 - WALL, PAN[1] / 2 - WALL, (SURFACE - FLOOR_T) / 2), (0, 0, (SURFACE + FLOOR_T) / 2), sand,
                round(RHO * (PAN[0] - 2 * WALL) * (PAN[1] - 2 * WALL) * (SURFACE - FLOOR_T), 2), 'contype="2" conaffinity="0"'),
           "</body>"]
    out += [f'<body name="litter_lid" {_pose(bx, by, PAN[2] + 0.001, byaw)}><freejoint name="litter_lid"/>',
            *_shell("lid", 0.0, LID_H, lid, 0.55, gap=(0.10, 0.17)),
            _box("lid_top", (PAN[0] / 2, PAN[1] / 2, 0.003), (0, 0, LID_H + 0.003), lid, 0.25)]
    for sx in (-1, 1):  # tabs that keep it from sliding off the rim
        for sy in (-1, 1):
            out.append(_box(f"lid_tab{sx}{sy}", (0.012, 0.012, 0.008), (sx * (PAN[0] / 2 - WALL - 0.017), sy * (PAN[1] / 2 - WALL - 0.017), -0.006),
                            "0.6 0.6 0.6 1", 0.005))
        out.append(_box(f"lid_post{sx}", (0.007, 0.009, 0.024), (sx * 0.065, 0, LID_H + 0.028), "0.3 0.3 0.3 1", 0.01))
    out += [_box("lid_handle", (0.072, 0.010, 0.008), (0, 0, HANDLE_Z), "0.3 0.3 0.3 1", 0.04, 'friction="1 0.01 0.0005" condim="4"'), "</body>"]
    p, yaw = scoop_home(lay)
    out += [f'<body name="scoop" {_pose(*p, yaw)}><freejoint name="scoop"/>', *_scoop_geoms(), "</body>"]
    sx, sy, syaw = lay.stand
    out += [f'<body name="scoop_stand" {_pose(sx, sy, 0, syaw)}>',
            _box("scoop_stand", (0.10, 0.085, STAND_H / 2), (-0.022, 0, STAND_H / 2), "0.55 0.42 0.3 1", 2.0),
            # holds the neck up: the handle is the heavier end
            _box("stand_prop", (0.008, 0.02, 0.0065), (-0.112, 0, STAND_H + 0.0065), "0.55 0.42 0.3 1", 0.02)]
    for s in (-1, 1):
        out.append(_box(f"stand_side{s}", (0.075, 0.003, 0.010), (0, s * 0.076, STAND_H + 0.010), "0.55 0.42 0.3 1", 0.05))
    out.append("</body>")
    c, s = math.cos(byaw), math.sin(byaw)
    world = lambda x, y: (bx + c * x - s * y, by + s * x + c * y)  # noqa: E731
    for i, (x, y, z, half, cy) in enumerate(lay.clumps):
        wx, wy = world(x, y)
        out.append(f'<body name="clump{i}" {_pose(wx, wy, z, byaw + cy)}><freejoint name="clump{i}"/><geom name="clump{i}" type="ellipsoid" '
                   f'size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" density="1300" friction="0.35 0.01 0.002" condim="6" rgba="0.36 0.27 0.18 1"/></body>')
    placed = []
    while len(placed) < grains:
        x, y = rng.uniform(-PAN[0] / 2 + 0.02, PAN[0] / 2 - 0.02), rng.uniform(-PAN[1] / 2 + 0.02, PAN[1] / 2 - 0.02)
        if any(math.hypot(x - a, y - b) < 2.1 * GRAIN_R for a, b in placed) or any(
                math.hypot(x - q[0], y - q[1]) < q[3][0] + GRAIN_R for q in lay.clumps):
            continue
        placed.append((x, y))
        wx, wy = world(x, y)
        out.append(f'<body name="grain{len(placed) - 1}" pos="{wx:.4f} {wy:.4f} {SURFACE + GRAIN_R + 0.0005:.4f}"><freejoint/><geom type="sphere" '
                   f'size="{GRAIN_R}" density="1100" contype="1" conaffinity="3" condim="3" friction="0.6 0.005 0.0001" rgba="0.92 0.90 0.84 1"/></body>')
    return "\n".join(out)


def tool_entries(lay: Layout) -> list[dict]:
    a = math.radians(HAND_PITCH)
    p, yaw = scoop_home(lay)
    bx, by, byaw = lay.box
    loc = lambda pos, yw: {"room": "unknown", "place": "litter corner", "frame": "world", "pos": [float(v) for v in pos],  # noqa: E731
                           "yaw_deg": math.degrees(yw), "known": True}
    return [
        {"id": "litter_box", "name": "Litter box (pan with litter)", "kind": "container", "location": loc((bx, by, 0), byaw),
         "opening": {"center": [0, 0, PAN[2]], "half_size": [PAN[0] / 2 - WALL, PAN[1] / 2 - WALL]},
         "litter": {"surface_z": SURFACE, "floor_z": FLOOR_T},
         "limits": ["Litter is dirty: only the scoop goes into it, never a hand."], "sim_body": "litter_pan"},
        {"id": "litter_lid", "name": "Litter box lid", "kind": "tool", "location": loc((bx, by, PAN[2] + 0.001), byaw),
         "size_m": [0.144, 0.020, 0.016], "footprint": [PAN[0] / 2, PAN[1] / 2], "uses": ["keeps litter and smell in"],
         "spots": {"floor": {"pos": [lay.lid_spot[0], lay.lid_spot[1], 0.016], "yaw_deg": math.degrees(lay.lid_spot[2])}},
         "grasp_points": {"handle": {"pos": [0, 0, HANDLE_Z], "approach": [0, 0, -1], "opening": [0, -1, 0]}},
         "limits": ["Open side clips first, if it has them."], "sim_body": "litter_lid"},
        {"id": "litter_scoop", "name": "Sifting litter scoop", "kind": "tool", "location": loc(p, yaw), "size_m": [0.15, 0.022, 0.03],
         "uses": ["sift clumps out of litter"],
         "features": {"basket": {"back_x": SCOOP_BACK, "tip_x": SCOOP_TIP, "floor_z": SCOOP_Z, "width": SCOOP_W, "wall": SCOOP_WALL}},
         "grasp_points": {"handle": {"pos": [0, 0, 0], "approach": [math.cos(a), 0, -math.sin(a)], "opening": [0, -1, 0]}},
         "limits": ["Dirty: nothing but litter and the trash can. Keep it on its own stand."], "sim_body": "scoop"},
    ]


class ScoopFinder:
    """For ctx.world.finders: where the scoop is, from its blue in one colour picture. The scoop's known shape is laid over
    the blue patch, level (its place and turn). Not in a hand: seen from above, a nose 3 degrees up or down hardly
    shows, and tries at it came out 1 to 2 cm off at the tip, where going by how it was taken is 3 to 5 mm off."""

    size = (1080, 1920)
    CAP = 12.0  # px: anything further off is hidden or something else

    def __init__(self, world, item="litter_scoop"):
        self.w, self.item, self.log = world, item, []
        world.finders[item] = self
        p, R = world.pose(item)
        self.pts = (world.surface_points(item, 250) - p) @ R

    def __call__(self, frames, item, guess):
        import cv2
        from scipy.optimize import least_squares
        from scipy.spatial import cKDTree

        f, (p, R) = frames[0], guess
        if self.w._nth(item) in self.w.b.grip:
            return None
        c = f.rgb.astype(float)
        blue = (c[..., 2] > 1.5 * c[..., 0]) & (c[..., 2] > 1.1 * c[..., 1]) & (c[..., 2] > 35)
        pts = self.pts
        uv = f.project(p + pts @ R.T)
        reach = 0.16 * f.f / max(0.2, float((p - f.pos) @ f.R[:, 2]))
        lo = np.maximum(uv.min(0) - reach, 0).astype(int)
        hi = np.minimum(uv.max(0) + reach, [blue.shape[1], blue.shape[0]]).astype(int)
        if np.any(hi - lo < 10):
            return None
        part = blue[lo[1]:hi[1], lo[0]:hi[0]].astype(np.uint8)
        v, u = np.nonzero(part)
        if len(u) < 60:
            return None
        rng = np.random.default_rng(0)
        mask = (np.c_[u, v] + lo)[rng.permutation(len(u))[:500]].astype(float)
        far = cv2.copyMakeBorder(part, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=0)
        far = cv2.distanceTransform(1 - far, cv2.DIST_L2, 5)
        cap = lambda e: self.CAP * np.tanh(e / self.CAP)  # noqa: E731

        def pose(q):
            co, si = math.cos(q[2]), math.sin(q[2])
            return p + [q[0], q[1], 0], np.array([[co, -si, 0], [si, co, 0], [0, 0, 1.0]]) @ R

        sd = np.array([0.05, 0.05, 0.25])

        def res(q):
            a, B = pose(q)
            w = f.project(a + pts @ B.T)
            x = cv2.remap(far, (w[:, 0] - lo[0] + 20).astype(np.float32), (w[:, 1] - lo[1] + 20).astype(np.float32), cv2.INTER_LINEAR,
                          borderValue=self.CAP * 2).ravel()
            back = cKDTree(w).query(mask)[0]
            return np.r_[cap(x) / np.sqrt(len(x)), cap(np.maximum(back - 1.0, 0)) / np.sqrt(len(back)), 0.3 * q / sd]

        starts = []  # the patch's middle over the shape's middle, for several turns
        mid = mask.mean(0)
        for turn in np.radians([-25, -12, 0, 12, 25]):
            q = np.array([0, 0, turn])
            a, B = pose(q)
            c0 = a + B @ pts.mean(0)
            q[:2] = (f.on_plane(mid[None], float(c0[2]))[0] - c0)[:2]
            starts.append(q)
        fits = [least_squares(res, q, x_scale=sd, diff_step=1e-3, max_nfev=25) for q in starts]
        best = min(fits, key=lambda k: k.cost)
        err = res(best.x)[:len(pts) + len(mask)]
        px = float(np.sqrt((err ** 2).sum()))
        self.log.append((round(px, 2), np.round(best.x, 3).tolist()))
        return pose(best.x) if px < 5.0 else None


class LitterBed:
    """The bed's forces on the clumps and the scoop, and the loose litter the scoop carries."""

    def __init__(self, m, d, n_clumps):
        self.pan = m.body("litter_pan").id
        self.scoop = m.body("scoop").id
        self.clumps = [m.body(f"clump{i}").id for i in range(n_clumps)]
        self.c_geom = [m.geom(f"clump{i}").id for i in range(n_clumps)]
        self.c_dof = [m.jnt_dofadr[m.body_jntadr[b]] for b in self.clumps]
        # sample points of the scoop: (point, area seen from the front, area seen from above and below)
        pts = [((SCOOP_BACK, y, SCOOP_Z + z), SCOOP_W / 4 * SCOOP_WALL / 2, 0.0) for y in np.linspace(-0.045, 0.045, 4) for z in (0.008, 0.024)]
        tine = 2 * TINE_R
        pts += [((x, y, SCOOP_Z), tine * 0.01, tine * SCOOP_LEN / 5) for x in np.linspace(SCOOP_BACK + 0.012, SCOOP_TIP - 0.003, 5)
                for y in np.linspace(-SCOOP_W / 2, SCOOP_W / 2, TINES)]
        pts += [((SCOOP_TIP, y, SCOOP_Z), tine * SCOOP_W / 4, tine * SCOOP_W / 4) for y in np.linspace(-0.045, 0.045, 4)]
        self.pts = np.array([p for p, _, _ in pts])
        self.front = np.array([a for _, a, _ in pts])
        self.flat = np.array([a for _, _, a in pts])
        self.mid = np.array([SCOOP_BACK + SCOOP_LEN / 2, 0, SCOOP_Z])
        self.load = 0.0  # kg of loose litter on the scoop now
        self.peak_load = self.peak_force = 0.0
        self.force = np.zeros(3)
        self.v = np.zeros((len(pts), 3))
        self.v_prev = np.zeros(3)
        self.shake = 0.0

    def __call__(self, m, d):
        dt = m.opt.timestep
        P, R = d.xpos[self.pan], d.xmat[self.pan].reshape(3, 3)
        inside = lambda q: (np.abs(q[..., 0]) < PAN[0] / 2 - WALL) & (np.abs(q[..., 1]) < PAN[1] / 2 - WALL)  # noqa: E731
        # clumps
        for b, g, a in zip(self.clumps, self.c_geom, self.c_dof):
            loc = R.T @ (d.xpos[b] - P)
            h = float(m.geom_size[g][2])
            sub = float(np.clip((SURFACE - (loc[2] - h)) / (2 * h), 0, 1)) if inside(loc) and loc[2] > 0 else 0.0
            w = m.body_mass[b] * G
            d.xfrc_applied[b, 2] = w * min(1.0, 2 * sub)
            if sub > 0:
                area = 4 * h * float(m.geom_size[g][0])
                yield_n = K_LUMP * RHO * G * max(SURFACE - loc[2] + h, 0.0) * area * 0.5
                speed = float(np.linalg.norm(d.qvel[a:a + 3]))
                m.dof_damping[a:a + 3] = yield_n / (speed + 0.01)
                m.dof_damping[a + 3:a + 6] = yield_n * h / (float(np.linalg.norm(d.qvel[a + 3:a + 6])) + 0.3)
            else:
                m.dof_damping[a:a + 6] = 0.0
        # scoop
        p, Rs = d.xpos[self.scoop], d.xmat[self.scoop].reshape(3, 3)
        com = d.xipos[self.scoop]
        W = p + self.pts @ Rs.T
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.scoop, vel, 0)
        # velocity at each point (mj_objectVelocity gives it at the body frame's origin), smoothed over 30 ms
        v = vel[3:] + np.cross(vel[:3], W - p)
        self.v += (v - self.v) * min(1.0, dt / 0.03)
        loc = (W - P) @ R
        depth = np.where(inside(loc) & (loc[:, 2] > 0), np.clip(SURFACE - loc[:, 2], 0, None), 0.0)
        speed = np.linalg.norm(self.v, axis=1)
        u = self.v / (speed + 0.02)[:, None]
        n = Rs[:, 2]
        across = np.abs(u @ n)
        area = self.flat * across + self.front * np.sqrt(np.clip((u ** 2).sum(1) - across ** 2, 0, None))
        F = -(K_PLOUGH * RHO * G * depth * area)[:, None] * u
        # the litter it carries: picked up while the basket rises through the bed, drains once out
        c = p + Rs @ self.mid
        c_loc = R.T @ (c - P)
        over = float(SURFACE - c_loc[2]) if inside(c_loc) else -1.0
        a_now = (vel[3:] - self.v_prev) / 0.03  # acceleration, from a velocity smoothed over 30 ms (raw contact jitter is not shaking)
        self.v_prev += a_now * dt
        self.shake += (min(float(np.linalg.norm(a_now)), 20.0) - self.shake) * dt / 0.15
        cap = RHO * SCOOP_LEN * SCOOP_W * SCOOP_WALL * max(0.0, float(n[2])) ** 2
        tau = 0.25 if self.shake > 1.5 else 0.9
        self.load = min(cap, max(RHO * SCOOP_LEN * SCOOP_W * over, self.load * math.exp(-dt / tau)))
        self.peak_load = max(self.peak_load, self.load)
        # a clump lying in that litter is carried along with it
        for b, a in zip(self.clumps, self.c_dof):
            q = Rs.T @ (d.xpos[b] - p)
            if self.load > 0.01 and over <= 0 and SCOOP_BACK < q[0] < SCOOP_TIP + 0.005 and abs(q[1]) < SCOOP_W / 2 and 0 < q[2] - SCOOP_Z < SCOOP_WALL:
                f = -(d.qvel[a:a + 3] - vel[3:] - np.cross(vel[:3], d.xpos[b] - p)) * m.body_mass[b] / 0.02
                cap = 0.5 * self.load * G
                f *= min(1.0, cap / (float(np.linalg.norm(f)) + 1e-9))
                m.dof_damping[a:a + 6] = 0.0
                d.xfrc_applied[b, :3] = f + [0, 0, d.xfrc_applied[b, 2]]
        # weight of that litter counts once it is lifted clear of the bed
        up = np.array([0, 0, -self.load * G * (1.0 if over <= 0 else 0.0)])
        total = F.sum(0) + up
        d.xfrc_applied[self.scoop, :3] = total
        d.xfrc_applied[self.scoop, 3:] = np.cross(W - com, F).sum(0) + np.cross(c - com, up)
        d.xfrc_applied[self.pan, :3] = -F.sum(0)
        self.force = F.sum(0)
        self.peak_force = max(self.peak_force, float(np.linalg.norm(self.force)))
