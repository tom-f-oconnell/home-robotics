"""A hand washing station for the robot, next to the sink, as MJCF text plus the model of what it does to a hand.

A row of identical open tubs, each just wide enough for both fingers of one hand pointing straight down, lined with what does
the work there: brushes in soapy water, plain water, sanitizer (optional), and a towel to dry on. The hand visits them in that order. HYPOTHETICAL: none of it is made.

Station frame: origin on the counter in the middle of the row, the row along x, the fingers open along y.

What is simulated: the robot, contacts with the tubs, the drag of bristles and towel, how high the water comes up the fingers, and, for
about a thousand points on the fingers' surface, how far bristles have rubbed over each, how long each was under water and how far the towel
rubbed it. What isn't: germs, grease, suds, drops and splashes. A point counts as scrubbed only if a bristle can get straight to it."""

from __future__ import annotations

import mujoco
import numpy as np

from .shapes import v

PITCH = 0.086  # m between tubs
HX, HY = 0.038, 0.077  # half the inside of a tub, along the row and along the fingers' opening
WALL, FLOOR, RIM = 0.0025, 0.004, 0.088  # m: wall, floor, height of the rim above the counter
WATER = 0.067  # m above the counter with no hand in it
REACH = {"x": 0.030, "y": 0.040, "mid": 0.030, "floor": 0.020}  # m: how far bristles stand out from the short walls, long walls, each side of the middle one, and the floor
CLEAR = 0.008  # m between fingertips and the tub's floor at the lowest
TIP = 0.015  # m from the point between the fingers (TCP) to the fingertips
DRAG = {"soap": 5.0, "towel": 5.0}  # N a finger, moving through it all the way in. ASSUMED
COLOUR = {"soap": "0.35 0.6 0.85 0.55", "rinse": "0.75 0.88 0.95 0.45", "sanitizer": "0.95 0.9 0.5 0.5"}
CELLS = ("soap", "rinse", "towel")


def tub_xy(cells, name):
    k = list(cells).index(name)
    return (k - (len(cells) - 1) / 2) * PITCH


def station(name="wash_station", pos=(0, 0, 0), yaw=0.0, cells=CELLS, rgb="0.93 0.94 0.95"):
    """Fixed to the counter by its weight (0.6 l of water a tub) and a rubber mat."""
    white, look = f'rgba="{rgb} 1"', 'contype="0" conaffinity="0" mass="0"'
    w = f'{white} friction="0.5 0.005 0.0001"'
    n = len(cells)
    g = [f'<geom name="{name}_floor" type="box" size="{v(n * PITCH / 2, HY + WALL, FLOOR / 2)}" pos="0 0 {FLOOR / 2}" {w}/>']
    for s in (-1, 1):
        g.append(f'<geom name="{name}_side{s}" type="box" size="{v(n * PITCH / 2, WALL / 2, RIM / 2)}" pos="{v(0, s * (HY + WALL / 2), RIM / 2)}" {w}/>')
    for k in range(n + 1):  # walls between the tubs
        t = (PITCH - 2 * HX) / 2
        g.append(f'<geom name="{name}_wall{k}" type="box" size="{v(t, HY, RIM / 2)}" pos="{v((k - n / 2) * PITCH, 0, RIM / 2)}" {w}/>')
    for c in cells:
        x = tub_xy(cells, c)
        if c in COLOUR:
            g.append(f'<geom type="box" size="{v(HX, HY, (WATER - FLOOR) / 2)}" pos="{v(x, 0, (WATER + FLOOR) / 2)}" rgba="{COLOUR[c]}" {look} group="1"/>')
        if c in ("soap", "towel"):
            col = 'rgba="0.15 0.3 0.55 0.9"' if c == "soap" else 'rgba="0.95 0.75 0.55 1"'
            top = (RIM + 0.0 + FLOOR) / 2
            g.append(f'<geom name="{name}_{c}_mid" type="box" size="{v(HX - 0.004, 0.003, RIM / 2)}" pos="{v(x, 0, RIM / 2)}" {w}/>')  # the board the middle brush is on
            for s in (-1, 1):  # drawn only: the hook below is what they do
                g.append(f'<geom type="box" size="{v(HX - 0.002, 0.005, RIM / 2 - 0.004)}" pos="{v(x, s * (HY - 0.006), top)}" {col} {look} group="1"/>')
    a = yaw / 2
    return f'<body name="{name}" pos="{v(pos)}" quat="{np.cos(a):.6f} 0 0 {np.sin(a):.6f}">{"".join(g)}</body>'


def item(name="wash_station", pos=(0, 0, 0), yaw=0.0, cells=CELLS):
    return dict(id=name, name="hand washing station", kind="fixture", sim_body=name, cells=list(cells), size_m=[len(cells) * PITCH, 2 * HY, RIM],
                location=dict(place="counter by the sink", pos=list(pos), yaw_deg=float(np.degrees(yaw)), known=True),
                uses=["scrub, rinse, sanitize and dry the robot's own fingers"],
                limits=["Soap and rinse water are changed by a person: every day, and after raw meat, litter or toilet jobs.",
                        "The sanitizer is 1 tablespoon of unscented bleach in a gallon (4 ml per litre), made fresh every day. Never after ammonia or urine without the rinse first."])


def _finger_points(m, side, n, below):
    """(body, points, normals) on the drawn shape of this hand's fingers, in each finger's own frame, up to `below` m from the tips."""
    out = []
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    s = m.site(f"{side}_tcp").id
    S, p = d.site_xmat[s].reshape(3, 3), d.site_xpos[s]
    rng = np.random.default_rng(0)
    for f in "rl":
        b = m.body(f"link_{side}7{f}").id
        X, q = d.xmat[b].reshape(3, 3), d.xpos[b]
        V, F, looks = [], [], [i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_contype[i] == 0 and m.geom_dataid[i] >= 0]
        for g in looks:  # a finger may be drawn in several pieces
            k = m.geom_dataid[g]
            F.append(m.mesh_face[m.mesh_faceadr[k]:][: m.mesh_facenum[k]] + sum(map(len, V)))
            V.append(m.mesh_vert[m.mesh_vertadr[k]:][: m.mesh_vertnum[k]].astype(float) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        V, F = np.concatenate(V), np.concatenate(F)
        A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        N = np.cross(B - A, C - A)
        area = np.linalg.norm(N, axis=1)
        pick = rng.choice(len(F), 12 * n, p=area / area.sum())
        u, w = rng.uniform(size=(2, len(pick), 1))
        u, w = np.where(u + w > 1, 1 - u, u), np.where(u + w > 1, 1 - w, w)
        W = A[pick] + u * (B - A)[pick] + w * (C - A)[pick]
        N = N[pick] / area[pick, None]
        up = TIP - (W - p) @ S[:, 2]  # m from the fingertips
        keep = np.flatnonzero(up < below)
        if len(looks) > 1:  # where one piece lies on another there is nothing to wash
            own = np.repeat(looks, [m.mesh_facenum[m.geom_dataid[g]] for g in looks])[pick]
            under = lambda i: any(0 <= mujoco.mj_rayMesh(m, d, g, W[i] + 2e-4 * N[i], N[i], None) < 0.013 for g in looks if g != own[i])  # noqa: E731
            keep = np.array([i for i in keep[:3 * n] if not under(i)])
        keep = keep[:n]
        out.append((b, (W[keep] - q) @ X, N[keep] @ X, up[keep]))
    return out


class Wash:
    """Keeps count of what each bit of one or both hands has been through. A hook: env.hooks.append(Wash(env))."""

    def __init__(self, env, name="wash_station", cells=CELLS, below=0.075, n=500, every=5):
        self.env, self.cells, self.every, self.k = env, list(cells), every, 0
        self.name, self.body = name, env.model.body(name).id
        m = env.model
        self.pts = {s: _finger_points(m, s, n, below) for s in "rl"}
        z = lambda: [np.zeros(len(x[3])) for x in self.pts["r"]]  # noqa: E731
        self.score = {s: {k: z() for k in ("scrub_m", "rinse_s", "sanitizer_s", "towel_m")} for s in "rl"}
        self.waterline = {s: 0.0 for s in "rl"}  # highest the water came up this hand (m from the tips)
        self.palm_gap = {s: 1.0 for s in "rl"}  # least height of the palm's underside above the water (m)
        self.last = {}
        self.peak = {s: 0.0 for s in "rl"}
        self.hidden = {}

    def up(self, s):
        return np.concatenate([x[3] for x in self.pts[s]])

    def get(self, s, key):
        return np.concatenate(self.score[s][key])

    def _blocked(self, m, d, b, W, D):
        """Whether the finger itself is between the point and where bristles along D come from."""
        hit, out = np.zeros(1, np.int32), np.zeros(len(W), bool)
        geoms = [i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_contype[i] == 0 and m.geom_dataid[i] >= 0]
        for i, (p, e) in enumerate(zip(W, D)):
            t = min((x for x in (mujoco.mj_rayMesh(m, d, g, p + 5e-4 * e, e, None) for g in geoms) if x >= 0), default=-1)
            out[i] = 0 <= t < 0.03
        del hit
        return out

    def __call__(self, m, d):
        self.k += 1
        if self.k % self.every:
            return
        dt = m.opt.timestep * self.every
        o, R = d.xpos[self.body], d.xmat[self.body].reshape(3, 3)
        for s in "rl":
            tcp = (d.site_xpos[m.site(f"{s}_tcp").id] - o) @ R
            fb = [x[0] for x in self.pts[s]]
            for b in fb:
                d.xfrc_applied[b] = 0
            half = len(self.cells) * PITCH / 2
            if abs(tcp[0]) > half or abs(tcp[1]) > HY or tcp[2] > 0.2:
                self.last.pop(s, None)
                continue
            c = self.cells[int(np.clip((tcp[0] + half) // PITCH, 0, len(self.cells) - 1))]
            x0 = tub_xy(self.cells, c)
            tipz = tcp[2] - TIP
            level = WATER
            if c in COLOUR and tipz < WATER:  # two fingers of 24 x 20 mm push the water up
                a, A = 2 * 0.024 * 0.020, 4 * HX * HY
                level = WATER + (WATER - tipz) * a / (A - a)
                self.waterline[s] = max(self.waterline[s], level - tipz)
                self.palm_gap[s] = min(self.palm_gap[s], tipz + 0.087 - level)
            for i, (b, P, N, up) in enumerate(self.pts[s]):
                X, q = d.xmat[b].reshape(3, 3), d.xpos[b]
                W = (P @ X.T + q - o) @ R
                Nw = N @ X.T @ R
                loc = W - [x0, 0, 0]
                inside = (np.abs(loc[:, 0]) < HX) & (np.abs(loc[:, 1]) < HY) & (loc[:, 2] > 0)
                wet = inside & (loc[:, 2] < level) if c in COLOUR else np.zeros(len(W), bool)
                if c == "rinse":
                    self.score[s]["rinse_s"][i] += dt * wet
                if c == "sanitizer":
                    self.score[s]["sanitizer_s"][i] += dt * wet
                prev = self.last.get((s, i))
                self.last[(s, i)] = (c, W)
                if c not in DRAG or prev is None or prev[0] != c:
                    continue
                move = W - prev[1]
                deep = np.mean(inside & (loc[:, 2] < RIM))
                vel = move.mean(0) / dt
                f = -DRAG[c] * deep * np.tanh(np.linalg.norm(vel) / 0.02) * vel / max(np.linalg.norm(vel), 1e-6)
                F = R @ f
                d.xfrc_applied[b] = np.r_[F, np.cross(d.subtree_com[b] * 0 + (W.mean(0) @ R.T + o) - d.xipos[b], F)]
                if not inside.any():
                    continue
                step = np.linalg.norm(move, axis=1)
                got = np.zeros(len(W), bool)
                sy = np.sign(loc[:, 1].mean())
                floor = loc[:, 2] < FLOOR + REACH["floor"]
                # bristles: where they grow from -> direction from the finger to there, and which points are within their reach
                for D, near in (([1, 0, 0], loc[:, 0] > HX - REACH["x"]), ([-1, 0, 0], loc[:, 0] < -HX + REACH["x"]),
                                ([0, sy, 0], sy * loc[:, 1] > HY - REACH["y"]), ([0, -sy, 0], sy * loc[:, 1] < 0.003 + REACH["mid"]),
                                ([0, 0, -1], floor)):
                    D = np.array(D, float)
                    key = (s, i, tuple((X.T @ R @ D).round(1)))
                    if key not in self.hidden:
                        face = Nw @ D > 0.25
                        block = np.ones(len(W), bool)
                        block[face] = self._blocked(m, d, b, (P @ X.T + q)[face], np.tile(R @ D, (face.sum(), 1)))
                        self.hidden[key] = block
                    got |= near & ~self.hidden[key]
                self.score[s]["scrub_m" if c == "soap" else "towel_m"][i] += step * (got & inside & (loc[:, 2] < (level if c == "soap" else RIM)))

    def summary(self, s, line, scrub=0.15, rinse=2.0, towel=0.10):
        """Shares of the finger surface below `line` (m from the tips) that got enough of each."""
        up = self.up(s) < line
        out = {"scrubbed": float(np.mean(self.get(s, "scrub_m")[up] >= scrub)), "rinsed": float(np.mean(self.get(s, "rinse_s")[up] >= rinse)),
               "dried": float(np.mean(self.get(s, "towel_m")[up] >= towel)), "sanitizer_s_least": float(np.min(self.get(s, "sanitizer_s")[up]))}
        return {k: round(x, 3) for k, x in out.items()} | {"waterline_mm": round(1e3 * self.waterline[s], 1), "palm_above_water_mm": round(1e3 * self.palm_gap[s], 1)}
