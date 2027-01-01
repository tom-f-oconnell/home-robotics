"""Water in a carried container, without simulating a fluid.

What it does, every few physics steps:
  * the water's surface is flat and square to the apparent gravity (gravity minus the
    container's own acceleration), which swings like a pendulum at the first sloshing
    frequency of a round tank, so starting and stopping makes it slosh;
  * water above the lowest point of the rim runs out over it (weir formula) and falls in
    an arc from there, into whichever bowl it lands in, the sink, or the floor;
  * the tap fills the container when its outlet is over the mouth;
  * the weight of the water is added to the container (and to the bowl).
What it leaves out: splashing, drops running down the outside, the time the arc takes."""

from __future__ import annotations

import mujoco
import numpy as np

G = 9.81
SLOSH_MAX = 0.35  # steepest surface slope a wave reaches (about 20 deg). ASSUMED
EVERY = 5  # physics steps between updates
CLEAR, BLUE = (0.80, 0.88, 0.90, 0.30), (0.2, 0.5, 0.9, 0.7)  # how it is drawn: nearly colourless for the robot's cameras, blue for films


class Water:
    def __init__(self, env, body: str, points, volume_ml: float, mouth, mouth_r: float, sections, wall: float = 0.002,
                 bowls: dict | None = None, tap: dict | None = None, sink: dict | None = None, slosh_r: float = 0.037, damping: float = 0.03):
        """bowls: name -> dict(radius, floor, height, ml). tap: dict(outlet, joint, max_angle,
        flow). sink: dict(x=(lo, hi), y=(lo, hi), z)."""
        m, d = env.model, env.data
        self.m, self.d, self.body = m, d, m.body(body).id
        self.name, self.pts, self.cap = body, np.asarray(points), float(volume_ml)
        self.mouth, self.mouth_r, self.sections, self.wall = np.array(mouth, float), mouth_r, sections, wall
        self.bowls = {k: dict(v, id=m.body(k).id, cap=np.pi * v["radius"] ** 2 * (v["height"] - v["floor"]) * 1e6) for k, v in (bowls or {}).items()}
        self.tap, self.sink = tap, sink
        self.ml, self.spilled, self.to_sink, self.poured = 0.0, 0.0, 0.0, 0.0
        self.max_head_carry = -1.0
        self.w = float(np.sqrt(1.841 * G / slosh_r))  # deep water; about 3.5 Hz for this radius
        self.zeta, self.s, self.ds = damping, np.zeros(2), np.zeros(2)
        self.vel, self.acc, self.k = np.zeros(3), np.zeros(3), 0
        self.empty = {b: (float(m.body_mass[b]), m.body_ipos[b].copy(), m.body_inertia[b].copy()) for b in [self.body] + [v["id"] for v in self.bowls.values()]}
        self.stream, self.spill_log, self.look = [], [], CLEAR
        self._drops = [m.body(f"drop{i}").mocapid[0] for i in range(12) if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"drop{i}") >= 0]
        for b in self.bowls.values():
            self._weigh(b["id"], b["ml"], b["floor"], b["ml"] / 1e6 / (np.pi * b["radius"] ** 2), b["radius"])
        env.hooks.append(self.step)
        env.props["water"] = self

    # --------------------------------------------------------------- shape
    def surface(self, ml: float, up) -> tuple[float, float]:
        """(height of the surface, height of the rim's lowest point) along the unit vector up,
        both in the container's own frame."""
        u = np.asarray(up, float)
        h = self.pts @ u
        k = int(np.clip(ml / self.cap * len(h), 0, len(h) - 1))
        lip = float(self.mouth @ u - self.mouth_r * np.sqrt(max(0.0, 1 - u[2] ** 2)))
        return float(np.partition(h, k)[k]), lip

    def ml_left_at(self, tilt: float) -> float:
        """How much stays in the container held still at this tilt (rad)."""
        u = np.array([np.sin(-tilt), 0, np.cos(tilt)])
        lip = float(self.mouth @ u - self.mouth_r * abs(u[0]))
        return float(((self.pts @ u) < lip).mean() * self.cap)

    # --------------------------------------------------------------- every step
    def step(self, m, d):
        self.k += 1
        if self.k % EVERY:
            return
        dt = m.opt.timestep * EVERY
        R = d.xmat[self.body].reshape(3, 3)
        p = d.xpos[self.body]
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.body, v6, 0)
        v = v6[3:] + np.cross(v6[:3], R[:, 2] * 0.35 * self.ml / 1e6 / (np.pi * 0.037 ** 2))  # near the middle of the water
        a = (v - self.vel) / dt
        self.vel = v.copy()
        self.acc += 0.4 * (a - self.acc)
        self.ds += dt * (-2 * self.zeta * self.w * self.ds - self.w ** 2 * (self.s - self.acc[:2] / G))
        self.s += dt * self.ds
        n = np.linalg.norm(self.s)
        if n > SLOSH_MAX:  # a real wave breaks instead of growing
            self.s *= SLOSH_MAX / n
            self.ds *= 0.5
        self._fill(m, d, p, R, dt)
        self.stream = []
        if self.ml > 0.5:
            up = np.r_[self.s, 1.0]
            u = R.T @ (up / np.linalg.norm(up))
            top, lip = self.surface(self.ml, u)
            head = top - lip
            self.head = head
            if head > 0:
                b = 2 * np.sqrt(max(2 * self.mouth_r * head - head ** 2, 0)) if head < self.mouth_r else 2 * self.mouth_r
                q = min(0.4 * b * head * np.sqrt(2 * G * head) * 1e6 * dt, self.ml)
                self.ml -= q
                low = -np.r_[u[:2], 0.0]
                n = np.linalg.norm(low)
                low = low / n if n > 1e-6 else np.array([1.0, 0, 0])
                lip_w = p + R @ (self.mouth + self.mouth_r * low)
                out = R[:, 2].copy()  # along the container, away from its bottom, also past horizontal
                out[2] = 0
                out /= max(np.linalg.norm(out), 1e-6)
                self._fall(lip_w, out * 0.6 * np.sqrt(2 * G * head) + v6[3:] + np.cross(v6[:3], lip_w - p), q)
        self._look(m, d)

    def tap_flow(self) -> float:
        if not self.tap:
            return 0.0
        q = float(self.d.qpos[self.m.joint(self.tap["joint"]).qposadr[0]])
        frac = np.clip((q - 0.05) / (self.tap["max_angle"] - 0.05), 0, 1)
        return float(frac * self.tap["flow"])

    def _fill(self, m, d, p, R, dt):
        q = self.tap_flow() * dt
        if q <= 0:
            return
        o = np.asarray(self.tap["outlet"])
        c = p + R @ self.mouth
        if R[2, 2] > 0.9 and np.hypot(*(c - o)[:2]) < self.mouth_r - 0.008 and c[2] < o[2]:
            take = min(q, max(0.0, self.cap * 0.98 - self.ml))
            self.ml += take
            self.to_sink += q - take
        else:
            self.to_sink += q

    def _fall(self, start, vel, q):
        self.poured += q
        hit = None
        for name, b in self.bowls.items():
            c, bR = self.d.xpos[b["id"]], self.d.xmat[b["id"]].reshape(3, 3)
            dz = start[2] - (c[2] + b["height"])
            if dz < 0 or bR[2, 2] < 0.95:
                continue
            t = (vel[2] + np.sqrt(vel[2] ** 2 + 2 * G * dz)) / G
            at = start[:2] + vel[:2] * t
            if np.hypot(*(at - c[:2])) < b["radius"] - 0.004:
                hit, land = b, np.r_[at, c[2] + b["floor"]]
                over = max(0.0, b["ml"] + q - b["cap"])
                b["ml"] += q - over
                self._spill(over, name)
                break
        if hit is None:
            t = (vel[2] + np.sqrt(vel[2] ** 2 + 2 * G * start[2])) / G
            at, s = start[:2] + vel[:2] * t, self.sink
            land = np.r_[at, 0.0]
            if s and s["x"][0] < start[0] < s["x"][1] and s["y"][0] < start[1] < s["y"][1] and start[2] > s["z"]:
                self.to_sink += q
                land = np.r_[start[:2], s["z"]]
            else:
                self._spill(q, "floor")
        T = (vel[2] + np.sqrt(vel[2] ** 2 + 2 * G * max(start[2] - land[2], 0))) / G
        self.stream = [start + vel * t - [0, 0, G / 2 * t * t] for t in np.linspace(0, T, 12)]

    def _spill(self, q, where):
        if q > 0:
            self.spilled += q
            if not self.spill_log or self.d.time - self.spill_log[-1]["t"] > 0.5 or self.spill_log[-1]["where"] != where:
                self.spill_log.append(dict(t=round(float(self.d.time), 2), where=where, ml=0.0))
            self.spill_log[-1]["ml"] += float(q)

    # --------------------------------------------------------------- weight and looks
    def _weigh(self, b, ml, z0, h, r):
        """Body b as its empty self plus a cylinder of water of depth h on z0."""
        M0, c0, I0 = self.empty[b]
        w = ml / 1000
        M = M0 + w
        zc = (M0 * c0[2] + w * (z0 + h / 2)) / M
        self.m.body_subtreemass[[0, b]] += M - self.m.body_mass[b]  # MuJoCo keeps this sum itself only when the model is built
        self.m.body_mass[b] = M
        self.m.body_ipos[b][2] = zc
        side = M0 * (zc - c0[2]) ** 2 + w * ((z0 + h / 2 - zc) ** 2 + h * h / 12 + r * r / 4)
        self.m.body_inertia[b] = I0 + [side, side, w * r * r / 2]

    def paint(self, look):
        """Draw the water this way from now on: CLEAR or BLUE."""
        self.look = look
        for i in range(self.m.ngeom):
            n = self.m.geom(i).name or ""
            if "_water" in n and self.m.geom_rgba[i][3] > 0:
                self.m.geom_rgba[i] = look
            elif self.m.body(self.m.geom_bodyid[i]).name.startswith("drop"):
                self.m.geom_rgba[i] = (*look[:3], min(1, look[3] + 0.1))

    def _look(self, m, d):
        left, top = self.ml / 1e6, self.wall
        for i, (a, b, ro) in enumerate(self.sections):
            g = m.geom(f"{self.name}_water{i}").id
            area = np.pi * (ro - self.wall) ** 2
            z0 = max(a, self.wall)
            h = min(left / area, b - z0)
            left -= h * area
            m.geom_size[g][1] = max(h / 2, 1e-4)
            m.geom_pos[g][2] = z0 + h / 2
            m.geom_rgba[g] = (*self.look[:3], self.look[3] if h > 1e-4 else 0.0)
            top = z0 + h if h > 1e-4 else top
        self._weigh(self.body, self.ml, self.wall, max(top - self.wall, 1e-3), 0.037)
        for name, b in self.bowls.items():
            g = m.geom(f"{name}_water").id
            h = b["ml"] / 1e6 / (np.pi * b["radius"] ** 2)
            m.geom_size[g][1], m.geom_pos[g][2] = max(h / 2, 1e-4), b["floor"] + h / 2
            m.geom_rgba[g] = (*self.look[:3], self.look[3] if h > 5e-4 else 0)
            self._weigh(b["id"], b["ml"], b["floor"], h, b["radius"])
        pts = self.stream
        if not pts and self.tap_flow() > 0:
            o, c = np.asarray(self.tap["outlet"]), d.xpos[self.body] + d.xmat[self.body].reshape(3, 3) @ self.mouth
            low = c[2] - 0.1 if np.hypot(*(c - o)[:2]) < self.mouth_r and c[2] < o[2] else self.sink["z"]
            pts = [np.r_[o[:2], z] for z in np.linspace(o[2], low, 12)]
        for i, k in enumerate(self._drops):
            d.mocap_pos[k] = pts[i] if pts else [0, 0, -3]


def drops_xml() -> str:
    """Twelve blobs that show the stream (pictures only)."""
    return "\n".join(f'<body name="drop{i}" mocap="true" pos="0 0 -3"><geom type="sphere" size="0.007" rgba="0.80 0.88 0.90 0.4" contype="0" conaffinity="0"/></body>' for i in range(12))
