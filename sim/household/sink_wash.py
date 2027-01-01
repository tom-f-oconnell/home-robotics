"""Washing the robot's fingers in an ordinary sink, as MJCF text plus the model of what it does to a hand.

- A brush tub stands in the sink: brushes on its walls like the counter station's soap tub, and a tray that leads the tap's water into it. The
  hand points straight down in it, beside the stream, so the water never runs over the motors. A small hole in its floor empties it.
- An ordinary pump bottle of dish soap stands beside the sink, its spout over a small ledge that runs into the tub.
- A kitchen towel hangs from a hook on the cabinet's front. The hand pinches it and pulls down.
HYPOTHETICAL: the tub isn't made. Counter frame as in sink.py. Water is a level and a soap share worked out from flow, not a fluid: no splashes."""

from __future__ import annotations

import mujoco
import numpy as np

from . import sink
from . import wash_station as ws
from .shapes import v

TUB_X, TUB_Y = 0.125, 0.22  # m: the tub's middle, to the side of the stream away from the lever
FLOOR_Z = sink.TOP - sink.SINK_DEPTH
VOLUME = 600.0  # ml in the tub up to the overflow (ws.WATER)
DRAIN = 15.0  # ml/s out of a 6 mm hole when full, by Torricelli with a flow factor of 0.6
SOAP_X, SOAP_Y, PUMP_H, PUMP_TRAVEL = 0.312, 0.40, 0.19, 0.014  # bottle on the counter beside the sink; height of the pump's top; its stroke
PUMP_N = (6.0, 12.0)  # N at the start and end of the stroke. ASSUMED
HOOK_X, HOOK_Z, TOWEL_W, TOWEL_T = 0.42, sink.TOP - 0.05, 0.050, 0.028  # the towel hangs bunched from one hook
INSERT, INSERT_X, INSERT_Y = ("soap", "rinse"), 0.085, 0.212
GREEN = "0.10 0.62 0.25"  # of the tub: white on a steel sink has no outline a camera can hold on to
LINKS, LINK = 5, 0.09
DRIED = 0.045  # m from the tips: as far as the towel should reach
HOOK_OUT = 0.048  # m: the towel's middle in front of the cabinet, so that the fingers can go 18 mm past it
TOWEL_N = 0.6  # friction of the fingers on cotton. ASSUMED


def soap_bottle(side, bx, by):
    """A pump bottle of dish soap on the counter, its spout towards the sink."""
    k = (PUMP_N[1] - PUMP_N[0]) / PUMP_TRAVEL
    return (f'<body name="soap_bottle" pos="{v(bx, by, sink.TOP)}"><geom name="soap_bottle" type="cylinder" size="0.032 0.07" pos="0 0 0.07" rgba="0.9 0.55 0.15 1"/>'
            f'<body name="soap_pump" pos="0 0 {v(PUMP_H)}"><joint name="soap_pump" type="slide" axis="0 0 -1" range="0 {v(PUMP_TRAVEL)}" limited="true" stiffness="{k:.1f}" springref="{v(-PUMP_N[0] / k)}" damping="8" armature="0.05"/>'
            f'<geom name="soap_pump" type="cylinder" size="0.014 0.006" pos="0 0 -0.006" mass="0.01" rgba="0.95 0.95 0.95 1" friction="1 0.01 0.001"/>'
            f'<geom type="capsule" size="0.005" fromto="0 0 -0.008 {v(-side * 0.065, 0)} -0.012" mass="0.004" rgba="0.95 0.95 0.95 1"/>'
            f'<geom type="capsule" size="0.005" fromto="0 0 -0.012 0 0 -0.045" mass="0.003" rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/></body></body>')


def parts(side=1, towel_x=None, soap_dy=0.0, insert=False):
    """side: which side of the stream (+1 = +x) the tub stands on."""
    white = 'rgba="0.93 0.94 0.95 1" friction="0.5 0.005 0.0001"'
    tub = ws.station("brush_tub", (side * TUB_X, TUB_Y, FLOOR_Z), 0.0, ("soap",), GREEN)
    # the tray: from under the tap to the tub's rim
    x1, x0 = TUB_X - ws.PITCH / 2, -0.03
    z = ws.RIM - 0.006
    tray = (f'<geom name="tub_tray" type="box" size="{v((x1 - x0) / 2, 0.085, 0.002)}" pos="{v(side * ((x0 + x1) / 2), TUB_Y + 0.02, FLOOR_Z + z)}" euler="0 {side * 3} 0" {white}/>'
            f'<geom name="tub_leg" type="box" size="0.006 0.05 {v(z / 2 - .004)}" pos="{v(side * (x0 + .01), TUB_Y + 0.02, FLOOR_Z + z / 2 - .004)}" {white}/>')
    x2 = TUB_X + ws.PITCH / 2  # the ledge under the soap's spout
    tray += f'<geom name="tub_ledge" type="box" size="{v((0.262 - x2) / 2, 0.085, 0.002)}" pos="{v(side * (x2 + 0.262) / 2, TUB_Y + 0.07, FLOOR_Z + z)}" euler="0 {-side * 3} 0" {white}/>'
    if insert:  # two standing tubs, soap and rinse, and the tap isn't used: a person fills them
        tub, tray = ws.station("sink_insert", (side * INSERT_X, INSERT_Y, FLOOR_Z), 0.0, INSERT, GREEN), ""
    bx, by = side * SOAP_X, SOAP_Y + soap_dy
    soap = soap_bottle(side, bx, by)
    tx = side * HOOK_X if towel_x is None else towel_x
    t = ""
    for i in reversed(range(LINKS)):
        pos = (tx, -HOOK_OUT, HOOK_Z) if i == 0 else (0, 0, -LINK)
        t = (f'<body name="towel_{i}" pos="{v(pos)}"><joint type="hinge" axis="1 0 0" damping="0.02" armature="0.0002"/><joint type="hinge" axis="0 1 0" damping="0.02" armature="0.0002"/>'
             f'<geom name="towel_{i}" type="box" size="{v(TOWEL_W / 2, TOWEL_T / 2, LINK / 2 - 0.001)}" pos="0 0 {v(-LINK / 2)}" mass="0.025" rgba="0.95 0.75 0.55 1" friction="{TOWEL_N} 0.01 0.001" priority="2" solref="0.01 1" solimp="0.6 0.9 0.006"/>{t}</body>')
    hook = f'<body name="towel_hook" pos="{v(tx, 0.0, HOOK_Z + 0.012)}"><geom type="capsule" size="0.004" fromto="0 0.02 0 0 {-HOOK_OUT - 0.002} 0" rgba="0.5 0.5 0.52 1" contype="0" conaffinity="0"/></body>'
    stream = f'<body name="stream" pos="0 {v(sink.OUTLET[1], 0)}"><geom name="stream" type="cylinder" size="0.005 {v((sink.OUTLET[2] - FLOOR_Z - ws.RIM) / 2)}" pos="0 0 {v((sink.OUTLET[2] + FLOOR_Z + ws.RIM) / 2)}" rgba="0.6 0.8 0.95 0" mass="0" group="1"/></body>'  # solid, so that the planner keeps the arms out of the water
    if insert:
        stream = ""
    return tub + (f'<body name="tub_inlet">{tray}</body>' if tray else "") + soap + hook + t + stream


def excludes():
    return '<exclude body1="tap_lever" body2="counter"/>' + "".join(f'<exclude body1="towel_{i}" body2="towel_{j}"/>' for i in range(LINKS) for j in range(i)) + "".join(f'<exclude body1="towel_{i}" body2="counter"/>' for i in range(LINKS))


def items(side=1, towel_x=None, soap_dy=0.0, insert=False):
    tx = side * HOOK_X if towel_x is None else towel_x
    tub = [ws.item("sink_insert", [side * INSERT_X, INSERT_Y, FLOOR_Z], 0.0, INSERT)]
    tub[0]["location"]["place"] = "sink"
    return (tub if insert else []) + [dict(id="brush_tub", name="brush tub in the sink", kind="fixture", sim_body="brush_tub", cells=["soap"], size_m=[ws.PITCH, 2 * ws.HY, ws.RIM],
                 location=dict(place="sink", pos=[side * TUB_X, TUB_Y, FLOOR_Z], known=True), uses=["scrub and rinse the robot's own fingers under the running tap"])][insert:] + [
            dict(id="soap_bottle", name="pump bottle of dish soap", kind="fixture", sim_body="soap_bottle", sim_joint="soap_pump", size_m=[0.064, 0.064, PUMP_H],
                 location=dict(place="counter beside the sink", pos=[side * SOAP_X, SOAP_Y + soap_dy, sink.TOP], known=True), uses=["press the pump once for a squirt of soap"]),
            dict(id="towel_hook", name="the robot's own kitchen towel on a hook", kind="fixture", sim_body="towel_hook", size_m=[TOWEL_W, TOWEL_T, LINKS * LINK],
                 location=dict(place="cabinet front", pos=[tx, 0.0, HOOK_Z + 0.012], known=True, on="tap", from_it=[tx, 0.0, HOOK_Z + 0.012]), uses=["dry the inside of the fingers: pinch it and pull down"])]


def find_tub(world, item, also=lambda: ()):
    """Look for a green tub in the sink by its color, leaving out what of it the water, the brushes and its own walls hide.
    also(): bodies that stand in it now and hide some of it too."""
    from homebot.eyes import ColourFinder

    m, d_ = world.m, mujoco.MjData(world.m)
    body = m.body(item).id
    P = []
    for g in range(m.ngeom):  # points all over its boxes
        if m.geom_bodyid[g] == body and m.geom(g).name:
            q = np.linspace(-1, 1, 14)
            u, w = (a.ravel() for a in np.meshgrid(q, q))
            for ax in range(3):
                for s in (-1, 1):
                    X = np.zeros((len(u), 3))
                    X[:, ax], X[:, (ax + 1) % 3], X[:, (ax + 2) % 3] = s, u, w
                    P.append(X * m.geom_size[g] + m.geom_pos[g])
    P = np.vstack(P)

    def seen(f, p, R):
        eye = (np.asarray(f.pos) - p) @ R
        mujoco.mj_kinematics(m, d_)
        o, Q = d_.xpos[body], d_.xmat[body].reshape(3, 3)
        way = (P - eye) @ Q.T
        far = np.linalg.norm(way, axis=1)
        geom, dist = np.full(len(P), -1, np.int32), np.zeros(len(P))
        was = m.geom_group.copy()
        m.geom_group[:] = np.where(np.isin(m.geom_bodyid, (body, m.body("counter").id, *(m.body(b).id for b in also()))), 0, 5)  # the sink's edge hides some too
        try:
            mujoco.mj_multiRay(m, d_, o + Q @ eye, (way / far[:, None]).ravel(), np.array([1, 0, 0, 0, 0, 0], np.uint8), 1, -1, geom, dist, None, len(P), 10.0)
        finally:
            m.geom_group[:] = was
        out = P[(geom < 0) | (dist > far - 0.002)]
        return out[np.random.default_rng(0).permutation(len(out))[:900]]

    green = lambda c: (c[..., 1] > 1.5 * c[..., 0]) & (c[..., 1] > 1.35 * c[..., 2]) & (c[..., 1] > 35)  # noqa: E731
    return ColourFinder(world, item, green, seen)


class SinkWash(ws.Wash):
    """Scrubbing as in the counter station, plus the tap, the soap and the towel. rinse_s counts only time in water that holds under 5% of a squirt's soap."""

    CLEAR = 0.05

    def __init__(self, env):
        super().__init__(env, "brush_tub", ("soap",))
        m = env.model
        self.sensor = False
        self.ml, self.soap, self.used, self.down, self.squirts = 0.0, 0.0, 0.0, False, 0
        self.lever, self.pump = m.joint("tap_lever").qposadr[0], m.joint("soap_pump").qposadr[0]
        self.stream = m.geom("stream").id
        self.towels = [m.body(f"towel_{i}").id for i in range(LINKS)]
        self.stream_gap = {s: 1.0 for s in "rl"}  # least level distance (m) from the stream to the palm or wrist
        self.palm = {s: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in (f"link_{s}5", f"link_{s}6") and m.geom_contype[g]] for s in "rl"}
        self.touched = []  # who pressed or moved what, in order

    def level(self):
        return ws.FLOOR + (ws.WATER - ws.FLOOR) * min(1.0, self.ml / VOLUME)

    def __call__(self, m, d):
        if (self.k + 1) % self.every:
            self.k += 1
            return
        dt = m.opt.timestep * self.every
        flow = sink.FLOW_MAX * float(np.clip(d.qpos[self.lever] / sink.LEVER_MAX, 0, 1))
        flow = 0.0 if flow < 3 else flow
        if self.sensor:  # a touch-free tap: runs while a hand is in the tub
            o = d.xpos[self.body]
            flow = 60.0 if any(np.hypot(*(d.site_xpos[m.site(f"{s}_tcp").id] - o)[:2]) < 0.05 and d.site_xpos[m.site(f"{s}_tcp").id][2] - o[2] < 0.15 for s in "rl") else 0.0
        self.used += flow * dt
        m.geom_rgba[self.stream, 3] = 0.7 if flow else 0.0
        p = d.qpos[self.pump]
        if p > 0.010 and not self.down:
            self.down, self.squirts = True, self.squirts + 1
            self.soap = min(2.0, self.soap + 1.0)
        elif p < 0.004:
            self.down = False
        out = DRAIN * np.sqrt(self.ml / VOLUME)
        self.ml += (flow - out) * dt
        over = max(0.0, self.ml - VOLUME)
        self.ml = min(max(self.ml, 0.0), VOLUME)
        if self.ml > 1:
            self.soap *= np.exp(-(out * dt + over) / max(self.ml, 50.0))  # well mixed
        if flow:
            for s in "rl":
                for g in self.palm[s]:
                    gap = float(np.hypot(*(d.geom_xpos[g][:2] - np.array(sink.OUTLET[:2])))) - m.geom_rbound[g]
                    if d.geom_xpos[g][2] - m.geom_rbound[g] < sink.OUTLET[2] and gap < 0.3:
                        fr = np.zeros(6)
                        gap = mujoco.mj_geomDistance(m, d, g, self.stream, 0.3, fr)
                    self.stream_gap[s] = min(self.stream_gap[s], gap)
        was, ws.WATER = ws.WATER, self.level()
        wet_before = {s: [x.copy() for x in self.score[s]["scrub_m"]] for s in "rl"}
        try:
            super().__call__(m, d)
        finally:
            ws.WATER = was
        o, R = d.xpos[self.body], d.xmat[self.body].reshape(3, 3)
        for s in "rl":
            tcp = (d.site_xpos[m.site(f"{s}_tcp").id] - o) @ R
            if abs(tcp[0]) < ws.PITCH / 2 and abs(tcp[1]) < ws.HY and tcp[2] < 0.2:
                for i, (b, P, N, up) in enumerate(self.pts[s]):
                    z = ((P @ d.xmat[b].reshape(3, 3).T + d.xpos[b] - o) @ R)[:, 2]
                    under = z < self.level()
                    if self.soap < 0.05:
                        self.score[s]["scrub_m"][i] = wet_before[s][i]  # no soap, no wash
                        self.score[s]["rinse_s"][i] += dt * under
                    elif self.soap > 0.2:
                        self.score[s]["rinse_s"][i][under] = 0.0
            self._dry(m, d, s, dt)

    def _dry(self, m, d, s, dt):
        for i, (b, P, N, up) in enumerate(self.pts[s]):
            W, n = P @ d.xmat[b].reshape(3, 3).T + d.xpos[b], N @ d.xmat[b].reshape(3, 3).T
            vel6 = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel6, 0)
            for t in self.towels:
                Q = d.xmat[t].reshape(3, 3)
                mid = d.xpos[t] + Q @ [0, 0, -LINK / 2]
                loc, nl = (W - mid) @ Q, n @ Q
                on = (np.abs(loc) < np.array([TOWEL_W / 2 + 0.004, TOWEL_T / 2 + 0.002, LINK / 2])).all(1) & (nl[:, 0] * np.sign(loc[:, 0]) < -0.5)
                if on.any():
                    vt = np.zeros(6)
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, t, vt, 0)
                    self.score[s]["towel_m"][i] += on * np.linalg.norm(vel6[3:] - vt[3:]) * dt

    def inner(self, s, line):
        """The points on the gripping faces: they look at the other finger."""
        m = self.env.model
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        k = m.site(f"{s}_tcp").id
        S, p = d.site_xmat[k].reshape(3, 3), d.site_xpos[k]
        out = []
        for b, P, N, up in self.pts[s]:
            X = d.xmat[b].reshape(3, 3)
            out.append(((N @ X.T @ S)[:, 1] * np.sign(((P @ X.T + d.xpos[b] - p) @ S)[:, 1].mean()) < -0.7) & (up < line))
        return np.concatenate(out)

    def summary(self, s, line, **k):
        out = super().summary(s, line, **k)
        g = self.inner(s, min(line, DRIED))
        out["dried"] = round(float(np.mean(self.get(s, "towel_m")[g] >= 0.05)), 3)
        return out | {"stream_to_motor_mm": round(1e3 * self.stream_gap[s])}


class InsertWash(SinkWash):
    """The two-tub insert: standing water, as at the counter station, and the towel."""

    def __init__(self, env):
        ws.Wash.__init__(self, env, "sink_insert", INSERT)
        self.sensor, self.used, self.stream_gap = False, 0.0, {"r": 1.0, "l": 1.0}
        self.towels = [env.model.body(f"towel_{i}").id for i in range(LINKS)]

    def __call__(self, m, d):
        ws.Wash.__call__(self, m, d)
        if self.k % self.every == 0:
            for s in "rl":
                self._dry(m, d, s, m.opt.timestep * self.every)
