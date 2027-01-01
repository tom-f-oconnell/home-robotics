"""Light as in a real home, in real units, for the robot's cameras (camera.py). Optional: nothing here is used unless HOMEBOT_LIGHT is set.

The simulator's own lights are even and shine through everything. Here each picture is lit again from scratch: the simulator gives the colour of every
surface and its distance, and this file works out how many lux fall on it.

  * Lamps have a brightness in lumens and a pattern (`Lamp.kind`): a bare bulb shines all round, a ceiling panel mostly down, a recessed spot in a
    cone, a shaded table lamp up and down and dimly through its shade.
  * Shadows come from depth pictures taken from the lamps.
  * Light thrown back by walls, floor and furniture is carried by a few dozen small lights put where the lamps' rays land, with shadows of their
    own, so it is darker under a table or inside a cupboard.
  * Windows (with sun, sky or a street lamp behind them), TV screens and mirrors are flat patches laid over the scene (`Patch`), since most of our
    scenes have none. A mirror shows the room. A dark window or a TV that is off mirrors it faintly.
  * Glossy surfaces show highlights of the lamps.
  * Where a scene has no walls or ceiling, the room's box stands in for them.

sensor.py turns the result (cd/m2) into a picture. What 1 lux is, is then fixed by physics, not by taste: a matt surface that throws back the share a of
E lux has a * E / pi cd/m2, and the sensor counts the photons of that.

    rig = make_rig(m, d, "evening")       # or from the environment, as Camera does:
    HOMEBOT_LIGHT=evening                 # one of PRESETS
    HOMEBOT_LUX=10                        # scale all light so that this much falls on the work surface or floor in front of the robot
    HOMEBOT_LAMP=300 HOMEBOT_LAMP_AT=-0.25,0   # the robot's own lamp in lumens, and where: m to the right of its head camera and above it
"""

from __future__ import annotations

import os
import zlib
from dataclasses import dataclass, field, replace

import mujoco
import numpy as np

GAMMA = 2.2  # the simulator's colours are meant for a screen
BOUNCE = 0.5  # share of the light an average room throws back: pale walls, darker floor and furniture (a guess)
WARM, NEUTRAL, DAY, BLUE = (1.25, 1.0, 0.55), (1.1, 1.0, 0.8), (0.97, 1.0, 1.08), (0.75, 0.95, 1.5)  # red, green, blue for the same lux
LUMA = np.array([0.2126, 0.7152, 0.0722])


SWITCHES: dict = {}  # a lamp's `switch` -> function of the scene's data giving 0 (off) to 1: for a scene with switches that work


def _tint(c):
    c = np.asarray(c, float)
    return c / (c @ LUMA)


@dataclass
class Lamp:
    name: str
    pos: tuple
    lumens: float
    kind: str = "bulb"  # "bulb" all round, "panel" flat and wide, "spot" a cone, "shade" a shaded lamp
    down: tuple = (0.0, 0.0, -1.0)  # which way panel and spot point
    beam: float = 60.0  # degrees across where a spot is half as bright
    size: float = 0.04  # m, radius of what glows
    colour: tuple = WARM
    on: bool = True
    switch: str | None = None  # the wall switch that turns it on

    def intensity(self, v):
        """Candela towards unit vectors v (n, 3), pointing away from the lamp."""
        c = v @ np.asarray(self.down, float)
        if self.kind == "panel":
            return self.lumens / np.pi * np.maximum(c, 0)
        if self.kind == "spot":
            k = np.log(0.5) / np.log(np.cos(np.radians(self.beam / 2)))
            return self.lumens * (k + 1) / (2 * np.pi) * np.maximum(c, 0) ** k
        if self.kind == "shade":  # 35% each up and down through the openings (about 35 degrees to either side), 30% through the shade
            k = 3.5
            return self.lumens * (0.35 * (k + 1) / (2 * np.pi) * np.abs(c) ** k + 0.30 / (4 * np.pi) * 1.27 * np.sqrt(np.maximum(1 - c * c, 0)))
        return np.full(len(v), self.lumens / (4 * np.pi))


@dataclass
class Patch:
    """A flat rectangle on a wall or a stand. R's columns: to the right, up, and out of it into the room."""
    name: str
    kind: str  # "window", "screen" or "mirror"
    pos: tuple
    R: np.ndarray
    half: tuple  # m, half width and half height
    nits: float = 0.0  # cd/m2 of its own on average
    colour: tuple = DAY
    picture: np.ndarray | None = None  # (h, w, 3), averaging about 1: what it shows
    mirrors: float = 0.0  # share of light it throws back like a mirror
    sun: tuple | None = None  # (direction towards the sun, lux straight on), for a window

    @property
    def area(self):
        return 4 * self.half[0] * self.half[1]


@dataclass
class Rig:
    lo: np.ndarray  # the room's corners, m
    hi: np.ndarray
    lamps: list = field(default_factory=list)
    patches: list = field(default_factory=list)
    wall: tuple = (0.72, 0.70, 0.66)  # share of light thrown back
    ceiling: tuple = (0.80, 0.80, 0.78)
    floor: tuple = (0.35, 0.28, 0.20)
    scale: float = 1.0  # all light but the robot's own times this
    own: float = 0.0  # lumens of the lamp on the robot's head
    own_at: tuple = (0.0, 0.06)  # m, to the right of the camera and above it

    def lumens(self) -> float:
        return self.scale * (sum(x.lumens for x in self.lamps if x.on) + sum(np.pi * p.nits * p.area for p in self.patches))

    def state(self):
        return (self.scale, self.own, tuple((x.name, x.on, x.lumens, tuple(x.pos)) for x in self.lamps), tuple((p.name, p.nits) for p in self.patches))


# ------------------------------------------------------------------------------------------ taking pictures from anywhere
class Raw:
    """Colour-without-light and depth from any place, in one scene."""

    def __init__(self, m, size=768):
        self.m, self.size = m, size
        g = m.vis.global_
        g.offwidth, g.offheight = max(g.offwidth, size), max(g.offheight, size)
        smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0
        self.r = mujoco.Renderer(m, size, size, max_geom=max(10000, 2 * m.ngeom + 200))
        m.vis.quality.offsamples = smooth
        self.hidden = np.zeros(m.ngeom, bool)

    def close(self):
        self.r.close()

    def scene(self, d, hide=None):
        """hide: (ngeom,) bool, geoms that don't count."""
        m = self.m
        old = m.geom_group.copy()
        if hide is not None:
            m.geom_group[hide] = 5
        try:
            self.r.update_scene(d)
        finally:
            m.geom_group[:] = old
        flat(self.r.scene)
        for f in ("mjRND_SHADOW", "mjRND_REFLECTION", "mjRND_SKYBOX", "mjRND_FOG", "mjRND_HAZE"):
            self.r.scene.flags[getattr(mujoco.mjtRndFlag, f)] = 0

    def shoot(self, pos, R, tan, size, near=0.02, far=40.0, colour=False, labels=False):
        """From pos, looking along R's third column (x right, y down), tan: of half the view. size: pixels, a number or (rows, columns); tan is for
        the rows. Returns depth along the view (0: nothing there), and with colour=True the colours, with labels=True the geom numbers."""
        h, w = (size, size) if np.isscalar(size) else size
        sc, ctx = self.r.scene, self.r._mjr_context
        for c in sc.camera:
            c.pos, c.forward, c.up = pos, R[:, 2], -R[:, 1]
            c.frustum_near, c.frustum_far = near, far
            c.frustum_top, c.frustum_bottom, c.frustum_center, c.frustum_width = near * tan, -near * tan, 0, near * tan * w / h
            c.orthographic = 0
        rect = mujoco.MjrRect(0, 0, w, h)
        self.r._gl_context.make_current()
        z = np.empty((h, w), np.float32)
        rgb = np.empty((h, w, 3), np.uint8) if colour else None
        mujoco.mjr_render(rect, sc, ctx)
        mujoco.mjr_readPixels(rgb, z, rect, ctx)
        out = [np.where(z > 0, near * far / (near + z * (far - near)), 0)[::-1]]
        if colour:
            out.append(rgb[::-1])
        if labels:
            flags = sc.flags.copy()
            sc.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = sc.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = 1
            rgb = np.empty((h, w, 3), np.uint8)
            mujoco.mjr_render(rect, sc, ctx)
            mujoco.mjr_readPixels(rgb, None, rect, ctx)
            np.copyto(sc.flags, flags)
            k = rgb[::-1].astype(np.int64) @ [1, 256, 65536]
            table = np.full(sc.ngeom + 1, -1)
            for g in sc.geoms[: sc.ngeom]:
                if g.segid != -1 and g.objtype == mujoco.mjtObj.mjOBJ_GEOM:
                    table[g.segid + 1] = g.objid
            out.append(table[np.minimum(k, sc.ngeom)])
        return out[0] if len(out) == 1 else out


def flat(scene):
    """Every surface in its own colour, however it faces: no lights, no shadows, no shine."""
    x = scene.lights[0]
    scene.nlight = 1
    x.headlight, x.castshadow = 1, 0
    x.ambient, x.diffuse, x.specular = (1, 1, 1), (0, 0, 0), (0, 0, 0)
    for k in range(scene.ngeom):
        if scene.geoms[k].emission:
            scene.geoms[k].emission = 0


def looking(z):
    """Axes (x right, y down, z ahead) of a view along z."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.cross([0, 0, 1.0] if abs(z[2]) < 0.9 else [1.0, 0, 0], z)
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


class Shadow:
    """What one point sees: a wide view, or six for a lamp that shines all round."""

    def __init__(self, raw, pos, axis=None, size=512, near=0.03):
        self.pos, self.size = np.asarray(pos, float), size
        self.tan = 1.0 if axis is None else 3.0
        self.views = [looking(v) for v in ((0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))] if axis is None else [looking(axis)]
        self.maps = [raw.shoot(self.pos, R, self.tan, size, near) for R in self.views]
        self.shots = raw

    def _px(self, c):
        return ((c[:, :2] / c[:, 2:3] / self.tan + 1) * self.size / 2 - 0.5).astype(np.float32)

    def lit(self, P, N):
        """(n,) share of the light that reaches points P with normals N: 0 in shadow, 1 in the open."""
        import cv2

        v = P - np.float32(self.pos)
        dist = np.sqrt(np.einsum("ij,ij->i", v, v))
        v = v + N * (0.006 + 3.5 / self.size * dist * self.tan)[:, None]  # a little off the surface, or it would shade itself
        out = np.ones(len(P), np.float32)
        face = np.argmax(np.stack([v @ R[:, 2] for R in self.views]), 0) if len(self.views) > 1 else np.zeros(len(P), int)
        for k, (R, zmap) in enumerate(zip(self.views, self.maps)):
            i = np.flatnonzero(face == k)
            if not len(i):
                continue
            c = (v if len(i) == len(v) else v[i]) @ np.float32(R)
            ok = c[:, 2] > 0.02
            uv = self._px(np.where(ok[:, None], c, 1.0))
            inv = np.where(zmap > 0, 1 / np.maximum(zmap, 1e-4), 0).astype(np.float32)
            mine = 1 / np.maximum(c[:, 2], 1e-4)
            s = np.zeros(len(i), np.float32)
            for a, b in ((-0.7, -0.7), (0.7, -0.7), (-0.7, 0.7), (0.7, 0.7)):
                near = _look_up(cv2, inv, uv + np.float32([a, b]))
                s += 0.25 * np.clip((mine * 1.015 - near) / (0.01 * mine) + 0.5, 0, 1)
            inside = ok & (np.abs(uv - self.size / 2).max(1) < self.size / 2 - 1)
            out[i] = np.where(inside, s, 1.0 if self.tan > 1 else s)
        return out


def _look_up(cv2, im, uv):
    """Nearest pixel for any number of points (cv2 takes at most 32767 in a row)."""
    u = np.clip(np.round(uv).astype(np.int32), 0, im.shape[1] - 1)
    return im[u[:, 1], u[:, 0]]


def _around(n, axis=None, cos=True, turn=0.0):
    """n directions spread evenly: over the whole sphere, or round an axis, by the cosine."""
    k = np.arange(n) + 0.5
    a = np.pi * (3 - np.sqrt(5)) * k + turn
    c = 1 - 2 * k / n if axis is None else np.sqrt(1 - k / n)
    s = np.sqrt(np.maximum(1 - c * c, 0))
    v = np.c_[s * np.cos(a), s * np.sin(a), c]
    return v if axis is None else v @ looking(axis).T


@dataclass
class Small:
    """One point that light comes from, for shading: a piece of a lamp or patch, or a spot on a wall that throws light back."""
    pos: np.ndarray
    cd: object  # (n, 3) unit vectors away from it -> (n,) candela
    tint: np.ndarray
    shadow: Shadow
    size: float  # m: nearer than this it isn't a point any more
    shines: bool = False  # makes highlights
    sun: Patch | None = None


# ------------------------------------------------------------------------------------------ shading
class Light:
    """One state of the scene, lit by a Rig. `prepare(d)`, then `shade` any picture of it."""

    def __init__(self, m, rig: Rig, clear=(), gloss=None, bounces=22, stride=4, raw=None):
        self.m, self.rig, self.bounces, self.stride = m, rig, bounces, stride
        self.raw = raw or Raw(m)
        self.see_through = np.zeros(m.ngeom, bool)
        self.see_through[list(clear)] = True
        self.gloss = gloss  # (ngeom + 1, 2): share mirrored straight on, sharpness
        self.key, self.small, self.full = None, [], {}

    def close(self):
        self.raw.close()

    # ---------------------------------------------------- where light comes from
    def prepare(self, d, head=None):
        """head: (pos, R) of the head camera, for the robot's own lamp beside it."""
        for x in self.rig.lamps:
            if x.switch in SWITCHES:
                level = float(SWITCHES[x.switch](d))
                full = self.full.setdefault(x.name, x.lumens)
                x.on, x.lumens = level > 0, full * max(level, 1e-6)
        key = (self.rig.state(), zlib.crc32(np.round(d.geom_xpos, 5).tobytes()), zlib.crc32(np.round(d.geom_xmat, 4).tobytes()),
               None if head is None or not self.rig.own else zlib.crc32(np.round(np.r_[head[0], head[1].ravel()], 4).tobytes()))
        if key == self.key:
            return
        self.key, rig, raw = key, self.rig, self.raw
        raw.scene(d, self.see_through)
        self.data, self.small, rays = d, [], []
        own = []
        if rig.own and head is not None:  # beside the camera: a wide cone the way it looks, and not scaled with the room's light
            own = [Lamp("own", tuple(head[0] + head[1][:, :2] @ [rig.own_at[0], -rig.own_at[1]]), rig.own, "spot", tuple(head[1][:, 2]), beam=90.0, size=0.01, colour=NEUTRAL)]
        self.glow = [x for x in rig.lamps if x.on and x.lumens * rig.scale > 1e-9]
        for x in [*self.glow, *own]:
            k = 1.0 if x in own else rig.scale
            tint, axis = _tint(x.colour), None if x.kind in ("bulb", "shade") else np.asarray(x.down, float)
            spots = [np.asarray(x.pos, float)]
            if x.size > 0.1:  # a wide lamp casts soft shadows: four pieces
                F = looking(x.down)
                spots = [spots[0] + 0.5 * x.size * (a * F[:, 0] + b * F[:, 1]) for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
            for p in spots:
                sh = Shadow(raw, p, axis)
                cd = (lambda v, x=x, q=k / len(spots): q * x.intensity(v))
                self.small.append(Small(p, cd, tint, sh, max(x.size, 0.03), True))
                rays.append((sh, cd, tint, axis, k * x.lumens / len(spots)))
        for p in rig.patches:
            n, lum = np.asarray(p.R)[:, 2], p.nits * rig.scale
            if lum > 1e-9:
                spots = [np.asarray(p.pos) + n * 0.03 + 0.5 * (a * p.half[0] * p.R[:, 0] + b * p.half[1] * p.R[:, 1])
                         for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
                for q in spots:
                    sh = Shadow(raw, q, n)
                    cd = (lambda v, n=n, i=lum * p.area / 4: i * np.maximum(v @ n, 0))
                    self.small.append(Small(q, cd, _tint(p.colour), sh, 0.5 * min(p.half), True))
                    rays.append((sh, cd, _tint(p.colour), n, np.pi * lum * p.area / 4))
            if p.sun is not None and rig.scale > 0:
                self._sun(p, rays)
        total = sum(r[-1] for r in rays)
        for j, (sh, cd, tint, axis, lm) in enumerate(rays):
            self._throw_back(sh, cd, tint, axis, lm, max(1, round(self.bounces * lm / total)), j)

    def _sun(self, p, rays):
        to, lux = np.asarray(p.sun[0], float) / np.linalg.norm(p.sun[0]), p.sun[1] * self.rig.scale
        far = 30.0
        q = np.asarray(p.pos) + far * to
        sh = Shadow.__new__(Shadow)
        sh.pos, sh.size, sh.tan, sh.views, sh.shots = q, 768, 3.5 / far, [looking(-to)], self.raw
        z = self.raw.shoot(q, sh.views[0], sh.tan, sh.size, 1.0, far + 15)
        # what stands outside the window, or is the wall it is in, doesn't shade: the sun comes in through the opening only
        g = ((np.arange(sh.size) + 0.5) / sh.size * 2 - 1) * sh.tan
        at = q + np.dstack([g[None] * z, g[:, None] * z, z]) @ sh.views[0].T
        z[(at - p.pos) @ p.R[:, 2] < 0.10] = 0
        sh.maps = [z]
        s = Small(q, lambda v: np.full(len(v), lux * far**2), _tint((1.06, 1.0, 0.85)), sh, 0.0, True, p)
        self.small.append(s)
        # the patch of sun on the floor lights the room
        u = np.array([(a, b) for a in (-0.5, 0.5) for b in (-0.5, 0.5)])
        for a, b in u:
            o = np.asarray(p.pos) + a * p.half[0] * p.R[:, 0] + b * p.half[1] * p.R[:, 1] + 0.05 * p.R[:, 2]
            z = self.raw.shoot(o, looking(-to), 0.05, 8)
            lm = lux * p.area / 4 * max(-float(to @ p.R[:, 2]), 0)
            self._spot_on(o, -to, float(z[4, 4]), None, lm, s.tint)

    def _throw_back(self, sh, cd, tint, axis, lumens, n, j):
        v = _around(n * 4, axis, turn=j)
        w = cd(v) / (1 if axis is None else np.maximum(v @ axis, 1e-3))  # the directions already follow the cosine
        if w.sum() <= 0:
            return
        # the n strongest-lit directions out of 4 n, evenly through the running total
        c = np.cumsum(w) / w.sum()
        for i in np.searchsorted(c, (np.arange(n) + 0.5) / n):
            face = int(np.argmax([v[i] @ R[:, 2] for R in sh.views]))
            q = v[i] @ sh.views[face]
            a, b = np.clip(((q[:2] / q[2] / sh.tan + 1) * sh.size / 2).astype(int), 0, sh.size - 1) if q[2] > 1e-3 else (0, 0)
            z = float(sh.maps[face][b, a]) if np.abs(q[:2]).max() < q[2] * sh.tan else 0.0
            self._spot_on(sh.pos, v[i], z / max(q[2], 1e-3), None, lumens / n, tint)

    def _spot_on(self, o, v, dist, n, lumens, tint):
        """Light of `lumens` leaving o along v lands on the first thing at `dist` (0: on the room's box) and is thrown back from there."""
        rig = self.rig
        box, face = self._to_box(o[None], v[None])
        if not 0 < dist <= box[0] + 0.05:
            dist, n = float(box[0]), self._box_normal(face[0])
            a = np.array(rig.floor if face[0] == 2 else rig.ceiling if face[0] == 5 else rig.wall)
        else:  # its own colour and slope, from a small picture of it
            z, rgb = self.raw.shoot(o, looking(v), 0.03, 9, colour=True)
            a = (rgb[3:6, 3:6].reshape(-1, 3).mean(0) / 255) ** GAMMA
            g = (np.arange(9) - 4) / 4.5 * 0.03
            at = np.dstack([g[None] * z, g[:, None] * z, z]) @ looking(v).T
            n = np.cross(at[4, 7] - at[4, 1], at[7, 4] - at[1, 4]) if z[4, [1, 7]].all() and z[[1, 7], 4].all() else -v
            n = n / max(np.linalg.norm(n), 1e-12)
            n = -v if not np.isfinite(n).all() or abs(n @ v) < 0.05 else n * -np.sign(n @ v)
        p = o + v * dist + 0.02 * n
        lm = lumens * np.asarray(tint) * a / (1 - BOUNCE)  # and what is thrown back a second time and on, from about there too
        y = float(lm @ LUMA)
        if y > 0:
            self.small.append(Small(p, lambda u, n=n, i=y / np.pi: i * np.maximum(u @ n, 0), lm / y, Shadow(self.raw, p, n, 160), 0.45))

    def _to_box(self, o, v):
        """How far to the room's box, and which side: 0..2 its low x, y, z, 3..5 its high ones."""
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(v > 0, (self.rig.hi - o) / v, np.where(v < 0, (self.rig.lo - o) / v, np.inf))
        t = np.where(t > 1e-3, t, np.inf)
        k = np.argmin(t, 1)
        return t[np.arange(len(t)), k], k + 3 * (v[np.arange(len(t)), k] > 0)

    @staticmethod
    def _box_normal(face):
        n = np.zeros(3)
        n[int(face) % 3] = 1 if face < 3 else -1
        return n

    # ---------------------------------------------------- how much falls where
    def lux(self, P, N, view=None, gloss=None):
        """Light on points: (n, 3) lux for red, green, blue, and with view (unit vectors to the camera) what glossy ones throw there, in cd/m2."""
        P, N = np.float32(P), np.float32(N)
        E = np.zeros((len(P), 3), np.float32)
        S = np.zeros_like(E)
        for s in self.small:
            v = P - np.float32(s.pos)
            r2 = np.einsum("ij,ij->i", v, v)
            v /= np.sqrt(np.maximum(r2, 1e-9))[:, None]
            cos = -np.einsum("ij,ij->i", v, N)
            e = s.cd(v) * np.maximum(cos, 0) / (r2 + s.size**2)
            if s.sun is not None:
                p = s.sun
                t = ((p.pos - P) @ p.R[:, 2]) / np.minimum(-(v @ p.R[:, 2]), -1e-6)
                q = P - v * t[:, None] - p.pos
                edge = [np.clip((p.half[k] - np.abs(q @ p.R[:, k])) / (0.009 * np.maximum(t, 1)) + 0.5, 0, 1) for k in (0, 1)]  # the sun is half a degree wide
                e *= edge[0] * edge[1] * (t > 0)
            on = np.flatnonzero(e > 1e-7)
            if not len(on):
                continue
            x = np.zeros(len(P), np.float32)
            x[on] = e[on] * s.shadow.lit(P[on], N[on])
            E += x[:, None] * s.tint.astype(np.float32)
            if s.shines and view is not None:
                h = view - v
                h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-9
                ks, k = gloss[:, 0], np.minimum(gloss[:, 1], 2 / max((s.size / np.sqrt(max(np.median(r2), 0.01))) ** 2, 1e-6))
                S += (x * ks * (k + 8) / (8 * np.pi) * np.maximum((h * N).sum(1), 0) ** k)[:, None] * s.tint.astype(np.float32)
        return E, S

    def level(self, xy, z, n=(0, 0, 1.0)) -> float:
        """Lux on a flat meter lying at these places (k, 2), on average."""
        P = np.c_[np.atleast_2d(xy), np.full(len(np.atleast_2d(xy)), z)]
        return float((self.lux(P, np.tile(np.asarray(n, float), (len(P), 1)))[0] @ LUMA).mean())

    # ---------------------------------------------------- a picture
    def shade(self, colours, depth, geom, f, pos, R, mirror=True, need=None):
        """cd/m2 (h, w, 3) of a view from pos with axes R (x right, y down, z ahead).
        colours: (h, w, 3) uint8 drawn with `flat` light; depth 0: nothing there; geom: numbers of what is seen, -1 for none.
        need: (h, w) bool, the part that matters: the rest may be wrong."""
        h, w = depth.shape
        x, y = (np.arange(w) + 0.5 - w / 2) / f, (np.arange(h) + 0.5 - h / 2) / f
        D = np.dstack([np.broadcast_to(x, (h, w)), np.broadcast_to(y[:, None], (h, w)), np.ones((h, w))]).astype(np.float32)
        a = (colours.astype(np.float32) / 255) ** GAMMA
        none = (geom < 0) | (depth <= 0) | (depth > 30)
        z = depth.astype(np.float32).copy()
        s = self.stride
        rows, cols = np.r_[0 : h - 1 : s, h - 1], np.r_[0 : w - 1 : s, w - 1]
        at = np.ix_(rows, cols)
        N = np.zeros((h, w, 3), np.float32)
        if none.any():  # walls and ceiling that the scene hasn't got
            v, u = np.nonzero(none)
            ray = D[v, u] @ R.T
            t, face = self._to_box(np.broadcast_to(pos, ray.shape), ray)
            t = np.where(np.isfinite(t), t, 30.0)
            z[v, u] = t
            r = self.rig
            a[v, u] = np.array([r.wall, r.wall, r.floor, r.wall, r.wall, r.ceiling], np.float32)[face]
        P = D * z[..., None]
        # slope of every pixel, from the nearer neighbour on each axis, so that it doesn't reach over an edge
        def step(ax):
            d1 = np.diff(P, axis=ax)
            pad = [(0, 0)] * 3
            pad[ax] = (0, 1)
            fw = np.pad(d1, pad, mode="edge")
            pad[ax] = (1, 0)
            bw = np.pad(d1, pad, mode="edge")
            return np.where(np.abs(fw[..., 2:]) < np.abs(bw[..., 2:]), fw, bw)

        N = np.cross(step(0), step(1))
        N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-20
        N *= -np.sign((N * D).sum(2, keepdims=True) + 1e-20)
        ps, ns, gs = P[at].reshape(-1, 3) @ R.T + pos, N[at].reshape(-1, 3) @ R.T, geom[at].ravel()
        ray = D[at].reshape(-1, 3) @ R.T
        gl = self.gloss[gs] if self.gloss is not None else np.zeros((len(gs), 2))
        ray = -ray / np.linalg.norm(ray, axis=1, keepdims=True)
        if need is None:
            E, S = self.lux(ps, ns, ray, gl)
        else:
            import cv2

            i = np.flatnonzero(cv2.dilate(need.astype(np.uint8), np.ones((2 * s + 1,) * 2, np.uint8))[at])
            E, S = np.zeros((2, len(ps), 3), np.float32)
            E[i], S[i] = self.lux(ps[i], ns[i], ray[i], gl[i])
        k = (len(rows), len(cols))
        E, S = self._fill(E.reshape(*k, 3), S.reshape(*k, 3), z, N, rows, cols)
        L = a * E / np.pi + S
        if mirror:
            self._lay_over(L, z, f, pos, R)
        return L

    def _fill(self, E, S, z, N, rows, cols):
        """From every third pixel to all: each takes from the corners round it that lie on the same surface."""
        h, w = z.shape
        i, j = np.minimum(np.arange(h) // self.stride, len(rows) - 2), np.minimum(np.arange(w) // self.stride, len(cols) - 2)
        fy = ((np.arange(h) - rows[i]) / (rows[i + 1] - rows[i])).astype(np.float32)[:, None]
        fx = ((np.arange(w) - cols[j]) / (cols[j + 1] - cols[j])).astype(np.float32)[None]
        zs, ns = z[np.ix_(rows, cols)], N[np.ix_(rows, cols)]
        oE, oS, W = np.zeros((h, w, 3), np.float32), np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
        for a in (0, 1):
            for b in (0, 1):
                q = np.ix_(i + a, j + b)
                g = (fy if a else 1 - fy) * (fx if b else 1 - fx) + 0.02
                g = g * (np.exp(-np.abs(zs[q] - z) / (0.015 * z + 1e-6)) * np.maximum((ns[q] * N).sum(2), 0) ** 6 + 1e-5)
                oE += g[..., None] * E[q]
                oS += g[..., None] * S[q]
                W += g
        return oE / W[..., None], oS / W[..., None]

    def _lay_over(self, L, z, f, pos, R):
        h, w = z.shape
        for p in self.rig.patches:
            n, c = np.asarray(p.R)[:, 2], np.asarray(p.pos, float)
            high = (pos - c) @ n
            if high <= 0.02:
                continue
            corner = (c + np.array([(a * p.half[0], b * p.half[1]) for a in (-1, 1) for b in (-1, 1)]) @ np.asarray(p.R)[:, :2].T - pos) @ R
            if (corner[:, 2] <= 0.05).all():
                continue
            u0, v0, u1, v1 = 0, 0, w, h
            if (corner[:, 2] > 0.05).all():
                q = corner[:, :2] / corner[:, 2:] * f + [w / 2, h / 2]
                (u0, v0), (u1, v1) = np.clip(np.floor(q.min(0)).astype(int), 0, [w, h]), np.clip(np.ceil(q.max(0)).astype(int) + 1, 0, [w, h])
            if u1 <= u0 or v1 <= v0:
                continue
            V, U = np.mgrid[v0:v1, u0:u1]
            d = np.dstack([(U + 0.5 - w / 2) / f, (V + 0.5 - h / 2) / f, np.ones(U.shape)]) @ R.T
            t = -high / np.minimum(d @ n, -1e-9)
            q = pos + d * t[..., None] - c
            x, y = (q @ p.R[:, 0]) / p.half[0], (q @ p.R[:, 1]) / p.half[1]
            on = (np.abs(x) < 1) & (np.abs(y) < 1) & (t < z[v0:v1, u0:u1] + 0.06 + 0.02 * t)
            if not on.any():
                continue
            glow = np.broadcast_to(p.nits * self.rig.scale * _tint(p.colour), (int(on.sum()), 3))
            if p.picture is not None:
                ph, pw = p.picture.shape[:2]
                glow = glow * p.picture[np.clip(((1 - y[on]) / 2 * ph).astype(int), 0, ph - 1), np.clip(((x[on] + 1) / 2 * pw).astype(int), 0, pw - 1)]
            part = L[v0:v1, u0:u1]
            new = glow.astype(np.float32)
            if p.mirrors:
                new = new + p.mirrors * self._reflected(p, U[on], V[on], f, pos, R, (h, w))
            part[on] = new
        for x in self.glow:  # the lamps themselves
            c = (np.asarray(x.pos) - pos) @ R
            if c[2] < 0.1:
                continue
            u, v, r = f * c[0] / c[2] + w / 2, f * c[1] / c[2] + h / 2, max(f * x.size / c[2], 1.0)
            u0, u1, v0, v1 = (int(np.clip(q, 0, m)) for q, m in ((u - r, w), (u + r + 1, w), (v - r, h), (v + r + 1, h)))
            if u1 <= u0 or v1 <= v0:
                continue
            V, U = np.mgrid[v0:v1, u0:u1]
            on = ((U + 0.5 - u) ** 2 + (V + 0.5 - v) ** 2 < r * r) & (z[v0:v1, u0:u1] > c[2] - 0.05 - x.size)
            to = (pos - x.pos) / np.linalg.norm(pos - x.pos)
            L[v0:v1, u0:u1][on] = self.rig.scale * float(x.intensity(to[None])[0]) / (np.pi * x.size**2) * _tint(x.colour)

    def _reflected(self, p, u, v, f, pos, R, size):
        """What pixels (u, v) see in a patch: the room from behind the glass, at half size and without mirrors in the mirror."""
        import cv2

        n, c = np.asarray(p.R)[:, 2], np.asarray(p.pos, float)
        M = np.eye(3) - 2 * np.outer(n, n)
        at, Q = pos - 2 * ((pos - c) @ n) * n, M @ R * [-1, 1, 1]  # a mirror image can't be had by turning: swap left and right afterwards
        h, w = size[0] // 2, size[1] // 2
        if max(h, w) > self.raw.size:
            k = self.raw.size / max(h, w)
            h, w = int(h * k), int(w * k)
        k = h / size[0]
        behind = (self.data.geom_xpos - c) @ n < 0.03
        behind[self.m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE] = False
        self.raw.scene(self.data, behind)
        z, rgb, geom = self.raw.shoot(at, Q, size[0] / 2 / f, (h, w), colour=True, labels=True)
        self.raw.scene(self.data, self.see_through)
        im = self.shade(rgb, z, geom, f * k, at, Q, mirror=False)
        x, y = (size[1] - 1 - u + 0.5) * w / size[1] - 0.5, (v + 0.5) * k - 0.5
        return im[np.clip(np.round(y).astype(int), 0, h - 1), np.clip(np.round(x).astype(int), 0, w - 1)]


# ------------------------------------------------------------------------------------------ rooms
ROOM: tuple | None = None  # ((x, y, z) low corner, high corner), for a scene that knows its room

BARE_WALL: int | None = None  # a wall on which no window, TV or mirror may hang, as the scene has things there: 0 at high x, 1 high y, 2 low x, 3 low y


def room_of(m, d):
    """The box of the room the robot is in: what the scene says, its walls, or round what stands still and the robot."""
    if ROOM is not None:
        return np.array(ROOM[0], float), np.array(ROOM[1], float)
    still = (m.body_weldid[m.geom_bodyid] == 0) & (m.geom_type != mujoco.mjtGeom.mjGEOM_PLANE) & (m.geom_group < 4)
    i = np.flatnonzero(still)
    if not len(i):
        return np.array([-2.0, -2, 0]), np.array([2.0, 2, 2.5])
    c, half = d.geom_xpos[i], np.abs(d.geom_xmat[i].reshape(-1, 3, 3)) @ m.geom_aabb[i, 3:, None]
    c = c + np.einsum("nij,nj->ni", d.geom_xmat[i].reshape(-1, 3, 3), m.geom_aabb[i, :3])
    lo, hi = (c - half[..., 0]).min(0), (c + half[..., 0]).max(0)
    walls = any(m.body(int(b)).name.startswith("wall") for b in m.geom_bodyid[i])
    try:
        at = d.body("base_link").xpos[:2]
    except KeyError:
        at = (lo[:2] + hi[:2]) / 2
    if not walls:  # open sides: 1.6 m behind and beside the robot
        for k in (0, 1):
            lo[k], hi[k] = min(lo[k], at[k] - 1.6), max(hi[k], at[k] + 1.6)
    lo[2], hi[2] = 0.0, max(2.5, hi[2] + 0.02)
    return lo, hi


def _facing(n):
    n = np.asarray(n, float)
    up = np.array([0, 0, 1.0])
    return np.c_[np.cross(up, n), up, n]


def _tv_picture(rng):
    """Blobs and edges of saturated colour: what matters is that it is bright, uneven and none of the robot's business."""
    import cv2

    im = cv2.resize(rng.uniform(0, 1, (5, 8, 3)).astype(np.float32) ** 2, (160, 90), interpolation=cv2.INTER_CUBIC)
    for _ in range(6):
        cv2.rectangle(im, *[tuple(int(v) for v in rng.integers(0, (160, 90))) for _ in range(2)], [float(v) for v in rng.uniform(0, 1, 3) ** 2], -1)
    return np.clip(im, 0, None) / max(float(im.mean()), 1e-3)


def _outside(rng, night=False):
    """A view out of a window: sky above, houses and trees below, the bars of the frame."""
    import cv2

    im = np.ones((120, 90, 3), np.float32) * (1.7 if not night else 0.3)
    x = 0
    while x < 90:
        w, top = int(rng.integers(8, 30)), int(rng.integers(55, 90))
        im[top:, x : x + w] = rng.uniform(0.15, 0.5) * (1 if not night else 0.3)
        x += w
    if night:
        cv2.circle(im, (int(rng.integers(20, 70)), 45), 2, (60.0, 45.0, 20.0), -1)
    im[57:61] = im[:, 43:47] = 0.35 if not night else 0.05
    return im / im.mean()


def _off(x):
    return replace(x, on=False)


def _base(m, d, seed):
    """A room with the usual: a flush ceiling light, a shaded lamp in a corner, and on the walls a window, a TV, a mirror and a light switch's place."""
    rng = np.random.default_rng(900 + seed)
    lo, hi = room_of(m, d)
    c, (sx, sy, _) = (lo + hi) / 2, hi - lo
    # on which walls they hang goes by the seed
    def wall(k, along, height):
        ax, side = k % 2, 1 if k < 2 else -1
        p = np.array([0.0, 0.0, height])
        p[ax] = hi[ax] - 0.01 if side > 0 else lo[ax] + 0.01
        p[1 - ax] = c[1 - ax] + along * (hi[1 - ax] - lo[1 - ax]) / 2
        n = np.zeros(3)
        n[ax] = -side
        return p, _facing(n)

    k = int(rng.integers(4))
    if BARE_WALL is not None:
        k = BARE_WALL + 1
    ceiling = [Lamp("ceiling", (*(c[:2] + rng.uniform(-0.15, 0.15, 2) * [sx, sy]), hi[2] - 0.08), 1500, "panel", size=0.17, switch="main")]
    if max(sx, sy) > 5:
        ceiling = [replace(ceiling[0], name=f"ceiling{j}", pos=tuple(np.where(np.arange(3) == (0 if sx > sy else 1), c + s * (hi - lo) / 4, ceiling[0].pos)))
                   for j, s in enumerate((-1, 1))]
    shade = Lamp("table lamp", (lo[0] + 0.35, lo[1] + 0.35, 1.25), 800, "shade", size=0.13)
    window = Patch("window", "window", *wall(k, rng.uniform(-0.4, 0.4), 1.45), (0.55, 0.65), mirrors=0.08, picture=_outside(rng))
    tv = Patch("tv", "screen", *wall(k + 1, rng.uniform(-0.3, 0.3), 1.05), (0.61, 0.35), mirrors=0.04, colour=BLUE, picture=_tv_picture(rng))
    mirror = Patch("mirror", "mirror", *wall(k + 2, rng.uniform(-0.4, 0.4), 1.2), (0.3, 0.7), mirrors=0.88)
    return Rig(lo, hi, [*ceiling, shade], [window, tv, mirror]), rng


def _sunny(rig, rng):
    w = rig.patches[0]
    n, side = w.R[:, 2], w.R[:, 0]
    to = -n * 1.0 + side * rng.uniform(-0.5, 0.5) + np.array([0, 0, rng.uniform(0.5, 1.0)])
    return replace(w, nits=5000, sun=(to / np.linalg.norm(to), 40000.0))


def make_rig(m, d, preset="evening", seed=0) -> Rig:
    """PRESETS, in the room this scene has."""
    rig, rng = _base(m, d, seed)
    window, tv, mirror = rig.patches
    lamps = {x.name: x for x in rig.lamps}
    shade = lamps.pop("table lamp")
    top = list(lamps.values())
    night = replace(window, nits=0.03, colour=WARM, picture=_outside(rng, True))  # a street lamp somewhere outside
    off = [_off(x) for x in top]
    if preset == "evening":  # all lamps on, dark outside
        out = [*top, shade], [night, mirror, tv]
    elif preset == "spots":  # six recessed spots instead of a ceiling panel: pools of light and hard shadows
        g = [(rig.lo + (rig.hi - rig.lo) * [a, b, 1])[:2] for a in (0.2, 0.5, 0.8) for b in (0.25, 0.75)]
        out = [Lamp(f"spot{k}", (*q, rig.hi[2] - 0.02), 600, "spot", beam=60, size=0.045, switch="main") for k, q in enumerate(g)], [night, mirror]
    elif preset == "lamp":  # one table lamp
        out = [*off, shade], [night, mirror]
    elif preset == "tv":  # only the TV
        out = [*off, _off(shade)], [night, mirror, replace(tv, nits=60)]
    elif preset == "day":  # grey sky outside, no lamps
        out = [*off, _off(shade)], [replace(window, nits=2500), mirror, tv]
    elif preset == "sun":  # low sun straight in
        out = [*off, _off(shade)], [_sunny(rig, rng), mirror, tv]
    elif preset == "night":  # all off; a street lamp outside
        out = [*off, _off(shade)], [night, mirror, tv]
    elif preset == "dark":  # nothing at all
        out = [*off, _off(shade)], [replace(window, nits=0.0, colour=WARM), mirror]
    elif preset == "plain":  # one ceiling light and nothing else: for measuring against brightness alone
        out = top, []
    else:
        raise ValueError(f"HOMEBOT_LIGHT is one of {', '.join(PRESETS)}, not {preset!r}")
    rig.lamps, rig.patches = out
    return rig


PRESETS = ("evening", "spots", "lamp", "tv", "day", "sun", "night", "dark", "plain")


def work_spot(m, d):
    """Where a light meter would be held: ((k, 2) places, height). In front of the robot, on the highest wide thing there up to 1.1 m, or the floor."""
    try:
        b = d.body("base_link")
        at, ahead = b.xpos[:2], b.xmat.reshape(3, 3)[:2, 0]
    except KeyError:
        at, ahead = np.zeros(2), np.array([1.0, 0])
    side = np.array([-ahead[1], ahead[0]])
    P = np.array([at + a * ahead + s * side for a in (0.55, 0.75, 0.95) for s in (-0.3, 0, 0.3)])
    z, hit = [], np.zeros(1, np.int32)
    root = m.body("base_link").id if "base_link" in [m.body(k).name for k in range(m.nbody)] else -1
    for p in P:
        h = 1.15
        for _ in range(12):  # down through the robot's own arms and whatever can move
            t = mujoco.mj_ray(m, d, np.array([*p, h]), np.array([0, 0, -1.0]), None, 1, -1, hit)
            if t < 0:
                h = 0.0
                break
            h -= t
            if hit[0] >= 0 and m.body_weldid[m.geom_bodyid[hit[0]]] == 0 and m.body_rootid[m.geom_bodyid[hit[0]]] != root:
                break
            h -= 0.002
        z.append(max(h, 0.0))
    z = np.array(z)
    top = float(np.median(z))
    return P[np.abs(z - top) < 0.05] if (np.abs(z - top) < 0.05).any() else P, top


def from_environment(m, d, seed=0) -> Rig | None:
    name = os.environ.get("HOMEBOT_LIGHT", "")
    if name in ("", "0"):
        return None
    rig = make_rig(m, d, name, seed)
    rig.own = float(os.environ.get("HOMEBOT_LAMP", "0") or 0)
    rig.own_at = tuple(float(x) for x in os.environ.get("HOMEBOT_LAMP_AT", "0,0.06").split(","))
    return rig


def set_lux(light: Light, d, lux: float):
    """Scale the room's light so that `lux` falls on the work spot."""
    own, light.rig.own = light.rig.own, 0.0
    light.rig.scale = 1.0
    light.prepare(d)
    now = light.level(*work_spot(light.m, d))
    light.rig.own = own
    light.rig.scale = lux / now if now > 0 else 0.0
