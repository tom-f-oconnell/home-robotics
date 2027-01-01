"""What the robot's cameras would see: a colour image and a depth image with the faults of
real depth sensing, from any MuJoCo scene.

Two kinds of depth, chosen with Camera(depth=...) or $HOMEBOT_DEPTH:
- "pair" (default): two ordinary cameras side by side. Both pictures are rendered and OpenCV's
  stereo matcher (SGBM) works out the depth, so plain, shiny and see-through things fail by
  themselves rather than by a rule. See CameraPair.
- "active": a depth camera that projects its own infrared pattern (RealSense D435 style),
  imitated by spoiling the true depth. See DepthFaults.
$HOMEBOT_LIGHT lights the scene as a real home would be (lighting.py) and puts a real sensor and lens behind it (sensor.py); without it, light
is even and always enough.
$HOMEBOT_HEAD chooses the head camera: "wide" (default), a pair 12 cm apart with a wide view, assumed before the real
camera was known, or "oakd", a Luxonis OAK-D: two grey cameras 7.5 cm apart with a colour one between them. See OAKD.

This is the only file in robot/vision that reads the simulator's labels. It uses them to
decide how each surface looks to the sensor (a glass is see-through, a plate has almost no
texture) and nothing else: a Frame carries images and the camera's believed pose, not labels.

All fault sizes are my estimates, not measurements. Measure a few of the real dishes with the OAK-D
and correct these numbers.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import mujoco
import numpy as np

try:
    from . import lighting, sensor
except ImportError:  # imported as plain `camera`, with this folder on the path
    import lighting
    import sensor

# With HOMEBOT_LIGHT: (share thrown back like a mirror, how sharp), for what stands still and for loose things
GLOSS = {"plain": (0.02, 60.0), "plain thing": (0.04, 400.0), "counter": (0.04, 90.0), "shiny": (0.5, 250.0), "dark": (0.03, 60.0), "clear": (0.04, 800.0)}


@dataclass
class CameraPair:
    """Two ordinary cameras `baseline` apart, looking the same way. The left one is the camera in
    the robot model; it also gives the colour picture."""
    baseline: float = 0.12  # m; wide for accuracy, still fits the head
    min_range: float = 0.45  # m; nearer things need more search and are not matched
    turn: float = np.radians(0.02)  # rad, 1 sigma per axis: how far the pair has turned against
    #                                 each other since it was calibrated
    noise: float = 2.0  # grey levels of 255, 1 sigma per pixel
    exposure: float = 0.02  # brightness difference between the two, 1 sigma
    # Fine texture real surfaces have and the simulated ones lack: grey levels, 1 sigma. It is
    # what a stereo matcher holds on to.
    texture: dict = field(default_factory=lambda: {"plain": 1.5, "counter": 5.0, "shiny": 0.5, "dark": 1.0, "clear": 0.0})
    # Reflections of the room (which the simulator doesn't draw): grey levels, 1 sigma. Each
    # camera sees them in another place on the thing, which misleads the matcher. "plain" is glazed.
    reflect: dict = field(default_factory=lambda: {"plain": 4.0, "counter": 1.0, "shiny": 45.0, "dark": 6.0, "clear": 25.0})
    see_through: float = 0.7  # how much of what the matcher sees at a glass is what's behind it
    # A pair of its own on either side of the colour camera: (rows, columns) and degrees across. None: the colour camera is the left one
    grey: tuple | None = None


# Luxonis OAK-D, from https://docs.luxonis.com/hardware/products/OAK-D (read 2026-12-31): stereo OV9282, 1280 x 800,
# 72 x 49 degrees, 7.5 cm apart, no light of its own; colour IMX378, 69 x 55 degrees. Nearest depth at full size 0.4 m, with
# "extended disparity" (0.8 m without, 0.2 m at half size). Its faults (turn, noise, texture) are the same guesses as above.
# The colour picture is scaled down from 4056 x 3040; its rolling shutter and autofocus aren't imitated.
OAKD = CameraPair(baseline=0.075, min_range=0.40, grey=((800, 1280), 72.0))
OAKD_SIZE = (1080, 1440)


def head_size() -> tuple:
    """(rows, columns) of the head camera's colour picture."""
    return OAKD_SIZE if os.environ.get("HOMEBOT_HEAD") == "oakd" else (1080, 1920)


@dataclass
class DepthFaults:
    """For depth="active"."""
    baseline: float = 0.05  # m between the two infrared cameras
    disparity_noise: float = 0.08  # px (1 sigma), independent per 4 px patch
    disparity_drift: float = 0.08  # px, slowly varying over the image
    min_range: float = 0.20  # m; closer than this there is no depth
    max_range: float = 6.0
    # per kind of surface: (share of the area with no depth, share that reads what is behind,
    # extra noise in m on what is left)
    surfaces: dict = field(default_factory=lambda: {
        "plain": (0.01, 0.0, 0.0),
        "shiny": (0.45, 0.0, 0.012),  # cutlery
        "dark": (0.25, 0.0, 0.003),  # black handles absorb the infrared pattern
        "clear": (0.45, 0.45, 0.02),  # drinking glasses
    })


@dataclass
class Mounting:
    """How wrong the robot is about where its camera is: hand-eye calibration plus joint
    slack. Drawn once per run, constant while it lasts, and fixed to the camera (it turns with the head and the base)."""
    pos: float = 0.003  # m, 1 sigma per axis
    rot: float = np.radians(0.3)  # rad, 1 sigma per axis


def _received(png, steps, f, pos, R):
    import cv2

    return Frame(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy(), steps / 5000.0, f, pos, R)


@dataclass
class Frame:
    rgb: np.ndarray  # h, w, 3 uint8
    depth: np.ndarray  # h, w metres along the view axis; 0 = no reading
    f: float  # focal length, px
    pos: np.ndarray  # where the robot believes the camera is (world)
    R: np.ndarray  # its axes: x right, y down, z forward, as columns
    light: object = None  # sensor.Exposure, with HOMEBOT_LIGHT: shutter, gain, and about how many lux there are
    views: dict = field(default_factory=dict)  # every lens's own picture: "left" and "right" (grey), "colour"; for a pair the left one is the picture above

    def to_send(self):
        """For robot/compute: the picture as a PNG (a JPEG of a fifth of the size put one knife of 25 dishes 27 mm off), and depth in steps of 0.2 mm."""
        import cv2

        png = cv2.imencode(".png", self.rgb[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1, cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_HUFFMAN_ONLY])[1]
        steps = np.clip(np.round(self.depth * 5000), 0, 65535).astype(np.uint16)
        return _received, (png.tobytes(), steps, self.f, self.pos, self.R)

    def project(self, p):
        """World points (n, 3) -> pixels (n, 2)."""
        c = (np.asarray(p) - self.pos) @ self.R
        z = np.maximum(c[:, 2], 1e-6)
        h, w = self.depth.shape
        uv = self.f * c[:, :2] / z[:, None]
        uv += (w / 2 - 0.5, h / 2 - 0.5)
        return uv

    def rays(self, uv):
        """Unit-depth view rays in world axes for pixels (n, 2)."""
        h, w = self.depth.shape
        uv = np.asarray(uv, float)
        return np.c_[(uv[:, 0] + 0.5 - w / 2) / self.f, (uv[:, 1] + 0.5 - h / 2) / self.f, np.ones(len(uv))] @ self.R.T

    def points(self, mask):
        """World points of the pixels in `mask` that have a depth reading."""
        v, u = np.nonzero(mask & (self.depth > 0))
        return self.pos + self.rays(np.c_[u, v]) * self.depth[v, u][:, None]

    def on_plane(self, uv, z):
        """Where the view rays of pixels meet the horizontal plane at height z."""
        r = self.rays(uv)
        return self.pos + r * ((z - self.pos[2]) / r[:, 2])[:, None]


SURFACES: dict[str, str] = {}  # body name -> "clear", "shiny", "dark" or "plain": for a scene to fill in before it makes its Camera


def surface_of(body_name: str) -> str:
    if body_name in SURFACES:
        return SURFACES[body_name]
    t = body_name.rsplit("_", 1)[0]
    if t == "glass":
        return "clear"
    if t == "chef_knife":
        return "dark"
    if t in ("fork", "table_knife", "spoon", "teaspoon"):
        return "shiny"
    return "plain"


def _turn(v) -> np.ndarray:
    """Rotation matrix of a rotation vector."""
    q, R, a = np.zeros(4), np.zeros(9), np.linalg.norm(v)
    mujoco.mju_axisAngle2Quat(q, np.asarray(v) / max(a, 1e-12), a)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _belief(x):
    """The robot's Belief (robot/aharobot/belief.py) whose model or data x is, if that is in use."""
    mod = sys.modules.get("belief")
    return mod.of(x) if mod else None


class Camera:
    """One camera of the model. `see(d)` takes a picture."""

    def __init__(self, m, name="head_cam", size=None, faults: DepthFaults | None = None,
                 mounting: Mounting | None = None, seed=0, perfect=False,
                 depth: str | None = None, pair: CameraPair | None = None, light=None):
        """light: a lighting.Rig, or a function of the scene's data that makes one; otherwise $HOMEBOT_LIGHT says."""
        b = _belief(m)  # the picture is of the real scene, not of what the robot believes
        m = b.m if b else m
        real = name == "head_cam" and size is None and os.environ.get("HOMEBOT_HEAD") == "oakd"
        pair, size = pair or (OAKD if real else CameraPair()), size or (head_size() if name == "head_cam" else (1080, 1920))
        self.m, self.name, self.size, self.perfect = m, name, size, perfect
        self.depth = depth or os.environ.get("HOMEBOT_DEPTH", "pair")
        if self.depth not in ("pair", "active", "none"):
            raise ValueError(f"depth is 'pair', 'active' or 'none', not {self.depth!r}")
        self.faults, self.pair = faults or DepthFaults(), pair
        self.rng = np.random.default_rng(seed)
        mt = mounting or Mounting()
        k = 0.0 if perfect else 1.0
        self.dp = k * mt.pos * self.rng.standard_normal(3)
        self.dr = k * mt.rot * self.rng.standard_normal(3)
        self.shared = bool(b and mounting is None and not perfect)
        if self.shared:  # a robot has one head camera, however many scripts look through it
            self.dp, self.dr = b.mount(name, mt.pos, mt.rot)
        grey = self.pair.grey if self.depth == "pair" and not perfect else None
        for h, w in (size, *(grey[:1] if grey else ())):
            m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, w), max(m.vis.global_.offheight, h)
        self.r = mujoco.Renderer(m, *size)
        self.grey = [mujoco.Renderer(m, *grey[0])] if grey else None  # colour and depth, then object numbers
        # Without edge smoothing: hal's graphics driver blends the numbers of neighbouring objects into numbers of others, or of none.
        smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0
        self.ids = mujoco.Renderer(m, *size)
        if grey:
            self.grey.append(mujoco.Renderer(m, *grey[0]))
        m.vis.quality.offsamples = smooth
        kinds = [surface_of(m.body(int(b)).name) for b in m.geom_bodyid]
        self.kind = np.array(kinds + ["plain"])
        rng = np.random.default_rng(5000 + seed)
        self.pair_turn = self.pair.turn * rng.standard_normal(3)
        self.pair_gain = 1 + self.pair.exposure * rng.standard_normal()
        self.grain = rng.standard_normal((48, 48, 48)).astype(np.float32)
        still = np.array([m.body_weldid[b] == 0 for b in m.geom_bodyid] + [False])
        self.level = np.array([self.pair.texture["counter" if s and k == "plain" else k] for k, s in zip(self.kind, still)],
                              np.float32)
        self.mirror = np.array([self.pair.reflect["counter" if s and k == "plain" else k] for k, s in zip(self.kind, still)],
                               np.float32)
        self.clear = np.flatnonzero(self.kind[:-1] == "clear")
        self.seed, self.light, self._rig, self.eyes = seed, None, light, {}
        self.lit = not perfect and (light is not None or os.environ.get("HOMEBOT_LIGHT", "") not in ("", "0"))
        self.raw = lighting.Raw(m) if self.lit else None
        self.lamp = True  # the robot's own lamp ($HOMEBOT_LAMP), if it has one, is on
        self.views = {}
        self.slow = None

    def close(self):
        for r in self.renderers():
            r.close()

    def renderers(self):
        """Every renderer in use. Each has its own copy of the scene's meshes: after changing one (cloth), upload it to all and say `changed`."""
        return [self.r, self.ids, *(self.grey or ()), *([self.raw.r] if self.raw else ())]

    def changed(self):
        """A mesh has a new shape, so its shadows are out of date."""
        if self.light is not None:
            self.light.key = None

    def _render(self, d, what):
        r = self.ids if what == "seg" else self.r
        if what == "depth":
            r.enable_depth_rendering()
        elif what == "seg":
            r.enable_segmentation_rendering()
        try:
            r.update_scene(d, self.name)
            if what == "rgb" and self.lit:  # the surfaces' own colours; the light comes later
                lighting.flat(r.scene)
                flags = r.scene.flags.copy()
                for k in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION, mujoco.mjtRndFlag.mjRND_SKYBOX):
                    r.scene.flags[k] = 0
                im = r.render().copy()
                np.copyto(r.scene.flags, flags)
                return im
            return r.render().copy()
        finally:
            r.disable_depth_rendering()
            r.disable_segmentation_rendering()

    def see(self, d) -> Frame:
        m, (h, w) = self.m, self.size
        b = _belief(d)
        if b:
            from belief import move

            f = self.see(b.d)
            if self.shared and self.name in b.learned:  # what it has worked out about its camera, see Landmarks.find_camera
                p, r = b.learned[self.name]
                f.pos, f.R = f.pos + f.R @ p, f.R @ _turn(r)
            f.pos, f.R = move(b.E, f.pos, f.R)
            return f
        cam = m.camera(self.name).id
        self.shot, self.views = None, {}
        if self.lit:
            self._light_up(d, cam)
        rgb = self._render(d, "rgb")
        depth = self._render(d, "depth").astype(np.float64)
        f = (h / 2) / np.tan(np.radians(m.cam_fovy[cam]) / 2)
        if not self.perfect:
            if self.grey:
                rgb, depth = self._photo(d, rgb, depth, f, 1.0, "colour")[1], self._match_grey(d, depth.shape, f)
                self.views["colour"] = rgb
            elif self.depth == "pair":
                rgb, depth = self._match(d, rgb, depth, f)
            elif self.depth == "none":  # one ordinary camera
                rgb, depth = self._photo(d, rgb, depth, f, 1.0, "colour")[1], np.zeros_like(depth)
                self.views["colour"] = rgb
            else:
                depth = self._spoil(d, depth, f)
        depth[depth > self.faults.max_range] = 0
        R = d.cam_xmat[cam].reshape(3, 3) * [1, -1, -1]  # MuJoCo looks along -z, y up
        return Frame(rgb, depth, f, d.cam_xpos[cam] + R @ self.dp, R @ _turn(self.dr), self.shot, self.views)

    # ---------------------------------------------------------- real light
    def stand_still(self, on=True, seconds=0.2, frames=4):
        """While the robot and what it looks at stand still, it can expose longer and average some pictures: about 20 times the light. Only with
        HOMEBOT_LIGHT; the simulator's own light is always enough. The blur of a robot that moves all the same isn't imitated."""
        self.slow = (seconds, frames) if on else None
        for e in self.eyes.values():
            self._pace(e)

    def _pace(self, eye):
        if not hasattr(eye, "usual"):
            eye.usual = eye.longest, eye.frames
        eye.longest, eye.frames = (max(a, b) for a, b in zip(eye.usual, self.slow or (0, 0)))

    def _light_up(self, d, cam):
        """Work out the light in the scene as it stands."""
        m = self.m
        if self.light is None:
            rig = self._rig(d) if callable(self._rig) else self._rig
            rig = rig or lighting.from_environment(m, d, int(os.environ.get("HOMEBOT_LIGHT_SEED", self.seed)))
            self.light = lighting.Light(m, rig, self.clear, np.array([GLOSS[k] if s else GLOSS.get(k + " thing", GLOSS[k]) for k, s in zip(
                self.kind, [*(m.body_weldid[m.geom_bodyid] == 0), False])]), raw=self.raw)
            lux = os.environ.get("HOMEBOT_LUX") if self._rig is None else None
            if lux:
                lighting.set_lux(self.light, d, float(lux))
            self.own = self.light.rig.own
        self.light.rig.own = self.own if self.lamp else 0.0
        self.light.prepare(d, (d.cam_xpos[cam].copy(), d.cam_xmat[cam].reshape(3, 3) * [1, -1, -1]) if self.light.rig.own else None)

    def _eye(self, which, size):
        if which not in self.eyes:
            head = self.name == "head_cam"
            kind = sensor.OV9282 if self.pair.grey and which != "colour" else sensor.IMX378 if self.pair.grey else sensor.BOARD if head else sensor.WRIST
            self.eyes[which] = sensor.Eye(kind, size, which if head else "wrist", self.seed)
            self._pace(self.eyes[which])
        return self.eyes[which]

    def _lit_photo(self, d, rgb, depth, geom, f, gain, which, rough, shine):
        """Like _photo, from the light in the scene. rough, shine: (h, w) the fine texture and the reflections of the room, in grey levels."""
        R = d.cam_xmat[self.m.camera(self.name).id].reshape(3, 3) * [1, -1, -1]
        pos = d.cam_xpos[self.m.camera(self.name).id].copy()
        L = self.light.shade(rgb, depth, geom, f, pos, R)
        room = float(np.median(L.mean(-1)))
        L = np.maximum(L * (1 + rough / 110)[..., None] + (shine * room / 110)[..., None], 0)
        match = L
        glass = np.isin(geom, self.clear)
        if glass.any() and self.pair.see_through > 0:
            old = self.m.geom_group[self.clear].copy()
            self.m.geom_group[self.clear] = 5
            z, seg = self._render(d, "depth").astype(np.float64), self._render(d, "seg")
            behind = self.light.shade(self._render(d, "rgb"), z, np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1), f, pos, R, need=glass)
            self.m.geom_group[self.clear] = old
            match = L.copy()
            match[glass] += self.pair.see_through * (behind[glass] - L[glass])
        eye = self._eye(which, depth.shape)
        if which == "right":  # the two of a pair are exposed alike
            return [eye.expose(match, self.rng, self._left, gain)[0], None]
        first, self._left = eye.expose(match, self.rng, None, gain)
        if which == "left" and self.grey:
            return [first, None]
        self.shot = self._left
        return [first, first if match is L else eye.expose(L, self.rng, self._left, gain)[0]]

    # ---------------------------------------------------------- two ordinary cameras
    def _photo(self, d, rgb, depth, f, gain, which="left"):
        """(what the matcher gets, the colour picture): a rendered picture with what the
        simulator leaves out, the fine texture of real surfaces, reflections and a sensor's noise."""
        import cv2
        from scipy.ndimage import map_coordinates

        def grain(q):
            return 1.6 * map_coordinates(self.grain, q.T, order=1, mode="grid-wrap")

        m, (h, w) = self.m, depth.shape
        cam = m.camera(self.name).id
        C = d.cam_xmat[cam].reshape(3, 3)
        seg = self._render(d, "seg")
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        v, u = np.nonzero((geom >= 0) & (depth < 4))
        gm = geom[v, u]
        rows = (np.arange(h) + 0.5 - h / 2) / f
        cols = (np.arange(w) + 0.5 - w / 2) / f
        P = np.dstack([cols[None] * depth, -rows[:, None] * depth, -depth]).astype(np.float32)
        P0 = P[v, u] @ C.T
        p = P0 + d.cam_xpos[cam]
        b = m.geom_bodyid[gm]  # the texture is fixed to the body, so it moves with it
        p = np.einsum("nji,nj->ni", d.xmat[b].reshape(-1, 3, 3), p - d.xpos[b])
        rough = self.level[gm] * (0.8 * grain(p / 0.003) + 0.6 * grain(p / 0.012))
        # the room, by the direction a surface throws the view ray: 10 and 3 degree features
        P = cv2.GaussianBlur(P, (0, 0), 1.0)
        n = np.cross(cv2.Sobel(P, cv2.CV_32F, 1, 0), cv2.Sobel(P, cv2.CV_32F, 0, 1))[v, u] @ C.T
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        ray = P0 / np.linalg.norm(P0, axis=1, keepdims=True)
        out = ray - 2 * (ray * n).sum(1, keepdims=True) * n
        shine = self.mirror[gm] * (0.8 * grain(out / 0.17 + 7) + 0.6 * grain(out / 0.05 + 19))
        if self.lit:
            whole = np.zeros((2, h, w), np.float32)
            whole[0, v, u], whole[1, v, u] = rough, shine
            return self._lit_photo(d, rgb, depth, geom, f, gain, which, *whole)
        add = rough + shine
        im = rgb.astype(np.float32)
        match = im
        if len(self.clear) and self.pair.see_through > 0:
            old = m.geom_group[self.clear].copy()
            m.geom_group[self.clear] = 5  # hidden by the default view options
            behind = self._render(d, "rgb").astype(np.float32)
            m.geom_group[self.clear] = old
            glass = np.isin(geom, self.clear)
            match = im.copy()
            match[glass] += self.pair.see_through * (behind[glass] - im[glass])
        noise = self.pair.noise * self.rng.standard_normal(im.shape, np.float32)
        res = []
        for x in (match, im):
            x = x.copy()
            x[v, u] += add[:, None]
            res.append(np.clip(x * gain + noise, 0, 255).astype(np.uint8))
        return res

    def _match(self, d, rgb, depth, f):
        """The left picture, and the depth OpenCV works out from it and the right one."""
        import cv2

        c, m = self.pair, self.m
        cam = m.camera(self.name).id
        left, picture = self._photo(d, rgb, depth, f, 1.0)
        pos, mat = d.cam_xpos[cam].copy(), d.cam_xmat[cam].copy()
        try:
            R = mat.reshape(3, 3)
            d.cam_xpos[cam] = pos + c.baseline * R[:, 0]
            d.cam_xmat[cam] = (R @ _turn(self.pair_turn)).ravel()
            right, _ = self._photo(d, self._render(d, "rgb"), self._render(d, "depth").astype(np.float64), f, self.pair_gain, "right")
        finally:
            d.cam_xpos[cam], d.cam_xmat[cam] = pos, mat
        self.views |= {"left": left, "right": right}
        return picture, self._stereo(left, right, f)

    def _stereo(self, left, right, f):
        import cv2

        c = self.pair
        n = 16 * int(np.ceil(f * c.baseline / c.min_range / 16))
        g = [cv2.copyMakeBorder(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), 0, 0, n, 0, cv2.BORDER_REPLICATE) for x in (left, right)]
        k = 5
        sgbm = cv2.StereoSGBM_create(0, n, k, P1=8 * k * k, P2=32 * k * k, disp12MaxDiff=2, preFilterCap=31,
                                     uniquenessRatio=8, speckleWindowSize=150, speckleRange=2,
                                     mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        disp = sgbm.compute(*g)[:, n:].astype(np.float64) / 16
        return np.where(disp > 1, f * c.baseline / np.maximum(disp, 1e-3), 0.0)

    def _match_grey(self, d, shape, f):
        """Depth from two grey cameras on either side of the colour one, as the colour camera would see it."""
        import cv2

        c, m = self.pair, self.m
        (h, w), across = c.grey
        fg = (w / 2) / np.tan(np.radians(across) / 2)
        cam = m.camera(self.name).id
        pos, mat, fovy, own = d.cam_xpos[cam].copy(), d.cam_xmat[cam].copy(), m.cam_fovy[cam], (self.r, self.ids)
        R, shots = mat.reshape(3, 3), []
        try:
            m.cam_fovy[cam] = np.degrees(2 * np.arctan(h / 2 / fg))
            self.r, self.ids = self.grey
            for side, turn, gain, which in ((-0.5, np.zeros(3), 1.0, "left"), (0.5, self.pair_turn, self.pair_gain, "right")):
                d.cam_xpos[cam] = pos + side * c.baseline * R[:, 0]
                d.cam_xmat[cam] = (R @ _turn(turn)).ravel()
                x, _ = self._photo(d, self._render(d, "rgb"), self._render(d, "depth").astype(np.float64), fg, gain, which)
                shots.append(cv2.cvtColor(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB))
        finally:
            d.cam_xpos[cam], d.cam_xmat[cam], m.cam_fovy[cam] = pos, mat, fovy
            self.r, self.ids = own
        self.views |= {"left": shots[0], "right": shots[1]}
        z = self._stereo(*shots, fg)
        z[z > self.faults.max_range] = 0
        # into the colour picture: each reading covers the pixels it falls on there, the nearest one wins
        v, u = np.nonzero(z)
        z = z[v, u]
        U = f * ((u + 0.5 - w / 2) / fg - 0.5 * c.baseline / z) + shape[1] / 2 - 0.5
        V = f * (v + 0.5 - h / 2) / fg + shape[0] / 2 - 0.5
        out, k = np.full(shape, np.inf), f / fg / 2
        for a in (-k, k):
            for b in (-k, k):
                x, y = np.round(U + a * 1.15).astype(int), np.round(V + b * 1.15).astype(int)
                ok = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
                np.minimum.at(out, (y[ok], x[ok]), z[ok])
        return np.where(np.isfinite(out), out, 0.0)

    # ------------------------------------------- a depth camera with its own light

    def _blobs(self, px):
        """Smooth random field over the image, roughly standard normal, `px` across (in a
        720-row image, about the resolution of the depth sensor)."""
        import cv2

        h, w = self.size
        px = max(1, round(px * h / 720))
        n = self.rng.standard_normal((h // px + 3, w // px + 3)).astype(np.float32)
        x = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
        return x / x.std()

    def _spoil(self, d, depth, f):
        import cv2
        from scipy.stats import norm

        m, fa = self.m, self.faults
        seg = self._render(d, "seg")
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        kind = self.kind[geom]
        behind = depth
        if len(self.clear):
            old = m.geom_group[self.clear].copy()
            m.geom_group[self.clear] = 5  # hidden by the default view options
            behind = self._render(d, "depth").astype(np.float64)
            m.geom_group[self.clear] = old
        out = depth.copy()
        lost = np.zeros(depth.shape, bool)
        patch = self._blobs(4)
        for k, (none, through, extra) in fa.surfaces.items():
            on = kind == k
            if not on.any():
                continue
            b = self._blobs(7)
            gone = b < norm.ppf(none)
            thru = ~gone & (b < norm.ppf(min(none + through, 1 - 1e-9)))
            out[on & thru] = behind[on & thru]
            lost |= on & gone
            out[on & ~thru] += extra * self._blobs(6)[on & ~thru]
        # stereo: noise is even in disparity, so it grows with the square of the distance
        f = f * 720 / self.size[0]  # the depth sensor's own resolution
        disp = f * fa.baseline / np.maximum(out, 1e-3)
        disp += fa.disparity_noise * patch + fa.disparity_drift * self._blobs(160)
        out = f * fa.baseline / np.maximum(disp, 1e-3)
        # Strip beside a nearer thing that only one of the two infrared cameras sees, and
        # mixed readings around edges
        shift = np.maximum(disp - np.roll(disp, 1, axis=1), 0)
        jumps = np.argwhere(shift > 2)
        for v, u in jumps:
            lost[v, max(0, u - int(min(shift[v, u], 60) * self.size[0] / 720)):u] = True
        g = cv2.morphologyEx(depth.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        lost |= (g > 0.03) & (self._blobs(3) > -0.3)
        out[lost | (out < fa.min_range)] = 0
        return out
