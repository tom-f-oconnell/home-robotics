"""What the robot's cameras would see: a colour image and a depth image with the faults of
a real stereo depth camera, from any MuJoCo scene.

This is the only file in robot/vision that reads the simulator's labels. It uses them to
decide how each surface spoils the depth (a glass is see-through, a spoon is a mirror) and
nothing else: a Frame carries images and the camera's believed pose, not labels.

The fault sizes are my estimates for an active stereo camera such as a RealSense D435, not
measurements. Tom's camera model isn't known yet; measure a few of the real dishes with it
and correct FAULTS.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class DepthFaults:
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
    slack. Drawn once per run, constant while it lasts."""
    pos: float = 0.003  # m, 1 sigma per axis
    rot: float = np.radians(0.3)  # rad, 1 sigma per axis


@dataclass
class Frame:
    rgb: np.ndarray  # h, w, 3 uint8
    depth: np.ndarray  # h, w metres along the view axis; 0 = no reading
    f: float  # focal length, px
    pos: np.ndarray  # where the robot believes the camera is (world)
    R: np.ndarray  # its axes: x right, y down, z forward, as columns

    def project(self, p):
        """World points (n, 3) -> pixels (n, 2)."""
        c = (np.asarray(p) - self.pos) @ self.R
        z = np.maximum(c[:, 2], 1e-6)
        h, w = self.depth.shape
        return np.c_[self.f * c[:, 0] / z + w / 2 - 0.5, self.f * c[:, 1] / z + h / 2 - 0.5]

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


def surface_of(body_name: str) -> str:
    t = body_name.rsplit("_", 1)[0]
    if t == "glass":
        return "clear"
    if t == "chef_knife":
        return "dark"
    return "shiny" if t in ("fork", "table_knife", "spoon", "teaspoon") else "plain"


class Camera:
    """One camera of the model. `see(d)` takes a picture."""

    def __init__(self, m, name="head_cam", size=(1080, 1920), faults: DepthFaults | None = None,
                 mounting: Mounting | None = None, seed=0, perfect=False):
        self.m, self.name, self.size, self.perfect = m, name, size, perfect
        self.faults = faults or DepthFaults()
        self.rng = np.random.default_rng(seed)
        mt = mounting or Mounting()
        k = 0.0 if perfect else 1.0
        self.dp = k * mt.pos * self.rng.standard_normal(3)
        self.dr = k * mt.rot * self.rng.standard_normal(3)
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, size[1])
        m.vis.global_.offheight = max(m.vis.global_.offheight, size[0])
        self.r = mujoco.Renderer(m, *size)
        kinds = [surface_of(m.body(int(b)).name) for b in m.geom_bodyid]
        self.kind = np.array(kinds + ["plain"])
        self.clear = np.flatnonzero(self.kind[:-1] == "clear")

    def close(self):
        self.r.close()

    def _render(self, d, what):
        if what == "depth":
            self.r.enable_depth_rendering()
        elif what == "seg":
            self.r.enable_segmentation_rendering()
        try:
            self.r.update_scene(d, self.name)
            return self.r.render().copy()
        finally:
            self.r.disable_depth_rendering()
            self.r.disable_segmentation_rendering()

    def see(self, d) -> Frame:
        m, (h, w) = self.m, self.size
        cam = m.camera(self.name).id
        rgb = self._render(d, "rgb")
        depth = self._render(d, "depth").astype(np.float64)
        f = (h / 2) / np.tan(np.radians(m.cam_fovy[cam]) / 2)
        if not self.perfect:
            depth = self._spoil(d, depth, f)
        depth[depth > self.faults.max_range] = 0
        R = d.cam_xmat[cam].reshape(3, 3) * [1, -1, -1]  # MuJoCo looks along -z, y up
        dR = np.zeros(9)
        q = np.zeros(4)
        a = np.linalg.norm(self.dr)
        mujoco.mju_axisAngle2Quat(q, self.dr / max(a, 1e-12), a)
        mujoco.mju_quat2Mat(dR, q)
        return Frame(rgb, depth, f, d.cam_xpos[cam] + self.dp, dR.reshape(3, 3) @ R)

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
        geom = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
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
