"""Simulated socks on a table for testing sock pairing (socks.py): shapes, knit patterns,
wear, and a camera picture with uneven light, blur and noise.

Each sock is a flat L-shaped outline with its own drawn texture, rendered by MuJoCo from
straight above. Two socks of a pair share a design and differ as real ones do: separate
wear and fading, slightly different stretch, any turn, and either side up. A sock lying the
other way over shows the mirrored outline. Nine in ten are low-cut ankle socks, the rest crew socks, for men's shoe sizes 8 to 12
(foot 22.5 to 26 cm lying flat, an estimate).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy import ndimage

ROBOT = Path(__file__).resolve().parents[2] / "robot"
sys.path[:0] = [str(ROBOT), str(ROBOT / "aharobot")]

TEX = 256  # texture pixels along the longer side of a sock
W, H = 1280, 960
TABLE = (1.60, 1.20)  # m, exactly what the camera sees
CAM_Z = 1.6
SLOTS = [(x, y) for y in (0.39, 0.0, -0.39) for x in (-0.585, -0.195, 0.195, 0.585)]  # far enough apart not to touch


@dataclass
class Design:
    kind: str  # plain, stripes, heel_toe, dots, argyle, logo
    base: tuple  # RGB 0..1
    accent: tuple
    foot: float  # m
    leg: float
    width: float
    period: float  # m, of stripes or dots
    phase: float
    seed: int


COLORS = {
    "black": (0.05, 0.05, 0.055), "charcoal": (0.13, 0.13, 0.14), "navy": (0.05, 0.07, 0.16), "grey": (0.45, 0.45, 0.46),
    "white": (0.86, 0.86, 0.84), "red": (0.62, 0.09, 0.10), "green": (0.10, 0.36, 0.18), "blue": (0.12, 0.27, 0.62),
    "brown": (0.28, 0.17, 0.10), "mustard": (0.75, 0.55, 0.12), "pink": (0.85, 0.50, 0.58), "purple": (0.33, 0.16, 0.42),
}
KINDS = ("plain", "stripes", "heel_toe", "dots", "argyle", "logo")


def random_design(rng, dark_plain=False) -> Design:
    names = list(COLORS)
    base = str(rng.choice(["black", "charcoal", "navy"] if dark_plain else names))
    accent = str(rng.choice([n for n in names if np.abs(np.subtract(COLORS[n], COLORS[base])).max() > 0.2]))
    return Design("plain" if dark_plain else str(rng.choice(KINDS)), COLORS[base], COLORS[accent],
                  foot=rng.uniform(0.225, 0.26), leg=rng.uniform(0.015, 0.045) if rng.random() < 0.9 else rng.uniform(0.10, 0.18), width=rng.uniform(0.078, 0.095),
                  period=rng.uniform(0.012, 0.035), phase=rng.uniform(0, 1), seed=int(rng.integers(1 << 30)))


def outline(ds: Design, stretch=(1.0, 1.0)):
    """Mask of the sock (rows: up the leg, columns: along the foot) and metres per pixel."""
    foot, leg, w = ds.foot * stretch[0], ds.leg * stretch[1], ds.width
    size = max(foot, leg + w) + 0.01
    k = size / TEX
    yy, xx = np.mgrid[0:TEX, 0:TEX] * k  # yy up from the sole, xx from the heel to the toe
    r = w / 2
    body = (yy < w) & (xx < foot - r) & (xx > 0)
    toe = (xx - (foot - r)) ** 2 + (yy - r) ** 2 < r ** 2
    up = (xx > 0) & (xx < w) & (yy < leg + w)
    m = body | toe | up
    m &= ~((xx < r) & (yy < r) & ((xx - r) ** 2 + (yy - r) ** 2 > r ** 2))  # round heel
    return np.pad(m[:-6, :-6], ((3, 3), (3, 3))), k


def texture(ds: Design, rng, wear=0.5, stretch=(1.0, 1.0)):
    """RGB texture and mask. `wear` 0..1 scales this one sock's own fading, stains and pilling."""
    mask, k = outline(ds, stretch)
    yy, xx = (np.mgrid[0:TEX, 0:TEX] - 3) * k
    yy, xx = yy / stretch[1], xx / stretch[0]
    w = ds.width
    # distance along the sock: up the leg, then out along the foot
    along = np.where(yy > w, ds.foot + yy, xx + 0.4 * yy)
    across = np.where(yy > w, xx, yy)
    img = np.ones((TEX, TEX, 3)) * ds.base
    acc = np.array(ds.accent)
    p = ds.period
    if ds.kind == "stripes":
        img[((along / p + ds.phase) % 1) < 0.5] = acc
    elif ds.kind == "heel_toe":
        img[(xx > ds.foot - 0.05) | (np.hypot(xx, yy) < 0.055) | (yy > ds.leg + w - 0.025)] = acc
    elif ds.kind == "dots":
        q = p * 1.3
        img[np.hypot(((xx / q + ds.phase) % 1) - 0.5, ((yy / q) % 1) - 0.5) < 0.27] = acc
    elif ds.kind == "argyle":
        q = 2 * p
        img[np.abs(((xx / q + ds.phase) % 1) - 0.5) + np.abs(((yy / (1.4 * q)) % 1) - 0.5) < 0.33] = acc
    elif ds.kind == "logo":
        r2 = np.random.default_rng(ds.seed)
        blob = ndimage.zoom(r2.random((4, 4)) > 0.5, 8, order=0)
        cx, cy = int((0.45 * w) / k), int((w + 0.5 * ds.leg) / k)
        s = blob.shape[0] // 2
        cy, cx = np.clip(cy, s, TEX - s), np.clip(cx, s, TEX - s)
        img[cy - s: cy + s, cx - s: cx + s][blob] = acc
    # cuff and knit are part of the design; the rest is this sock's own
    img[yy > ds.leg + w - 0.012] *= 0.85
    img *= (1 + 0.05 * np.sin(2 * np.pi * across / 0.004))[..., None]
    fade = wear * rng.uniform(0, 0.10)
    img = img * (1 - fade) + 0.5 * fade
    worn = ndimage.gaussian_filter(rng.standard_normal((TEX, TEX)), 14)
    worn = np.clip(worn / worn.std(), 0, 3) * 0.03 * wear
    img = img + worn[..., None] * (0.6 - img)
    img += 0.012 * wear * ndimage.gaussian_filter(rng.standard_normal((TEX, TEX)), 1)[..., None] * 3
    return np.clip(img, 0, 1), mask


FAR = 0.45  # m from the table's front edge to the middle of the robot's base
TABLE_TOP = 0.75  # m, its height
PX = W / TABLE[0]  # pixels per m, from above


def render(designs, rng, wear=0.5, light=0.35, noise=0.012, table_rgb=(0.72, 0.62, 0.50), robot=None, seed=0):
    """Picture (uint8 RGB) of the socks laid out one per slot, and each sock's true mask.
    designs: one Design per sock (a pair is the same Design twice).
    robot: seen by this robot's head camera (robot/vision/camera.py, faults and mounting error included) as it stands at the
    table, and turned into a view from above with what the robot believes about its camera; otherwise by one straight above."""
    assert len(designs) <= len(SLOTS)
    spec = _with_robot(robot) if robot else mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
    spec.visual.headlight.ambient = [0.45] * 3
    spec.visual.headlight.diffuse = [0.1] * 3
    spec.visual.headlight.specular = [0] * 3
    wb = spec.worldbody
    side = rng.uniform(-1, 1, 2)
    wb.add_light(pos=[1.2 * side[0], 1.2 * side[1], 1.6], dir=[-side[0], -side[1], -1.4], diffuse=[light + 0.25] * 3,
                 specular=[0] * 3, castshadow=False)
    half = [TABLE[0] / 2, TABLE[1] / 2] if robot else [2, 2]
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[*half, 0.01], pos=[0, 0, -0.01], rgba=[*table_rgb, 1])
    wb.add_camera(name="top", pos=[0, 0, CAM_Z], fovy=float(np.degrees(2 * np.arctan(TABLE[1] / 2 / CAM_Z))))
    slots = rng.permutation(len(SLOTS))[: len(designs)]
    for i, (ds, s) in enumerate(zip(designs, slots)):
        img, mask = texture(ds, rng, wear, rng.uniform(0.97, 1.03, 2))
        _, k = outline(ds)
        rgb = np.where(mask[..., None], img, 0)
        # bleed the colours past the outline so that no dark rim shows
        idx = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        rgb = rgb[idx[0], idx[1]]
        t = spec.add_texture(name=f"t{i}", type=mujoco.mjtTexture.mjTEXTURE_2D, width=TEX, height=TEX, nchannel=3)
        t.data = (rgb * 255).astype(np.uint8).tobytes()
        mat = spec.add_material(name=f"m{i}", specular=0, shininess=0)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"t{i}"
        # the outline as a grid of small quads
        n = 64
        cells = mask[TEX // n // 2:: TEX // n, TEX // n // 2:: TEX // n]
        flip = rng.random() < 0.5
        verts, uv, faces, ids = [], [], [], {}
        size = TEX * k

        def vid(a, b):
            if (a, b) not in ids:
                ids[a, b] = len(verts)
                verts.append([(b / n - 0.5) * size * (-1 if flip else 1), (a / n - 0.5) * size, 0.0])
                uv.append([b / n, a / n])
            return ids[a, b]

        for a, b in zip(*np.nonzero(cells)):
            q = [vid(a, b), vid(a, b + 1), vid(a + 1, b + 1), vid(a + 1, b)]
            q = q[::-1] if flip else q
            faces += [q[0], q[1], q[2], q[0], q[2], q[3]]
        verts = np.array(verts)
        verts[:, :2] -= (verts[:, :2].min(0) + verts[:, :2].max(0)) / 2
        # MuJoCo wants a closed-looking solid, so add one point underneath
        verts = np.vstack([verts, [0, 0, -0.004]])
        uv.append([0.5, 0.5])
        faces += [0, len(verts) - 1, 1]
        me = spec.add_mesh(name=f"s{i}", inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        me.uservert, me.userface, me.usertexcoord = verts.ravel().tolist(), faces, np.array(uv).ravel().tolist()
        x, y = SLOTS[s]
        g = wb.add_geom(name=f"sock{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"s{i}", material=f"m{i}", contype=0, conaffinity=0)
        ang = rng.uniform(0, 2 * np.pi)
        g.pos = [x + rng.uniform(-0.01, 0.01), y + rng.uniform(-0.01, 0.01), 0.005 + 0.001 * i]
        g.quat = [np.cos(ang / 2), 0, 0, np.sin(ang / 2)]
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    if robot:
        return _by_robot(m, d, robot, len(designs), seed)
    r = mujoco.Renderer(m, H, W)
    r.update_scene(d, "top")
    img = r.render().astype(float) / 255
    r.close()
    m.vis.quality.offsamples = 0  # no edge smoothing for object numbers: some graphics drivers blend neighbouring ones into wrong numbers
    r = mujoco.Renderer(m, H, W)
    r.enable_segmentation_rendering()
    r.update_scene(d, "top")
    seg = r.render()[..., 0].copy()
    r.close()
    # the camera: a brighter side, slight colour cast, blur and noise
    ramp = np.linspace(-1, 1, W)[None, :] * rng.uniform(-0.12, 0.12) + np.linspace(-1, 1, H)[:, None] * rng.uniform(-0.12, 0.12)
    img = img * (1 + ramp[..., None]) * rng.uniform(0.97, 1.03, 3)
    img = ndimage.gaussian_filter(img, (0.8, 0.8, 0)) + rng.normal(0, noise, img.shape)
    masks = [seg == m.geom(f"sock{i}").id for i in range(len(designs))]
    return (np.clip(img, 0, 1) * 255).astype(np.uint8), masks


def _with_robot(robot):
    import variants

    return variants.attach('<mujoco><option integrator="implicitfast"/><worldbody><geom type="plane" size="4 4 0.1" pos="0 0 -0.75" rgba="0.78 0.76 0.73 1"/></worldbody></mujoco>', robot)


def _by_robot(m, d, robot, n, seed):
    """The head camera's picture as seen from above, and the true masks there."""
    import cv2
    import variants
    from vision.camera import Camera

    variants.set_home(m, d, robot, base=(0, -TABLE[1] / 2 - FAR, np.pi / 2))
    # the scene has the table's top at height 0, so the robot stands lower
    m.body_pos[m.body("base_link").id][2] -= TABLE_TOP
    pose = {2: 1.5, 3: 0.0} if variants.ROBOTS[robot].arms == "scara" else {2: 2.0}
    for s, sgn in (("r", -1), ("l", 1)):  # arms out of the picture
        for j, v in pose.items():
            d.joint(f"joint_{s}{j}").qpos[0] = sgn * v
    mujoco.mj_forward(m, d)
    cam = Camera(m, "head_cam", seed=seed, depth="none")
    f = cam.see(d)
    seg = cam._render(d, "seg")[..., 0]
    cam.close()
    corners = np.array([[-0.5, -0.3, 0.005], [0.5, -0.3, 0.005], [0.5, 0.3, 0.005], [-0.5, 0.3, 0.005]])
    size = round(TABLE[0] * PX) - 16, round(TABLE[1] * PX) - 16  # without the table's very edge
    px = np.c_[corners[:, 0] * PX + size[0] / 2, size[1] / 2 - corners[:, 1] * PX].astype(np.float32)

    H_ = cv2.getPerspectiveTransform(px, f.project(corners).astype(np.float32))
    flat = cv2.warpPerspective(f.rgb, H_, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    true = cv2.warpPerspective(seg.astype(np.float32), H_, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)  # for the score
    return flat, [true == m.geom(f"sock{i}").id for i in range(n)]
