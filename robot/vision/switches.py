"""Finding light switches on a wall in one colour picture, telling their kinds apart, and telling them from outlets.

    found = find(frame, point, normal, kinds=None, along=0.15, updown=0.15)     # best first: [Found(kind, pos, ...)]

The wall's place comes from the map (or from depth), so the picture of it can be flattened as if seen straight on, 1 mm to a pixel. Then the drawings of
a plate (70 x 114 mm, the usual US one) is slid over it, and where it fits, the edges inside are compared with drawings of the known kinds. No learned model and no depth. An outlet has the same plate as a switch, so outlets are drawn too: a robot must not put a
finger there. Which way a switch stands isn't told: a lever seen from above is hard to read, and with two switches to one lamp up needn't mean on. The
light itself tells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

W, H = 35, 57  # mm, half the plate
PROUD = 0.006  # m, how far its face stands out from the wall
SWITCHES = ("toggle", "rocker", "dimmer", "button")
OTHERS = ("outlet",)


@dataclass
class Found:
    kind: str
    pos: np.ndarray  # middle of the plate on the wall, world
    plate: float  # how well a plate's outline fits, up to about 0.7
    like: float  # how alike the inside and the drawing of this kind are, -1 to 1
    ahead: float  # by how much that beats the next best kind

    @property
    def sure(self) -> bool:
        """A faint outline (a plate in the wall's own colour, seen from straight ahead) will do if the inside is very clearly a switch."""
        clear = self.plate > 0.14 and self.like > 0.35 and self.ahead > 0.06
        return self.kind in SWITCHES and (clear or self.like > 0.45 and self.ahead > 0.10)


LEAST_PLATE = 0.08  # nothing below is looked at


def _lines(kind, state=None):
    """[(x0, y0, x1, y1)] in mm from the middle, y up: the edges one sees."""
    box = lambda x, y, a, b: [(x - a, y - b, x + a, y - b), (x - a, y + b, x + a, y + b), (x - a, y - b, x - a, y + b), (x + a, y - b, x + a, y + b)]  # noqa: E731
    ring = lambda y, r: [(r * np.cos(t), y + r * np.sin(t), r * np.cos(t + 0.4), y + r * np.sin(t + 0.4)) for t in np.arange(0, 2 * np.pi, 0.4)]  # noqa: E731
    if kind == "toggle":
        s = 1 if state else -1
        return box(0, 0, 6, 12.5) + box(0, 7 * s, 4.5, 6)
    if kind in ("rocker", "dimmer"):
        inner = box(0, 0, 16.5, 33.3)
        return inner if kind == "rocker" else inner + box(0, 0, 2, 28) + box(0, 22 * (2 * (state or 0) - 1), 9, 5)
    if kind == "button":
        return ring(0, 16)
    if kind == "outlet":
        return ring(19.5, 16.5) + ring(-19.5, 16.5) + [(s * 6.3, y + 3 - 4, s * 6.3, y + 3 + 4) for s in (-1, 1) for y in (19.5, -19.5)]
    raise ValueError(kind)


def _ways(kind):
    return [1, 0] if kind == "toggle" else [0.0, 0.25, 0.5, 0.75, 1.0] if kind == "dimmer" else [None]


def _stencil(lines, scale, size):
    """(horizontal edges, vertical edges) as two pictures of weights, rows downwards."""
    a = np.zeros((2, size[1], size[0]), np.float32)
    cx, cy = size[0] / 2, size[1] / 2
    for x0, y0, x1, y1 in lines:
        n = max(2, int(np.hypot(x1 - x0, y1 - y0) * scale * 2))
        t = np.linspace(0, 1, n)
        u, v = (x0 + t * (x1 - x0)) * scale + cx, cy - (y0 + t * (y1 - y0)) * scale
        k = np.hypot(x1 - x0, y1 - y0)
        ok = (u >= 0) & (v >= 0) & (u < size[0]) & (v < size[1])
        np.maximum.at(a[0], (v[ok].astype(int), u[ok].astype(int)), abs(x1 - x0) / k)
        np.maximum.at(a[1], (v[ok].astype(int), u[ok].astype(int)), abs(y1 - y0) / k)
    return a


def flatten(frame, point, normal, along, updown, scale):
    """The wall round a point as seen straight on: (grey picture, axis to the right on the wall). scale: pixels per mm."""
    import cv2

    n = np.asarray(normal, float) / np.linalg.norm(normal)
    right = np.cross([0, 0, 1.0], n)
    a, b = int(2 * along * 1000 * scale), int(2 * updown * 1000 * scale)
    u, v = np.meshgrid((np.arange(a) + 0.5 - a / 2) / scale / 1000, (b / 2 - np.arange(b) - 0.5) / scale / 1000)
    P = np.asarray(point, float) + PROUD * n + u[..., None] * right + v[..., None] * np.array([0, 0, 1.0])
    uv = frame.project(P.reshape(-1, 3)).reshape(b, a, 2).astype(np.float32)
    ahead = ((P - frame.pos) @ frame.R[:, 2]) > 0.05
    grey = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    fine = frame.f / np.median(np.linalg.norm(P - frame.pos, axis=-1)) / 1000 / scale  # picture's pixels to one here
    if fine > 1.5:
        grey = cv2.GaussianBlur(grey, (0, 0), 0.4 * fine)
    inside = ahead & (uv[..., 0] > 2) & (uv[..., 1] > 2) & (uv[..., 0] < grey.shape[1] - 3) & (uv[..., 1] < grey.shape[0] - 3)
    return cv2.remap(grey, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), right, inside


def _look_like(inner, scale):
    """How alike the edges inside a plate and the drawing of each kind are, -1 to 1: {(kind, state): likeness}. inner: (2, h, w), the middle being
    the plate's, with some room to shift."""
    import cv2

    room = int(round(5 * scale))
    h, w = inner.shape[1] - 2 * room, inner.shape[2] - 2 * room
    out = {}
    for kind in (*SWITCHES, *OTHERS, "blank"):
        if kind == "blank":
            continue
        for s in _ways(kind):
            a = _stencil(_lines(kind, s), scale, (w, h))
            a = np.stack([cv2.GaussianBlur(x, (0, 0), max(1.0 * scale, 0.8)) for x in a])
            a -= a.mean()
            num = sum(cv2.filter2D(e, -1, k, borderType=cv2.BORDER_CONSTANT) for e, k in zip(inner, a))
            n = np.ones((h, w), np.float32) / (2 * h * w)
            mean = sum(cv2.filter2D(e, -1, n, borderType=cv2.BORDER_CONSTANT) for e in inner)
            var = sum(cv2.filter2D(e * e, -1, n, borderType=cv2.BORDER_CONSTANT) for e in inner) - mean**2
            c = num / np.sqrt(np.maximum(var, 1e-6) * 2 * h * w * (a * a).sum())
            m, q = h // 2 + room, w // 2 + room
            out[kind, s] = float(c[m - room : m + room + 1, q - room : q + room + 1].max())
    return out


def find(frame, point, normal, kinds=None, along=0.15, updown=0.15, scale=None, most=5) -> list[Found]:
    """Plates within `along` and `updown` (m) of a point on a wall with this normal (pointing into the room)."""
    import cv2

    dist = float(np.linalg.norm(np.asarray(point) - frame.pos))
    scale = scale or float(np.clip(frame.f / dist / 1000, 0.35, 0.8))
    im, right, inside = flatten(frame, point, normal, along + 0.06, updown + 0.08, scale)
    im = cv2.GaussianBlur(im, (0, 0), 0.8)
    gy, gx = np.abs(cv2.Sobel(im, cv2.CV_32F, 0, 1) / 8), np.abs(cv2.Sobel(im, cv2.CV_32F, 1, 0) / 8)
    noise = 1.0 + 2.5 * float(np.median(np.maximum(gx, gy)))  # what the bare wall has
    E = np.stack([gy / (gy + noise), gx / (gx + noise)])
    wide = [cv2.dilate(e, np.ones((3, 3), np.uint8)) - 0.28 for e in E]
    size = (int(2 * (W + 12) * scale) | 1, int(2 * (H + 12) * scale) | 1)

    def score(line):
        a = _stencil([line], scale, size)
        return sum(cv2.filter2D(e, -1, k, borderType=cv2.BORDER_CONSTANT) for e, k in zip(wide, a)) / max(a.sum(), 1)

    sides = np.sort([score(k) for k in ((-W, -H, W, -H), (-W, H, W, H), (-W, -H, -W, H), (W, -H, W, H))], axis=0)
    plate = 0.5 * sides[:2].mean(0) + 0.5 * sides.mean(0)  # all four must be there: a corner of a picture has two
    # the plate's own margin and the wall just outside it are bare
    y, x = np.mgrid[0 : size[1], 0 : size[0]]
    x, y = np.abs(x - size[0] / 2 + 0.5) / scale, np.abs(y - size[1] / 2 + 0.5) / scale
    m = 3 / max(scale, 0.5)
    bare = (((x > W + m) | (y > H + m)) & (x < W + 11) & (y < H + 11)) | ((x < W - m) & (y < H - m) & ((x > 16.5 + m) | (y > 36 + m)))
    bare = bare.astype(np.float32)
    plate = plate - 1.2 * cv2.filter2D(np.maximum(E.max(0) - 0.28, 0), -1, bare / bare.sum(), borderType=cv2.BORDER_CONSTANT)
    h, w = plate.shape
    half = (int((36 + 5) * scale), int((20 + 5) * scale))  # of the part inside the plate, with room to shift
    ok = cv2.erode(inside.astype(np.uint8), np.ones((int(2 * H * scale) | 1, int(2 * W * scale) | 1), np.uint8), borderValue=0) > 0
    ok[: int(70 * scale)] = ok[h - int(70 * scale) :] = False
    ok[:, : int(50 * scale)] = ok[:, w - int(50 * scale) :] = False
    plate = np.where(ok, plate, -1)
    out = []
    for _ in range(3 * most):
        v, u = np.unravel_index(np.argmax(plate), plate.shape)
        if plate[v, u] < LEAST_PLATE or len(out) >= most:
            break
        like = _look_like(E[:, v - half[0] : v + half[0] + 1, u - half[1] : u + half[1] + 1], scale)
        if kinds:
            like = {k: x for k, x in like.items() if k[0] in kinds or k[0] in OTHERS}
        kind, state = max(like, key=like.get)
        rest = max([x for (k, _), x in like.items() if k != kind] or [0.0])
        pos = np.asarray(point, float) + right * ((u + 0.5 - w / 2) / scale / 1000) + np.array([0, 0, (h / 2 - v - 0.5) / scale / 1000])
        out.append(Found(kind, pos, float(plate[v, u]), like[kind, state], like[kind, state] - rest))
        r = int(60 * scale)
        plate[max(0, v - r) : v + r, max(0, u - r) : u + r] = -1
    return sorted(out, key=lambda f: -f.plate - f.like)
