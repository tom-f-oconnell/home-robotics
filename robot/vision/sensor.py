"""From light (cd/m2, lighting.py) to a picture: lens, sensor and automatic exposure, and dirt on the lens.

Only used with HOMEBOT_LIGHT. Cheap stand-ins for what matters to the robot's eyes:

  * Sensor: counts photons, so dim pictures are grainy; read noise, fixed speckle, 10 bits, full pixels clip. Exposure is longest first
    (`longest`, s), then gain, as Luxonis advises. Standing still, the robot may take several pictures and average them (`frames`).
  * Lens: a little blur, more to the edges; darker corners; colour fringes; what is left of distortion after calibration; and stray light, so that a
    bright lamp or window veils the whole picture.
  * Smudges: where the lens is dirty the picture is a mix of the sharp one and one smeared widely, which is how a greasy film that is far out of focus
    acts (Gu et al., "Removing image artifacts due to dirty camera lenses and thin occluders", SIGGRAPH Asia 2009, treat it likewise as attenuation
    plus scattered light). Dust only darkens spots.

Sizes of pixels are from data sheets. Sensitivity, noise and everything about the lenses are my estimates for cameras of this class, not
measurements: expect the light levels they lead to to be right to within a factor of 2 or 3.

    HOMEBOT_LENS=left:fingerprint,right:dust     colour, left, right, wrist or all; then a kind from SMUDGES, and :0.5 after it for half as bad
    HOMEBOT_EXPOSURE=0.2                         longest exposure, s (default 0.033, 30 pictures a second; 0.2 needs the robot to stand still)
    HOMEBOT_FRAMES=8                             pictures averaged
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

GAMMA = 2.2
PHOTONS = 9200.0  # per lux, second and square micrometre, 400 to 700 nm, for white light of about 300 lm per watt of light
TARGET = 0.20  # of full, on average: what automatic exposure aims at


@dataclass(frozen=True)
class Sensor:
    name: str
    width: float  # mm across the part used: with the picture's columns it gives the area that goes into one pixel
    f_number: float
    catch: float  # electrons per photon, filters included
    read: float  # electrons, 1 sigma, per pixel of its own
    full: float  # electrons, per pixel of its own
    pixel: float  # um, its own pixels
    colour: bool = True
    most_gain: float = 16.0  # ISO 1600
    speckle: float = 0.007  # fixed differences between pixels, 1 sigma
    dark: float = 30.0  # electrons per second and own pixel, warm housing


# OAK-D: OV9282 3.0 um, and IMX378 1.55 um with f/1.8. The pair: two board cameras with the common 2.9 um, 1/2.8 inch sensors. Wrist: small 1/4 inch ones.
OV9282 = Sensor("OV9282", 3.84, 2.0, 0.45, 5.0, 8000, 3.0, colour=False)
IMX378 = Sensor("IMX378", 6.29, 1.8, 0.20, 2.0, 4500, 1.55)
BOARD = Sensor("1/2.8 inch board camera", 5.57, 2.0, 0.22, 2.5, 10000, 2.9)
WRIST = Sensor("1/4 inch board camera", 3.67, 2.6, 0.18, 3.5, 5000, 1.4)


@dataclass(frozen=True)
class Lens:
    blur: float = 0.55  # px in the middle, 1 sigma, for a picture 1440 wide
    corner: float = 1.1  # px in the corners
    dark: float = 0.35  # how much darker the corners are
    fringe: float = 0.5  # px between red and blue in the corners
    bent: float = 0.2  # px, 1 sigma: distortion left after calibration
    stray: float = 0.015  # share of the light that is spread over the picture


SMUDGES = {  # what share of the light is smeared at the worst place, how wide the smear is (share of the picture's width), share that is lost, and the patch
    "fingerprint": dict(smear=0.45, wide=0.012, lost=0.05, patch="print"),
    "grease": dict(smear=0.75, wide=0.02, lost=0.08, patch="film"),
    "splash": dict(smear=0.85, wide=0.008, lost=0.05, patch="drops"),
    "dust": dict(smear=0.10, wide=0.03, lost=0.35, patch="specks"),
    "fog": dict(smear=0.60, wide=0.03, lost=0.0, patch="all"),
}


@dataclass
class Exposure:
    """What the camera reports with a picture, and what the robot works out from it."""
    seconds: float
    gain: float
    lux: float  # roughly how much light falls on what it looks at, taking that for 30% grey
    lost: float  # share of the picture that is blown out
    stretch: float = 1.0  # too dark even so: brightened by this factor afterwards, noise and all
    short: float = 1.0  # how much too dark the picture is: 1 is right, 0.1 a tenth of what it should be


def smudge_mask(kind, h, w, rng, strength=1.0):
    """(how much is smeared, how much is lost), each (h, w) 0 to 1. Dirt sits on the front glass, far out of focus, so its edges are soft."""
    import cv2

    s = SMUDGES[kind]
    y, x = np.mgrid[0:90, 0:160].astype(np.float32)
    a = np.zeros((90, 160), np.float32)
    if s["patch"] == "print":
        for _ in range(int(rng.integers(1, 3))):
            cx, cy, r, t = rng.uniform(40, 120), rng.uniform(25, 65), rng.uniform(22, 34), rng.uniform(0, np.pi)
            u, v = (x - cx) * np.cos(t) + (y - cy) * np.sin(t), -(x - cx) * np.sin(t) + (y - cy) * np.cos(t)
            e = np.clip(1.5 - 1.5 * np.hypot(u / r, v / (0.7 * r)), 0, 1)
            a = np.maximum(a, e * (0.8 + 0.2 * np.sin(np.hypot(u, v) * 1.6)))
    elif s["patch"] == "film":
        n = cv2.resize(rng.uniform(0, 1, (4, 6)).astype(np.float32), (160, 90), interpolation=cv2.INTER_CUBIC)
        a = np.clip((n - 0.25) * 1.8, 0, 1)
    elif s["patch"] in ("drops", "specks"):
        big = s["patch"] == "drops"
        for _ in range(int(rng.integers(6, 12) if big else rng.integers(25, 45))):
            cx, cy, r = rng.uniform(0, 160), rng.uniform(0, 90), rng.uniform(4, 10) if big else rng.uniform(1.5, 3.5)
            a = np.maximum(a, np.clip(1.6 - 1.6 * np.hypot(x - cx, y - cy) / r, 0, 1))
    else:
        a += 1
    a = cv2.GaussianBlur(a, (0, 0), 1.2)
    a = np.clip(cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1) * strength
    return a * s["smear"], a * s["lost"]


def dirt_from_environment(which: str):
    """(kind, strength) on this lens, or None."""
    for part in os.environ.get("HOMEBOT_LENS", "").split(","):
        lens, _, rest = part.strip().partition(":")
        if rest and lens in (which, "all"):
            kind, _, k = rest.partition(":")
            if kind == "clean":
                return None
            if kind not in SMUDGES:
                raise ValueError(f"HOMEBOT_LENS knows {', '.join(SMUDGES)}, not {kind!r}")
            return kind, float(k or 1)
    return None


class Eye:
    """One lens with its sensor: cd/m2 in, 8-bit picture out. Its flaws stay the same from picture to picture."""

    def __init__(self, sensor: Sensor, size, which="colour", seed=0, lens: Lens | None = None, dirt=None, longest=None, frames=None):
        import cv2

        self.s, self.size, self.which, self.lens = sensor, size, which, lens or Lens()
        self.longest = longest or float(os.environ.get("HOMEBOT_EXPOSURE", "0.033"))
        self.frames = frames or int(os.environ.get("HOMEBOT_FRAMES", "1"))
        h, w = size
        rng = np.random.default_rng([seed, sum(map(ord, which))])
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        x, y = (x - w / 2) / (w / 2), (y - h / 2) / (w / 2)
        r2 = (x * x + y * y) / (1 + (h / w) ** 2)  # 1 in the corners
        self.shade = 1 - self.lens.dark * r2
        self.edge = r2[..., None]
        k = w / 1440
        bend = [self.lens.bent * k * cv2.resize(rng.standard_normal((4, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) for _ in range(2)]
        u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.warp = [(u + bend[0] + f * x * r2, v + bend[1] + f * y * r2)
                     for f in ((self.lens.fringe * k / 2, 0.0, -self.lens.fringe * k / 2) if sensor.colour else (0.0,))]
        self.fixed = 1 + sensor.speckle * rng.standard_normal((h, w, 1)).astype(np.float32)
        self.k, self.bins = k, max((sensor.width * 1000 / w / sensor.pixel) ** 2, 1.0)
        self.area = (sensor.width * 1000 / w) ** 2  # um2 that go into one pixel
        self.set_dirt(dirt if dirt is not None else dirt_from_environment(which), seed)

    def set_dirt(self, dirt, seed=0):
        """dirt: (a kind from SMUDGES, how bad) or None."""
        self.dirt = dirt and (*smudge_mask(dirt[0], *self.size, np.random.default_rng([77, seed, sum(map(ord, self.which))]), dirt[1]), SMUDGES[dirt[0]]["wide"])

    def _through(self, L):
        """The lens."""
        import cv2

        h, w = self.size
        L = L.astype(np.float32)
        small = cv2.resize(L, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        if self.dirt:
            smear, lost, wide = self.dirt
            q = cv2.resize(L, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            near = cv2.resize(cv2.GaussianBlur(q, (0, 0), wide * w / 4), (w, h), interpolation=cv2.INTER_LINEAR)
            far = cv2.resize(cv2.GaussianBlur(small, (0, 0), 0.12 * w / 8), (w, h), interpolation=cv2.INTER_LINEAR)
            a = smear[..., None]
            L = (1 - lost[..., None]) * ((1 - a) * L + a * (0.7 * near + 0.3 * far))
        stray = cv2.resize(cv2.GaussianBlur(small, (0, 0), 0.06 * w / 8), (w, h), interpolation=cv2.INTER_LINEAR)
        L = (1 - self.lens.stray) * L + self.lens.stray * (0.5 * stray + 0.5 * small.mean((0, 1)))
        mid, out = (cv2.GaussianBlur(L, (0, 0), s * self.k) for s in (self.lens.blur, self.lens.corner))
        L = mid + self.edge * (out - mid)
        if self.s.colour:
            L = np.dstack([cv2.remap(L[..., c], *self.warp[c], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for c in range(3)])
        else:
            L = cv2.remap(L @ np.float32([0.3, 0.5, 0.2]), *self.warp[0], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., None]
        return L * self.shade[..., None]

    def expose(self, L, rng, like: Exposure | None = None, error=1.0):
        """(picture, Exposure). like: take over another camera's exposure, as the two of a pair do. error: how wrong its brightness is."""
        s = self.s
        L = self._through(L)
        per = PHOTONS * s.catch * 0.9 * np.pi / 4 / s.f_number**2 * self.area  # electrons per second and cd/m2
        full = s.full * self.bins
        x = np.sort(L[::16, ::16].max(-1).ravel()) * per / full  # of a full pixel, per second
        if like is None:
            lo, hi = -7.0, 9.0  # log10 of the exposure times gain at which the average is TARGET
            for _ in range(30):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if np.minimum(x * 10**mid, 1).mean() < TARGET else (lo, mid)
            want = 10**lo
            t = min(want, self.longest)
            gain = float(np.clip(want / t, 1, s.most_gain))
            short = min(t * gain / want, 1.0)
        else:
            t, gain, short = like.seconds, like.gain, like.short
        e = L * per * t * self.fixed
        # one draw for shot, read and dark noise together, over all the pictures averaged
        var = (e + s.dark * t * self.bins + s.read**2 * self.bins) / self.frames
        e = e + np.sqrt(var, dtype=np.float32) * rng.standard_normal(e.shape, np.float32)
        y = np.clip(e * gain / full * error, 0, 1)
        y = np.round(y * 1023 * self.frames) / (1023 * self.frames)
        if s.colour:  # white balance: most of the way to grey, from what isn't blown out
            ok = (y.max(-1) < 0.95)[::8, ::8]
            m = y[::8, ::8][ok].mean(0) if ok.sum() > 50 else np.ones(3)
            y = np.clip(y * np.clip(m[1] / np.maximum(m, 1e-4), 0.4, 3.5) ** 0.85, 0, 1)
        im = np.round(255 * y ** (1 / GAMMA)).astype(np.uint8)
        if like is not None:
            stretch = like.stretch
        else:  # software does the rest, from the 8 bits it gets
            top = float(np.percentile(im[::8, ::8].max(-1), 99))
            stretch = 230 / top if short < 0.5 and 2 < top < 180 else 1.0
        if stretch != 1:
            im = np.clip(im * np.float32(stretch), 0, 255).astype(np.uint8)
        lit = float(np.median(y)) * full / (per * t * gain)  # cd/m2
        ex = Exposure(t, gain, np.pi * lit / 0.3, float((y.max(-1) >= 0.99).mean()), stretch, short)
        return (im if s.colour else np.repeat(im, 3, 2)), ex
