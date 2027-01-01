"""Does a camera's lens need cleaning?

    c = LensCheck(Path("~/.cache/homebot/lenses"))      # where the pictures taken with clean lenses are kept
    c.pair(frame.views["left"], frame.views["right"])   # some pictures as the robot goes about its work: 4 or more, looking different ways
    c.seen_before("dock 1", {"left": ..., "colour": ...})   # the same view as on the day the lenses were cleaned, from the dock; 3 views
    for r in c.result(): r.lens, r.dirty, r.words

Dirt on the front glass stays at one place of the picture whatever the camera looks at, and takes detail away there: it smears it, veils it or blocks
it. So the picture is cut into cells, and the detail in each (the spread of its brightness at the scale of some pixels, for its average brightness) is
compared with what it should be. Two ways to know that:

  * the other camera of the pair, which sees nearly the same. Finds dirt on one of them, needs nothing remembered, and works anywhere;
  * the same lens when it was clean, from the same place, and by how much more it lost than the other lenses did: daylight in place of lamplight changes
    the detail in what they see, but for all of them alike. If all lost detail over much of the picture, that counts too ("film", such as grease from
    cooking). A camera on its own, such as one on a wrist, has only its own past to go by ("alone").

One view may differ for other reasons (something nearer to one camera, a chair moved). So each cell goes by the middle one of several views. Needs light
enough for the picture not to be grainy; `too_dark` says so.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CELLS = (9, 16)
LOSS = 0.25  # share of the detail gone that makes a cell count as dirty
SHARE = {"pair": 0.08, "before": 0.025, "film": 0.4, "alone": 0.12}  # of the cells, for the lens to count as dirty, by what it was compared with
LEAST_DETAIL = 0.012  # contrast a cell must have to say anything
NEED = 3  # views


@dataclass
class Result:
    lens: str
    dirty: bool | None  # None: can't tell yet
    share: float  # of the picture that is dirty
    loss: float  # of the detail there, 0 to 1
    where: str
    by: str  # a key of SHARE

    @property
    def words(self) -> str:
        if self.dirty is None:
            return f"{self.lens}: not enough good pictures to tell"
        if not self.dirty:
            return f"{self.lens}: clean"
        return f"{self.lens}: about {100 * self.share:.0f}% of the picture is blurred or blocked ({self.where}), {100 * self.loss:.0f}% of the detail gone there"


def too_dark(light) -> bool:
    """For a picture's sensor.Exposure: too grainy to judge the lens by."""
    return light is not None and (light.gain > 8 or light.short < 0.7)


def detail(im) -> np.ndarray:
    """Contrast of the fine detail in each cell, CELLS."""
    import cv2

    g = im.astype(np.float32)
    g = (g.mean(-1) if g.ndim == 3 else g) / 255
    g = g**2.2
    k = g.shape[1] / 1280
    if k != 1:
        g = cv2.resize(g, (1280, round(g.shape[0] / k)), interpolation=cv2.INTER_AREA if k > 1 else cv2.INTER_LINEAR)
    a, b, c = (cv2.GaussianBlur(g, (0, 0), s) for s in (1.0, 2.0, 8.0))
    size = CELLS[::-1]
    mean = cv2.resize(c, size, interpolation=cv2.INTER_AREA)
    band = cv2.resize((b - c) ** 2, size, interpolation=cv2.INTER_AREA)
    grain = cv2.resize(cv2.GaussianBlur((g - a) ** 2, (0, 0), 1), size, interpolation=cv2.INTER_AREA)  # noise, of which a bit is left in the band
    return np.sqrt(np.maximum(band - 0.026 * grain, 0)) / (mean + 0.02)


def near(left, right, share=0.075) -> np.ndarray:
    """Cells of the left and of the right picture (2, *CELLS) with something so near, such as the robot's own arms, that the two see it at quite
    different places: displaced by more than `share` of the picture's width (on the OAK-D nearer than about 0.8 m)."""
    import cv2

    a, b = (cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) if x.ndim == 3 else x, (400, round(400 * x.shape[0] / x.shape[1])), interpolation=cv2.INTER_AREA) for x in (left, right))
    flip = lambda x: x[:, ::-1].copy()  # noqa: E731
    out = []
    for p, q, back in ((a, b, False), (flip(b), flip(a), True)):
        pad = [cv2.copyMakeBorder(x, 0, 0, 96, 0, cv2.BORDER_CONSTANT) for x in (p, q)]
        z = cv2.StereoBM_create(96, 15).compute(*pad)[:, 96:] / 16 > share * 400
        z = cv2.morphologyEx(z.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        c = cv2.resize((flip(z) if back else z).astype(np.float32), CELLS[::-1], interpolation=cv2.INTER_AREA) > 0.08
        out.append(cv2.dilate(c.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    return np.array(out)


class LensCheck:
    def __init__(self, folder: Path | str | None = None):
        self.folder = Path(folder).expanduser() if folder else None
        self.logs = defaultdict(list)  # (lens, by) -> [log ratio of its detail to what it should be, a picture of CELLS with nan where it can't tell]

    @staticmethod
    def _log(now, clean):
        return np.where(clean > LEAST_DETAIL, np.log((now + 0.002) / (clean + 0.002)), np.nan)

    def pair(self, left, right, names=("left", "right"), light=None):
        if too_dark(light):
            return
        a, b = detail(left), detail(right)
        skip = near(left, right).any(0)
        a, b = np.where(skip, np.nan, a), np.where(skip, np.nan, b)
        self.logs[names[0], "pair"].append(self._log(a, b))
        self.logs[names[1], "pair"].append(self._log(b, a))

    def keep(self, place: str, views: dict, light=None) -> bool:
        """Right after cleaning: this is how it should look from here."""
        if too_dark(light):
            return False
        self.folder.mkdir(parents=True, exist_ok=True)
        np.savez(self.folder / f"{place.replace(' ', '_')}.npz", **{k: detail(v) for k, v in views.items()})
        return True

    def seen_before(self, place: str, views: dict, light=None) -> bool:
        f = self.folder / f"{place.replace(' ', '_')}.npz"
        if too_dark(light) or not f.exists():
            return False
        with np.load(f) as old:
            log = {k: self._log(detail(v), old[k]) for k, v in views.items() if k in old.files}
        for k, x in log.items():
            rest = [y for j, y in log.items() if j != k]
            if rest:  # other light makes other shadows, but for all lenses alike
                self.logs[k, "before"].append(x - np.mean(rest, axis=0))
            self.logs[k, "film" if rest else "alone"].append(x)
        return True

    def map(self, lens, by):
        """How much detail is gone in each cell, 0 to 1, nan where it can't tell."""
        x = np.array(self.logs[lens, by])
        enough = np.isfinite(x).sum(0) >= NEED
        mid = np.full(CELLS, np.nan)
        mid[enough] = np.nanmedian(x[:, enough], axis=0)
        return np.clip(1 - np.exp(mid), 0, 1)

    def result(self) -> list[Result]:
        out = []
        for lens, by in sorted(self.logs):
            q = self.map(lens, by)
            n = int(np.isfinite(q).sum())
            if n < 0.3 * q.size:
                out.append(Result(lens, None, 0.0, 0.0, "", by))
                continue
            bad = np.nan_to_num(q) > LOSS
            # one cell by itself is chance: it needs a neighbour
            pad = np.pad(bad, 1)
            bad &= sum(np.roll(pad, s, (0, 1))[1:-1, 1:-1].astype(int) for s in ((0, 1), (0, -1), (1, 0), (-1, 0))) > 0
            share = bad.sum() / n
            v, u = np.nonzero(bad)
            where = ""
            if len(u):
                y, x = (v.mean() + 0.5) / CELLS[0], (u.mean() + 0.5) / CELLS[1]
                where = "all over" if share > 0.6 else " ".join(("top" if y < 0.38 else "bottom" if y > 0.62 else "middle", "left" if x < 0.38 else "right" if x > 0.62 else "centre"))
            out.append(Result(lens, bool(share > SHARE[by]), float(share), float(np.nanmean(q[bad])) if bad.any() else 0.0, where, by))
        return out


def tell(results, send=None, clear=None) -> list[str]:
    """Ask the user to clean what needs it, by ntfy (homebot/alerts.py); take the request back once the lens is clean. Returns the lenses that are dirty."""
    from homebot import alerts

    send, clear = send or alerts.send, clear or alerts.clear
    names = {"left": "left head camera", "right": "right head camera", "colour": "middle head camera"}
    dirty = {}
    for r in results:
        if r.dirty and r.share * r.loss > dirty.get(r.lens, (0, None))[0]:
            dirty[r.lens] = r.share * r.loss, r
    for lens in {r.lens for r in results if r.dirty is not None}:
        name = names.get(lens, lens)
        if lens in dirty:
            r = dirty[lens][1]
            send("needs you", f"Please clean my {name}: about {100 * r.share:.0f}% of its picture is blurred or blocked ({r.where}). "
                 "A dry microfibre cloth is enough for dust, a damp one for grease.", key="lens_" + lens)
        else:
            clear("lens_" + lens, f"My {name} is clean again, thank you.")
    return sorted(dirty)
