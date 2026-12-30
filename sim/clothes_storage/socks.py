"""Find socks lying apart on a plain surface in one picture, and pair the matching ones.

    python sim/clothes_storage/socks.py photo.jpg --out pairs.jpg    # any photo from above
    python sim/clothes_storage/socks_eval.py                          # scores on simulated socks

Uses only the picture: no simulator labels and no trained network. Steps:

1. `find_socks`: fit the surface's colour (light may vary smoothly across it), mark what
   differs from it, one blob per sock.
2. `compare`: turn (and if needed mirror) one sock onto the other by its outline, then
   measure how the outlines, colours and patterns differ.
3. `pair_up`: a logistic score says how likely two socks are the same design. Pairs are
   chosen together (maximum-weight matching). A pair is only confirmed when its score is
   high and neither sock fits a clearly different third sock about as well; otherwise it
   is reported as unsure, for a person to decide.

The weights in WEIGHTS were fitted by socks_eval.py --fit on simulated socks, so on real
photos the scores rank candidates, but the probabilities aren't calibrated.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

P = 128  # pixels of the square patch each sock is put in
FEATURES = ("outline", "size", "colour", "histogram", "pattern")
# bias, then one weight per feature
WEIGHTS = np.array([9.51, -107, 0, -0.199, 0, -0.293])
SURE, MARGIN = 0.90, 0.20


@dataclass
class Sock:
    box: tuple  # x0, y0, x1, y1 in the picture
    mask: np.ndarray  # full-size bool
    patch: np.ndarray = None  # (P, P, 3) CIE Lab, light evened out
    patch_mask: np.ndarray = None
    area: float = 0.0  # pixels of the picture
    turned: np.ndarray = None  # small masks at every trial angle, both sides up


@dataclass
class Result:
    pairs: list = field(default_factory=list)  # (i, j, score)
    unsure: list = field(default_factory=list)  # (i, j, score, reason)
    single: list = field(default_factory=list)  # i


# ------------------------------------------------------------------------------- finding
def _surface(img, iters=6):
    """The bare surface's colour at every pixel: a smooth (4th degree) fit to the pixels that
    look like the picture's border."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (160, max(2, round(160 * h / w))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    def basis(hh, ww):
        y, x = np.mgrid[-1:1:hh * 1j, -1:1:ww * 1j]
        return np.stack([x ** i * y ** j for i in range(5) for j in range(5 - i)], -1)

    B, px = basis(sh, sw).reshape(-1, 15), small.reshape(-1, 3)
    rim = np.zeros((sh, sw), bool)
    rim[:4], rim[-4:], rim[:, :4], rim[:, -4:] = True, True, True, True
    med = np.median(small[rim], 0)
    keep = np.abs(px - med).max(1) < 0.2
    for _ in range(iters):
        c = np.linalg.lstsq(B[keep], px[keep], rcond=None)[0]
        keep = np.abs(B @ c - px).max(1) < 0.05
    return np.clip(basis(h, w) @ c, 0.02, 1.5)


def find_socks(img, min_share=0.003):
    """Socks in an RGB picture (uint8), largest first."""
    im = img.astype(np.float32) / 255
    bg = _surface(im)
    even = im / bg  # light evened out: the bare surface is 1, 1, 1
    differs = np.abs(cv2.GaussianBlur(even.astype(np.float32), (0, 0), 1.5) - 1).max(-1) > 0.13
    k = max(3, round(min(img.shape[:2]) * 0.006)) | 1
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(differs.astype(np.uint8), cv2.MORPH_CLOSE, el)
    m = ndimage.binary_fill_holes(cv2.morphologyEx(m, cv2.MORPH_OPEN, el))
    lab, n = ndimage.label(m)
    lab_img = cv2.cvtColor(np.clip(even * 0.75, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        mask = lab == i
        if mask.sum() < min_share * m.size:
            continue
        if mask[[0, -1]].any() or mask[:, [0, -1]].any():  # cut off by the picture's edge
            continue
        out.append(Sock((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop), mask, area=float(mask.sum())))
    if not out:
        return out
    out.sort(key=lambda s: -s.area)
    reach = max(np.hypot(s.box[2] - s.box[0], s.box[3] - s.box[1]) for s in out) + 4
    scale = P / reach  # one scale for all, so size still counts
    for s in out:
        mm = s.mask.astype(np.float32)
        cy, cx = ndimage.center_of_mass(mm)
        A = np.array([[scale, 0, P / 2 - scale * cx], [0, scale, P / 2 - scale * cy]])
        s.patch_mask = cv2.warpAffine(mm, A, (P, P), flags=cv2.INTER_AREA) > 0.5
        idx = ndimage.distance_transform_edt(~s.mask, return_distances=False, return_indices=True)
        s.patch = cv2.warpAffine(lab_img[idx[0], idx[1]], A, (P, P), flags=cv2.INTER_AREA)
    return out


# ----------------------------------------------------------------------------- comparing
ANGLES = np.arange(0, 360, 5)


def _turn(img, ang, flip, shift=(0, 0), linear=True):
    A = cv2.getRotationMatrix2D((P / 2, P / 2), float(ang), 1.0)
    A[:, 2] += shift
    if flip:
        img = img[:, ::-1].copy()
    return cv2.warpAffine(img, A, (P, P), flags=cv2.INTER_LINEAR if linear else cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_REPLICATE if img.ndim == 3 else cv2.BORDER_CONSTANT)


def _turned(s):
    if s.turned is None:
        mm = s.patch_mask.astype(np.float32)
        s.turned = np.stack([cv2.resize(_turn(mm, a, f), (32, 32), interpolation=cv2.INTER_AREA).ravel()
                             for f in (0, 1) for a in ANGLES])
    return s.turned


def _iou(a, b):
    return np.logical_and(a, b).sum() / max(np.logical_or(a, b).sum(), 1)


def align(a: Sock, b: Sock):
    """(angle, flip, shift) laying b over a, and the overlap (IoU) reached."""
    ta, tb = _turned(a)[0], _turned(b)
    inter = tb @ ta
    iou = inter / (ta.sum() + tb.sum(1) - inter)
    best = (-1.0,)
    bm = b.patch_mask.astype(np.float32)
    # the best few angles for each side up: a sock's outline alone can fit two ways
    for f in (0, 1):
        part = iou[f * len(ANGLES): (f + 1) * len(ANGLES)]
        a0 = ANGLES[int(np.argmax(part))]
        cur = (_iou(a.patch_mask, _turn(bm, a0, f) > 0.5), a0, f, (0.0, 0.0))
        for da, ds in ((2, 2), (1, 1)):
            for _ in range(4):
                was = cur
                for d_ang, sx, sy in ((da, 0, 0), (-da, 0, 0), (0, ds, 0), (0, -ds, 0), (0, 0, ds), (0, 0, -ds)):
                    t = (was[1] + d_ang, f, (was[3][0] + sx, was[3][1] + sy))
                    v = _iou(a.patch_mask, _turn(bm, *t) > 0.5)
                    if v > cur[0]:
                        cur = (v, *t)
                if cur is was:
                    break
        best = max(best, cur, key=lambda c: c[0])
    return best[1:], best[0]


def _hist(s):
    v = s.patch[s.patch_mask]
    h = [np.histogram(v[:, 0], 16, (0, 100))[0], np.histogram(v[:, 1], 16, (-60, 60))[0], np.histogram(v[:, 2], 16, (-60, 60))[0]]
    return [np.cumsum(x) / len(v) for x in h]


def compare(a: Sock, b: Sock):
    """How two socks differ (FEATURES, 0 = identical), as numbers for the logistic score."""
    (ang, f, sh), iou = align(a, b)
    bp = _turn(b.patch, ang, f, sh)
    both = ndimage.binary_erosion(a.patch_mask & (_turn(b.patch_mask.astype(np.float32), ang, f, sh) > 0.5), iterations=3)
    if both.sum() < 50:
        return np.array([1 - iou, 1.0, 50, 1.0, 50])
    # the two lie in different light and have faded differently: compare the medians for
    # colour, and the rest of the picture after taking the medians out
    A, B = cv2.GaussianBlur(a.patch, (0, 0), 1.0), cv2.GaussianBlur(bp, (0, 0), 1.0)
    colour = np.linalg.norm(np.median(A[both], 0) - np.median(B[both], 0))
    A, B = A - np.median(A[both], 0), B - np.median(B[both], 0)
    # let the pattern slide a little: knit stretches
    best = np.full(both.shape, np.inf)
    for dx in range(-4, 5, 2):
        for dy in range(-4, 5, 2):
            e = np.linalg.norm(A - np.roll(B, (dy, dx), (0, 1)), axis=-1)
            best = np.minimum(best, cv2.GaussianBlur(e, (0, 0), 3))
    hist = sum(np.abs(x - y).sum() for x, y in zip(_hist(a), _hist(b))) / 16
    return np.array([1 - iou, abs(np.log(a.area / b.area)), colour, hist, float(best[both].mean())])


def score(f, w=None):
    w = WEIGHTS if w is None else w
    return 1 / (1 + np.exp(-np.clip(w[0] + np.asarray(f) @ w[1:], -40, 40)))


# ------------------------------------------------------------------------------- pairing
def pair_up(S, sure=SURE, margin=MARGIN, possible=0.3) -> Result:
    """S: symmetric matrix of scores."""
    import networkx as nx

    n = len(S)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if S[i, j] > possible:
                G.add_edge(i, j, weight=float(S[i, j]))
    r, used = Result(), set()
    for i, j in sorted(tuple(sorted(e)) for e in nx.max_weight_matching(G)):
        used |= {i, j}
        why = ""
        if S[i, j] < sure:
            why = "not alike enough"
        for a, b in ((i, j), (j, i)):
            for k in range(n):
                # a third sock that a fits about as well, though it doesn't look like b
                if k not in (i, j) and S[a, k] > S[a, b] - margin and S[a, k] > possible and S[b, k] < sure:
                    why = why or f"sock {k + 1} fits sock {a + 1} about as well"
        (r.unsure.append((i, j, float(S[i, j]), why)) if why else r.pairs.append((i, j, float(S[i, j]))))
    r.single = [i for i in range(n) if i not in used]
    return r


def match(img, **kw):
    socks = find_socks(img)
    n = len(socks)
    S = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            S[i, j] = S[j, i] = score(compare(socks[i], socks[j]))
    return socks, S, pair_up(S, **kw)


def draw(img, socks, res):
    out = img.copy()
    palette = [(230, 60, 60), (40, 150, 60), (50, 90, 230), (230, 150, 20), (160, 60, 200), (20, 170, 180), (240, 100, 180), (120, 90, 40)]
    t = max(2, round(img.shape[1] / 400))

    def mark(i, col, text):
        cs, _ = cv2.findContours(socks[i].mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, col, t * 2)
        x0, y0, x1, y1 = socks[i].box
        org = (int((x0 + x1) / 2 - 12 * t * len(text) / 2), int((y0 + y1) / 2))
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (0, 0, 0), t * 3, cv2.LINE_AA)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (255, 255, 255), t, cv2.LINE_AA)

    for k, p in enumerate(res.pairs):
        for i in p[:2]:
            mark(i, palette[k % len(palette)], f"pair {k + 1}")
    for k, p in enumerate(res.unsure):
        for i in p[:2]:
            mark(i, (255, 255, 0), f"unsure {'ABCDEFGH'[k % 8]}")
    for i in res.single:
        mark(i, (128, 128, 128), "single")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("--out", default="sock_pairs.jpg")
    a = ap.parse_args()
    bgr = cv2.imread(a.photo)
    if bgr is None:
        raise SystemExit(f"can't read {a.photo}")
    s = 1280 / max(bgr.shape[:2])
    img = cv2.cvtColor(cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr, cv2.COLOR_BGR2RGB)
    socks, _, res = match(img)
    print(f"{len(socks)} socks: {len(res.pairs)} pairs, {len(res.unsure)} unsure, {len(res.single)} without a match")
    for i, j, p in res.pairs:
        print(f"  pair   {i + 1} + {j + 1}  score {p:.2f}")
    for i, j, p, why in res.unsure:
        print(f"  unsure {i + 1} + {j + 1}  score {p:.2f}: {why}")
    cv2.imwrite(a.out, cv2.cvtColor(draw(img, socks, res), cv2.COLOR_RGB2BGR))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
