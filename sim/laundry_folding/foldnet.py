"""FoldNet's synthetic garments as `garments.Garment` objects, so the folding code takes them.

FoldNet (Chen, Xiao, Wang, RA-L 2026, https://pku-epic.github.io/FoldNet) released 1,000
meshes each of T-shirts, trousers, vests and hoodies with labelled key points
(huggingface.co/datasets/Bowie375/FoldNet, CC BY 4.0). They are downloaded one at a time to
a local cache and are not stored in this repository.

    import foldnet
    g = foldnet.load("tshirt_sp", 3)          # a Garment, like garments.load()
    foldnet.pick("top_short", 5)              # five ids whose shape suits that routine
    python sim/laundry_folding/foldnet.py     # a table of the first garments of each category

What had to be chosen here, because FoldNet has nothing for it:
  size         FoldNet's garments are adult size (a T-shirt about 60 cm wide). They are
               scaled by 0.45, as LeHome does with most of its own, which puts them in reach.
  key points   LeHome's six. A sleeve end is the cuff's underarm corner; a trouser leg's
               "crotch side" is the outer seam level with the crotch.
  pass limits  FoldNet has no LeHome-style rule. LeHome sets its limits by hand for each
               garment, so each limit here is LeHome's median share of the same distance on
               the garment lying flat (over its 10 "Seen" garments of the type).
Sleeve and leg length vary freely, so the routine (long or short) is picked from the shape.
Vests have no sleeve ends, so LeHome's rule and our routines don't cover them.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

import garments as G

HF_BASE = "https://huggingface.co/datasets/Bowie375/FoldNet/resolve/main/mesh"
CACHE = Path(os.environ.get("FOLDNET_CACHE", Path.home() / ".cache" / "foldnet_garments"))
CATEGORIES = ("tshirt_sp", "hooded_close", "trousers")
COUNT = 1000
SCALE = 0.45

# LeHome's limit / the same distance on the flat garment, median over its 10 Seen garments
LIMIT_SHARE = {
    "top_long": (0.36, 0.25, 0.36, 0.62, 0.73),
    "top_short": (0.31, 0.41, 0.30, 0.49, 0.50),
    "pant_long": (0.29, 0.73, 0.68, 0.25),
    "pant_short": (0.86, 0.62, 0.77, 0.76),
}
PAIRS = {  # which key points each limit is about, in the order of garments.check
    "top": ((0, 4), (2, 3), (1, 5), (0, 1), (4, 5)),
    "pant_long": ((0, 4), (0, 2), (1, 3), (1, 5)),
    "pant_short": ((0, 1), (4, 5), (0, 4), (1, 5)),
}


def _fetch(rel: str) -> Path:
    dst = CACHE / rel
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    headers = {"User-Agent": "home-robotics-sim"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    with urllib.request.urlopen(urllib.request.Request(f"{HF_BASE}/{rel}", headers=headers), timeout=60) as r:
        tmp.write_bytes(r.read())
    tmp.replace(dst)
    return dst


def _read(category: str, index: int):
    info = json.loads(_fetch(f"{category}/{index}/mesh_info.json").read_text())
    names = info["triangulation"]["keypoint_idx"]
    v, f = [], []
    for line in _fetch(f"{category}/{index}/mesh.obj").read_text().splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            f.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    # The file keeps the panels (front, back, sleeves, collar) apart, with the vertices along
    # each seam repeated. Join them, or the garment falls into pieces when it is picked up.
    _, first, inv = np.unique(np.round(np.array(v), 6), axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    return np.array(v)[first], inv[np.array(f)], {k: int(inv[i[0]]) for k, i in names.items()}


def _split(v, f):
    """Every triangle into four, for a mesh as fine as LeHome's."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    uniq, inv = np.unique(e, axis=0, return_inverse=True)
    ab, bc, ca = (inv.reshape(3, -1) + len(v))
    a, b, c = f.T
    tri = np.concatenate([np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]])
    return np.concatenate([v, v[uniq].mean(1)]), tri


def kind_of(category: str, v, k) -> str:
    """Which of our routines fits: by sleeve length (against the body's width) or leg length (in FoldNet's shapes the
    outer seam is 42 to 49 cm or 80 cm and up, nothing between, in the first ten)."""
    d = lambda a, b: np.linalg.norm(v[k[a], :2] - v[k[b], :2])  # noqa: E731
    if category == "trousers":
        return "pant_long" if d("l_corner", "l_leg_o") > 0.65 else "pant_short"  # m, before scaling
    if "l_sleeve_bottom" not in k:
        raise ValueError(f"{category} has no sleeves: neither LeHome's rule nor our routines cover it")
    return "top_long" if d("l_shoulder", "l_sleeve_top") > 0.6 * d("l_corner", "r_corner") else "top_short"


def load(category: str, index: int, scale: float = SCALE, fine: bool = False) -> G.Garment:
    """One garment. About 4,000 to 6,000 vertices 7 mm apart; `fine` splits every triangle in four
    (3.5 mm apart, close to LeHome's spacing)."""
    v, f, k = _read(category, index)
    kind = kind_of(category, v, k)
    if kind.startswith("top"):
        keys = [k[n] for n in ("l_shoulder", "r_shoulder", "l_sleeve_bottom", "r_sleeve_bottom", "l_corner", "r_corner")]
    else:
        y = v[k["crotch"], 1]
        band = np.flatnonzero(np.abs(v[:, 1] - y) < 0.02)
        keys = [k["l_corner"], k["r_corner"], band[v[band, 0].argmin()], band[v[band, 0].argmax()],
                k["l_leg_o"], k["r_leg_o"]]
    keys = [int(i) for i in keys]
    if fine:
        v, f = _split(v, f)
    v = v * scale
    pairs = PAIRS["top" if kind.startswith("top") else kind]
    limits = [s * G._d(v[keys[i]], v[keys[j]]) for s, (i, j) in zip(LIMIT_SHARE[kind], pairs)]
    return G.Garment(kind, f"foldnet_{category}_{index}", v, f, keys, limits, scale)


def pick(kind: str, n: int, start: int = 0) -> list[tuple[str, int]]:
    """The first `n` garments, from index `start` on, that suit the routine `kind`."""
    cats = ("trousers",) if kind.startswith("pant") else ("tshirt_sp", "hooded_close")
    out = []
    for i in range(start, COUNT):
        for c in cats:
            v, _, k = _read(c, i)
            if kind_of(c, v, k) == kind:
                out.append((c, i))
                if len(out) == n:
                    return out
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=5)
    for c in CATEGORIES:
        for i in range(ap.parse_args().n):
            g = load(c, i)
            size = np.ptp(g.vertices, axis=0)[:2] * 100
            print(f"{g.name:26s} {g.kind:10s} {len(g.vertices):5d} vertices  {size[0]:.0f} x {size[1]:.0f} cm  "
                  f"limits {np.round(g.thresholds_cm, 1).tolist()}")


if __name__ == "__main__":
    main()
