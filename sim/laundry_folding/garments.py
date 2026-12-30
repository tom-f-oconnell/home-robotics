"""LeHome challenge garments for the Newton folding route, and LeHome-style pass/fail checks.

The garment meshes and their key points come from LeHome's asset release
(huggingface.co/datasets/lehome/asset_challenge, Apache-2.0 on its dataset card). They are
downloaded on first use into a local cache and are not stored in this repository. The
pass/fail rules below are our own code, written to match the distance rules in LeHome's
`source/lehome/lehome/utils/success_checker_chanllege.py` (Apache-2.0), so that results
from the two routes can be compared garment for garment.

Each garment has six key points (mesh vertex indices, LeHome's `check_point`) and a list
of distance thresholds (LeHome's `success_distance`, in centimetres before scaling; LeHome
multiplies them by the garment's scale, and so do we). Where the points are, in the
garment's own frame (collar or waistband toward +y):

  tops:          p0, p1 shoulders (left, right)   p2, p3 sleeve ends   p4, p5 hem corners
  long trousers: p0, p1 waistband corners          p2, p3 crotch sides  p4, p5 leg ends
  short trousers: same layout as long trousers

Folded means (distances in cm, thresholds t[i] already scaled):

  tops:           |p0p4| <= t0, |p2p3| <= t1, |p1p5| <= t2, |p0p1| >= t3, |p4p5| >= t4
                  (sleeves folded in to meet, then the body folded in half hem to collar)
  long trousers:  |p0p4| <= t0, |p0p2| >= t1, |p1p3| >= t2, |p1p5| <= t3
                  (folded in half, leg ends onto the waistband)
  short trousers: |p0p1| <= t0, |p4p5| <= t1, |p0p4| >= t2, |p1p5| >= t3
                  (folded in half sideways, left onto right)
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HF_BASE = "https://huggingface.co/datasets/lehome/asset_challenge/resolve/main/objects/Challenge_Garment/Release"
CACHE = Path(os.environ.get("LEHOME_GARMENT_CACHE", Path.home() / ".cache" / "lehome_garments"))

# one default garment per type (LeHome's "Seen_0"-style picks); any listed in LeHome's
# <Type>/<Type>.txt works too
GARMENTS = {
    "top_long": "Top_Long/Top_Long_Seen_0/TCLC_002_obj_exp",
    "top_short": "Top_Short/Top_Short_Seen_8/TNSC_Tshirt3_obj_exp",
    "pant_long": "Pant_Long/Pant_Long_Seen_0/PL_019_obj_exp",
    "pant_short": "Pant_Short/Pant_Short_Seen_0/PS_049_obj_exp",
}
# Every distinct mesh in LeHome's release, by its folder name. (Seen_5 and Seen_7 of a kind
# are often the same mesh in another colour; those are left out. "Unseen" is LeHome's name
# for the garments it keeps back from training.) The first of each kind is GARMENTS'.
_NAMES = {
    "top_long": "Seen_0/TCLC_002 Seen_1/TCLC_015 Seen_2/TCLC_028 Seen_3/TCLO_001 Seen_4/TCLO_073 Seen_5/TCLO_027 "
                "Seen_6/TNLC_010 Seen_7/TNLC_033 Seen_8/TNLO_008 Seen_9/TNLO_034_ Unseen_0/TCLC_018",
    "top_short": "Seen_8/TNSC_Tshirt3 Seen_0/TCSC_067 Seen_3/TCSC_Top004_1 Seen_5/TCSO_Baggy_Shirt Unseen_0/TNSC_Top231",
    "pant_long": "Seen_0/PL_019 Seen_1/PL_022 Seen_2/PL_030 Seen_3/PL_046 Seen_4/PL_053 Seen_5/PL_079 "
                 "Seen_6/PL_Pants095 Seen_7/PL_Pants100 Seen_8/PL_Pants106 Seen_9/PL_Pants107 Unseen_0/PL_Pants109 "
                 "Unseen_1/PL_Pants121",
    "pant_short": "Seen_0/PS_049 Seen_3/PS_050 Seen_6/PS_M1_089 Seen_8/PS_Short047 Unseen_0/PS_Short130",
}
ASSETS = {}  # kind -> {"Seen_0": "Top_Long/Top_Long_Seen_0/TCLC_002_obj_exp", ...}
for _kind, _names in _NAMES.items():
    _dir = "_".join(w.capitalize() for w in _kind.split("_"))
    ASSETS[_kind] = {n.split("/")[0]: f"{_dir}/{_dir}_{n.split('/')[0]}/{n.split('/')[1]}_obj_exp" for n in _names.split()}


KEY_NAMES = {
    "top_long": ["left shoulder", "right shoulder", "left sleeve end", "right sleeve end", "left hem corner", "right hem corner"],
    "top_short": ["left shoulder", "right shoulder", "left sleeve end", "right sleeve end", "left hem corner", "right hem corner"],
    "pant_long": ["left waistband corner", "right waistband corner", "left crotch side", "right crotch side", "left leg end", "right leg end"],
    "pant_short": ["left waistband corner", "right waistband corner", "left crotch side", "right crotch side", "left leg end", "right leg end"],
}


# LeHome's garments are about 40% of the size of a grown person's. `load(size="adult")` enlarges each one, in proportion, until the mean
# distance from waistband corner or shoulder to leg end or hem corner on its side is this (m). Typical sizes for a tall adult, a
# guess until somebody measures real clothes: a T-shirt 72 cm from shoulder to hem, trousers with a 1.05 m side seam, shorts of 50 cm.
SIZES = ("doll", "adult")
ADULT_LENGTH = {"top_long": 0.72, "top_short": 0.72, "pant_long": 1.05, "pant_short": 0.50}


def _fetch(rel: str) -> Path:
    dst = CACHE / rel
    if dst.exists() and (dst.suffix == ".json" or dst.stat().st_size > 1000):
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    headers = {"User-Agent": "home-robotics-sim"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    with urllib.request.urlopen(urllib.request.Request(f"{HF_BASE}/{rel}", headers=headers)) as r:
        tmp.write_bytes(r.read())
    if dst.suffix == ".usd" and tmp.stat().st_size < 1000:
        msg = tmp.read_text(errors="replace")[:200]
        tmp.unlink()
        raise RuntimeError(f"download of {rel} failed: {msg} (Hugging Face may rate-limit; set HF_TOKEN)")
    tmp.replace(dst)
    return dst


@dataclass
class Garment:
    kind: str  # top_long, top_short, pant_long, pant_short
    name: str
    vertices: np.ndarray  # (n, 3) metres, garment frame, already scaled
    triangles: np.ndarray  # (m, 3) int
    check_points: list[int]  # vertex indices of p0..p5 into `vertices`
    thresholds_cm: list[float]  # scaled like LeHome's
    scale: float


def sew(pts, tris):
    """Join points that lie in the same place. 17 of the 33 garments come as several pieces (a
    waistband, pockets, a back panel) that meet in doubled points along their seams; left like that,
    a piece could be pulled off the garment (found on hal, 2026-12-30: 21 of 373 runs)."""
    _, first, same = np.unique(np.round(pts / 1e-5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)  # keep the points in the order they had
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return pts[first[order]], rank[same.reshape(-1)][tris]


def split(pts, tris):
    """Cut every triangle into four at the middles of its edges, so that an enlarged garment keeps a fine mesh.
    The points it had come first, unmoved."""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    edges, where = np.unique(e, axis=0, return_inverse=True)
    ab, bc, ca = (len(pts) + where.reshape(-1).reshape(3, -1))
    a, b, c = tris.T
    new = np.concatenate([np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]])
    return np.concatenate([pts, pts[edges].mean(1)]), new


def load(kind: str, target_vertices: int | None = None, rel: str | None = None, size: str = "doll") -> Garment:
    """Load a LeHome garment, optionally simplified to about `target_vertices` vertices
    (the key points are then moved to the nearest remaining vertex). size: see ADULT_LENGTH."""
    from pxr import Usd, UsdGeom

    rel = rel or GARMENTS[kind]
    cfg = json.loads(_fetch(rel + ".json").read_text())
    stage = Usd.Stage.Open(str(_fetch(rel + ".usd")))
    mesh = next(UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    if not np.all(counts == 3):
        raise ValueError("expected a triangle mesh")
    tris = idx.reshape(-1, 3)
    scale = float(cfg["scale"][0])
    if size == "adult":  # before anything else, so that the thresholds grow with the garment
        k = pts[cfg["check_point"]] * scale
        scale *= ADULT_LENGTH[kind] / (0.5 * (np.linalg.norm(k[0] - k[4]) + np.linalg.norm(k[1] - k[5])))
    elif size != "doll":
        raise ValueError(f"size {size!r}, not one of {SIZES}")
    pts = pts * scale
    keys = pts[cfg["check_point"]]
    pts, tris = sew(pts, tris)
    if size == "adult" and (target_vertices or 40000) > len(pts):
        pts, tris = split(pts, tris)
    if target_vertices and target_vertices < len(pts):
        import fast_simplification

        p2, t2 = fast_simplification.simplify(pts.astype(np.float32), tris.astype(np.int32),
                                              target_reduction=1.0 - target_vertices / len(pts))
        pts, tris = np.asarray(p2, np.float64), np.asarray(t2, np.int64)
        used = np.unique(tris)
        remap = -np.ones(len(pts), int)
        remap[used] = np.arange(len(used))
        pts, tris = pts[used], remap[tris]
    check = [int(np.argmin(np.linalg.norm(pts - k, axis=1))) for k in keys]
    thresholds = [float(t) * scale for t in cfg["success_distance"]]
    return Garment(kind, Path(rel).name, pts, tris, check, thresholds, scale)


def _d(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) * 100.0)  # m -> cm


def check(kind: str, p: np.ndarray, t: list[float]) -> tuple[bool, dict]:
    """Pass/fail for key point positions p (6x3, metres) with scaled thresholds t (cm)."""
    if kind.startswith("top"):
        rules = [("p0-p4", 0, 4, "<=", t[0]), ("p2-p3", 2, 3, "<=", t[1]), ("p1-p5", 1, 5, "<=", t[2]),
                 ("p0-p1", 0, 1, ">=", t[3]), ("p4-p5", 4, 5, ">=", t[4])]
    elif kind == "pant_long":
        rules = [("p0-p4", 0, 4, "<=", t[0]), ("p0-p2", 0, 2, ">=", t[1]), ("p1-p3", 1, 3, ">=", t[2]),
                 ("p1-p5", 1, 5, "<=", t[3])]
    elif kind == "pant_short":
        rules = [("p0-p1", 0, 1, "<=", t[0]), ("p4-p5", 4, 5, "<=", t[1]), ("p0-p4", 0, 4, ">=", t[2]),
                 ("p1-p5", 1, 5, ">=", t[3])]
    else:
        raise ValueError(kind)
    details = {}
    ok = True
    for name, i, j, op, thr in rules:
        v = _d(p[i], p[j])
        passed = v <= thr if op == "<=" else v >= thr
        details[name] = {"cm": round(v, 1), "rule": f"{op} {thr:.1f}", "passed": bool(passed)}
        ok &= passed
    return bool(ok), details
