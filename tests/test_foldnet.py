"""FoldNet garment loader and the no-cloth folding check, on a made-up mesh (no download)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("newton")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim" / "laundry_folding"))
import foldnet  # noqa: E402
import paper_fold  # noqa: E402


def sheet(nx=20, ny=20, w=0.6, h=0.9):
    x, y = np.meshgrid(np.linspace(-w / 2, w / 2, nx), np.linspace(-h / 2, h / 2, ny), indexing="ij")
    v = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    a = (np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)).ravel()
    return v, np.r_[np.c_[a, a + ny, a + ny + 1], np.c_[a, a + ny + 1, a + 1]]


def test_panels_are_joined_at_their_seams(tmp_path, monkeypatch):
    v, f = sheet(4, 4)
    d = tmp_path / "trousers" / "0"
    d.mkdir(parents=True)
    lines = [f"v {a} {b} {c}" for a, b, c in np.r_[v, v + [0.6, 0, 0]]]  # two panels sharing an edge
    lines += [f"f {a + 1}/1 {b + 1}/1 {c + 1}/1" for a, b, c in np.r_[f, f + len(v)]]
    (d / "mesh.obj").write_text("\n".join(lines))
    (d / "mesh_info.json").write_text(json.dumps({"triangulation": {"keypoint_idx": {"seam": [12, 16]}}}))
    monkeypatch.setattr(foldnet, "CACHE", tmp_path)
    v2, f2, k = foldnet._read("trousers", 0)
    assert len(v2) == 2 * len(v) - 4 and len(f2) == 2 * len(f)
    assert np.allclose(v2[k["seam"]], v[12])


def test_split_keeps_the_area_and_the_key_points():
    v, f = sheet(5, 5)
    v2, f2 = foldnet._split(v, f)
    area = lambda v, f: np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()  # noqa: E731
    assert len(f2) == 4 * len(f) and np.isclose(area(v2, f2), area(v, f)) and np.allclose(v2[: len(v)], v)


def test_a_fold_across_one_leg_leaves_the_other_alone():
    v, f = sheet()
    f = f[~((np.abs(v[f][:, :, 0]).min(1) < 0.05) & (v[f][:, :, 1].min(1) < 0.0))]  # cut a crotch: two legs
    e = np.r_[f[:, :2], f[:, 1:], f[:, [0, 2]]]
    start = int(np.argmin(np.linalg.norm(v[:, :2] - [-0.3, -0.45], axis=1)))
    m = paper_fold.flap(v, e, v[:, 1] < -0.2, [start])
    assert m.any() and v[m, 0].max() < 0
