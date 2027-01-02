"""Fit the rule in floor_kind.npz: which pieces of floor are carpet.

    python robot/vision/train_floor_kind.py FOLDER       # downloads the pictures into FOLDER first (about 3 GB of traffic)

The materials are the CC0 ones in floor_kind_materials.json, from MatSynth (huggingface.co/datasets/gvecchio/MatSynth). "cloth" counts as
carpet. The photos in sim/rooms/materials are left out, so that the simulated rooms test the rule on materials it hasn't seen.
Each material gives 12 pieces of 35 cm, at a random scale, angle, sharpness and light; a quarter show an edge between carpet and hard floor.
"""

import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
HERE, DATA = Path(__file__).parent, "datasets/gvecchio/MatSynth/data"
SOFT, TURNS = ("carpet", "cloth"), 12


def fetch(folder: Path) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    kind = {n: k for k, v in json.loads((HERE / "floor_kind_materials.json").read_text()).items() for n in v}

    def one(path):
        with HfFileSystem().open(path, block_size=2**24) as h:
            f = pq.ParquetFile(h, pre_buffer=False)
            for g in range(f.metadata.num_row_groups):
                names = f.read_row_group(g, columns=["name"])["name"].to_pylist()
                want = {i: n for i, n in enumerate(names) if n in kind and not (folder / f"{kind[n]}__{n}.jpg").exists()}
                if not want:
                    continue
                for i, b in enumerate(f.iter_batches(batch_size=1, columns=["basecolor"], row_groups=[g])):
                    if i in want:
                        im = Image.open(io.BytesIO(b.column(0)[0].as_py()["bytes"])).convert("RGB")
                        im.resize((1024, 1024), Image.LANCZOS).save(folder / f"{kind[want[i]]}__{want[i]}.jpg", quality=90)

    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as e:
        list(e.map(one, sorted(HfFileSystem().glob(f"{DATA}/*.parquet"))))


def piece(path, rng):
    """35 cm of a material as the robot's camera might show it, seen from above, 224 x 224."""
    import cv2

    a = cv2.imread(str(path))[..., ::-1]
    w = 1024 * 0.35 / rng.uniform(0.9, 2.2)
    t = rng.uniform(0, 2 * np.pi) if rng.random() < 0.5 else rng.choice([0, np.pi / 2]) + rng.normal(0, 0.1)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    q = (np.array([(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]) * w @ R.T + rng.uniform(0, 1024, 2)).astype(np.float32)
    H = cv2.getPerspectiveTransform(q, np.array([(0, 0), (448, 0), (448, 448), (0, 448)], np.float32))
    b = cv2.warpPerspective(a, H, (448, 448), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_WRAP)
    few = int(350 / rng.uniform(1.5, 4.5)), int(350 / rng.uniform(1.5, 3.5))  # as many pixels as the camera has there
    b = cv2.resize(cv2.resize(b, few, interpolation=cv2.INTER_AREA).astype(np.float32), (224, 224), interpolation=cv2.INTER_LINEAR)
    return b * rng.uniform(0.45, 1.35) * rng.normal(1, 0.05, 3) * (1 + rng.uniform(-0.2, 0.2) * np.linspace(-1, 1, 224)[:, None, None])


def pieces(files, rng):
    """(pictures, share of each that is carpet)"""
    soft = [f.name.startswith(SOFT) for f in files]
    yy, xx = np.mgrid[-1:1:224j, -1:1:224j]
    side = lambda lim: (lambda t: xx * np.cos(t) + yy * np.sin(t) > rng.uniform(-lim, lim))(rng.uniform(0, 2 * np.pi))  # noqa: E731
    X, S = [], []
    for i, f in enumerate(files):
        for k in range(TURNS):
            b, share = piece(f, rng), float(soft[i])
            if k % 4 == 3:  # an edge between it and something of the other sort
                other, m = piece(files[rng.choice([j for j in range(len(files)) if soft[j] != soft[i]])], rng), side(0.9)
                b, share = np.where(m[..., None], b, other), m.mean() if soft[i] else 1 - m.mean()
            elif k % 4 == 2 and rng.random() < 0.5:  # the edge of a shadow
                b = b * np.where(side(0.8)[..., None], 1, rng.uniform(0.5, 0.8))
            X.append(np.clip(b + rng.normal(0, rng.uniform(1, 6), b.shape), 0, 255).astype(np.uint8))
            S.append(share)
    return np.stack(X), np.array(S)


def fit(X, soft, C=1e-2):
    """Logistic regression, both sorts weighing the same. Returns (w, c): log odds = X @ w + c."""
    from scipy.optimize import minimize

    mu, sd = X.mean(0), X.std(0).mean()
    A, y = np.c_[(X - mu) / sd, np.ones(len(X))], soft.astype(float)
    k = np.where(soft, 0.5 / y.mean(), 0.5 / (1 - y.mean()))

    def f(b):
        z = A @ b
        g = A.T @ (k * (1 / (1 + np.exp(-z)) - y)) / len(y) + 2 * C * np.r_[b[:-1], 0]
        return (k * np.logaddexp(0, -(2 * y - 1) * z)).mean() + C * b[:-1] @ b[:-1], g

    b = minimize(f, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=300)).x
    return b[:-1] / sd, b[-1] - mu @ b[:-1] / sd


if __name__ == "__main__":
    from vision.floor_kind import embed

    folder = Path(sys.argv[1])
    fetch(folder)
    wanted = {n for v in json.loads((HERE / "floor_kind_materials.json").read_text()).values() for n in v}
    files = sorted(f for f in folder.glob("*.jpg") if f.stem.split("__", 1)[1] in wanted)
    X, share = pieces(files, np.random.default_rng(100))
    X = embed(X)
    use = (share == 0) | (share >= 0.25)
    w, c = fit(X[use], share[use] >= 0.25)
    z = X @ w + c
    print(f"{len(files)} materials; on what it was fitted to: {(z[share == 1] < -0.5).mean():.1%} of carpet missed, {(z[share == 0] > -0.5).mean():.1%} of hard floor refused")
    np.savez(folder / "floor_kind.npz", w=w.astype(np.float32), c=np.float32(c))
    print("written to", folder / "floor_kind.npz", "- copy it to", HERE, "to use it")
