"""Choosing between possible grasps, and learning to choose better from saved attempts.

A strategy is a small JSON file. "random" picks any candidate: the first sessions should use
it, because a chooser can only learn from grasps that were varied. "learned" is a set of
small logistic models, each fitted to a different resample of the saved attempts. To pick, it
asks one model at random for its favourite, so it mostly uses what works and still tries what
the models disagree about.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "strategies"


def _design(X, mean, sd):
    Z = np.clip((X - mean) / sd, -4, 4)
    return np.c_[np.ones(len(Z)), Z, Z ** 2 - 1]


def _logistic(A, y, l2, iters=30):
    w = np.zeros(A.shape[1])
    pen = np.r_[1e-3, np.full(A.shape[1] - 1, l2)]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
        g = A.T @ (p - y) + pen * w
        H = (A * (p * (1 - p) + 1e-6)[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


class Strategy:
    def __init__(self, name="random", kind="random", **data):
        self.name, self.kind, self.data = name, kind, data

    # ------------------------------------------------------------ files
    @classmethod
    def load(cls, name_or_path):
        p = Path(name_or_path)
        if p.suffix != ".json":
            if str(name_or_path) == "random":
                return cls()
            p = HERE / f"{name_or_path}.json"
        raw = json.loads(p.read_text())
        return cls(raw.pop("name"), raw.pop("kind"), **raw)

    def save(self, folder=HERE) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / f"{self.name}.json"
        if p.exists():
            raise FileExistsError(f"{p} exists; strategies are never overwritten, choose a new name")
        p.write_text(json.dumps(dict(name=self.name, kind=self.kind, **self.data), indent=1))
        return p

    # ------------------------------------------------------------ using it
    def chances(self, features: list[dict], model=None) -> np.ndarray:
        """Predicted chance that each grasp works (nan for the random strategy)."""
        if self.kind == "random":
            return np.full(len(features), np.nan)
        X = np.array([[f.get(k, 0.0) for k in self.data["features"]] for f in features], float).reshape(len(features), -1)
        A = _design(X, np.array(self.data["mean"]), np.array(self.data["sd"]))
        W = np.array(self.data["models"])
        W = W if model is None else W[model:model + 1]
        return (1 / (1 + np.exp(-np.clip(A @ W.T, -30, 30)))).mean(1)

    def order(self, features: list[dict], rng) -> list[int]:
        """Candidates, most wanted first."""
        if self.kind == "random":
            return list(rng.permutation(len(features)))
        p = self.chances(features, int(rng.integers(len(self.data["models"]))))
        return list(np.argsort(-p, kind="stable"))


def fit(name, rows: list[tuple[dict, bool]], parent="random", l2=1.0, resamples=20, seed=0, note="") -> Strategy:
    """rows: (features of the grasp that was tried, whether it worked)."""
    if len(rows) < 10 or len({ok for _, ok in rows}) < 2:
        raise ValueError(f"{len(rows)} attempts with {len({ok for _, ok in rows})} kind(s) of outcome: too few to learn from")
    keys = sorted(set.intersection(*(set(f) for f, _ in rows)))
    X = np.array([[f[k] for k in keys] for f, _ in rows], float)
    keep = X.std(0) > 1e-6
    keys, X = [k for k, u in zip(keys, keep) if u], X[:, keep]
    y = np.array([ok for _, ok in rows], float)
    mean, sd = X.mean(0), X.std(0)
    A = _design(X, mean, sd)
    rng = np.random.default_rng(seed)
    W = [_logistic(A[i], y[i], l2) for i in (rng.integers(len(y), size=len(y)) for _ in range(resamples))]
    return Strategy(name, "learned", features=keys, mean=mean.tolist(), sd=sd.tolist(), models=np.round(W, 5).tolist(),
                    parent=parent, attempts=len(rows), worked=int(y.sum()), made=time.strftime("%Y-%m-%d %H:%M"), note=note)


def judge(strategy: Strategy, rows) -> dict:
    """How well predictions match attempts it was not fitted on. auc: the chance that a grasp
    that worked was rated above one that didn't (0.5 = no better than guessing)."""
    p, y = strategy.chances([f for f, _ in rows]), np.array([ok for _, ok in rows], bool)
    if y.all() or not y.any() or np.isnan(p).any():
        return dict(n=len(y), auc=None)
    a, b = p[y][:, None], p[~y][None]
    return dict(n=len(y), auc=round(float(((a > b) + 0.5 * (a == b)).mean()), 3), brier=round(float(((p - y) ** 2).mean()), 3),
                brier_of_guessing_the_average=round(float(y.mean() * (1 - y.mean())), 3))
