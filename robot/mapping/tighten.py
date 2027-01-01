"""The map straightened once the drive is over: pictures taken of the same things at different times pull its parts together.

    poses, n = tighten(shots, poses)        # {id: (x, y, yaw)}, and how many such pairs it used, 0 if the map was fine as it was

While it drives, the robot corrects itself whenever RTAB-Map knows a place again. In a big home that leaves small turning errors that add up
between two visits, and bends the map. Here every picture is compared with those that should show the same corner but were taken much earlier or
later. What stands on the floor is matched (places.py) and its depth gives how one picture lies to the other. All poses are then moved
together so that neighbours in time and these pairs agree, and pairs that the rest contradicts lose their say.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from places import LEAST, _features
from slam import compose, inverse, wrap

APART = 12  # pictures between two visits
BENT = 0.035  # m by which a tenth of the pairs must disagree with the map: 0.4 to 3.1 cm in nine good maps, 4, 15 and 30 in three bent ones


def _pair(a, b, f, cam, shape):
    """How picture b's robot stands in picture a's robot's frame: (pose, fitting points) or None."""
    uv, db, _ = b
    _, da, pa = a
    if len(da) < LEAST or len(db) < LEAST:
        return None
    m = cv2.BFMatcher().knnMatch(db, da, k=2)
    m = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    if len(m) < LEAST:
        return None
    h, w = shape
    K = np.array([[f, 0, w / 2 - 0.5], [0, f, h / 2 - 0.5], [0, 0, 1]])
    P, U = pa[[x.trainIdx for x in m]].astype(float), uv[[x.queryIdx for x in m]].astype(float)
    ok, r, t, inl = cv2.solvePnPRansac(P, U, K, None, iterationsCount=300, reprojectionError=3.0, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 20 or np.ptp(U[inl.ravel()], 0).max() < 0.15 * w:
        return None
    i = inl.ravel()
    r, t = cv2.solvePnPRefineLM(P[i], U[i], K, None, r, t)
    R = cv2.Rodrigues(r)[0].T
    body = R @ cam[1].T
    at = (-R @ t).ravel() - body @ cam[0]
    if abs(at[2]) > 0.08 or body[2, 2] < math.cos(math.radians(2.5)):
        return None
    return np.array([at[0], at[1], math.atan2(body[1, 0], body[0, 0])]), len(i)


def pairs(shots, poses, most=10):
    ids = [k for k in shots if k in poses]
    feats, cams = {}, {}
    for k in ids:
        x = shots[k]  # perhaps read from disk
        feats[k] = _features(x.rgb, x.depth / 1000.0, x.f, x.cam)
        cams[k] = x.f, x.cam, x.depth.shape
    # where each picture looks: 1.5 m ahead of the camera
    look = {}
    for k in ids:
        ahead = cams[k][1][1][:, 2]
        a = poses[k][2] + math.atan2(ahead[1], ahead[0])
        look[k] = (poses[k][0] + 1.5 * math.cos(a), poses[k][1] + 1.5 * math.sin(a), a)
    out = []
    for n, k in enumerate(ids):
        c = []
        for j in ids[: max(0, n - APART)]:
            d, t = math.hypot(look[k][0] - look[j][0], look[k][1] - look[j][1]), abs(wrap(look[k][2] - look[j][2]))
            if d < 2.2 and t < 1.0:
                c.append((d + t, j))
        c.sort()
        for _, j in c[:: max(1, len(c) // most)][:most]:
            got = _pair(feats[j], feats[k], *cams[k])
            if got is None:
                continue
            e = compose(inverse(compose(inverse(poses[j]), poses[k])), got[0])
            if math.hypot(*e[:2]) < 1.0 and abs(wrap(e[2])) < 0.2:
                out.append((j, k, got[0], got[1]))
    return out


def _apart(found, poses):
    return np.array([math.hypot(*(compose(inverse(poses[j]), poses[k]) - m)[:2]) for j, k, m, _ in found])


def tighten(shots, poses, found=None, bent=BENT):
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    found = pairs(shots, poses) if found is None else found
    ids = sorted(k for k in poses)
    at = {k: i for i, k in enumerate(ids)}
    edges = []  # (i, j, measured, 1 / sd of place, 1 / sd of turn, loop?)
    for a, b in zip(ids, ids[1:]):
        m = compose(inverse(poses[a]), poses[b])
        d, t = math.hypot(*m[:2]), abs(wrap(m[2]))
        edges.append((at[a], at[b], m, 1 / (0.004 + 0.012 * d), 1 / (0.002 + 0.006 * d + 0.008 * t), False))
    for j, k, m, n in found:
        edges.append((at[j], at[k], m, 1 / 0.02, 1 / 0.012, True))
    if not found:
        return dict(poses), 0
    I, J = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
    M, wp, wt, loop = np.array([e[2] for e in edges]), np.array([e[3] for e in edges]), np.array([e[4] for e in edges]), np.array([e[5] for e in edges])
    x0 = np.array([poses[k] for k in ids], float)

    def rest(x):
        x = np.vstack([x0[:1], x.reshape(-1, 3)])
        d = x[J, :2] - x[I, :2]
        c, s = np.cos(x[I, 2]), np.sin(x[I, 2])
        e = np.c_[(c * d[:, 0] + s * d[:, 1] - M[:, 0]) * wp, (-s * d[:, 0] + c * d[:, 1] - M[:, 1]) * wp, wrap(x[J, 2] - x[I, 2] - M[:, 2]) * wt]
        big = np.linalg.norm(e, axis=1)
        # a pair that disagrees by much more than it should is a mistake (Geman-McClure)
        e[loop] *= (9.0 / (9.0 + big[loop] ** 2 / soft))[:, None]
        return e.ravel()

    S = lil_matrix((3 * len(edges), 3 * (len(ids) - 1)), dtype=int)
    for n, (i, j) in enumerate(zip(I, J)):
        for v in (i, j):
            if v:
                S[3 * n: 3 * n + 3, 3 * (v - 1): 3 * v] = 1
    x = x0[1:].ravel()
    for soft in (100.0, 10.0, 1.0):  # first everybody has a say, then only those that agree
        x = least_squares(rest, x, jac_sparsity=S, method="trf", x_scale="jac", max_nfev=30).x
    x = np.vstack([x0[:1], x.reshape(-1, 3)])
    new = {k: x[i] for k, i in at.items()}
    good = _apart(found, new) < 0.05
    if not good.any() or np.percentile(_apart(found, poses)[good], 90) < bent:
        return dict(poses), 0  # as good as it gets: moving the pictures about by a few mm only blurs the low things on the map
    return new, int(good.sum())
