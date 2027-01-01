"""Where is a robot that has just been switched on in a home it has mapped?

    places = Places(shots, poses)                     # the map's pictures; a minute for 300 of them
    pose, looks = places.find_itself(base, squint)    # looks round until pictures agree; None if they don't

RTAB-Map's own recognition is good where the robot has been before, in the same spot. From other spots it mostly knew floor boards,
which look the same everywhere. So here only what stands on the floor counts: SIFT points at least 10 cm up, the pose
from their depth on the map (PnP), and no answer unless the camera comes out at its known height and upright, twice.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import cv2
import numpy as np

from explore import Explorer
from floor_map import FloorMap, level, points, put_right, stereo_offset, view
from slam import Fix, compose, inverse, wrap

UP = -0.45  # head tilt
PANS = (0.0, math.radians(52), math.radians(-52))
LEAST = 12  # matching points


def _features(rgb, depth, f, cam, most=700):
    """(pixels, descriptors, points in the robot's frame) of what stands at least 10 cm up."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kp, des = cv2.SIFT_create(most, contrastThreshold=0.02).detectAndCompute(grey, None)
    if des is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), np.zeros((0, 3))
    uv = np.array([k.pt for k in kp], np.float32)
    h, w = depth.shape
    i = np.clip(np.round(uv).astype(int), 0, [w - 1, h - 1])
    z = depth[i[:, 1], i[:, 0]]
    p = np.c_[(uv[:, 0] - w / 2 + 0.5) / f * z, (uv[:, 1] - h / 2 + 0.5) / f * z, z] @ cam[1].T + cam[0]
    a, b, c = level(*points(depth, f, cam, step=8))
    ok = (z > 0.3) & (z < 5.5) & (p[:, 2] - a - b * p[:, 0] - c * p[:, 1] > 0.10) & (np.hypot(p[:, 0], p[:, 1]) > 0.7)
    des = np.sqrt(des / np.maximum(des.sum(1, keepdims=True), 1e-6))
    return uv[ok], des[ok].astype(np.float32), p[ok]


class Places:
    def __init__(self, shots, poses):
        """shots: {id: explore.Shot}, depth already put right; poses: {id: (x, y, yaw)}."""
        D, P, K = [], [], []
        for k, s in shots.items():
            if k not in poses:
                continue
            _, des, p = _features(s.rgb, s.depth / 1000.0, s.f, s.cam)
            q = poses[k]
            c, n = math.cos(q[2]), math.sin(q[2])
            P.append(np.c_[q[0] + c * p[:, 0] - n * p[:, 1], q[1] + n * p[:, 0] + c * p[:, 1], p[:, 2]])
            D.append(des), K.append(np.full(len(p), k))
        self.des, self.pts, self.of = np.concatenate(D), np.concatenate(P), np.concatenate(K)
        self.index = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
        self.index.add([self.des])
        self.index.train()

    def look(self, rgb, depth, f, cam, tries=6):
        """[(pose on the map, points that fit)], best first, from one picture."""
        uv, des, _ = _features(rgb, depth, f, cam, 1200)
        if len(uv) < LEAST:
            return []
        near = self.index.knnMatch(des, k=12)
        votes, pairs = {}, {}
        for a, row in enumerate(near):
            for m in row:
                if m.distance > 0.55:
                    break
                k = int(self.of[m.trainIdx])
                if a not in pairs.setdefault(k, {}):  # the best of each picture
                    pairs[k][a] = (m.trainIdx, m.distance)
                    votes[k] = votes.get(k, 0) + 0.6 - m.distance
        h, w = depth.shape
        K, out = np.array([[f, 0, w / 2 - 0.5], [0, f, h / 2 - 0.5], [0, 0, 1]]), []
        for k in sorted(votes, key=lambda k: -votes[k])[:tries]:
            if len(pairs[k]) < LEAST:
                continue
            a = np.array(list(pairs[k]))
            b = np.array([v[0] for v in pairs[k].values()])
            ok, r, t, inl = cv2.solvePnPRansac(self.pts[b], uv[a].astype(float), K, None, iterationsCount=400, reprojectionError=4.0, flags=cv2.SOLVEPNP_EPNP)
            if not ok or inl is None or len(inl) < LEAST:
                continue
            i = inl.ravel()
            if np.ptp(uv[a[i]], 0).max() < 0.12 * w:  # a handful of points close together says little
                continue
            r, t = cv2.solvePnPRefineLM(self.pts[b[i]], uv[a[i]].astype(float), K, None, r, t)
            R = cv2.Rodrigues(r)[0].T  # the camera on the map
            body = R @ cam[1].T  # the robot on the map
            at = (-R @ t).ravel() - body @ cam[0]
            tilt = math.degrees(math.acos(min(1.0, body[2, 2])))
            if abs(at[2]) < 0.12 and tilt < 3.0:
                out.append((np.array([at[0], at[1], math.atan2(body[1, 0], body[0, 0])]), len(i)))
        return sorted(out, key=lambda o: -o[1])

    def find_itself(self, base, squint=None, turns=6, enough=45, moves=3):
        """(pose on the map, pictures taken); the pose is None if no two pictures agreed. In the middle of a bare room there is little
        to go by: after a full turn it drives to another spot and looks round again, `moves` times."""
        floor, at = FloorMap(), {}
        floor.clear.append((*np.asarray(base.odom)[:2], 0.7))
        said, off = [], [] if squint is None else [squint]
        n = 0
        for t in range(turns * (moves + 1)):
            if t and t % turns == 0 and not self._elsewhere(base, floor, at):
                break
            for tilt in (UP, 0.0):
                for pan in PANS:
                    rgb, depth, f, cam = base.look(pan, tilt)
                    n += 1
                    if squint is None:
                        c = stereo_offset(depth, f, cam)
                        off += [c] if c is not None else []
                    self.squint = float(np.median(off)) if off else 0.0
                    depth = put_right(depth, self.squint)
                    if tilt == 0.0:
                        floor.add(n, view(depth, f, cam, base.body, rgb=rgb))
                        at[n] = np.array(base.odom, float)
                    for pose, fits in self.look(rgb, depth, f, cam)[:2]:
                        said.append((compose(pose, inverse(base.odom)), fits, n))  # where the wheels' zero is on the map: stays put
            best = None
            for s, _, _ in said:
                mine = [q for q in said if math.hypot(*(compose(q[0], base.odom) - compose(s, base.odom))[:2]) < 0.20 and abs(wrap(q[0][2] - s[2])) < 0.07]
                total = sum(q[1] for q in mine)
                if len({q[2] for q in mine}) > 1 and (best is None or total > best[0]):
                    best = (total, mine)
            if best and best[0] >= enough:
                w = np.array([q[1] for q in best[1]], float)
                P = np.array([compose(q[0], base.odom) for q in best[1]])
                xy = (P[:, :2] * w[:, None]).sum(0) / w.sum()
                return np.array([*xy, math.atan2((np.sin(P[:, 2]) * w).sum(), (np.cos(P[:, 2]) * w).sum())]), n
            if base.turn(math.radians(60)):  # something in the way: the other way round
                base.turn(math.radians(-60))
        return None, n

    @staticmethod
    def _elsewhere(base, floor, at):
        """The longest straight drive, up to 1.6 m, over floor it has just seen."""
        st = floor.draw(at)
        me = SimpleNamespace(b=base, map=floor)
        for s in (1.6, 1.2, 0.8):
            for a in sorted(np.arange(-3.0, 3.1, 0.3), key=abs):
                if Explorer._fits(me, st, base.odom, a, s, 0.03):
                    return not (base.turn(a) or base.ahead(s))
        return False


class Follow:
    """Takes Slam's place in an Explorer on a finished map: the wheels, put right by every picture that fits the map."""

    def __init__(self, places, pose, odom):
        self.places, self.pose, self.odom = places, np.array(pose, float), np.array(odom, float)
        self.n, self.check, self.refused = 100000, None, 0  # numbers apart from the map's own pictures
        self.taken = {}

    def add(self, rgb, depth, f, cam, odom, sd=(0.02, 0.02)) -> Fix:
        self.n += 1
        was = compose(self.pose, compose(inverse(self.odom), odom))
        fits = 0
        for pose, k in self.places.look(rgb, depth, f, cam, tries=4):
            if math.hypot(*(pose - was)[:2]) < 0.25 and abs(wrap(pose[2] - was[2])) < 0.10:
                g, fits = k / (k + 25), k  # a few points say little
                was = was + g * np.array([pose[0] - was[0], pose[1] - was[1], wrap(pose[2] - was[2])])
                break
            self.refused += 1
        self.pose, self.odom = was, np.array(odom, float)
        self.taken[self.n] = was
        return Fix(self.n, was, int(fits > 0), fits)

    def poses(self):
        return dict(self.taken)

    def close(self):
        pass
