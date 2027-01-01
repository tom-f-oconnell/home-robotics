"""Where is a robot that has just been switched on in a home it has mapped?

    places = Places(shots, poses)                     # the map's pictures; a minute for 300 of them
    pose, looks = places.find_itself(base, squint)    # looks round until pictures agree; None if they don't

RTAB-Map's own recognition is good where the robot has been before, in the same spot. From other spots it mostly knew floor boards,
which look the same everywhere. So here only what stands on the floor counts: SIFT points at least 10 cm up, the pose
from their depth on the map (PnP), and no answer unless the camera comes out at its known height and upright, twice. Patterns
repeat on counters and wallpaper too (one start came out 1.3 m along a marble counter, sure of itself), so the walls and
furniture seen all round must also lie on the map's. Where pictures say nothing (a room papered with one repeating pattern), the
walls and bare floor seen in a full turn are tried everywhere on the map instead (`by_walls`).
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
SURE = 0.55  # by_walls: least score; right places had 0.66 to 0.73, the best wrong ones up to 0.47
BODY = (-0.40, 0.40, 0.35)  # the robot's own outline in the pictures of the map, roughly
ON_WALLS = 0.6  # share of the walls and furniture in view that must lie on those of the map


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
        self.map = FloorMap()
        for k, s in shots.items():
            if k not in poses:
                continue
            _, des, p = _features(s.rgb, s.depth / 1000.0, s.f, s.cam)
            q = poses[k]
            self.map.add(k, view(s.depth / 1000.0, s.f, s.cam, BODY))
            c, n = math.cos(q[2]), math.sin(q[2])
            P.append(np.c_[q[0] + c * p[:, 0] - n * p[:, 1], q[1] + n * p[:, 0] + c * p[:, 1], p[:, 2]])
            D.append(des), K.append(np.full(len(p), k))
        self.map.draw(poses)
        self.grids = None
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
        seen = []  # (what stood where, where the wheels said the robot was)
        said, off = [], [] if squint is None else [squint]
        n = 0
        for t in range(turns * (moves + 1) + 1):
            if t and t % turns == 0:
                two = self.by_walls(seen)
                if two and two[0][1] > SURE and two[1][1] < two[0][1] - 0.12:
                    return compose(two[0][0], base.odom), n
                if t == turns * (moves + 1) or not self._elsewhere(base, floor, at):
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
                    v = view(depth, f, cam, base.body, rgb=rgb if tilt == 0.0 else None)
                    seen.append((v, np.array(base.odom, float)))
                    if tilt == 0.0:
                        floor.add(n, v)
                        at[n] = np.array(base.odom, float)
                    for pose, fits in self.look(rgb, depth, f, cam)[:2]:
                        said.append((compose(pose, inverse(base.odom)), fits, n))  # where the wheels' zero is on the map: stays put
            best = None
            for s, _, _ in said:
                mine = [q for q in said if math.hypot(*(compose(q[0], base.odom) - compose(s, base.odom))[:2]) < 0.20 and abs(wrap(q[0][2] - s[2])) < 0.07]
                total = sum(q[1] for q in mine)
                if len({q[2] for q in mine}) > 1 and (best is None or total > best[0]) and self.on_walls(s, seen) > ON_WALLS:
                    best = (total, mine)
            if best and best[0] >= enough:
                w = np.array([q[1] for q in best[1]], float)
                P = np.array([compose(q[0], base.odom) for q in best[1]])
                xy = (P[:, :2] * w[:, None]).sum(0) / w.sum()
                pose = np.array([*xy, math.atan2((np.sin(P[:, 2]) * w).sum(), (np.cos(P[:, 2]) * w).sum())])
                two = self.by_walls(seen, compose(pose, inverse(base.odom)))
                # the same pattern somewhere else: the walls fit clearly better at another place
                if not two or two[0][1] < two[2][1] + 0.06:
                    return pose, n
                said = [q for q in said if not any(q is m for m in best[1])]
            if base.turn(math.radians(60)):  # something in the way: the other way round
                base.turn(math.radians(-60))
        return None, n

    def on_walls(self, zero, seen):
        """Share of the walls and furniture seen so far that lie on the map's, if the wheels' zero is at `zero` on the map."""
        me = SimpleNamespace(map=self.map)
        fits = [(Explorer._fit(me, v, compose(zero, o)), int(((v.stuff > 0) & (v.top > 0.25)).sum())) for v, o in seen]
        n = sum(k for _, k in fits)
        return sum(a * k for a, k in fits) / n if n else 0.0

    def _grids(self):
        """What a piece of wall says at each cell of the map (the same with sharper walls), what a piece of bare floor says, where it is bare."""
        if self.grids is None:
            m = self.map
            tot = m.bare + m.stuff
            known = tot > 0.3
            wall = (known & (m.stuff > 0.4 * tot) & (m.top > 0.25)).astype(np.uint8)
            bare = known & (m.stuff < 0.2 * tot)
            near = cv2.dilate(wall, np.ones((3, 3), np.uint8)) > 0
            W = np.where(near, 1.0, np.where(bare, -1.0, 0.0)).astype(np.float32)
            sharp = np.where(wall > 0, 1.0, np.where(near, 0.3, np.where(bare, -1.0, 0.0))).astype(np.float32)
            F = np.where(bare, 1.0, np.where(wall > 0, -1.0, 0.0)).astype(np.float32)
            self.grids = W, sharp, F, bare
        return self.grids

    def settle(self, v, pose):
        """`pose` moved by up to 16 cm and 4 degrees to where the walls and floor in view v lie best on the map's; None if that says little.
        Along a bare wall nothing says how far along it is, so moving costs something."""
        _, sharp, F, _ = self._grids()
        part = [(v.xy[(v.stuff > 0) & (v.top > 0.25)], sharp), (v.xy[v.bare > 0], F)]
        if len(part[0][0]) < 40 or len(part[1][0]) < 40:
            return None
        part = [(p[:: max(1, len(p) // 300)], grid) for p, grid in part]
        d = np.arange(-4, 5) * 0.04
        g = np.stack(np.meshgrid(d, d), -1).reshape(-1, 2)
        best = None
        for da in np.arange(-5, 6) * 0.014:
            c, n = math.cos(pose[2] + da), math.sin(pose[2] + da)
            tot = -0.3 * np.hypot(*g.T) - 0.3 * abs(da)
            for p, grid in part:
                r = np.c_[c * p[:, 0] - n * p[:, 1], n * p[:, 0] + c * p[:, 1]]
                i = self.map.cell(((pose[:2] + g)[:, None] + r[None]).reshape(-1, 2)).clip(0, self.map.n - 1)
                tot = tot + grid[i[:, 1], i[:, 0]].reshape(len(g), -1).mean(1) / 2
            k = int(tot.argmax())
            if best is None or tot[k] > best[0]:
                best = (float(tot[k]), np.array([*(pose[:2] + g[k]), pose[2] + da]))
        return best[1] if best[0] > 0.35 else None

    def by_walls(self, seen, also=None):
        """[(where the wheels' zero is on the map, score 0..1)]: the best place for the walls and floor seen in a full turn, and the best
        one that is elsewhere. Every 10 cm and 3 degrees, then finer. With `also`, a third: how well that place does."""
        W, sharp, F, bare = self._grids()
        m = self.map
        zero = seen[-1][1]  # work round the robot, not round the wheels' zero
        clouds = ([], [])  # walls, floor; the newest pictures last
        for v, o in seen:
            q = compose(inverse(zero), o)
            c, n = math.cos(q[2]), math.sin(q[2])
            xy = np.c_[q[0] + c * v.xy[:, 0] - n * v.xy[:, 1], q[1] + n * v.xy[:, 0] + c * v.xy[:, 1]]
            clouds[0].append(xy[(v.stuff > 0) & (v.top > 0.25)]), clouds[1].append(xy[v.bare > 0])
        rng = np.random.default_rng(0)
        pts, last = [], []
        for c in clouds:
            for to, part in ((pts, c), (last, c[-4:])):
                part = np.unique(np.round(np.concatenate(part) / 0.05).astype(int), axis=0) * 0.05
                to.append(part[rng.permutation(len(part))[:400]])
        if min(map(len, pts)) < 60:
            return []

        def score(xy, yaw, W=W, most=150, pts=pts):
            c, n = math.cos(yaw), math.sin(yaw)
            out = np.zeros(len(xy), np.float32)
            for p, grid in zip(pts, (W, F)):
                p = p[:most]
                r = np.c_[c * p[:, 0] - n * p[:, 1], n * p[:, 0] + c * p[:, 1]]
                i = m.cell((xy[:, None] + r[None]).reshape(-1, 2)).clip(0, m.n - 1)
                out += grid[i[:, 1], i[:, 0]].reshape(len(xy), -1).mean(1) / 2
            return out

        j = np.argwhere(bare)
        o = m.cell(np.zeros((1, 2)))[0]
        spots = (j[(j % 2 == 0).all(1)][:, ::-1] - o) * 0.05 + 0.025
        yaws = np.arange(0, 2 * math.pi, math.radians(3))
        all_ = np.stack([score(spots, a) for a in yaws])
        out = []
        for _ in range(2):
            a, k = np.unravel_index(all_.argmax(), all_.shape)
            at = np.array([*spots[k], yaws[a]])
            for step, turn in ((0.04, 0.015), (0.015, 0.005), (0.015, 0.005)):
                use = last if turn == 0.005 and min(map(len, last)) > 60 else pts  # the wheels have smeared the full turn by a few degrees
                g = np.stack(np.meshgrid(*[np.arange(-4, 5) * step] * 2), -1).reshape(-1, 2)
                fine = {da: score(at[:2] + g, at[2] + da, sharp, 400, use) for da in np.arange(-4, 5) * turn}
                da = max(fine, key=lambda d: fine[d].max())
                at = np.array([*(at[:2] + g[fine[da].argmax()]), at[2] + da])
            out.append((compose(at, inverse(zero)), float(score(at[None, :2], at[2], W, 400)[0])))
            far = np.hypot(*(spots - spots[k]).T) > 0.8
            turned = np.abs(wrap(yaws - yaws[a])) > 0.35
            all_[~turned[:, None] & ~far[None]] = -1
        if also is not None:
            at = compose(also, zero)
            out.append((also, float(score(at[None, :2], at[2], W, 400)[0])))
        return out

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
    """Takes Slam's place in an Explorer on a finished map: the wheels, put right by every picture that fits the map, or else by the walls."""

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
        if fits < 30:  # too few points to be sure of: the walls
            at = self.places.settle(view(depth, f, cam, BODY), was)
            if at is not None:
                was = was + 0.5 * (at - was)
        self.pose, self.odom = was, np.array(odom, float)
        self.taken[self.n] = was
        return Fix(self.n, was, int(fits > 0), fits)

    def poses(self):
        return dict(self.taken)

    def close(self):
        pass
