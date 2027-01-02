"""The fold routines' key points from the robot's head camera instead of the simulator.

The height of the cloth comes from the camera's depth (two grey cameras and a stereo matcher, robot/vision/camera.py).

fold_garment.py --eyes makes one of these for the run. It takes a picture of the empty table
before the garment is laid down, and one more whenever a routine asks where the points are
(between folds, with the hands parked). Only the points a plan is made from come from here; the score
still uses the simulator's. What the robot still gets told: where the table is, and whether this is a top or trousers."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "robot" / "vision"), str(HERE.parents[1] / "robot" / "aharobot")]
import aharobot_utils as au  # noqa: E402
import fold_garment as fg  # noqa: E402
import fold_newton as fn  # noqa: E402
import garment  # noqa: E402
import garment_scene  # noqa: E402
import lehome_points  # noqa: E402

STAYS = 0.04  # m
HUNG = 25  # cells of 4 x 4 mm. Recorded hands with cloth on them showed 20 to 290, ones that had let go 0 to 24
LOOK_TIME = 1.5  # s for the arms to get out of the picture, and again to come back


def upper_side(seen, high, cam, z):
    """World x, y and z of the cloth's upper side: one point per pixel of its outline `seen`, which is drawn as if all of it lay at the table's
    height `z`. What lies higher looks further from the camera (at `cam`) than it is: a folded T-shirt 10 cm thick came out 2 cm too long, one 20 cm
    thick more than twice as long as it was. So each pixel is followed down its line of sight to where that meets the heights `high`.
    Where the depth has a gap, as beside a steep edge, the height is that of the nearest place that has none."""
    from scipy.ndimage import distance_transform_edt, median_filter

    v, u = np.nonzero(seen > 0)
    x, y = garment.SPAN[1] - v * garment.RES, garment.SPAN[3] - u * garment.RES
    gap = ~np.isfinite(high)
    h = high[tuple(distance_transform_edt(gap, return_distances=False, return_indices=True))] if not gap.all() else np.zeros(seen.shape)
    h = median_filter(h, 9)  # single wrong depths, more of them 1 m away, made a strip 3 cm shorter
    up = np.zeros(len(x))
    left = np.ones(len(x), bool)
    for lv in np.arange(float(np.clip(h[v, u].max(initial=0.0), 0.0, 0.3)), 0.0, -0.004):
        a = cam[:2] + (np.c_[x, y] - cam[:2]) * (1 - lv / (cam[2] - z))
        i = np.clip(np.rint((garment.SPAN[1] - a[:, 0]) / garment.RES).astype(int), 0, h.shape[0] - 1)
        k = np.clip(np.rint((garment.SPAN[3] - a[:, 1]) / garment.RES).astype(int), 0, h.shape[1] - 1)
        hit = left & (h[i, k] >= lv)
        up[hit], left = lv, left & ~hit
    a = cam[:2] + (np.c_[x, y] - cam[:2]) * (1 - up / (cam[2] - z))[:, None]
    return np.c_[a, z + np.maximum(up, 0.001)]


class Eyes:
    def __init__(self, ep, seed=0):
        rng = np.random.default_rng(900 + seed)
        while True:  # any colour of cloth that isn't nearly the table's
            c = rng.uniform(0.05, 0.95, 3)
            if np.linalg.norm(c - [0.55, 0.42, 0.30]) > 0.25:
                break
        self.kind = ep.kind
        self.build = lambda: garment_scene.GarmentScene(ep.cloth(), ep.g.triangles, seed=seed, cloth=c, depth="pair")
        # which arms these are shows in their joints' limits: the pitch arms' second joint turns further
        self.pose = garment_scene.look_pose("pitch" if ep.m.joint("joint_r2").range[1] > 2 else "tall")
        self.pose = {s: np.array(q) for s, q in self.pose.items()}
        self.scene = None
        self.new_table()
        self.last, self.at, self.top = None, None, None
        # The robot laid the garment down itself, so it knows roughly which way the collar or waistband points
        a = fg.BASE_YAW[ep.kind] + (np.pi if ep.edge_out and ep.kind == "top_long" else 0.0)
        self.up = np.array([-np.sin(a), np.cos(a)])
        self.before = None  # the points at the look before, on the outline
        self.hung = HUNG

    def new_table(self):
        """The robot stands at another side of the table than before. What the empty table looks like from there it has to have seen before
        the garment was laid on it."""
        if self.scene is not None:
            self.scene.close()
        self.scene = self.build()
        self.scene.pose({n: x for s in "rl" for n, x in zip(au.ARM_JOINTS[s], self.pose[s])})
        self.table = garment.Table(self.scene.look(), self.scene.table, self.scene.z)
        self.at = None

    def _arms(self, ep):
        self.scene.pose({n: x for s in "rl" for n, x in zip(au.ARM_JOINTS[s], ep.q[s])})

    def look(self, ep):
        """What a picture taken now shows (garment.Points or None); one picture for as long as nothing has moved."""
        now = len(ep.qpos_frames), getattr(ep, "drives", 0)
        if now == self.at:
            return self.last
        back = {s: q.copy() for s, q in ep.q.items()}
        ep.move_joints(LOOK_TIME, self.pose)  # parked hands hide a grown person's garment
        self._arms(ep)
        f = self.scene.look(ep.cloth())
        ep.move_joints(LOOK_TIME, back)
        self.at = len(ep.qpos_frames), getattr(ep, "drives", 0)
        self.high = self.table.above(f)
        self.last = garment.find(f, self.table, self.kind.startswith("pant"), up=self.up)
        if self.last is not None:
            self._remember(self.last)
        if (to := os.environ.get("HOMEBOT_EYES_SAVE")) and self.last is not None:
            self._draw(ep, f, Path(to))
        return self.last

    def _draw(self, ep, views, to):
        """The picture from above with the outline (red), the points found (red) and the simulator's (green)."""
        import cv2

        pic = self.table._joined(views, self.scene.z + garment.CLOTH)[0][..., ::-1].copy()
        cs, _ = cv2.findContours(self.last.seen, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(pic, cs, -1, (0, 0, 255), 1)
        px = lambda q: (int(round((garment.SPAN[3] - q[1]) / garment.RES)), int(round((garment.SPAN[1] - q[0]) / garment.RES)))  # noqa: E731
        for j, (a, b) in enumerate(zip(lehome_points.shift(self.last.p, self.kind), ep.keys())):
            cv2.circle(pic, px(b), 6, (0, 255, 0), 1)
            cv2.circle(pic, px(a), 3, (0, 0, 255), -1)
            cv2.putText(pic, str(j), px(a), 0, 0.5, (0, 0, 0), 1)
        to.mkdir(parents=True, exist_ok=True)
        self.shots += 1
        cv2.imwrite(str(to / f"look{self.shots:02d}_{ep.stage.replace(' ', '_')}.png"), pic[px((1.0, 0))[1]:, 60:-60])

    shots = 0

    def moved(self, how):
        """The robot drove: `how` turns x, y (n, 2) seen from the old place into the new one's."""
        if self.before is not None:
            self.before = how(self.before)
        self.up = how(self.up[None])[0] - how(np.zeros((1, 2)))[0]

    def _remember(self, r):
        """Shoulders and waistband corners stay about where they were while sleeves, sides and legs are folded.
        If one now seems to be somewhere else, and the place it had is still on the outline, trust that."""
        if self.before is not None:
            m = r.seen > 0
            for j in (0, 1):
                if np.linalg.norm(r.p[j] - self.before[j]) > STAYS:
                    v, u = int((garment.SPAN[1] - self.before[j][0]) / garment.RES), int((garment.SPAN[3] - self.before[j][1]) / garment.RES)
                    k = int(0.015 / garment.RES)
                    win = m[max(v - k, 0):v + k + 1, max(u - k, 0):u + k + 1]
                    if win.any() and not win.all():
                        r.p[j] = self.before[j]
        self.before = r.p.copy()

    def keys(self, ep):
        """(6, 3) like Episode.keys(), at the height of the table; None if no garment is seen."""
        new = self.at
        r = self.look(ep)
        if r is None:
            return None
        new = new != self.at
        p = np.c_[lehome_points.shift(r.p, self.kind), np.full(6, fn.TABLE_TOP)]
        if not new:
            return p
        off = np.linalg.norm(p[:, :2] - ep.keys()[:, :2], axis=1)
        ep.note("looked", seen=p, off_mm=np.round(off * 1000).tolist(), sure=np.round(r.sure, 2).tolist())
        return p

    def cloth(self):
        """World x, y and z of the cloth's upper side, one point per 4 mm inside the outline, as last seen."""
        if self.top is None or self.top[0] is not self.last:  # once per picture: it takes 0.4 s, and plans ask for it many times
            self.top = self.last, upper_side(self.last.seen, self.high, self.scene.d.cam("head_cam").xpos, self.scene.z)
        return self.top[1].copy()

    def hanging(self, ep, xy, floor, r=0.05):
        """Cloth within r of `xy` that is higher than `floor`, in cells of 4 x 4 mm, in a picture taken with the hands where they are."""
        self._arms(ep)
        h = self.table.above(self.scene.look(ep.cloth()), 1.0, margin=10)  # the stereo depth blurs a hand's outline into the table beside it
        v, u = np.nonzero(h > floor - fn.TABLE_TOP)
        x, y = garment.SPAN[1] - v * garment.RES, garment.SPAN[3] - u * garment.RES
        return int((np.hypot(x - xy[0], y - xy[1]) < r).sum())
