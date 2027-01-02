"""Keeping the head camera on a cat, or on anything else on the floor that isn't on the map.

The robot draws the depth its map says it should see from where it thinks its camera is, and compares that with the
depth its two cameras measure. Whatever stands out in front of the map, has a colour that the map's things thereabouts don't, and is about the
size of a cat, is taken for the cat. So a dog, a child's leg or a bag put down in the way also stop the robot, which is the safe mistake to make. It
needs no trained detector; telling a cat from a bag does.

`CatSight` is an animals.CatWatch: it takes a small picture a few times a second while the robot works, turns
the head after the cat, and looks round for it when it is lost. While it is, the robot only creeps, and only over floor
it has just seen to be empty. The head turns 90 degrees to either side, so the robot never sees what is behind it.
Ordinary cameras low on the base help: the one in front sees under the robot's own arms, and one at the back, which the
robot doesn't have yet (HOMEBOT_REAR_CAM=1), sees what is behind it.
"""

from __future__ import annotations

import copy
import os

import mujoco
import numpy as np

from .animals import CREEP, HIGH, CatWatch
from .robot import variants
from .wand_eyes import head_angles

SIZE = (360, 640)
LOW, TOP = 0.05, 0.60  # m above the floor between which a cat shows
FAR = 6.0  # m: a cat further off is too few pixels
THICK = 0.055  # m: thinner things are not taken for a cat
SIDES = (0.0, 0.9, 1.5, 0.9, 0.0, -0.9, -1.5, -0.9, 0.0)  # rad, to the right: where the head looks for a lost cat, one after the other
DWELL = 0.5  # s at each
# HOMEBOT_CAT_WATCH: looks a second, and how long after the light the robot knows, 19 times in 20 (s). Estimates by sim/compute/cat_delay.py
WATCHES = {
    "": (5.0, 0.30),  # a Jetson or better, by comparing with the map
    "pi": (2.0, 0.60),  # a Raspberry Pi 4 alone, the same with smaller pictures
    "oakd": (10.0, 0.15),  # a detector in the OAK-D, and the map comparison 1.5 to 3 times a second, one camera at a time
}


def which_watch() -> str:
    kind = os.environ.get("HOMEBOT_CAT_WATCH", "pi" if float(os.environ.get("HOMEBOT_SLOW", 1)) >= 3 else "")
    if kind not in WATCHES:
        raise ValueError(f"HOMEBOT_CAT_WATCH is one of {[*WATCHES]}, not {kind!r}")
    return kind


def cat_sight(world, robot, hide, on_frame=None, low=("base_cam", "rear_cam"), seed=0):
    """The CatSight for the computer and camera the robot has."""
    kind = which_watch()
    rate, delay = WATCHES[kind]
    fast = ()
    if kind == "oakd":
        from .cat_detector import BoxEyes, PretendDetector

        fast = tuple(BoxEyes(PretendDetector(world, cam=c, seed=seed), c) for c in ("head_cam", *low))
    return CatSight(FloorEyes(world, hide), robot, rate=rate, delay=delay, on_frame=on_frame, low=tuple(FloorEyes(world, hide, cam=c) for c in low), fast=fast)


def _alike(c, base) -> bool:
    """Whether two colours are the same but for how light they are."""
    k = float(c @ base / (base @ base))
    return 0.2 < k < 4 and float(np.linalg.norm(c - k * base)) < 1.5 * (8 + 0.06 * float(np.linalg.norm(base)) * k)


class FloorEyes:
    """One small stereo picture at a time, and what stands on the floor in it that isn't on the map.

    world: a homebot.eyes.SeenWorld. hide: bodies to leave off the map, as the robot doesn't know where they are or they
    are too thin and quick to subtract. cam: with "base_cam", low on the front of the base, there is one picture and no depth,
    and a thing's distance comes from where it meets the floor. The robot's arms never hide the floor from that one."""

    def __init__(self, world, hide=(), size=None, cam="head_cam"):
        if size is None:  # on a Raspberry Pi 4 (robot/compute/README.md) the head's pictures are half as large. The low camera loses the cat like that
            size = tuple(n // 2 for n in SIZE) if cam == "head_cam" and which_watch() else SIZE
        self.world, self.b, self.size = world, world.b, size
        m = self.b.bm
        self.name, self.stereo = cam, cam == "head_cam"
        self.cam = world.camera(cam, size, "pair" if self.stereo else None)
        self.map = copy.copy(m)
        robot = np.array([m.body(int(m.body_rootid[k])).name == "base_link" for k in range(m.nbody)])
        for k in range(m.nbody):
            up = k
            while up and m.body(up).name not in hide:
                up = int(m.body_parentid[up])
            if up:
                n, a = m.body_geomnum[k], m.body_geomadr[k]
                self.map.geom_group[a: a + n] = 5  # not drawn
        self.mine = np.append(robot[m.geom_bodyid], False)  # geoms of the robot itself
        self.floor = m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        self.id = m.camera(cam).id
        smooth, self.map.vis.quality.offsamples = self.map.vis.quality.offsamples, 0
        self.r, self.ids = mujoco.Renderer(self.map, *size), mujoco.Renderer(self.map, *size)
        self.map.vis.quality.offsamples = smooth
        self.r.enable_depth_rendering()
        self.ids.enable_segmentation_rendering()
        for r in (self.r, self.ids, self.cam.r, self.cam.ids):  # shadows take a third of the time and change no depth
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        px = size[0] / 2 / np.tan(np.radians(m.cam_fovy[self.id]) / 2)
        self.slack = 1.4 / (px * self.cam.pair.baseline) if self.stereo else 0.0  # m per m2: depth off by 1.4 pixels between the two pictures
        self.frame = self.expect = None
        self.stuff = {}  # (material, colour on the map) -> (pixels, colour in the picture) of the best view so far

    def look(self):
        """Take a picture. Returns a list of (xy, thickness in m, pixels) of unknown things near the floor, thickest first."""
        import cv2

        self.b.refresh()
        d = self.b.bd
        f = self.frame = self.cam.see(d)
        keep = d.cam_xpos[self.id].copy(), d.cam_xmat[self.id].copy()
        try:  # the map, from where the robot believes its camera to be
            d.cam_xpos[self.id], d.cam_xmat[self.id] = f.pos, (f.R * [1, -1, -1]).ravel()
            self.r.update_scene(d, self.name)
            self.ids.update_scene(d, self.name)
            z0 = self.expect = self.r.render().astype(np.float32).copy()
            g = self.ids.render()
        finally:
            d.cam_xpos[self.id], d.cam_xmat[self.id] = keep
        geom = np.where(g[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), g[..., 0], -1)
        me = self.mine[geom].astype(np.uint8)
        # stereo smears the robot's own arms over what is beside them, further the nearer they are
        me = self.me = cv2.dilate(me, np.ones((9, 25), np.uint8)) > 0
        z = f.depth
        # in front of the map, by more than the depth's own error
        self.new = ((z > 0) & ~me & (z < z0 - np.maximum(0.08, self.slack * z0 ** 2))).astype(np.uint8)
        # Depth alone sees things at every edge of furniture, every time, so the colour must be new there too
        self.odd = (self._odd(f.rgb, geom) & ~me & (z0 < 1.5 * FAR)).astype(np.uint8)
        mask = cv2.morphologyEx(self.odd, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
        inner = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        out = []
        for i in range(1, n):  # most are scraps: look only at their own corner of the picture until one is worth more
            x, y, w, h, size = st[i]
            if size < 20:
                continue
            box = np.s_[y:y + h, x:x + w]
            px = 2 * float(inner[box][lab[box] == i].max())
            if size > 10 * px ** 2:  # a long strip: an edge, or the rod
                continue
            here = lab == i
            ring = cv2.dilate(np.pad(here, 2).astype(np.uint8), np.ones((5, 5), np.uint8)) - np.pad(here, 2)
            if np.pad(me, 2, constant_values=True)[ring > 0].mean() > 0.45:  # a scrap between the robot's arm and the picture's edge
                continue
            at = None
            # The cat's back is hardly further from the floor behind it than one pixel's depth error, so the blob as a whole decides
            ok = here & (z > 0)
            least = np.maximum(0.05, 0.4 * self.slack * z0 ** 2)
            front = float(np.median((z0 - z - least)[ok])) if ok.sum() >= 0.15 * here.sum() and ok.sum() >= 8 else None
            if front is not None and front > 0:  # depth shows it
                v, u = np.nonzero(ok & (z0 - z > least))
                q = f.pos + f.rays(np.c_[u, v]) * z[v, u][:, None]
                all_, q = len(q), q[(q[:, 2] > LOW) & (q[:, 2] < TOP)]
                if len(q) >= max(8, 0.4 * all_):  # not the top of a wall
                    xy = np.median(q[:, :2], 0)
                    away = (xy - f.pos[:2]) / max(np.linalg.norm(xy - f.pos[:2]), 1e-6)
                    # depth smears towards the floor behind it, so go by the nearer part
                    at = xy + away * np.percentile((q[:, :2] - xy) @ away, 25)
            elif px > 4:  # too far for depth, none there, or flat: where its lowest pixels meet the floor
                v, u = np.nonzero(here)
                low = v >= np.percentile(v, 95)
                v, u = int(v[low].mean()), int(u[low].mean())
                g = geom[min(v + 2, len(z) - 1), u]
                if g >= 0 and self.floor[g]:  # not where the robot's own arm or the picture's edge cuts it off
                    q = f.on_plane(np.array([[u, v]]), 0.02)[0]
                    if np.linalg.norm(q - f.pos) > 2.3 or front is None:  # nearer, depth would have shown anything that stands up: a mark or a rug
                        at = q[:2]
            if at is None or self._behind(at, z0):
                continue
            away = at - f.pos[:2]
            v, u = np.nonzero(here)
            side = z.shape[1] - 1
            inside = (v >= v.max() - 4) & (u > 12) & (u < side - 12)
            if not self.stereo and (u.min() < 3 or u.max() > side - 3) and not inside.any():
                # It goes on downwards outside the picture, so this may be a tail in the air: it can be nearer than it looks.
                # Where a paw stands inside the picture, its place is known
                away = away * min(1.0, 0.7 / max(np.linalg.norm(away), 1e-6))
                at = f.pos[:2] + away
            far = float(np.hypot(np.linalg.norm(away), f.pos[2]))
            thick = px * far / f.f
            legs = not self.stereo and far < 1.0 and here.sum() > 4000  # right in front of the camera its legs are apart from the rest
            if px >= 4 and (thick >= THICK or legs) and far < FAR:
                out.append((at + 0.05 * away / max(np.linalg.norm(away), 1e-6), thick, int(here.sum())))  # its near side is what shows
        return sorted(out, key=lambda o: -o[1])

    def _behind(self, xy, z0) -> bool:
        """Whether the map has something in front of that place on the floor, such as a wall: then it can't have been seen there."""
        f, p = self.frame, np.array([[*xy, 0.10]])
        u, v = np.round(f.project(p)[0]).astype(int)
        h, w = z0.shape
        if not (0 <= u < w and 0 <= v < h):  # what was seen stood above that place, so it isn't a cat on the floor there
            return bool(np.linalg.norm(xy - f.pos[:2]) > 1.5)
        return bool(z0[v, u] < ((p - f.pos) @ f.R)[0, 2] - 0.4)

    def _odd(self, rgb, geom):
        """Pixels of a colour that nothing on the map has within a few pixels of there. Each thing's own colour comes from the
        picture: what most of it looks like. Darker or lighter is still the same colour."""
        import cv2

        x = cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32)
        # While it drives the robot can be a degree wrong about where it stands. That shifts things by 6 pixels or so, and
        # near ones in the base cameras' pictures by more
        grow = 13 if self.stereo else 21
        known = geom < 0  # where the map has nothing it can't say
        m, parts = self.b.bm, {}
        for g in np.unique(geom[geom >= 0]):
            here = geom == g
            if not self.mine[g] and here.sum() >= 30:
                parts.setdefault((int(m.geom_matid[g]), *m.geom_rgba[g]), []).append((int(here.sum()), here, np.median(x[here], axis=0) + 1))
        for kind, like in parts.items():
            # parts made of the same stuff share their colours: a shifted table leg covers mostly floor, and the top doesn't
            like.sort(key=lambda o: -o[0])
            # A chair leg with the cat in front of it is mostly cat. So what the stuff looked like when most of it showed counts
            # (the best view so far), and a part's own colour only if it agrees with that. A new best view has to
            # agree too, unless the old one was poor: a cat right at the camera covers even the floor
            old = self.stuff.get(kind, (0, None))
            if like[0][0] > old[0] and (old[0] < 2000 or _alike(like[0][2], old[1])):
                self.stuff[kind] = like[0][0], like[0][2]
            usual = self.stuff[kind][1]
            for _, here, own in like:
                v, u = np.nonzero(here)
                box = np.s_[max(0, v.min() - grow):v.max() + grow, max(0, u.min() - grow):u.max() + grow]
                px, same = x[box], False
                for base in [usual] + [c for c in [own] + [o[2] for o in like[:3] if o[2] is not own] if _alike(c, usual)]:
                    k = px @ base / (base @ base)
                    left = px - k[..., None] * base
                    left = np.einsum("...i,...i", left, left)
                    same |= (k > 0.3) & (k < 2.5) & (left < (8 + 0.06 * np.linalg.norm(base) * k) ** 2)
                known[box] |= same & (cv2.dilate(here[box].astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0)
        return ~known

    def clear(self, points, margin=0.15):
        """For floor points (n, 2): True where the last picture shows the floor there, or the map's furniture, with nothing unknown in front."""
        f, (h, w) = self.frame, self.size
        out = np.zeros(len(points), bool)
        if f is None:
            return out
        for z in (0.10,) if self.stereo else (0.10, 0.20):
            # right beside the base the floor is below a base camera's picture, but a cat there would stick up into it
            p = np.c_[points, np.full(len(points), z)]
            zc = ((p - f.pos) @ f.R)[:, 2]
            uv = np.round(f.project(p)).astype(int)
            ok = (zc > (0.2 if z < 0.15 else 0.05)) & (uv[:, 0] >= 2) & (uv[:, 1] >= 2) & (uv[:, 0] < w - 2) & (uv[:, 1] < h - 2)
            if z > 0.15:
                ok &= ~inside
            inside = ok
            u, v = uv[ok].T
            seen = f.depth[v, u] if self.stereo else self.expect[v, u]
            out[ok] = (seen > zc[ok] - margin - self.slack * zc[ok] ** 2) & ((self.new if self.stereo else self.odd)[v, u] == 0) & ~self.me[v, u]
        return out

    def inside_furniture(self, points, z=0.10):
        """For floor points (n, 2): True where the map has something solid (boxes only) at that height."""
        m, d = self.b.bm, self.b.bd
        out = np.zeros(len(points), bool)
        for g in np.nonzero((m.geom_type == mujoco.mjtGeom.mjGEOM_BOX) & (m.geom_contype > 0) & ~self.mine[:m.ngeom])[0]:
            q = (np.c_[points, np.full(len(points), z)] - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
            out |= (np.abs(q) < m.geom_size[g]).all(1)
        return out

    def close(self):
        self.r.close(), self.ids.close()


class CatSight(CatWatch):
    """A CatWatch that looks. robot: an AhaRobotSim. on_frame(frame): called with each picture, for whatever else is to be
    followed in it. also: xy of something else worth having in the picture, such as a toy."""

    CELL, FRESH = 0.10, 2.5  # m; s for which floor seen to be empty counts as empty

    def __init__(self, eyes: FloorEyes, robot, rate=5.0, delay=0.15, on_frame=None, half=5.0, low: tuple[FloorEyes, ...] = (), fast=()):
        """low: more FloorEyes, on the base. The one in front sees under the arms, which hide the cat from the head when they
        reach out over it, and the floor right in front of the base. One at the back sees where the head can't turn to.
        fast: cat_detector.BoxEyes for the head and the low cameras. With them every look is theirs, and the comparison with the map is done MAP times a
        second, or MAP_LOST, one camera at a time (every time by the head if there is an on_frame, which wants its pictures)."""
        self.fast, self._map_t, self._map_k = fast, -1e9, 0
        self.eyes, self.robot, self.on_frame, self.also, self.low = eyes, robot, on_frame, None, low
        super().__init__(self._look, lambda: float(robot.d.time), rate=rate, delay=delay, noise=0.0, miss=0.0)
        self.every = 0.45 if fast else 1 / self.rate  # s: with a detector that misses the cat, between the looks that don't
        self._busy = False
        self._goal = self._spare = None
        self.lost_at = self.clock()  # since when it has been out of sight; None while it is seen
        self.turned, self._turn_at, self._want, self._maybe = 0, 0.0, None, None
        self.log = {"looks": 0, "seen": 0, "lost_times": 0, "lost_s": 0.0, "base_waits": 0, "seen_low_only": 0}
        self.a = [robot.m.actuator(n).id for n in ("head_pan", "head_tilt")]
        g = np.arange(-half, half, self.CELL) + self.CELL / 2
        self.cells = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        self.empty_at = np.full(len(self.cells), -1e9)
        self.filled = eyes.inside_furniture(self.cells)

    # ---- the head
    def _aim(self, xy, z=0.1):
        r = self.robot
        self._head(*head_angles(r.m, r.d, r.base_pose()[2], (*xy, z)))

    def leaves_head(self, move, *a, **k):
        """Do move(...), which turns the head to look at something else, without turning it back to the cat meanwhile."""
        self._busy = True
        try:
            return move(*a, **k)
        finally:
            self._busy = False

    def _head(self, pan, tilt):
        d = self.robot.d
        if self._busy:
            return
        self._goal = float(np.clip(pan, -1.57, 1.57)), float(np.clip(tilt, -0.9, 0.55))
        d.ctrl[self.a[0]], d.ctrl[self.a[1]] = self._clear_of_arms(*self._goal)

    HEAD_ROOM = 0.025  # m between the head and the arms. pitch_onepost's raised upper arm leaves 3 cm beside a head looking ahead

    def _clear_of_arms(self, pan, tilt):
        """The nearest way the head can look without touching an arm where the arms are now. A raised upper arm passes close
        by the head, and a head turned to the side sticks out further than one that looks ahead."""
        m, d = self.robot.m, self.robot.d
        if self._spare is None:
            self._spare = mujoco.MjData(m)
            ids = [m.body(n).id for n in ("link_head_pan", "link_head_tilt")]
            own = m.body_rootid[m.geom_bodyid] == m.body_rootid[ids[0]]
            solid = np.nonzero(own & (m.geom_contype != 0))[0]
            name = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
            self._hg = [g for g in solid if m.geom_bodyid[g] in ids]
            self._ag = [g for g in solid if name(g).startswith(("link_l", "link_r")) and "lift" not in name(g)]
            self._hq = [m.joint(f"joint_{n}").qposadr[0] for n in ("head_pan", "head_tilt")]
        s, best = self._spare, None
        for p in sorted((pan, *np.linspace(-1.5, 1.5, 21)), key=lambda p: abs(p - pan)):
            s.qpos[:] = d.qpos
            s.qpos[self._hq] = p, tilt
            mujoco.mj_kinematics(m, s)
            gap = min((mujoco.mj_geomDistance(m, s, h, a, 0.1, None) for h in self._hg for a in self._ag
                       if np.linalg.norm(s.geom_xpos[h] - s.geom_xpos[a]) < m.geom_rbound[h] + m.geom_rbound[a] + 0.1), default=0.1)
            if gap >= self.HEAD_ROOM:
                return p, tilt
            if best is None or gap > best[0]:
                best = gap, p
        return best[1], tilt

    # ---- one look
    def _look(self):
        t = self.clock()
        if self._goal is not None:  # the arms have moved since
            self._head(*self._goal)
        if self.fast:
            return self._pick(t, self._look_fast(t))
        found = self.eyes.look()
        clear = self.eyes.clear(self.cells)
        if not found or self.log["looks"] % 3 == 0:  # not every time while the head sees it, which saves computing
            under = []
            for e in self.low:
                under += e.look()
                clear |= e.clear(self.cells)
            if under and not found:
                found = under
                self.log["seen_low_only"] += 1
        for xy, *_ in found:  # one camera may look past what the other sees there
            clear &= np.linalg.norm(self.cells - xy, axis=1) > 0.3
        self.empty_at[clear] = t
        if self.on_frame is not None:
            self.eyes.frame.me = self.eyes.me
            self.on_frame(self.eyes.frame)
        return self._pick(t, found)

    MAP, MAP_LOST, GRACE = 1.5, 3.0, 0.6  # map comparisons a second while the detector sees the cat, and while it doesn't; s it may miss it before it counts as lost

    def _look_fast(self, t):
        """The detector on the head's picture and on one of the low ones, and now and then a comparison with the map."""
        found = self.fast[0].look()
        if len(self.fast) > 1:
            by_low = self.fast[1 + self.log["looks"] % (len(self.fast) - 1)].look()
            if by_low and not found:
                found = by_low
                self.log["seen_low_only"] += 1
        known = list(found)
        if t - self._map_t >= 1 / (5.0 if self.on_frame is not None else self.MAP if found else self.MAP_LOST) - 1e-3:
            self._map_t = t
            k = self._map_k  # twice the head, then one of the low ones
            which = [self.eyes if k % 3 or not self.low else self.low[k // 3 % len(self.low)]]
            if self.on_frame is not None and which[0] is not self.eyes:
                which.append(self.eyes)
            self._map_k += 1
            for e in which:
                more = e.look()
                clear = e.clear(self.cells)
                found = found + [o for o in more if all(np.linalg.norm(o[0] - k[0]) > 0.5 for k in known)]
                for xy, *_ in found:
                    clear &= np.linalg.norm(self.cells - xy, axis=1) > 0.3
                self.empty_at[clear] = t
                if e is self.eyes and self.on_frame is not None:
                    e.frame.me = e.me
                    self.on_frame(e.frame)
        for xy, *_ in known:  # the floor under the cat isn't empty, whenever that was seen
            self.empty_at[np.linalg.norm(self.cells - xy, axis=1) < 0.3] = -1e9
        return found

    def _pick(self, t, found):
        """Which of the things found is the cat, and where the head looks next."""
        gap = self.every
        self.log["looks"] += 1
        if found:
            last = self.xy
            if last is not None and t - self.seen[-1][0] < max(1.0, 2.5 * gap):  # the same one as before rather than a thicker new one
                found.sort(key=lambda o: np.linalg.norm(o[0] - last) - o[1])
            pick = found[0][0]
            if self.lost_at is not None:  # out of nowhere: believe it once it shows twice
                before, self._maybe = self._maybe, (t, pick)
                if before is None or t - before[0] > max(0.5, 1.6 * gap) or np.linalg.norm(pick - before[1]) > 0.8:
                    self._aim(pick)
                    return None
            self._maybe = None
            self.log["seen"] += 1
            self.lost_at, self.turned, self._last = None, 0, t
            self._aim(pick if self.also is None else 0.65 * pick + 0.35 * np.asarray(self.also)[:2])
            return pick
        if self.fast and self.lost_at is None and t - self._last < self.GRACE:
            return None
        if self.lost_at is None:
            self.lost_at, self._turn_at = t, t + max(0.6, 1.6 * gap)
            self.log["lost_times"] += 1
            if self.xy is not None:  # where it was heading
                self._aim(self.xy + 0.4 * np.clip(self.velocity, -2, 2))
        elif t >= self._turn_at:
            if self._want is not None and self.turned % 2:  # every other time, the way the robot wants to go
                self._aim(self._want)
                self._want = None
            else:
                self._head(SIDES[self.turned // 2 % len(SIDES)], -0.35)
            self.turned += 1
            self._turn_at = t + max(DWELL, 1.6 * gap)
        self.log["lost_s"] = round(self.log["lost_s"] + 1 / self.rate, 1)
        return None

    # ---- what may move while it is out of sight
    def _empty(self, points, share) -> bool:
        """Whether the floor at these points (n, 2) has just been seen with nothing on it."""
        n = int(round(np.sqrt(len(self.cells))))
        k = np.floor((np.asarray(points) - self.cells[0]) / self.CELL + 0.5).astype(int)
        ok = ((k >= 0) & (k < n)).all(1)
        k = np.clip(k, 0, n - 1)
        # no cat fits inside a cabinet, and its front hides the floor there from every camera
        return float((ok & (self.filled[k[:, 0] * n + k[:, 1]] | (self.clock() - self.empty_at[k[:, 0] * n + k[:, 1]] < self.FRESH))).mean()) >= share

    def base_unseen(self, v) -> float:
        """A creep, if the 40 cm of floor in front of where the base is going are seen to be empty. The first 15 cm
        can't be seen, and neither can its two corners; a cat there would stick out into what is."""
        r = self.robot
        if v is None or np.hypot(*v) < 0.02:  # turning on the spot, which it must be able to do to look behind itself
            return CREEP
        if np.hypot(*v) < 0.05:  # the drive asks for twice the distance per second, so these are its last 2.5 cm
            return 0.5 * CREEP
        x, y, yaw = r.base_pose()
        mid = np.array([x - 0.257 * np.cos(yaw), y - 0.257 * np.sin(yaw)])
        u = np.asarray(v, float) / np.hypot(*v)
        self._want = mid + 0.8 * u
        side = np.array([u, [-u[1], u[0]]])
        (x0, x1), (y0, y1) = variants.base_extent()  # with the cover, if it has one
        a = np.array([u @ [np.cos(yaw), np.sin(yaw)], u @ [-np.sin(yaw), np.cos(yaw)]])
        edge = min((x1 + 0.257 if a[0] > 0 else -x0 - 0.257) / max(abs(a[0]), 1e-6), (y1 if a[1] > 0 else -y0) / max(abs(a[1]), 1e-6))  # from the middle to its outline that way
        ok = any(self._empty(mid + np.stack(np.meshgrid(np.arange(edge + near, edge + 0.48, 0.1), np.arange(-0.35, 0.36, 0.1), indexing="ij"), -1).reshape(-1, 2) @ side, 0.7)
                 for near in (0.07, 0.17))  # the nearest row shows from the head only
        self.log["base_waits"] += not ok
        return CREEP if ok else 0.0

    def arms_unseen(self, points) -> float:
        """A creep for arms the cat would have to jump for, and for low ones if the floor round the hands is seen to be empty."""
        low = [p[:2] for p in points if p[2] < HIGH]
        if not low:
            return CREEP
        self._want = np.mean(low, 0)
        a = np.arange(0, 2 * np.pi, np.pi / 6)
        ring = np.concatenate([q * np.c_[np.cos(a), np.sin(a)] for q in (0.15, 0.35)])
        return CREEP if self._empty(np.concatenate([p + ring for p in low]), 0.6) else 0.0
