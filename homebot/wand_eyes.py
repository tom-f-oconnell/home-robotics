"""Finding a wand toy by camera: standing in its holder, in the robot's hand, and the toy on its string.

The robot knows its own wand: length, handle, string and colours come from the tool list (`features`, `looks`). The rod is
thinner than depth cameras see, so it is found as a line of its colour in the picture.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .robot import rot_about

UP = np.array([0, 0, 1.0])
SQUARE = np.radians(3)  # 1 sigma: how square to the furniture people put the holder down


def of_colour(rgb, colour, turn=18, grey=0.75, dark=40):
    """Mask of the pixels of a strong colour (r, g, b in 0..1): hue within `turn` degrees, at least `grey` of its saturation."""
    import cv2

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(int)
    h, s, _ = cv2.cvtColor(np.uint8([[np.asarray(colour) * 255]]), cv2.COLOR_RGB2HSV)[0, 0].astype(int)
    dh = np.abs((hsv[..., 0] - h + 90) % 180 - 90)
    return (dh <= turn // 2) & (hsv[..., 1] >= grey * s) & (hsv[..., 2] >= dark)


def line_of(mask, rng, near=2.0, tries=200, least=25):
    """The longest straight line of pixels in a mask: (n, 2) u, v pixels in order along it, or None."""
    v, u = np.nonzero(mask)
    if len(v) < least:
        return None
    p = np.c_[u, v].astype(float)
    best = None
    for _ in range(tries):
        a, b = p[rng.integers(len(p), size=2)]
        n = np.linalg.norm(b - a)
        if n < 10:
            continue
        t = (b - a) / n
        on = np.abs((p - a) @ [-t[1], t[0]]) < near
        if best is None or on.sum() > best[0]:
            best = on.sum(), on, a, t
    if best is None or best[0] < least:
        return None
    q = p[best[1]]
    return q[np.argsort((q - best[2]) @ best[3])]


def aim_head(world, xyz):
    """Turn the head to a point, pan and tilt from where the robot has its head, and wait."""
    from vision.aim import turn_head

    b, r = world.b, world.env.robot
    go = lambda: turn_head(r.ctrl, *head_angles(b.bm, b.bd, r.base_pose()[2], xyz))  # noqa: E731
    watch = getattr(r.guard, "watch", None)
    watch.leaves_head(go) if hasattr(watch, "leaves_head") else go()


def head_angles(m, d, yaw, xyz, down=np.radians(55)):
    """(pan, tilt) that put a point in the middle of the picture; the camera looks `down` at tilt 0.
    joint_head_pan turns to the right when positive."""
    v = np.asarray(xyz, float) - d.xpos[m.body("link_head_pan").id]
    pan = (yaw - np.arctan2(v[1], v[0]) + np.pi) % (2 * np.pi) - np.pi
    nod = m.body("link_head_tilt").id
    ahead = float(np.hypot(*m.body_pos[nod][:2]))  # the head nods about an axis this far in front of the one it turns about
    tilt = np.arctan2(-v[2], max(np.hypot(v[0], v[1]) - ahead, 0.05)) - down
    return float(np.clip(pan, -1.57, 1.57)), float(np.clip(tilt, -1.4, min(0.55, m.joint("joint_head_tilt").range[1])))


class WandFinder:
    """ctx.world.finders[item] = WandFinder(world, item, holder="wand_cup"): finds an upright wand in its holder. The height
    it stands at is known; where along the furniture and which way round are not. The holder's place on the map follows."""

    size = (1080, 1920)  # of the picture it wants: the rod is thin

    def __init__(self, world, item, holder=None, seed=0):
        self.w, self.item, self.holder = world, item, holder
        f = world.tools.get(item)["features"]
        self.colour, self.rod, self.r, self.tip = f["rod"]["colour"], f["rod"]["from"], f["rod"]["radius"], f["tip"]["pos"][2]
        self.rng = np.random.default_rng(seed)
        self.found, self.missed = False, 0

    def __call__(self, frames, item, guess):
        got = self._find(frames, item, guess)
        self.missed = 0 if got is not None else self.missed + 1
        self.found = got is not None or self.found and self.missed < 4  # after that it may be anywhere again
        return got

    def _find(self, frames, item, guess):
        from scipy.optimize import least_squares

        b = self.w.b
        f = self.w.marks().marks.line_up(b.bd, frames[0], b.at)  # the furniture it stands on shows how the camera is really turned
        px = line_of(of_colour(f.rgb, self.colour), self.rng, near=3.0, least=60)
        if px is None or np.linalg.norm(px[-1] - px[0]) < 0.08 * f.depth.shape[0]:
            return None
        h, w = f.depth.shape
        z = guess[0][2]
        ends = np.array([px[:5].mean(0), px[-5:].mean(0)])

        def rod(q):
            ax = np.array([q[2], q[3], 1.0])
            p = np.array([q[0], q[1], z])
            to = f.pos[:2] - p[:2]  # the near side of the rod is what shows where it goes into the handle
            return f.project(np.array([p + ax * self.rod + [*(self.r * to / np.linalg.norm(to)), 0], p + ax * self.tip]))

        flip = np.linalg.norm(rod([*guess[0][:2], 0, 0])[0] - ends[0]) > np.linalg.norm(rod([*guess[0][:2], 0, 0])[1] - ends[0])
        ends, px = (ends[::-1], px[::-1]) if flip else (ends, px)
        low = px[np.linalg.norm(px - ends[0], axis=1) < 0.4 * np.linalg.norm(ends[1] - ends[0])]  # above that the toy's weight bends the rod
        some = low[:: max(1, len(low) // 80)]
        inside = ((ends > 8) & (ends < [w - 8, h - 8])).all(1)
        known = self.found  # found before, so it can only be off by what the wheels slipped since
        lean = np.array([guess[0][0], guess[0][1]])

        behind = known and self._own_part_at(f, ends[0], ends[0] - ends[1])

        def res(q):
            a, b = rod(q)
            t = (b - a) / max(np.linalg.norm(b - a), 1e-6)
            e = (np.array([a, b]) - ends) @ t
            if known:  # behind the robot's hand, and at the top behind the string, it may well go on further
                e *= [0.02 if behind and e[0] < 0 else 1, 0.02 if e[1] > 0 else 1]
            return np.r_[(some - a) @ [-t[1], t[0]] / 2 / np.sqrt(len(some) / 20), e * inside / [1, 40], np.array(q[2:]) / 0.03, (np.array(q[:2]) - lean) / 0.03 * known]  # it leans a little in its holder

        fits = [least_squares(res, [*lean, 0, 0], x_scale=[0.01, 0.01, 0.01, 0.01], loss="soft_l1")] if known else [
                least_squares(res, [guess[0][0] + dx, guess[0][1] + dy, 0, 0], x_scale=[0.01, 0.01, 0.01, 0.01], loss="soft_l1")
                for dx in (-0.3, 0, 0.3) for dy in (-0.1, 0.1)]
        fit = min(fits, key=lambda o: o.cost)
        self.cost, self.fit = fit.cost, fit.x
        if fit.cost > 30 or not (inside[0] or known):  # the low end is what the hand goes by
            return None
        if known and np.linalg.norm(fit.x[:2] - lean) > 0.06:
            return None
        pos, R = np.array([fit.x[0], fit.x[1], z]), guess[1]
        self.by_rod = pos
        return self._holder(f, pos) if self.holder else (pos, R)

    def _own_part_at(self, f, px, way) -> bool:
        """Whether a part of the robot itself is in the picture right where the rod seems to end, so that it may only be hidden."""
        m, d = self.w.b.bm, self.w.b.bd
        head = m.body("link_head_tilt").id
        t = way / max(np.linalg.norm(way), 1e-6)
        n, hit = np.array([-t[1], t[0]]), np.zeros(1, np.int32)
        for ray in f.rays(np.array([px + a * t + b * n for a in (4, 12) for b in (-12, 0, 12)])):
            if mujoco.mj_ray(m, d, f.pos, ray, None, 1, head, hit) >= 0 and m.body_rootid[m.geom_bodyid[hit[0]]] == m.body_rootid[head]:
                return True
        return False

    def _holder(self, f, pos):
        """The holder stands under the wand, more or less square to the furniture. Its edges show exactly where."""
        b = self.w.b
        k = b.bm.body(self.holder).id
        yaw0 = np.radians(self.w.tools.get(self.item)["location"].get("yaw_deg", 0.0))
        yaw = np.arctan2(b.bd.xmat[k][3], b.bd.xmat[k][0])
        b.believe(self.holder, *(pos[:2] - b.bd.xpos[k][:2]), yaw0 - yaw)
        try:
            fix = self.w.marks().marks.find_thing(b.bd, f, self.holder, (0.015, 0.015, SQUARE))
        except IndexError:  # none of its tries found enough edges
            fix = None
        self.fix = fix
        if fix and fix.sure:
            b.believe(self.holder, fix.x, fix.y, fix.turn)
            pos, yaw0 = pos + [fix.x, fix.y, 0], yaw0 + fix.turn
        return pos, rot_about(UP, yaw0)


class WandInHand:
    """Follows the held wand and its toy in the head camera's pictures: on_frame(frame).

    Between two fingers the wand turns about the line from one to the other when the cat pulls, so that angle is what the
    picture corrects. The toy is small: one picture gives the direction, and the floor or the string's length the distance.
    world.pose(item) and world.pose(toy) then answer with what was seen. `toy_age`: s since the toy was last seen."""

    def __init__(self, world, item, seed=0):
        self.w, self.item = world, item
        f = world.tools.get(item)["features"]
        self.rod, self.tip, self.string, self.toy = f["rod"], float(f["tip"]["pos"][2]), float(f["string_m"]), f["toy"]
        self.toy_colour, self.toy_r = f["toy_looks"]["colour"], f["toy_looks"]["radius"]
        self.rng = np.random.default_rng(seed)
        self.toy_seen = -1e9
        self.log = {"pictures": 0, "rod": 0, "toy": 0}
        self.k, self.kt = world._nth(item), world.b.nth[world.m.body(self.toy).id]

    ANGLES = np.radians(np.arange(-60, 60.1, 1.5))  # that it may have turned to between the fingers
    TEMP, CAP, SLIP = 4.0, 8.0, 0.02  # how little one picture says, its errors being much like those of the one before
    rest = None  # how the hand first held it

    @property
    def toy_age(self):
        return float(self.w.b.d.time) - self.toy_seen

    def __call__(self, frame):
        b = self.w.b
        if self.k not in b.grip:
            self.rest = None
            return
        self.log["pictures"] += 1
        self.log["rod"] += self._rod(frame)
        p, R = self.w.pose(self.item)
        tip = p + R[:, 2] * self.tip
        b.child.pop(self.kt, None)  # it hangs on a string and no longer moves as one with the rod
        got = self._toy(frame, tip)
        if got is not None:
            self.toy_seen = self.w.seen[self.toy] = float(b.d.time)
            self.log["toy"] += 1
        else:
            last = b.get(self.kt)[0]
            far = np.linalg.norm(last - tip) - self.string
            if self.toy_age > 1.5 or far > 0.1:  # hidden for long, or it must have come along: under the tip
                got = tip - [0, 0, min(self.string, tip[2] - self.toy_r)]
                away = got - (p + R[:, 2] * ((got - p) @ R[:, 2]))  # beside the rod, not in it, when that stands upright
                if np.linalg.norm(away) < 0.05:
                    got = got + 0.05 * R[:, 1]
        if got is not None:
            b.put(self.kt, got, np.eye(3))
            b._places()

    def _rod(self, f) -> bool:
        """How likely is each angle the rod may have turned to between the fingers? The picture must show rod all along where
        it would be, except behind the robot's arms, and none beside it or further on. One picture hardly tells towards the
        camera from away, and a pull on the string bends the rod, so what earlier pictures said still counts."""
        if self.k in self.w.b.grip and self.rest is None:
            c, H = self.w.b._hand(self.w.b.grip[self.k][0])
            p, R = self.w.pose(self.item)
            self.rest = H.T @ (p - c), H.T @ R
            self.odds = -0.5 * (self.ANGLES / 0.1) ** 2
        if self.careful is not None:
            got = self.measure(f)
            if got is not None:
                self.careful.append(got)
            return got is not None
        if self.frames is None and (self.settled or hasattr(f, "me") and float(self.w.b.d.time) - self._large_at < self.EVERY):
            return False
        cost = self._cost(self._larger(f))
        if cost is None:
            return False
        if self.frames is not None:
            self.frames.append(cost)
            return True
        got = np.array([cost(q) for q in self.ANGLES])
        if np.isnan(got).all() or np.nanmin(got) > 6.0:
            self.misfits += 1
            return False
        self.misfits = 0
        got = np.where(np.isnan(got), np.nanmax(got), got)
        # it may have slipped a little since, or, rarely, a lot
        was = np.exp(self.odds - self.odds.max())
        was = np.convolve(np.pad(was, 1, mode="edge"), [self.SLIP, 1 - 2 * self.SLIP, self.SLIP], "valid")
        was = was / was.sum() + 1e-4
        self.odds = np.log(was) - np.minimum(got - got.min(), self.CAP) / self.TEMP
        near = np.abs(self.ANGLES - self.ANGLES[self.odds.argmax()]) < 0.08
        like = np.exp(self.odds[near] - self.odds.max())
        c, H = self.w.b._hand(self.w.b.grip[self.k][0])
        p, R = self._turned(float((like * self.ANGLES[near]).sum() / like.sum()))
        self.w.b.put(self.k, c + H @ p, H @ R)
        return True

    LARGE, EVERY = (720, 1280), 0.5  # its size, and s between two of them, except when the head is kept on the rod for it
    _large_at = -1e9

    def _larger(self, f):
        """The same view, in colour only, with more pixels. In the cat watch's 640 x 360 the rod's thin end drops out, and a rod that looks
        shorter seems to point more towards the camera or away from it: up to 20 degrees off, against 2 with the larger one."""
        import cv2

        if f.depth.shape[0] >= self.LARGE[0]:
            return f
        cam = self.w.camera("head_cam", self.LARGE)
        for r in (cam.r, cam.ids):  # shadows take most of the time, and the rod's colour doesn't need them
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        g = self.w.see("head_cam", self.LARGE)
        self._large_at = float(self.w.b.d.time)
        me = getattr(f, "me", None)
        g.me = None if me is None else cv2.resize(me.astype(np.uint8), self.LARGE[::-1], interpolation=cv2.INTER_NEAREST) > 0
        return g

    def _cost(self, f):
        """A function of (turn, lean) in rad that says how badly a rod lying so in the hand would fit this picture (px of a 640 x 360 one), or None
        if the picture shows no rod."""
        import cv2

        mask = of_colour(f.rgb, self.rod["colour"])
        k = mask.shape[0] / 360  # all limits are in pixels of a 640 x 360 picture
        px = line_of(mask, self.rng, near=3.0 * k, tries=60, least=15 * k)
        if px is None:
            return None
        h, w = mask.shape
        on = np.ones((h, w), np.uint8)
        u, v = px.astype(int).T
        on[v, u] = 0
        far = cv2.distanceTransform(on, cv2.DIST_L2, 3)  # px to the nearest bit of rod
        me = getattr(f, "me", None)
        px = px[:: max(1, len(px) // 40)]
        c, H = self.w.b._hand(self.w.b.grip[self.k][0])
        along = np.linspace(self.rod["from"], self.tip, 24)
        weight = np.linspace(1.5, 0.5, 24)  # its end bends

        def cost(q, lean=0.0):
            p, S = self._turned(q, lean)
            pts = c + H @ p + np.outer(along, H @ S[:, 2])
            if ((pts - f.pos) @ f.R)[:, 2].min() < 0.1:
                return np.nan
            uv = f.project(pts)
            i, j = np.round(uv).astype(int).T
            show = (i >= 3) & (j >= 3) & (i < w - 3) & (j < h - 3)
            if me is not None:
                show[show] = ~me[j[show], i[show]]
            if show.sum() < 5:
                return np.nan
            miss = np.average(np.minimum(far[j[show], i[show]] / k, 12), weights=weight[show])
            e, t = uv[0], uv[-1] - uv[0]
            s = np.clip((px - e) @ t / max(t @ t, 1e-6), 0, 1)
            return miss + np.minimum(np.linalg.norm(px - e - s[:, None] * t, axis=1) / k, 12).mean()

        return cost

    CLEARLY = 1.5  # px
    settled = False  # measured, and nothing pulls on it any more: single pictures of a rod up beside the head would only spoil it
    misfits = 0  # pictures in a row that show a rod, but not where any small turn would put it
    unsure = False  # the last survey fitted two ways nearly as well
    frames = None  # a list while the head is kept on the lowered rod

    def survey(self) -> bool:
        """Work out (turn, lean) anew, whatever was believed, from the pictures taken since `frames` was made a list."""
        got, self.frames, self.misfits = self.frames or [], None, 0
        if len(got) < 2 or self.k not in self.w.b.grip:
            return False

        def total(q, lean, of=got):
            v = [g(q, lean) for g in of]
            return 99.0 if np.isnan(v).any() else float(np.mean(v)) + 0.5 * (lean / 0.3) ** 2 + 0.2 * (q / 0.5) ** 2

        def finest(tries, n=8):
            """The best of the n most promising tries, each followed downhill."""
            out = []
            for _, q, a in sorted(tries)[:n]:
                best = (total(q, a), q, a)
                for step in (2.0, 1.0, 1.0, 0.5):
                    best = min((total(best[1] + i, best[2] + j), best[1] + i, best[2] + j) for i in np.radians([-step, 0, step]) for j in np.radians([-step, 0, step]))
                out.append(best)
            return min(out)

        # 2 degrees apart: with 4 the right answer was stepped over (2 degrees off is 8 px at the far end). A few pictures do for that
        few = got[:: max(1, len(got) // 8)]
        tries = [(total(q, a, few), q, a) for q in np.radians(np.arange(-64, 65, 2)) for a in np.radians(np.arange(-32, 33, 2))]
        best, near = finest(tries), finest([t for t in tries if max(abs(t[1]), abs(t[2])) < np.radians(9)])
        # towards the camera and away look much alike, so what was believed stands unless something else fits clearly better
        self.gain = near[0] - best[0]
        self.unsure = 0.4 < self.gain < self.CLEARLY
        if self.gain < self.CLEARLY:
            best = near if near[0] < 90 else best
        self.fit = best
        if best[0] > 6.0:
            return False
        c, H = self.w.b._hand(self.w.b.grip[self.k][0])
        self.rest = self._turned(best[1], best[2])
        self.odds = -0.5 * (self.ANGLES / 0.1) ** 2
        self.w.b.put(self.k, c + H @ self.rest[0], H @ self.rest[1])
        self.w.b._places()
        return True

    careful = None  # a list while the head is kept on the raised rod: every picture's (turn, lean) goes there

    def measure(self, f):
        """(turn between the fingers, lean to the side) in rad, from where the rod's tip shows in one picture, or None if it doesn't.
        For a rod with nothing pulling on it. Seen from the head a raised rod leans away from it or towards it, and only its tip shows
        how much. A lean to the side has to be worked out with it, or the two get mixed up."""
        from scipy.optimize import least_squares

        mask = of_colour(f.rgb, self.rod["colour"])
        px = line_of(mask, self.rng, near=3.0, tries=60, least=15)
        if px is None:
            return None
        h, w = mask.shape
        ends = np.array([px[:3].mean(0), px[-3:].mean(0)])
        c, H = self.w.b._hand(self.w.b.grip[self.k][0])

        def at(q):
            p, S = c + H @ self._turned(*q)[0], H @ self._turned(*q)[1]
            return f.project(p + np.outer([self.rod["from"], self.tip], S[:, 2]))

        a, b = at((0.0, 0.0))
        tip = ends[int(np.linalg.norm(ends[1] - a) > np.linalg.norm(ends[0] - a))]  # the end further from the hand
        if not ((tip > 6) & (tip < [w - 6, h - 6])).all():
            return None
        some = px[:: max(1, len(px) // 30)]

        def off(q):
            a, b = at(q)
            t = (b - a) / max(np.linalg.norm(b - a), 1e-6)
            return np.r_[(some - a) @ [-t[1], t[0]] / 3, b - tip, q[1] / 0.05]

        fit = min((least_squares(off, (q, 0.0), loss="soft_l1", bounds=([-1.0, -0.3], [1.0, 0.3])) for q in (-0.5, 0.0, 0.5)), key=lambda o: o.cost)
        return fit.x if fit.cost < 20 else None

    def _turned(self, q, lean=0.0):
        """The wand in the hand's frame, turned from how the hand first held it: about the line from finger to finger (the hand's y),
        and to the side."""
        p0, R0 = self.rest
        T = rot_about(np.array([0, 1.0, 0]), q)
        if lean:
            n = np.cross([0, 1.0, 0], T @ R0[:, 2])
            T = rot_about(n / np.linalg.norm(n), lean) @ T
        return T @ p0, T @ R0

    def settle(self) -> bool:
        """Take over what the careful pictures said, if enough of them agree."""
        got, self.careful = np.array(self.careful or []), None
        if len(got) < 3 or self.k not in self.w.b.grip:
            return False
        # the swinging string hides the thin tip in many pictures. Then the rod looks shorter, as if it leaned further away
        got = got[got[:, 0] > got[:, 0].max() - 0.06]
        if len(got) < 3 or got.std(axis=0).max() > np.radians(1.5):  # close to the head they can lie 4 to 28 degrees apart
            return False
        c, H = self.w.b._hand(self.w.b.grip[self.k][0])
        self.rest = self._turned(*np.median(got, axis=0))
        self.odds = -0.5 * (self.ANGLES / 0.1) ** 2
        self.w.b.put(self.k, c + H @ self.rest[0], H @ self.rest[1])
        self.w.b._places()
        return True

    def _toy(self, f, tip):
        import cv2

        mask = of_colour(f.rgb, self.toy_colour, turn=24, grey=0.6).astype(np.uint8)
        n, _, st, mid = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best = None
        for i in range(1, n):
            if st[i, 4] < 3:
                continue
            ray = f.rays(mid[i][None])[0]
            ray = ray / np.linalg.norm(ray)
            spot = None
            if ray[2] < -0.02:
                q = f.pos + ray * (self.toy_r - f.pos[2]) / ray[2]
                spot = q if np.linalg.norm(q - tip) < self.string * 1.1 else None
            if spot is None:  # in the air: as near as the ray comes to hanging straight down
                hang = tip - [0, 0, self.string]
                q = f.pos + ray * max(0.1, (hang - f.pos) @ ray)
                spot = q if np.linalg.norm(q - tip) < self.string * 1.2 else None
            if spot is None:
                continue
            want = 3.1 * (self.toy_r * f.f / max((spot - f.pos) @ f.R[:, 2], 0.1)) ** 2
            if st[i, 4] > 4 * want + 6:  # far too big for it
                continue
            if best is None or st[i, 4] > best[0]:
                best = st[i, 4], spot
        return None if best is None else best[1]
