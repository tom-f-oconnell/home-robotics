"""Practice with one dish at a time: move it to another place on the counter, into the
dishwasher rack, to another place in the rack, or back out. Each put-down is the next start,
so nobody has to reset anything.

The session is told what the dish is (sizes as in sim/dish_unloading/items.py; measure the
real one). On the counter its place is found in the head camera's picture with robot/vision.
In the rack, where a detector gets lost among the wires, the robot goes by where it put the
dish and checks that the depth picture agrees.

A grasp is a hand pose in the dish's own frame, so the same description serves for picking it
up in one place and putting it down in another. Start with plastic or cheap dishes.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import see
from .record import GOOD
from .session import Grasp, NeedsPerson

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "robot" / "aharobot", REPO / "sim" / "dish_unloading"):
    sys.path.insert(0, str(p))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # before vision imports huggingface_hub; see robot/vision/detector.py
import grasping as g  # noqa: E402
from dish_unloading import scene  # noqa: E402
from dish_unloading.items import CUTLERY, ITEM_TYPES  # noqa: E402

Z = np.array([0.0, 0, 1])
KIND_RACK = {"plate": "lower", "hollow": "upper", "cutlery": "lower"}


@dataclass
class Move:
    src: str
    dst: str
    start: tuple  # believed pose of the dish (position, rotation)
    goal: tuple  # where it should go; for round dishes any turn about its axis will do

    def saved(self):
        return dict(src=self.src, dst=self.dst, start=self.start, goal=self.goal)


def spin(R, a):
    return R @ g.rot_about([0, 0, 1], a)


def surface(item, n=16):
    """Points on the dish's surface with outward normals (own frame), for checking a depth
    picture against where the dish should be."""
    s = ITEM_TYPES[item]
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = np.c_[np.cos(a), np.sin(a), 0 * a]
    if s.kind == "plate":
        r, t = s.dims
        p = np.concatenate([np.concatenate([k * r * c + [0, 0, z] for k in (0.4, 0.7, 0.95)]) for z in (-t / 2, t / 2)])
        return p, np.repeat([[0, 0, -1.0], [0, 0, 1.0]], len(p) // 2, 0)
    if s.kind == "hollow":
        rb, rt, h, _ = s.dims
        p = np.concatenate([(rb + (rt - rb) * k) * c + [0, 0, k * h] for k in (0.2, 0.4, 0.6, 0.8)])
        return p, np.tile(c, (4, 1))
    return np.zeros((0, 3)), np.zeros((0, 3))


def agrees(fr, item, pose, tol=0.015):
    """(share of the dish's visible surface that the depth picture finds where it should be,
    how many points could be judged). Points hidden behind something nearer don't count."""
    p, n = surface(item)
    if not len(p):
        return 0.0, 0
    pos, R = pose
    p, n = p @ R.T + pos, n @ R.T
    facing = ((fr.pos - p) * n).sum(1) > 0.2 * np.linalg.norm(fr.pos - p, axis=1)
    p = p[facing]
    uv = np.round(fr.project(p)).astype(int)
    h, w = fr.depth.shape
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    p, uv = p[ok], uv[ok]
    if not len(p):
        return 0.0, 0
    want = (p - fr.pos) @ fr.R[:, 2]
    got = fr.depth[uv[:, 1], uv[:, 0]]
    seen = (got > 0) & (got > want - 0.04)
    return (float((np.abs(got - want)[seen] < tol).mean()) if seen.any() else 0.0), int(seen.sum())


def rolled(fr, item, pose, tol=0.03):
    """A plate can roll along its slot. Looks for it up to 18 cm either way: (share, points,
    pose there); other dishes are only checked where they should be."""
    share, n = agrees(fr, item, pose, tol)
    if ITEM_TYPES[item].kind != "plate" or abs(pose[1][2, 2]) > 0.7:
        return share, n, pose
    along = np.cross(pose[1][:, 2], Z)
    along /= np.linalg.norm(along)
    best = (share, n, pose)
    for d in sorted(np.arange(-0.18, 0.181, 0.015), key=abs):
        q = pose[0] + d * along, pose[1]
        s, k = agrees(fr, item, q, tol)
        if k >= 8 and s > best[0] + 0.05:
            best = (s, k, q)
    return best


class Dishes:
    name = "dishes"
    drives = True
    carry_heights = (1.15, 1.05, 1.25, 1.35)  # m, of the hand while driving; the first that the arm can do
    clear_height = 0.25  # above the counter, for swinging an arm out over the dish
    max_reach_checks, max_reach_s = 48, 600.0  # then give up on this move; the time is only a last resort
    seconds = dict(reach=1.8, down=1.4, lift=1.5, carry=1.8)
    short_ok = 0.012
    slip_mm = 2.0
    release_opening = 0.08

    def __init__(self, home, robot, item, find=None, candidates=48):
        self.home, self.robot, self.item, self.n = home, robot, item, candidates
        self.spec = ITEM_TYPES[item]
        self.kind = self.spec.kind
        self.counter = home.stations["counter"]
        self.places = home.options.get("places", ["counter", "rack"])
        self.look_from = tuple(home.options.get("look_from", home.base))
        self.find = find or Finder(self.counter)
        rng = np.random.default_rng(0)
        self.slots = rack_poses(item, home) if "rack" in self.places else []
        rng.shuffle(self.slots)
        self.reset()

    def reset(self):
        self.at = None  # (place, pose) where the robot believes the dish is
        self.blocked = 0
        self.trouble = None
        self.way_back = None

    # ------------------------------------------------------------------ where is it, where to
    def next_move(self, rng):
        r = self.robot
        if self.trouble:
            raise NeedsPerson(self.trouble)
        if not self._go_look():
            raise NeedsPerson("the robot can't get to where it looks at the counter from")
        fr = r.look("head")
        if self.blocked >= 4:
            raise NeedsPerson(f"no way found to pick up or put down the {self.item} from here; move it")
        if self.at is None or self.at[0] == "counter":
            pose = self.find(fr, self.item)
            if pose is None:
                raise NeedsPerson(f"the {self.item} is not on the counter as far as the camera can tell, nor where it was meant to go; put it on the counter")
            self.at = ("counter", pose)
        dst = str(rng.choice(self.places)) if not self.blocked % 2 else self.places[0]  # no way found: try the easiest place
        src, start = self.at
        return Move(src, dst, start, self._goal(dst, start, rng))

    def _go_look(self):
        r = self.robot
        # if there is no direct way back, go the way it came
        return r.drive(self.look_from) or (self.way_back is not None and r.drive(self.way_back) and r.drive(self.look_from))

    def gave_up(self, move):
        self.blocked += 1

    def _goal(self, dst, start, rng):
        if dst == "rack":
            free = [s for s in self.slots if np.linalg.norm(s[0] - start[0]) > 0.03] or self.slots
            return free[int(rng.integers(len(free)))]
        c = self.counter
        upright = self.kind == "hollow"
        z = c.floor + (self.spec.dims[1] / 2 if self.kind == "plate" else 0.0 if upright else 0.006)
        if self.kind == "plate":  # over the counter's front edge, where fingers can get under it
            m = self.spec.dims[0]
            xy = np.array([rng.uniform(c.lo()[0] + m, c.hi()[0] - m), c.lo()[1] + m - self.overhang])
        else:
            m = np.minimum(0.06 if upright else 0.12, np.asarray(c.size) / 2 - 0.01)
            xy = rng.uniform(c.lo() + m, c.hi() - m)
        a = rng.uniform(-0.4, 0.4)
        return np.r_[xy, z], g.rot_about([0, 0, 1], a)

    overhang = 0.08  # m a plate sticks out over the counter's edge

    # ------------------------------------------------------------------ grasps
    def grasps(self, frame, move, rng):
        r = self.robot
        pos, R = move.start
        out = []
        for _ in range(self.n):
            c = self._one(rng, R, move)
            if c is None:
                continue
            rel_p, rel_R, opening, features, pre = c
            pick = (pos + R @ rel_p, R @ rel_R)
            if move.src == "counter" and pick[1][1, 2] < -0.3:
                continue  # pointing back at the counter's front edge: the robot would have to stand behind it
            back = lambda q, d: (q[0] - d * q[1][:, 2], q[1])  # noqa: E731
            a = rng.uniform(0, 2 * np.pi) if self.kind != "cutlery" and not self.spec.handle and move.dst == "rack" else 0.0
            gp, gR = move.goal[0], spin(move.goal[1], a)
            put = (gp + gR @ rel_p + 0.006 * Z, gR @ rel_R)
            over = (put[0] + 0.12 * Z, put[1])
            features |= dict(to_rack=float(move.dst == "rack"), from_rack=float(move.src == "rack"))
            first = back(pick, pre) if move.src == "counter" or pick[1][2, 2] > -0.5 else (pick[0] + pre * Z, pick[1])
            way = [first, pick]
            if move.src == "counter" and self.kind != "cutlery" and first[0][2] < self.counter.floor + self.clear_height:
                # come down beside the dish: swinging the arm out low knocks it over
                way.insert(0, (np.r_[first[0][:2], self.counter.floor + self.clear_height], first[1]))
            out.append(Grasp("right" if rng.random() < 0.7 else "left", way, (pick[0] + 0.14 * Z, pick[1]), [over, put],
                             float(min(opening, r.max_opening)), features, dict(rel=[rel_p, rel_R], goal=[gp, gR])))
        return out

    def _one(self, rng, R, move):
        """One possible grasp in the dish's own frame: (position, rotation, opening, features, approach distance)."""
        s, maxo = self.spec, self.robot.max_opening
        if self.kind == "plate":
            rad, t = s.dims
            deep = rng.uniform(0.02, 0.075)
            # which part of the rim: the one hanging over the counter's edge, or the top one in the rack
            want = -np.array([0, 1.0, 0]) if move.src == "counter" else Z
            e = R.T @ want
            e[2] = 0
            a = np.arctan2(e[1], e[0]) + rng.uniform(-0.25, 0.25)
            e = np.array([np.cos(a), np.sin(a), 0])
            tilt = rng.uniform(-0.06, 0.06)  # wider than this, the plate turns in the fingers and misses its slot
            F = g.rot_about(np.cross(e, Z), tilt) @ g.tcp_frame(-e, Z)
            return e * (rad - deep), F, 0.05, dict(deep=deep, tilt=abs(tilt), off_centre=abs(float(a - np.arctan2(*(R.T @ want)[[1, 0]])))), 0.10
        if self.kind == "hollow":
            rb, rt, h, _ = s.dims
            if 2 * rt + 0.012 > maxo:  # too wide to go round (a bowl): pinch the rim, one finger inside
                a, deep = rng.uniform(0, 2 * np.pi), rng.uniform(0.012, 0.045)
                e = np.array([np.cos(a), np.sin(a), 0])
                return e * (rt - 0.006) + [0, 0, h - deep], g.tcp_frame(-Z, e), 0.06, dict(deep=deep, rim=1.0), 0.10
            up = rng.uniform(0.30, 0.75)
            a = rng.uniform(-np.pi, np.pi)
            past = rng.uniform(-0.01, 0.02)  # how far past the middle the fingertips go
            e = np.array([np.cos(a), np.sin(a), 0])  # the way the hand points
            # 1: along the handle, the fingers close clear of it; -1: one finger closes beside it
            # and turns the mug a little; in between a finger lands on it and the grip is loose
            handle = float(np.cos(2 * a)) if s.handle else 0.0
            if s.handle and -0.7 < handle < 0.3:
                return None
            tilt = rng.uniform(0.0, 0.35)  # hand coming slightly from above
            F = g.tcp_frame(np.cos(tilt) * e - np.sin(tilt) * Z, np.cross(e, Z))
            return past * e + [0, 0, up * h], F, min(maxo, 2 * rt + 0.035), dict(up=up, past=past, tilt=tilt, handle=handle), 0.12
        L = s.dims[0]
        along, tilt, deep = rng.uniform(-0.42, 0.10), rng.uniform(-0.15, 0.15), rng.uniform(-0.004, 0.006)
        F = g.rot_about([0, 1, 0], tilt) @ g.tcp_frame(-Z, [0, 1.0, 0])
        return np.array([along * L, 0, 0.004 - deep]), F, 0.045, dict(along=along, tilt=abs(tilt), deep=deep), 0.10

    # ------------------------------------------------------------------ checks
    def width(self):
        """Opening (mm) the hand should be left with, holding this dish properly."""
        s = self.spec
        if self.kind == "plate":
            return 1000 * s.dims[1]
        if self.kind == "hollow":
            return 1000 * 2 * s.dims[0] if 2 * s.dims[1] + 0.012 <= self.robot.max_opening else 1000 * s.dims[3]
        return 5.0

    def in_hand(self, frame, gr, robot, ev, when):
        gap = 1000 * robot.opening(gr.hand)
        if gap < max(1.5, 0.35 * self.width()):
            return False, f"fingers {gap:.1f} mm apart, too close for a {self.item}"
        if self.kind == "hollow" and gap > self.width() + 15:  # across the handle: it tips or turns when let go
            return None, f"fingers {gap:.1f} mm apart, too far for a {self.item} held round its body"
        p, R = robot.hand_pose(gr.hand)
        rel_p, rel_R = gr.info["rel"]
        pose = p - R @ rel_R.T @ rel_p, R @ rel_R.T
        share, n = agrees(frame, self.item, pose, tol=0.02)
        ev[f"seen_{when}"] = [round(share, 2), n]
        if self.item == "glass" or self.kind == "cutlery" or n < 8:
            return True, f"fingers {gap:.1f} mm apart (nothing the depth camera could confirm)"
        if share < 0.35:
            return None, f"fingers {gap:.1f} mm apart, but the {self.item} isn't seen where it should be ({share:.0%} of {n} points)"
        return True, f"fingers {gap:.1f} mm apart, {share:.0%} of {n} points where expected"

    def held_otherwise(self, gr, move, hand):
        """The fingers closed short of where they were meant to: work out how the dish sits in the
        hand from where the hand really was, or it is looked for in the wrong place later."""
        (p, R), (pos, Rd) = hand, move.start
        gr.info["rel"], gr.info["held_otherwise"] = [Rd.T @ (p - pos), Rd.T @ R], True

    def stuck(self, frame, gr, robot, ev):
        return False

    def settle(self, outcome, before, after, gr, move, ev, flags):
        """Look at where it should be now (the robot is back where it looks from)."""
        r = self.robot
        self.way_back = gr.bases[0]
        self._go_look()
        fr = r.look("head")
        rel_goal = gr.info["goal"]
        self.now = None
        good = outcome == GOOD
        if good and move.dst == "rack":
            if gr.info.get("held_otherwise"):  # then it also stands otherwise: where the hand let go of it
                (p, R), (rel_p, rel_R) = gr.info["let_go_at"], gr.info["rel"]
                rel_goal = p - R @ rel_R.T @ rel_p, R @ rel_R.T
                ev["off_goal_mm"] = round(1000 * float(np.linalg.norm(rel_goal[0] - gr.info["goal"][0])), 1)
                if ev["off_goal_mm"] > 30:
                    flags.add("doubtful")
            share, n, there = rolled(fr, self.item, rel_goal)
            ev["rolled_mm"] = round(1000 * float(np.linalg.norm(there[0] - rel_goal[0])), 1)
            ev["seen_in_rack"] = [round(share, 2), n]
            if n < 8 or self.item == "glass" or self.kind == "cutlery":
                flags.add("doubtful")
            elif share < 0.4:
                return "misplaced"
            elif share < 0.7:  # leaning, or in the next slot
                flags.add("doubtful")
            self.now = ("rack", there)
            return outcome
        if move.src == "rack" and outcome in ("missed", "out_of_reach", "stopped"):
            share, n = agrees(fr, self.item, move.start, tol=0.03)
            if share >= 0.4:
                self.now = self.at  # still where it was
                return outcome
        found = self.find(fr, self.item)
        if found is None:
            if good:
                flags.add("doubtful")
                self.now = None
            return outcome
        self.now = ("counter", found)
        if good:
            ev["off_goal_mm"] = round(1000 * float(np.linalg.norm(found[0][:2] - rel_goal[0][:2])), 1)
            axis = 0 if self.kind == "cutlery" else 2
            ev["tipped_deg"] = round(float(np.degrees(np.arccos(np.clip(found[1][:, axis] @ rel_goal[1][:, axis], -1, 1)))), 1)
            if ev["tipped_deg"] > 40 and self.kind == "hollow":
                return "misplaced"
            if ev["off_goal_mm"] > 80:
                return "misplaced"
            if ev["off_goal_mm"] > 30:
                flags.add("off_target")
        return outcome

    def finished(self, outcome, gr, move, after):
        self.blocked = 0
        self.at = self.now
        if self.at is not None and self.at[0] == "counter" and self.kind == "hollow" and self.at[1][1][2, 2] < 0.7:
            self.at = None
            self.trouble = f"the {self.item} is lying on its side or upside down; stand it up"


class Finder:
    """Finds a known dish on the counter in one picture.

    empty=None: robot/vision's detector, trained on real photos. It needs a GPU to be quick.
    empty=Frame: a picture from the same spot with the counter empty; what has changed since is
    the dish. Quick and needs no network, but the robot must stand where it stood then, so
    take a new one whenever the light or the counter changes. Falls back on the detector."""

    def __init__(self, counter, empty=None):
        self.c, self.empty = counter, empty

    def region(self, fr, shape):
        lo, hi, z = self.c.lo(), self.c.hi(), self.c.floor
        uv = fr.project([[x, y, zz] for x in (lo[0], hi[0]) for y in (lo[1] - 0.09, hi[1]) for zz in (z, z + 0.13)])
        return np.clip(np.r_[uv.min(0) - 10, uv.max(0) + 10], 0, [shape[1], shape[0]] * 2).astype(int)

    def changed(self, fr):
        """Outline of what is new since the empty picture, leaving out shadows (which darken
        without changing colour)."""
        import cv2

        a, b = self.empty.rgb.astype(np.float32) + 8, fr.rgb.astype(np.float32) + 8
        q = b / a
        shade = q.mean(2)
        colour = np.abs(q / shade[..., None] - 1).max(2)
        x0, y0, x1, y1 = self.region(fr, fr.depth.shape)
        near = np.zeros(shade.shape, bool)
        near[y0:y1, x0:x1] = True
        light = np.abs(shade - 1) > 0.08
        shadow = (shade < 1) & (shade > 0.35) & (colour < 0.03)
        # a shadow has soft or straight edges but no detail: keep dark parts that touch the dish itself
        m = (light & ~shadow | (colour > 0.06)) & near
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n < 2 or st[1:, cv2.CC_STAT_AREA].max() < 60:
            return None
        m = (lab == 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return cv2.drawContours(np.zeros_like(m), cs, -1, 1, cv2.FILLED) > 0

    def __call__(self, fr, item):
        from vision import detector
        from vision.locate import WORD, Locator

        loc = Locator(ITEM_TYPES, self.c.floor)
        word = WORD.get(item, item)
        dets = []
        if self.empty is not None and np.linalg.norm(fr.pos - self.empty.pos) < 0.02:
            m = self.changed(fr)
            if m is not None:
                y, x = np.nonzero(m)
                box = np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], float)
                dets = [detector.Detection(word, 1.0, box, [m], {word: 1.0})]
        for source in (lambda: dets, lambda: detector.detect(fr.rgb, self.region(fr, fr.depth.shape), prompts={word: detector.PROMPTS[word]})):
            best = None
            for det in source():
                o = loc.locate(fr, det, types=[item])
                if o is not None and o.fit > 0.6 and (best is None or o.score > best.score):
                    best = o
            if best is not None:
                return best.pos, best.R
            if self.empty is not None and not dets:
                return None  # nothing has changed: the counter is empty
        return None


def rack_poses(item, home):
    """Places in the rack where this dish is known to stand, in the home's frame, from the
    dishwasher's rack positions in the unloading scene. For a real dishwasher: put the dish in
    each place by hand once, with the hand holding it, and save the poses in the home file."""
    given = home.options.get("rack_poses", {}).get(item)
    if given:
        return [(np.array(p, float), g.quat_to_R(q)) for p, q in given]
    which = KIND_RACK[ITEM_TYPES[item].kind] if item != "chef_knife" else "upper"
    o = scene.rack_world_origin(which, scene.RACK_OUT_Q)
    out = {}
    for seed in range(12):
        for it in scene.sample_layout(seed).to_unload:
            if it.type == item:
                p, q = np.array(it.pos, float), np.array(it.quat, float)
                if ITEM_TYPES[item].kind == "hollow":  # stands upright here, so that it can go straight back to the counter
                    p, q = np.r_[p[:2], 0.006], np.array([1.0, 0, 0, 0])
                out[tuple(np.round(p[:2], 2))] = (o + p, g.quat_to_R(q))
    return list(out.values())
