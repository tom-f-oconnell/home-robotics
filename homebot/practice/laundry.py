"""Practice with laundry: move pieces from the bag to the bed one at a time, and when the bag
is empty, back again. Pieces no hand can bring across are first moved within their own place,
towards the other one.

Nothing here knows how many pieces there are or what they look like: a grasp is chosen from
the height map alone, and the check is whether cloth hangs from the hand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import see
from .record import GOOD
from .robot_api import Stopped
from .session import Grasp, NeedsPerson
from .stations import CELL

DOWN = np.array([0, 0, -1.0])


def hand_down(yaw):
    """Hand pointing straight down, fingers opening along `yaw` (rad; 0 = along y)."""
    y = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    return np.stack([np.cross(y, DOWN), y, DOWN], axis=1)


@dataclass
class Move:
    src: str
    dst: str

    def saved(self):
        return dict(src=self.src, dst=self.dst)


class Laundry:
    name = "laundry"
    drives = False  # both places are in reach from one parked spot, so wheel slip adds no error
    max_reach_checks = 24
    max_reach_s = 600.0  # a last resort: a slow computer should choose the same grasp
    seconds = dict(reach=1.5, down=1.2, lift=2.0, carry=1.8)
    short_ok = 0.015
    slip_mm = 1.5
    release_opening = 0.09
    hang_min = 90  # depth readings under the hand that count as cloth hanging from it
    shut_mm = 0.4  # fingers within this of where they stop when empty have nothing between them
    arrived_l = 1.0  # litres more at the goal that can't be depth noise (0.7 was seen with nothing moved)
    empty_litres = 0.2  # less than this left counts as empty
    thick = 0.015  # m above the floor of a place from which a cell counts as cloth

    def __init__(self, home, robot, candidates=60, within=False):
        """within=True: only ever stir things around inside the first station."""
        self.home, self.robot, self.n = home, robot, candidates
        self.a, self.b = list(home.stations)[:2]
        self.within = within
        self.empty_mm = {}  # opening each hand reads when it closes on nothing
        self.reset()

    def reset(self):
        self.src = self.a
        self.blocked = 0  # moves in a row for which nothing was in reach
        self.shuffle = False

    # ------------------------------------------------------------------ what next
    def next_move(self, rng):
        st = self.home.stations
        if not self.empty_mm:  # the hands are empty before the first attempt
            for hand in self.robot.hands:
                self.empty_mm[hand] = 1000 * self.robot.close_hand(hand)
        head = see.steady(self.robot, "head")
        self.views = {n: [head] for n in (self.a, self.b)}
        near = self._from_above(st[self.src])
        if near is not None:
            self.views[self.src].insert(0, near)
        left = {n: see.volume(st[n], self._cloth(st[n], *self.views[n])) for n in (self.a, self.b)}
        if left[self.src] < self.empty_litres and not self.within:  # look closely before saying where the rest is
            other = self.b if self.src == self.a else self.a
            near = self._from_above(st[other])
            if near is not None:
                self.views[other].insert(0, near)
                left[other] = see.volume(st[other], self._cloth(st[other], *self.views[other]))
        if max(left.values()) < self.empty_litres:
            raise NeedsPerson("no laundry left in either place (it may have fallen on the floor); put some back")
        if self.within:
            return Move(self.a, self.a)
        if left[self.src] < self.empty_litres:
            self.src = self.b if self.src == self.a else self.a
            self.shuffle = False
        dst = self.b if self.src == self.a else self.a
        if self.blocked >= 3:
            raise NeedsPerson(f"what is left in the {self.src} can't be reached; push it towards the middle")
        return Move(self.src, self.src if self.shuffle else dst)

    def seen(self):
        return {f"close_{n}": v[0] for n, v in self.views.items() if len(v) > 1}

    def gave_up(self, move):
        self.shuffle = move.src != move.dst  # next time move it nearer first
        self.blocked += 1

    def _from_above(self, st):
        """Hold a wrist camera over the middle of a place and look down: from there depth is
        good to a few millimetres and the bag's walls hide nothing."""
        r = self.robot
        for hand in r.hands if st.center[1] < 0 else r.hands[::-1]:
            for yaw in np.radians([90, -90, 0, 180, 45, -45]):
                R = hand_down(yaw)
                c = np.r_[st.center, st.top + 0.30]
                pose = (c + 0.12 * R[:, 0], R)  # the camera sits behind the fingers and looks 30 degrees ahead
                if r.reachable(hand, [pose]):
                    try:
                        r.move(hand, pose, 1.5, straight=False)
                    except Stopped:  # no clear way there: look from another side
                        r.rest()
                        continue
                    r.wait(0.2)
                    fr = see.steady(r, f"{hand}_wrist")
                    r.rest()
                    if (st.heights(fr) > 0).mean() > 0.5:
                        return fr
        return None

    def _cloth(self, st, *frames):
        """Height map with the bare floor and walls taken out (nan = no cloth)."""
        h = st.heights(*frames)
        on = np.nan_to_num(h) > st.floor + self.thick
        if st.rim is not None:  # readings on the walls smear into the nearest cells
            on[:2], on[-2:], on[:, :2], on[:, -2:] = False, False, False, False
        return np.where(see.biggest_patch(on), h, np.nan)

    # ------------------------------------------------------------------ grasps
    def grasps(self, frame, move, rng):
        src, dst = self.home.stations[move.src], self.home.stations[move.dst]
        r = self.robot
        h = self._cloth(src, *self.views[move.src])
        self.h_src, self.h_dst = src.heights(frame), dst.heights(frame)
        self.maps = {move.src: self.h_src, move.dst: self.h_dst}
        cells = np.argwhere(~np.isnan(h))
        if not len(cells):
            return []
        gx, gy, bump = see.relief(h)
        # half the tries go to the highest places, where single folds stand up; half anywhere
        weight = np.exp((h[tuple(cells.T)] - np.nanmax(h)) / 0.03)
        weight = 0.5 * weight / weight.sum() + 0.5 / len(cells)
        out = []
        for c in cells[rng.choice(len(cells), size=10 * self.n, p=weight)]:  # many don't fit between the bag's walls
            if len(out) >= self.n:
                break
            i, j = c
            xy = src.cell_xy(i, j)
            yaw = rng.uniform(-np.pi / 2, np.pi / 2)
            depth = rng.uniform(0.005, 0.05)
            opening = rng.uniform(0.05, r.max_opening)
            low = src.floor + r.finger_reach + 0.004  # fingertips just clear of the bottom
            z = max(h[i, j] - depth, low)
            R = hand_down(yaw)
            wall = float(min((xy - src.lo()).min(), (src.hi() - xy).min()))
            if src.rim is not None:
                if z + r.hand_back < src.rim:  # the wide part of the hand goes in as well
                    ends = xy + np.outer([-1, 1], R[:2, 1]) * r.hand_width / 2
                    if not src.inside(ends, 0.01).all():
                        continue
                if wall < 0.03 or not src.inside(xy + np.outer([-1, 1], R[:2, 1]) * (opening / 2 + 0.02)).all():
                    continue
            grad = np.array([gx[i, j], gy[i, j]])
            steep = float(np.hypot(*grad))
            across = float((grad @ R[:2, 1]) ** 2 / max(steep ** 2, 1e-9)) if steep > 0.05 else 0.5
            above = max(src.top, dst.top) + 0.16
            goal = self._drop_spot(src, dst, xy, rng)
            hands = r.hands if rng.random() < 0.5 else r.hands[::-1]
            # the hand on the side of the pick first: fewer reach checks fail
            hand = "right" if xy[1] < -0.05 else "left" if xy[1] > 0.15 else hands[0]
            features = dict(depth=float(h[i, j] - z), opening=float(opening), height=float(h[i, j] - src.floor),
                            bump=float(bump[i, j]), steep=min(steep, 3.0), across_slope=across, wall=min(wall, 0.15),
                            near_floor=float(z - src.floor))
            hi, lifted = np.r_[xy, above], np.r_[xy, max(src.top, h[i, j]) + 0.30]
            drop = np.r_[goal, np.nanmax(np.r_[self._near(self.h_dst, dst, goal), dst.floor]) + 0.10]
            over = np.r_[goal, max(above + 0.14, drop[2] + 0.1)]
            out.append(Grasp(hand, [(hi, R), (np.r_[xy, z], R)], (lifted, R), [(over, R), (drop, R)], float(opening), features,
                             dict(cell=[int(i), int(j)], yaw_deg=float(np.degrees(yaw)))))
        return out

    def _near(self, h, st, xy, r=8):
        i, j = st.index(xy)
        near = h[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1]
        return near[~np.isnan(near)]

    def _drop_spot(self, src, dst, xy, rng):
        # well away from the edges, or the next grasp pulls things onto the floor
        m = np.minimum(0.15, np.asarray(dst.size) / 2 - 0.02)
        if src is dst:  # towards the other station
            other = self.home.stations[self.b if src.name == self.a else self.a]
            to = np.asarray(other.center) - np.asarray(src.center) if not self.within else rng.normal(size=2)
            goal = xy + 0.15 * to / np.linalg.norm(to)
        else:
            goal = rng.uniform(dst.lo() + m, dst.hi() - m)
        return np.clip(goal, dst.lo() + m, dst.hi() - m)

    # ------------------------------------------------------------------ checks
    def in_hand(self, frame, g, robot, ev, when):
        p, _ = robot.hand_pose(g.hand)
        # higher than anything that lay under the hand before: a pile on the bed isn't in the hand
        clear = 0.0
        for st, h in ((self.home.stations[n], self.maps[n]) for n in self.maps):
            if st.inside(p[:2], -0.15):
                clear = max(clear, st.top, *self._near(h, st, p[:2], r=16)) + 0.03
        n = see.hanging(frame, p, clear, own=robot.outline("head"))
        ev[f"seen_{when}"] = n
        gap = robot.opening(g.hand) * 1000 - self.empty_mm[g.hand]
        said = f"{n} readings under the hand, fingers {gap:.1f} mm further apart than when empty"
        if (n >= self.hang_min) != (gap > self.shut_mm):  # the camera and the fingers disagree
            return None, f"unclear: {said}"
        return n >= self.hang_min, ("cloth held: " if n >= self.hang_min else "nothing held: ") + said

    def stuck(self, frame, g, robot, ev):
        p, _ = robot.hand_pose(g.hand)
        ev["seen_released"] = see.hanging(frame, p, p[2] - 0.10, radius=0.10, own=robot.outline("head"))
        return ev["seen_released"] >= self.hang_min

    def settle(self, outcome, before, after, g, move, ev, flags):
        src, dst = self.home.stations[move.src], self.home.stations[move.dst]
        a_src, a_dst = src.heights(after), dst.heights(after)
        ev["left_source_l"] = round(see.volume(src, self.h_src) - see.volume(src, a_src), 2)
        ev["came_to_goal_l"] = round(see.volume(dst, a_dst) - see.volume(dst, self.h_dst), 2)
        ev["rise_at_goal_mm"] = round(1000 * see.gained(self.h_dst, a_dst, *dst.index(g.place[-1][0][:2])), 1)
        if src is dst:
            return outcome
        came, rise = ev["came_to_goal_l"], ev["rise_at_goal_mm"]
        if outcome == GOOD and rise < 4 and came < self.arrived_l:
            # The hand arrived with cloth and left without, yet the goal looks no fuller. One piece
            # changes the volume by less than depth noise does, and a piece that already lay partly
            # at the goal, or that squashes the pile, adds nothing: a person has to say.
            flags.add("doubtful")
            if came < 0.15:
                return "misplaced"
        if outcome in ("dropped", "slipped") and came > self.arrived_l:
            flags.add("doubtful")  # lost on the way, but it seems to have landed at the goal
        if outcome == "stuck_to_hand" and (rise >= 4 or came > 0.15):
            flags.add("doubtful")  # seen under the open hand, but the goal is fuller: it fell off after, or was the pile
        return outcome

    def finished(self, outcome, g, move, after):
        self.blocked = 0
        self.shuffle = False
