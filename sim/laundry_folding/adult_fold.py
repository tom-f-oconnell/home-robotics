"""Fold clothes of a grown person's size (garments.load(size="adult")), on both robot designs.

    python sim/laundry_folding/adult_fold.py --robot tall_onepost --garment top_short --paper     # no cloth, seconds
    python sim/laundry_folding/adult_fold.py --robot pitch_onepost --garment pant_long --device cuda:0

The hands reach only about 55 cm forward at table height, less than a T-shirt is wide or
long. So the robot stands as near the table as it can (its body's front is 7 cm ahead of the arms' origin,
the table starts at 10 cm), the table is narrow enough (76 cm) to be worked from both long sides, and the robot
drives between folds: round to the other side, or along the table. Folds that go further than an arm reaches are
laid down half-way and taken on from the other side.

  T-shirt:   both sides in (28 cm wide), then in thirds from the ends
  trousers:  one leg onto the other, then both ends to the middle, then in half
  shorts:    one leg onto the other, then in half

Driving isn't simulated: hands parked, the cloth is put where the robot would see it from its new place.
The table's length isn't either: it is as long as needed, 1.2 m is enough for trousers.

Passed means: it fits the drawer (at most MAX_SIZE), and is stacked properly (no part further out, FILL of its
rectangle covered). LeHome's rule doesn't fit, because these folds end smaller than LeHome's.
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fold_garment as fg  # noqa: E402
import fold_newton as fn  # noqa: E402
import garment_scene  # noqa: E402
import garments as G  # noqa: E402
import paper_fold  # noqa: E402

# 30 in deep, a common folding table. On one of 60 cm a T-shirt's sleeves hung over both edges, and dragged the sides
# back while they were folded (hal, adult4).
TABLE = {"x": (0.10, 0.862), "y": (-1.2, 1.2)}
MIDDLE = 0.5 * sum(TABLE["x"])
STRIP = 0.28  # m, width of a top with its sides in (fits a drawer 40 cm deep two abreast)
MAX_SIZE = (0.32, 0.36)  # m, a little over the 30 x 32 cm the drawers were planned for: the trousers are 30 x 32 at best
FILL = 0.8
MIN_FLAP = 0.06  # m, a top's side narrower than this can't be turned over: narrow tops get a narrower strip
NEAR_END = 0.19  # m, the end of a strip lies this far away to be turned over from the table's short end. Nearer, a gripper's base meets the robot's base or lift (0.18: 2 mm apart)
STICKS_OUT = 0.03  # m, a corner of a turned-over end that is this far outside the strip's side is tucked in
FAR = 0.52  # m, no hand lays anything down further away than this
SIDE_Y = 0.42  # m, nor grabs a long side further to the left or right than this
HAND_Y = 0.20  # m, a hand working alone covers y from -0.15 to 0.55 on its own side: the middle of that
INSET = 0.025  # m, how far inside an edge a hand grabs. This, TIP, GRIP and CLEAR: the one setting of run_grab_sweep.sh
# that held two layers and let them go at both cloth frictions, 0.5 and 0.25 (docs/runs/grab_1231)
TIP = np.radians(30)
GRIP = 0.0025  # m between the closed fingers with nothing in them; on cloth they stop where it pushes back (fg.GRIP_FORCE)
CLEAR = 0.004  # m, fingertips above the cloth where they let go
FADE = 0.45  # m, without cloth simulation: how far beyond a hand a pulled leg still moves, less and less
PADS = (0.25, 0.61, 1.0, 0.61)  # friction: cloth on cloth, table, the fingers' inner faces, the rest of them. Guesses but the third
SHORT = 0.03  # m, a long flap is let go this much before its mark, like the long trousers' legs
CREASE_BACK = 0.025  # m, a T-shirt's first crease ends this much nearer to its edge than planned (4 to 7 cm on hal, adult18): the side springs
# back a little and the crease is round. Then the second side's place is out of reach
ALL_THERE = 0.7  # a strip's end counts as all there where it is this much of its full thickness (that 6 to 10 cm in)
LEFT_BEHIND = 0.04  # m: cloth still this far beyond the line an end was turned over stayed behind
STEP_MOST = 0.06  # m, the hand goes at most this much further in for that
PUSH = 0.06  # m, how far an upright hand pushes an end's edge in first: best of 4, 6 and 8 cm for hems and shirt
TAUT = 0.03  # m, two hands on a long edge move this much apart each: with less, the middle of a T-shirt's
# side sagged and stayed behind (hal, adult5; 5 cm of slack in 75 is about 11 cm of sag)
END_FORCE = 25.0  # N on a strip's ends, many layers thick: with 10 N they slid out between closing and the drop (hal, adult29_legends_pitch). grip_bench.py,
# 8 layers: 10 N holds 1 N of pull and loses 3, 25 N holds 3 and loses 6. The real gripper should do about 40 N
FEW = 0.01  # a smaller share of the cloth than this isn't fetched: each go pushes the pile about a bit too (hal, adult29_legends_pitch, 141 points)
CORNERS = 0.18  # m, a strip's end wider than this is turned over in two goes


class Adult:
    """The routines; mixed into the episode with simulated cloth and the one with paper."""

    SIZE = "adult"
    tip = TIP

    def drive(self, turn=False, along=0.0, swing=0.0, to_end=0):
        """To the other side of the table (`turn`), or `along` metres to the robot's left, or round the table's middle by `swing` rad, which
        turns the cloth by as much the other way. The table itself stays straight here: its edge would come nearer on one side, 3 cm at the shoulders for 10 degrees.
        `to_end`: to the table's short end on the robot's left (1) or right (-1), which is taken to be 7 cm beyond the cloth's end."""
        self.park()

        def how(xy):
            if swing:
                a, b = np.cos(swing), np.sin(swing)
                return (np.asarray(xy, float) - [MIDDLE, 0]) @ np.array([[a, -b], [b, a]]) + [MIDDLE, 0]
            if to_end:
                return (np.asarray(xy, float) @ np.array([[0, to_end], [-to_end, 0]])) + shift
            if turn and self.rolled:  # from one short end to the other
                return -np.asarray(xy, float) + shift
            return np.asarray(xy, float) * (-1 if turn else 1) + [2 * MIDDLE if turn else 0, -along]

        shift = np.zeros(2)
        if turn and self.rolled:
            seen = how(self.plan_cloth()[:, :2])
            shift = np.array([NEAR_END - np.quantile(seen[:, 0], 0.005), -np.quantile(seen[:, 1], [0.005, 0.995]).mean()])
        if to_end:
            seen = how(self.plan_cloth()[:, :2])
            shift = np.array([NEAR_END - np.quantile(seen[:, 0], 0.005), -np.quantile(seen[:, 1], [0.005, 0.995]).mean()])
            self.turn_table()
        c = self.cloth().copy()
        c[:, :2] = how(c[:, :2])
        self.put_cloth(c)
        self.laid = [how(p) for p in self.laid]
        if self.eyes is not None:
            self.eyes.moved(how)
        self.drives += 1
        self.note("drove", to_other_side=turn, to_short_end=to_end, along_mm=round(along * 1000), swing_deg=round(float(np.degrees(swing))), keys=self.keys())
        self.wait(0.3)

    def line_up(self):
        """Stand square to the strip. Trouser legs laid on each other lie at 5 to 10 degrees to the table, as they are spread; folded like that, the
        pile came out 6 cm wider than the strip is (hal, adult31_leg_tall: 35 cm along the table, 29 along itself)."""
        c = self.plan_cloth()[:, :2]
        by = np.radians(np.arange(-15, 16))
        wide = [np.ptp(np.quantile(c @ [np.cos(a), np.sin(a)], [0.005, 0.995])) for a in by]
        a = float(by[int(np.argmin(wide))])
        self.note("strip", askew_deg=round(float(np.degrees(a))), wide_mm=round(min(wide) * 1000), along_the_table_mm=round(wide[len(by) // 2] * 1000))
        if abs(a) > np.radians(1.5) and wide[len(by) // 2] - min(wide) > 0.01:
            self.drive(swing=a)

    def start(self):
        """Hands up out of the way while the cloth settles: LeHome's meshes start up to 32 cm high, and one
        that starts around a hand stays hooked on it."""
        q = garment_scene.look_pose("pitch" if self.m.joint("joint_r2").range[1] > 2 else "tall")
        for s in "rl":
            self.q[s] = np.array(q[s], float)
            self.d.qpos[self.ctrl.qadr[s]] = self.q[s]
        fg.mujoco.mj_forward(self.m, self.d)
        self.sim.set_robot_pose(self._pose())

    drives = 0
    rolled = False  # began from a recording made at the table's short end
    from_short_end = True  # the trousers' ends; False: from the long side, one hand at a corner (None of hal's runs passed that way)
    drawing = False  # the whole garment is being pulled nearer, see draw()
    end_lift = 0.5  # as Episode.peak_height, for turning the ends over
    begin = None  # (cut recording, fold): start with the trousers' ends from there, see --ends-from
    first_cut = None  # --before: the recording with the first fold, if `begin` starts later
    laid = ()  # where the hands left the edge of the leg on top, seen from where the robot is now

    def turn_table(self):
        """The simulated table as it lies for a robot at its short end: as deep as it was long."""
        (x0, x1), (y0, y1) = TABLE["x"], TABLE["y"]
        fn.TABLE.update(x=(x0, x0 + y1 - y0), y=((x0 - x1) / 2, (x1 - x0) / 2))
        if hasattr(self.sim, "turn_table"):
            self.sim.turn_table()
        if self.eyes is not None:
            self.eyes.new_table()

    def put_cloth(self, c):
        if len(self.qpos_frames) < self.replay_until:
            return  # --resume: the recording knows where the cloth is
        for st in (self.sim.state_0, self.sim.state_1):
            st.particle_q.assign(c * fg.CM)
            st.particle_qd.zero_()

    @property
    def inset(self):
        """How far in from an edge a hand grabs. The camera places edges to within about a centimetre, so a little further with --eyes."""
        return INSET + (0.008 if self.eyes is not None else 0.0)

    def edge(self, y, low=True, r=0.02):
        """The cloth's edge nearest to the robot (or furthest) at this y."""
        x = self.plan_cloth()
        x = x[np.abs(x[:, 1] - y) < r, 0]
        return float(np.quantile(x, 0.01 if low else 0.99)) if len(x) else None

    def end_edge(self, x, sign, r=0.01):
        """The cloth's edge to the robot's left (sign 1) or right (-1) at this x."""
        c = self.plan_cloth()
        y = c[np.abs(c[:, 0] - x) < r, 1]
        return sign * float(np.quantile(sign * y, 0.995)) if len(y) else None

    def at_end_edge(self, x, sign):
        """(where to grab the edge on the left or right at this x, the way into the cloth from it). A pinch only holds
        near an edge: 5 cm inside the shoulder the fingers slid off and it stayed where it was (hal, adult1)."""
        a, b = self.end_edge(x - 0.015, sign), self.end_edge(x + 0.015, sign)
        u = np.array([0.03, b - a, 0.0]) if a is not None and b is not None else np.array([1.0, 0, 0])
        u /= np.linalg.norm(u)
        inward = np.array([-u[1], u[0], 0.0]) * -sign
        return np.array([x, self.end_edge(x, sign), fg.TT]) + self.inset * inward, inward

    def wide_enough(self, grab):
        """How far each finger opens (m from the middle) to go round the edge at `grab`. A strip's end turned over once is up to 5 cm high, and hands open
        4 cm took hold of a part of it that slid out as they rose (hal, adult49_roll_tall)."""
        c = self.plan_cloth()
        high = max(float(np.quantile(c[np.hypot(c[:, 0] - g[0], c[:, 1] - g[1]) < 0.03, 2], 0.98)) for g in grab.values()) - fg.TT
        return float(np.clip((high + 0.02) / 2, fg.GRIP_OPEN, fg.GRIP_RELEASE))

    def across(self, ys, line, spread=False, even=False):
        """Turn the near side over the line x = `line`, with the hands at the two `ys`. `spread`: pull the cloth taut
        between the hands if the arms reach. `even`: where one hand can't reach far enough, both lay down nearer by as much: clipped
        one by one, a T-shirt's second side was turned over 3 cm askew (hal, adult18_top_tall)."""
        ys = sorted(ys)
        grab, drop, odir = {}, {}, {}
        for s, y in zip("rl", ys):
            grab[s] = np.array([max(self.edge(y) + self.inset, TABLE["x"][0] + 0.015), y, fg.TT])
            drop[s] = np.array([min(2 * line - grab[s][0], FAR), y, fg.TT])
            odir[s] = np.array([1.0, 0.0, 0.0])
        if all(line - g[0] < 0.05 for g in grab.values()):
            return  # it went over with the part before (paper always does): what would be grabbed is the crease
        cut = max(max(2 * line - g[0] - FAR for g in grab.values()), 0.0)
        even = even and STRIP + cut / 2 <= self.strip_room()
        if cut:
            self.note("out of reach", cut_mm=round(cut * 1000), both_nearer=bool(even), strip_room_mm=round(self.strip_room() * 1000) if self.kind == "top_short" else "")
        if even:  # out of reach for one hand: both stop short by the same, so that the crease stays parallel to the strip
            for s in drop:
                drop[s][0] = 2 * line - grab[s][0] - cut
        # Up as high as the flap is wide, over the crease, and down: carried lower (7 to 10 cm, hal's adult1), the
        # side of a T-shirt was dragged over itself instead of turning, and pulled out of the fingers.
        # Laid down up to 6 cm nearer if it can't reach that far.
        for nearer, slack in ((0.0, 0.0), (0.0, TAUT), (0.03, TAUT), (0.06, TAUT)):
            to = {s: drop[s] - [nearer if even or drop[s][0] > FAR - 0.03 else 0, (slack if s == "l" else -slack) if spread else 0, 0] for s in drop}
            if self.carry(grab, to, odir, peak=True, soft=True, under_edge=True, grip_open=self.wide_enough(grab)):
                drop = to
                break
        else:
            raise fg.Refused(self.plan_problem)
        self.laid = [*self.laid, *(drop[s][:2] + [self.inset, 0] for s in drop)]

    def pull_on(self, ys):
        """From the other side: the edge that was laid down short of its place is taken on to the edge under it."""
        grab, drop, odir, lip = {}, {}, {}, {}
        for s, y in zip("rl", sorted(ys)):
            x = self.flap_edge(y)
            to = self.under_edge(y)
            if x is None or to is None or x - to < 0.015:
                continue
            # What the lower finger slides in on: the leg underneath, or the bare table where the flap lies past that leg. With the
            # flap's own edge included the hand went in 1 cm too high and closed on air (hal's adult17); with a roll further out, 2 cm (adult18).
            under, x0 = self.way_in(x, y, to)
            into = x
            x = into = self.step_edge(x0 + 0.03, y, under)
            into = self.step_edge(x + 0.02, y, under, 0.008, after=x)  # a thin lip in front of a bunch gives no hold: take the bunch
            grab[s], drop[s] = np.array([into + self.inset, y, fg.TT]), np.array([to + into - x + self.inset, y, fg.TT])
            grab[s][2] = under
            odir[s] = np.array([1.0, 0.0, 0.0])
            lip[s] = into - x
        if grab:
            self.pulling = True
            self.harder(lambda: self.carry(grab, drop, odir, lift=0.03, rise=0.0, under_edge=True))
            self.pulling = False
            now = [drop[s][:2] - [lip[s] + self.inset, 0] for s in drop]  # that is where the edge is from here on
            self.laid = [p for p in self.laid if min(abs(p[1] - q[1]) for q in now) > 0.1] + now

    pulling = False
    ends_done = 0  # --ends-done
    ridges = True  # see ridge()
    pushes = True  # cloth gives way to a finger (not on paper)

    def flap_edge(self, y):
        """x of the edge that was in the hands last, at this y. A camera can't tell it from the leg below,
        so with --eyes it is taken to be where the hands left it."""
        if self.eyes is not None:
            p = sorted(self.laid, key=lambda q: q[1])
            return float(np.interp(y, [q[1] for q in p], [q[0] for q in p])) if p else None
        c = self.cloth()[self.flap]
        c = c[np.abs(c[:, 1] - y) < 0.03]
        return float(np.median(c[:, 0])) if len(c) else None

    def way_in(self, x, y, to):
        """(Height, x) of the lowest cloth just in front of the flap's edge, which is about x: as near to the flap as it is that low.
        The edge can have rolled up 9 cm inside a bunch (hal's adult18_legs3_tall), so look 12 cm out, but not past the lower leg's edge `to`."""
        c = self.plan_cloth()
        c = c[np.abs(c[:, 1] - y) < 0.008]
        xs = np.arange(max(x - 0.12, min(to + 0.01, x - 0.01)), x, 0.005)
        top = [c[np.abs(c[:, 0] - a) < 0.005, 2].max(initial=fg.TT) for a in xs]
        i = np.flatnonzero(np.array(top) < min(top) + 0.0015)[-1]
        return float(top[i]), float(xs[i])

    def step_edge(self, x, y, under, step=0.0025, after=None):
        """Where the flap's edge really starts near x: the first step up from `under` on the way in. What was in the hands may
        have curled back, so that the outer edge of the bunch lies up to 2 cm from it."""
        c = self.plan_cloth()
        c = c[(np.abs(c[:, 1] - y) < 0.02) & (np.abs(c[:, 0] - x) < 0.03) & (c[:, 2] > under + step)]
        if after is not None:  # within 5 cm of there; there itself if nothing steps up that high
            return max(after, float(np.quantile(c[:, 0], 0.02))) if len(c) > 5 else after
        return float(np.quantile(c[:, 0], 0.02)) if len(c) else x

    def under_edge(self, y):
        """x of the lower leg's edge on the robot's side; with --eyes, the outline's."""
        if self.eyes is not None:
            return self.edge(y, r=0.03)
        c = self.cloth()[~self.top_layer]
        c = c[np.abs(c[:, 1] - y) < 0.03, 0]
        return float(np.quantile(c, 0.01)) if len(c) else None

    def end_step(self, x, sign):
        """The layers of an end don't stop at the same place: one or two stick out up to 5 cm further. By how much, m; 0 if less than
        1 cm. A hand that went in from the outermost edge had the rest by their last few mm or not at all, and they slid out
        (hal, adult20_ends_tall, adult23_topends_tall). Turning what sticks out over the rest first didn't work either. Looks only as wide as a hand: 2 cm further along, the end can look quite different."""
        out = self.end_edge(x, sign, r=0.015)
        c = self.plan_cloth()
        c = c[np.abs(c[:, 0] - x) < 0.015]
        ys = np.arange(0.0, 0.1, 0.005)
        top = np.array([c[np.abs((out - c[:, 1]) * sign - v - 0.004) < 0.004, 2].max(initial=fg.TT) for v in ys]) - fg.TT
        thick = np.flatnonzero(top >= ALL_THERE * np.median(top[12:]))
        step = float(ys[thick[0]]) if len(thick) else 0.0
        return step if step >= 0.01 else 0.0

    def ridge(self, s, edge, to, sign):
        """An upright hand can't get under an edge: its inner finger rests on the cloth, so the outer one slides over the bottom layers. So
        it first pushes the edge in along the table with its fingers shut, and all layers stand up in a ridge (run_ridge_bench.sh).
        `edge`: where the end's edge is, `to`: where the hand will lay it. Where the ridge is once the hand is up again; None if the arm can't do it."""
        into = np.array([0, -sign, 0.0])
        shut = fg.GRIP_CLOSED
        low = np.array([edge[0], edge[1], fg.TT + 0.001 + self.below_tcp(s, 0.0, shut)])
        a, b = low - 0.035 * into, low + PUSH * into
        up = np.array([0, 0, 0.06])
        self.grabs = {s: b}
        way = [a + up, a, b, b + up, 0.5 * (b + to) * [1, 1, 0] + [0, 0, b[2] + 0.5 * abs(to[1] - b[1])], np.r_[to[:2], b[2] + 0.02]]
        odir, gap, _, q = self._plan_hands({s: way}, {s: into}, opened=[shut] * 5 + [fg.GRIP_RELEASE])
        if self.plan_problem or gap < 0:
            self.note("not tried", why=self.plan_problem or "arms too close", pushing=True)
            return None
        self.way_round = {s}
        try:
            self.move_joints(1.5, q, {s: shut}, rise=0.06)
            self.move(0.5, {s: (a, odir[s])})
            self.move(0.8, {s: (b, odir[s])})
            self.move(0.5, {s: (b + up, odir[s])})
        except fg.Refused as e:  # on the way, which the plan doesn't look at; the fingers are shut and hold nothing
            self.note("not tried", why=str(e), pushing=True)
            self.park()
            return None
        finally:
            self.way_round = set()
        if not self.pushes:
            return edge + self.inset * into
        c = self.plan_cloth()
        c = c[np.abs(c[:, 0] - edge[0]) < 0.012]
        y = (edge[1] - c[:, 1]) * sign  # how far in from where the edge was
        c, y = c[(y > -0.02) & (y < PUSH + 0.06)], y[(y > -0.02) & (y < PUSH + 0.06)]
        if not len(c):
            return None
        high, now = float(c[:, 2].max()), float(np.quantile(y, 0.01))
        top = float(y[c[:, 2] > high - 0.004].mean())
        self.note("pushed the edge in", ridge_mm=round((high - fg.TT) * 1000), at_mm=round(top * 1000), edge_at_mm=round(now * 1000))
        return np.array([edge[0], edge[1] - sign * max(top, now + 0.01), fg.TT])

    def end_over(self, sign, line, short=SHORT):
        """Turn the strip's end on the left (sign 1) or right (-1) over the line y = `line`, one corner after the other, each from the side of
        the table it's nearer to: the far one is out of reach. One hand in the middle pulled a T-shirt's end to a point: its corners lagged
        5 cm and it spread to 45 cm wide (hal, adult26_topends_tall). Going for the far corner, the arms got only to the middle and it came to
        a point again (adult30_ends_tall). On trousers one hand took one leg and left the other (adult25_half_tall). Two hands at once would
        collide, on either robot. Ends on the side it began. Returns how far the robot drove for it, m."""
        c = self.plan_cloth()
        end = float(np.quantile(c[:, 1] * sign, 0.995)) * sign
        # Within 15 cm of the end: a halved T-shirt's collar end slants by 8 cm, and by its tip alone it looked narrow enough for one hand
        # in the middle, which left the near half behind in a wad (hal, adult35_top_tall)
        near, far = (float(np.quantile(c[np.abs(c[:, 1] - end) < 0.15, 0], q)) for q in (0.02, 0.98))
        xs = np.arange(near + 0.01, far - 0.005, 0.01)
        edge = [self.end_edge(x, sign, r=0.015) for x in xs]
        xs, edge = np.array([(x, e) for x, e in zip(xs, edge) if e is not None]).T  # the first corner takes the other one along a bit
        part = (near - 0.02, 0.5 * (near + far)) if far - near > CORNERS else None
        side, off = 1, 0.0  # what was at (x, y) is now at (x, y + off), or from the other side of the table (-1) at (2 MIDDLE - x, off - y)
        for k in range(4):
            def began(x, side=side, off=off):
                return side * float(np.interp(x if side > 0 else 2 * MIDDLE - x, xs, edge)) + off

            off -= self.part_over(sign * side, side * line + off, short, part, began)
            c = self.plan_cloth()
            rest = c[(c[:, 1] - (side * line + off)) * sign * side > LEFT_BEHIND, 0]
            part = tuple(np.quantile(rest, [0.02, 0.98])) if len(rest) else (0.0, 0.0)
            self.note("left behind", from_to_mm=[round(x * 1000) for x in part], points=len(rest))
            if part[1] - part[0] < 0.05 or len(rest) < FEW * len(c):
                break
            if np.mean(part) > MIDDLE:
                self.drive(turn=True)
                side, off, part = -side, -off, (2 * MIDDLE - part[1], 2 * MIDDLE - part[0])
        if side < 0:
            self.drive(turn=True)
            off = -off
        return -off

    def part_over(self, sign, line, short, part, began):
        """One go of end_over(). `part`: of what lies between these two x; `began`: x -> y where the end's edge was before the first go."""
        c = self.plan_cloth()
        if part:
            c = c[(c[:, 0] > part[0]) & (c[:, 0] < part[1])]
        end = float(np.quantile(c[:, 1] * sign, 0.995)) * sign
        near, far = (float(np.quantile(c[np.abs(c[:, 1] - end) < 0.06, 0], q)) for q in (0.02, 0.98))
        mid = 0.5 * (near + far)

        def grab_y(x):
            """As far in as usual from where most layers start at this x: an end is often slanted too (4 cm over a strip's width, hal, adult24_top_tall)."""
            return self.end_edge(x, sign, r=0.015) - sign * (self.inset + min(self.end_step(x, sign), STEP_MOST))

        y0 = grab_y(mid)
        self.note("the end", edge_in_mm=round((end - self.end_edge(mid, sign, r=0.015)) * sign * 1000), most_layers_in_mm=round(self.end_step(mid, sign) * 1000))
        y1 = 2 * line - y0 + sign * short
        half = 0.5 * (y0 + y1)

        def go(s, x, along, tip):
            """Hand s at x, from a place `along` further to the left."""
            edge = self.end_edge(x, sign, r=0.015)
            goes = 2 * (line - along) - (began(x) - along)  # where this bit of the edge belongs
            if tip == 0.0 and self.ridges:
                to = np.array([x, goes + sign * (0.01 + short), fg.TT])
                top = self.ridge(s, np.array([x, edge, fg.TT]), to, sign)
                if top is None:
                    return False
                self.peak_height = self.end_lift
                try:
                    return self.carry({s: top}, {s: to}, {s: np.array([0, -sign, 0.0])}, peak=True, soft=True, under_edge=True, tip=0.0, grip_open=fg.GRIP_RELEASE)
                finally:
                    self.peak_height = 0.5
            self.peak_height = self.end_lift
            try:
                y = grab_y(x)
                return self.carry({s: np.array([x, y, fg.TT])}, {s: np.array([x, goes + edge - y + sign * short, fg.TT])},
                                  {s: np.array([0, -sign, 0.0])}, peak=True, soft=True, under_edge=True, tip=tip)
            except fg.Refused:  # on the way to the cloth, which the plan doesn't look at
                if self.grip[s] < 0.5 * fg.GRIP_OPEN:
                    raise  # it has hold of the cloth already
                return False
            finally:
                self.peak_height = 0.5

        ways = [(s, half - (HAND_Y if s == "l" else -HAND_Y)) for s in ("lr" if sign > 0 else "rl")]
        where = 0.0
        # The pitch arms can't tip a hand to the left or right: upright then, which needs a ridge to grip.
        # Up to 8 cm nearer than the middle, for what lies too far off to be taken there.
        for d, tip, (s, along) in [(d, t, w) for d in (0.0, 0.03, 0.05, 0.08) for t in (None, 0.0) for w in ways]:
            if abs(along - where) > 1e-6:
                self.drive(along=along - where)
            where = along
            if self.harder(go, s, mid - d, along, tip):
                self.park()
                return where
        raise fg.Refused(f"no way to turn the end at y = {y0:.2f} over")

    def harder(self, go, *args):
        """go(*args) with the force for thick ends."""
        usual, fg.GRIP_FORCE = fg.GRIP_FORCE, max(fg.GRIP_FORCE, END_FORCE)
        try:
            return go(*args)
        finally:
            fg.GRIP_FORCE = usual

    def fold(self):
        self.move_joints(1.5, self.q_park)
        if self.stop_after == 0:
            raise StopIteration("only let the garment settle (--folds 0)")
        if self.begin and self.kind != "top_short" and (self.kind != "pant_long" or self.begin[1] > 4):
            c, planned = self.recorded(self.begin[1])
            self.take_over(self.begin[1], 0.5 * float(c[:, 1].min() + c[:, 1].max()))  # the robot stands at the middle before the ends
            self.fold_ends(quarters=self.kind == "pant_long")
        elif self.kind == "top_short":
            self.fold_top()
        elif self.kind == "pant_long":
            self.fold_legs(quarters=True)
        elif self.kind == "pant_short":
            self.fold_legs(quarters=False)
        else:
            raise fg.Refused(f"no adult routine for {self.kind} yet")

    def recorded(self, fold):
        """(The cloth as the recording named in --ends-from has it when this fold was planned, seen from where the robot stood then; True).
        If the recording stops with the fold before: as that left it, seen from there; False."""
        z = np.load(self.begin[0], allow_pickle=False)
        if z["cloth_mm"].shape[1] != len(self.g.vertices):  # a T-shirt check once ran for a night on another shirt's mesh
            raise SystemExit(f"{self.begin[0]} is a recording of another garment: see --assets")
        i = np.flatnonzero((z["fold"] == fold) & (z["event"] == "plan"))
        planned = len(i) > 0
        i = i[0] if planned else np.flatnonzero(z["fold"] == fold - 1)[-1]
        return np.array(z["cloth_mm"][i] / 1000.0, float), planned

    def take_over(self, fold, on=0.0, turn=None):
        """Start with this fold. `on`: how far the robot drives along the table for it, after the fold before; `turn`: how far before going round to the other side, if it does."""
        c, planned = self.recorded(fold)
        if fold > 2 and np.ptp(c[:, 0]) > np.ptp(c[:, 1]):  # recorded from the table's short end. Turned only after the cloth had settled, the
            self.turn_table()  # table's old edge let what lay beyond it fall (hal, adult49_roll_legs_tall)
            self.rolled = True
        under = fn.in_table(c, fn.TABLE["x"], fn.TABLE["y"], 0.0)  # recorded before the table kept them out
        c[under, 2] = fn.TABLE_TOP + fn.TABLE_SKIN
        self.put_cloth(c)
        self.folds_done = fold - 1
        self.note("began from a recording", points_lifted_out_of_table=len(under), keys=self.keys())
        if not planned and turn is not None:
            self.drive(along=turn)
            self.drive(turn=True)
        if not planned and on:
            self.drive(along=on)
        self.wait(0.5)

    def sleeve_in(self, crease=False):
        """Turn what sticks out on the near side over the line of the side seam at the hem. False if nothing does."""
        c, k = self.plan_cloth(), self.plan_keys()
        at = k[4:6, 1].mean()  # beside the hem, where no sleeve lies
        line = np.quantile(c[np.abs(c[:, 1] - at) < 0.08, 0], 0.01)
        if crease:  # the sides are in: the strip's own edge, most of which has no sleeve beside it. It bends, and beside the hem it lay
            # 3 cm further in, so that up to six tucks were made of nothing (hal, adult18, adult20)
            ys = np.linspace(*np.quantile(c[:, 1], [0.05, 0.95]), 20)
            line = float(np.median([self.edge(y) for y in ys]))
        tip = c[c[:, 0].argmin()]
        if tip[0] > line - (0.045 if crease else 0.03):  # the narrow fold along the strip takes in the rest
            return False
        x0 = TABLE["x"][0] + 0.015
        first = "l" if tip[1] > 0 else "r"
        if tip[0] + self.inset > x0:
            ways = [(first, np.array([tip[0] + self.inset, tip[1], fg.TT]), np.array([1.0, 0, 0]))]
        else:  # the tip hangs over the table's edge: take the sleeve by one of its sides there. The pitch arms only
            # reach in away from their shoulder, so for them it is the side toward the hem, with either hand
            sides = [self.at_end_edge(x0 + self.inset, e) for e in (1, -1)]
            ways = [(h, *g) for h in (first, "lr".replace(first, "")) for g in sides]
        for hand, g, u in ways:
            to = np.array([min(2 * line - g[0], FAR), g[1], fg.TT])
            if self.carry({hand: g}, {hand: to}, {hand: u}, peak=True, soft=True, under_edge=True):
                break
        else:
            raise fg.Refused(self.plan_problem)
        self.park()
        return True

    def side_hands(self):
        """A top's side facing the robot: (its two key points, shoulder and hem; where along it the hands go)."""
        k = self.plan_keys()
        i = (0, 4) if k[0][0] + k[4][0] < k[1][0] + k[5][0] else (1, 5)
        ys = [float(np.clip(k[j][1], -SIDE_Y, SIDE_Y)) for j in i]
        ys = [y - 0.02 * np.sign(y - np.mean(ys)) for y in ys]
        return i, [self.shoulder(ys[0], np.sign(ys[0] - ys[1])), ys[1]]

    def shoulder(self, y, up):
        """Where to take a top's side beside the shoulder: the nearest y to it at which the edge facing the robot (the sleeve's, if it
        lies beside the body) has stopped curving back. Turned in on its own first, the sleeve stayed behind on the table when the
        side went over, and pulled the shoulder back 9 cm (hal, adult16)."""
        ys = y - up * np.arange(-0.03, 0.12, 0.01)
        x = np.array([v if (v := self.edge(t, r=0.01)) is not None else np.inf for t in ys])
        return float(ys[np.argmax(x < x.min() + 0.015)] - up * 0.02)

    def strip_room(self):
        """How wide a T-shirt's strip may stay, m: if it's folded in thirds shorter than the pass rule's short side, its width can be the long side."""
        return (MAX_SIZE[1] if np.ptp(np.quantile(self.plan_cloth()[:, 1], [0.005, 0.995])) / 3 < MAX_SIZE[0] - 0.03 else MAX_SIZE[0]) - 0.01

    def fold_top(self):
        k = self.plan_keys()
        strip = min(STRIP, float(np.ptp(k[[0, 1, 4, 5], 0].reshape(2, 2).mean(0))) - 2 * MIN_FLAP)
        first = 1
        if self.begin:  # --ends-from
            first = self.begin[1]
            self.put_cloth(self.recorded(1)[0] if first < 3 else self.recorded(first)[0])
            k = self.plan_keys()
            strip = min(STRIP, float(np.ptp(k[[0, 1, 4, 5], 0].reshape(2, 2).mean(0))) - 2 * MIN_FLAP)
            self.take_over(first)
            if self.rolled:
                self.roll_up()
                self.park()
                return
            if self.ends_done:  # the hem's third lies on the middle one: only the shoulders are left
                c = self.plan_cloth()
                lo, hi = np.quantile(c[:, 1], [0.005, 0.995])
                up = 1 if self.plan_keys()[:2, 1].mean() > 0.5 * (lo + hi) else -1
                self.end_over(up, 0.5 * (lo + hi))
                self.park()
                return
        for side in range(min(first, 3) - 1, 2):
            i, ys = self.side_hands()
            if (self.edge(ys[0]) or 0) < TABLE["x"][0] + 0.015 and self.sleeve_in():
                i, ys = self.side_hands()  # beside the shoulder it hung over the table's edge, where no finger gets under it
            k = self.plan_keys()
            if side == 0:
                line = k[[0, 1, 4, 5], 0].mean() - strip / 2 + CREASE_BACK
            else:  # as far from the first crease as the strip is wide
                c = self.plan_cloth()
                body = c[np.abs(c[:, 1] - k[list(i), 1].mean()) < 0.15, 0]
                line = float(np.quantile(body, 0.995)) - strip
            self.across(ys, line, spread=True, even=True)
            self.drive(turn=True)
        clean = 0
        for _ in range(6):  # sleeves and whatever else sticks out of the strip, from both sides
            if self.strip_room() > MAX_SIZE[0] and np.ptp(np.quantile(self.plan_cloth()[:, 0], [0.01, 0.99])) <= self.strip_room():
                break
            clean = 0 if self.sleeve_in(crease=True) else clean + 1
            if clean == 2:
                break
            self.drive(turn=True)
        # The strip stays wider than planned (38 cm on hal): the arms can't carry the sides further in. A narrow fold along it afterwards, with
        # two hands 48 or 64 cm apart, took in 4 cm at the drop and sprang back to 0 and 1.5 (adult30 and adult32_narrow_tall).
        # So a strip that is too wide is folded in half along its middle, as trousers are.
        self.halve()
        # A sleeve that still sticks out is 4 to 7 cm of extra width in the end, and swings out further with every turn (hal, adult54_top_tall).
        c = self.plan_cloth()
        ys = np.linspace(*np.quantile(c[:, 1], [0.05, 0.95]), 20)
        far = float(np.median([self.edge(y, low=False) for y in ys]))
        if c[:, 0].max() > far + 0.045:
            self.drive(turn=True)
        self.sleeve_in(crease=True)
        if np.quantile(self.plan_cloth()[:, 0], [0.02, 0.98]).mean() > MIDDLE:
            self.drive(turn=True)  # the ends are turned over from the side where the strip is nearer
        self.line_up()
        self.roll_up()
        self.park()

    def roll_up(self):
        """Fold a strip up from its hem end, standing at the table's short end, as the sides are
        folded: both hands at the near edge. From the long side only one hand reaches an end, and gathers it into a fan (hal, adult39_ends_tall)."""
        # Rolled up from the waist, trouser legs, which only lie on each other, slid apart at every pull: from 27 to 36 cm (hal, adult50 and
        # adult52_leg_tall). From the hems the hands hold both legs, and at the far end they are one piece. A T-shirt's hem is a straighter end
        # than its collar, where a sleeve can stick out (adult52_top_tall).
        k = self.plan_keys()
        hems = (k[4:6] - k[:2]).mean(0)
        if not self.rolled:
            self.drive(to_end=1 if hems[1] > 0 else -1)
        elif hems[0] > 0 and np.ptp(self.plan_cloth()[:, 0]) > (1.1 if self.kind == "pant_long" else 0.72):  # recorded at the other end, before the first turn
            self.drive(turn=True)
        for _ in range(8):
            c = self.plan_cloth()
            long = float(np.ptp(np.quantile(c[:, 0], [0.005, 0.995])))
            self.note("pile", long_mm=round(1000 * long), really_mm=round(1000 * float(np.ptp(np.quantile(self.cloth()[:, 0], [0.005, 0.995])))))
            if long <= MAX_SIZE[1] - 0.02:
                break
            lo, hi = np.quantile(c[c[:, 0] < np.quantile(c[:, 0], 0.005) + 0.1, 1], [0.01, 0.99])
            out = float(np.clip((hi - lo - 0.14) / 2, 0.015, 0.045))  # closer than 14 cm the pitch arms meet
            ys = [lo + out, hi - out]
            self.draw(ys, NEAR_END)
            self.corner_in()
            lo, hi = self.end_sides()
            ys = [lo + out, hi - out]
            near = float(np.median([self.edge(y) for y in np.linspace(*ys, 9)]))
            self.harder(self.across, ys, min(0.5 * (near + self.inset + FAR), near + long / 2))

    def end_sides(self):
        """The y of the strip's two sides next to the robot."""
        c = self.plan_cloth()
        return np.quantile(c[c[:, 0] < np.quantile(c[:, 0], 0.005) + 0.1, 1], [0.01, 0.99])

    def corner_in(self):
        """Tuck in what sticks out sideways of the end next to the robot, with the one hand on that side. Turned over, one trouser cuff landed
        askew, and 4 cm of it stayed outside the strip at every later step (hal, adult56_leg_tall)."""
        near, far = np.quantile(self.plan_cloth()[:, 0], [0.005, 0.995])
        if far - near < 0.5:  # too short to tell its width from, and thick by now: one more turn and it is done
            return
        for s, sign in (("r", -1), ("l", 1)):
            xs = np.arange(near + 0.03, near + 0.22, 0.01)
            side = np.array([sign * self.end_edge(x, sign) for x in xs])
            body = float(np.median([sign * self.end_edge(x, sign) for x in np.arange(near + 0.22, near + 0.5, 0.02) if x < self.plan_cloth()[:, 0].max() - 0.02] or side))
            i = int(side.argmax())
            out = side[i] - body
            if out < STICKS_OUT:
                continue
            x = float(np.median(xs[side > side[i] - 0.01]))  # the middle of the tip, not one end of it
            grab = {s: np.array([x, sign * (side[i] - self.inset), fg.TT])}
            drop = {s: grab[s] - [0.0, sign * 2 * (out + 0.005 - self.inset / 2), 0.0]}
            self.note("sticks out", side=s, by_mm=round(1000 * out), at_mm=round(1000 * x))
            self.carry(grab, drop, {s: np.array([0.0, -sign, 0.0])}, peak=True, soft=True, under_edge=True, grip_open=self.wide_enough(grab))

    def halve(self):
        """Fold a strip that is wider than the pass rule allows in half along its length, both hands at its near side."""
        c = self.plan_cloth()
        if np.ptp(c[:, 0]) <= self.strip_room():  # all of it, as in the rule
            return
        if np.quantile(c[:, 0], [0.02, 0.98]).mean() > MIDDLE:
            self.drive(turn=True)  # from the side where the strip is nearer
        self.line_up()
        c = self.plan_cloth()
        lo, hi = np.quantile(c[:, 1], [0.005, 0.995])
        ys = [max(lo + 0.06, -SIDE_Y), min(hi - 0.06, SIDE_Y)]
        self.draw(ys, FAR + self.inset - 0.01 - float(np.ptp(c[:, 0])))
        x = np.array([[self.edge(y), self.edge(y, low=False)] for y in np.linspace(*ys, 15)], float)
        self.across(ys, float(np.median(x.mean(1))))

    def draw(self, ys, near):
        """Pull the whole garment nearer by its near side, low over the table, until that side lies at x = `near`. Lying in the middle
        of the table, the strip's far side is 7 to 9 cm out of reach for both robots. On simulated cloth all of it came along without bunching,
        but by half as much as the hands moved, and the middle of the side lagged 8 cm behind (hal, adult35_top_tall). So once
        more, by the middle if that lags, which straightens the side; further pulls brought 1 to 2 cm (adult36_top_tall)."""
        near = max(near, 0.15)  # nearer, the pitch arms miss it by 5 mm
        mid = 0.5 * sum(ys)
        for _ in range(2):
            by = ys if np.ptp(ys) < 0.4 else max(ys, [mid - 0.17, mid + 0.17], key=lambda p: sum(self.edge(y) for y in p) - 0.02 * (p is not ys))  # where it lags
            grab = {s: np.array([self.edge(y) + self.inset, y, fg.TT]) for s, y in zip("rl", sorted(by))}
            most = min(self.edge(y) for y in np.linspace(*sorted(ys), 15)) - 0.13  # what is nearest already stays within reach
            drop = {s: np.array([max(near + self.inset, g[0] - most), g[1], fg.TT]) for s, g in grab.items()}
            lag = float(np.median([self.edge(y) for y in np.linspace(*sorted(ys), 15)])) - near
            if lag < 0.05 or min(g[0] - drop[s][0] for s, g in grab.items()) < 0.02:
                break
            self.drawing = True
            try:
                if not self.harder(lambda: self.carry(grab, drop, {s: np.array([1.0, 0, 0]) for s in grab}, lift=0.015, rise=0.0, under_edge=True, soft=True, grip_open=self.wide_enough(grab))):
                    continue
            finally:
                self.drawing = False
            self.note("drawn nearer", near_side_mm=[round(1000 * self.edge(y)) for y in np.linspace(*sorted(ys), 5)], wanted_mm=round(near * 1000))

    def fold_legs(self, quarters):
        self.laid = []
        first = self.begin[1] if self.begin else 1  # --ends-from: the folds before this one are in the recording
        if self.begin:
            # which points are which leg's shows only before the first fold (that of the garment as it's loaded, if the recording
            # starts later). The robot had driven to that fold's middle by then: undo it
            z = np.load(self.begin[0], allow_pickle=False)
            c = self.recorded(1)[0] if 1 in z["fold"] else np.array(np.load(self.first_cut, allow_pickle=False)["cloth_mm"][0] / 1000.0, float)
            self.put_cloth(c)
            y = self.plan_keys()
            y = y[[0, 4] if y[0][0] + y[4][0] < y[1][0] + y[5][0] else [1, 5], 1].min()
            self.put_cloth(c + [0, y + 0.03, 0])
        k = self.plan_keys()
        near = (0, 4) if k[0][0] + k[4][0] < k[1][0] + k[5][0] else (1, 5)
        far = (1, 5) if near == (0, 4) else (0, 4)
        line = float(np.mean([self.edge(k[j][1] * 0.8) for j in near] + [self.edge(k[j][1] * 0.8, low=False) for j in far])) 
        y = sorted(k[list(near), 1])
        parts = [(y[0] + 0.03, 0.0), (0.0, y[1] - 0.03)] if quarters else [(max(y[0] + 0.03, -SIDE_Y), min(y[1] - 0.03, SIDE_Y))]
        c = self.cloth()  # which points are which leg's: only used without --eyes, and by the paper cloth
        out = np.array([self.edge(v) for v in np.linspace(y[0] + 0.02, y[1] - 0.02, 30)], float)
        at = np.interp(c[:, 1], np.linspace(y[0] + 0.02, y[1] - 0.02, 30), out)
        self.flap = np.flatnonzero(np.abs(c[:, 0] - at) < 0.012)  # the outer seam of the leg on top
        self.top_layer = c[:, 0] < line
        where = 0.0
        for i, (a, b) in enumerate(parts, 1):
            m = 0.5 * (a + b) if quarters else 0.0
            if i >= first:
                if i == first > 1:
                    self.take_over(i, m - where)
                else:
                    self.drive(along=m - where)
                self.across([a - m, b - m], line)
            where = m
        if first <= len(parts):
            self.drive(along=-where)
            self.drive(turn=True)
        back, where = -where, 0.0
        for i, (a, b) in enumerate(parts, len(parts) + 1):
            a, b = -b, -a
            m = 0.5 * (a + b) if quarters else 0.0
            if i >= first:
                if i == first:
                    self.take_over(i, m - where, turn=back if i == len(parts) + 1 else None)
                else:
                    self.drive(along=m - where)
                # With 10 N most of the cloth slid out of the fingers on the way (157 points to 16), the legs stayed 8 cm apart at the hems, and the
                # ends took one leg at a time (hal, adult31 and adult33_leg_tall). So pull_on() grips harder.
                self.pull_on([a - m, b - m])
            where = m
        self.drive(along=-where)
        self.fold_ends(quarters)

    def fold_ends(self, quarters):
        if not self.ends_done and not self.rolled:
            self.line_up()
        if self.from_short_end:
            self.roll_up()
            self.park()
            return
        if quarters:
            for sign in (1, -1) if not self.ends_done else (-1,) * (self.ends_done < 2):
                c = self.plan_cloth()
                lo, hi = np.quantile(c[:, 1], [0.005, 0.995])
                if self.ends_done:  # a quarter of the strip lies on it already
                    first = (hi - lo) * 2 / 3
                    mid = lo + first
                if sign > 0:
                    mid = 0.5 * (lo + hi)
                    first = hi - mid
                line = mid + sign * first / 2
                at = self.end_over(sign, line)
                mid -= at
        c = self.plan_cloth()
        lo, hi = np.quantile(c[:, 1], [0.005, 0.995])
        # One hand takes the whole pile by the middle of an end: by the thinner one. From the thick one, 4.6 cm at the waist, half of the
        # layers slid out of the hand as it rose (hal, adult22_waist_tall)
        x = float(np.quantile(c[:, 0], [0.02, 0.98]).mean())
        high = {}
        for sign, end in ((1, hi), (-1, lo)):
            near = c[(np.abs(c[:, 1] - end) < 0.08) & (np.abs(c[:, 0] - x) < 0.04), 2]
            high[sign] = float(np.quantile(near, 0.95)) - fg.TT
        self.note("pile at the ends", left_mm=round(high[1] * 1000), right_mm=round(high[-1] * 1000))
        sign = 1 if high[1] < high[-1] - 0.003 else -1
        self.end_over(sign, 0.5 * (lo + hi))
        self.park()

    def size(self):
        """(shorter, longer side) in m of the smallest rectangle round the cloth."""
        c = self.cloth()[:, :2]
        best = None
        for a in np.radians(np.arange(0, 90, 1.0)):
            e = np.sort(np.ptp(c @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]), axis=0))
            if best is None or e[0] * e[1] < best[0] * best[1]:
                best = e
        return best

    def check(self):
        a, b = self.size() * 100
        fill = fn.rect_fill(self.cloth(), self.sim.model.tri_indices.numpy()) * 100
        d = {}
        for name, v, op, t in (("short side", a, "<=", MAX_SIZE[0] * 100), ("long side", b, "<=", MAX_SIZE[1] * 100), ("filled %", fill, ">=", FILL * 100)):
            d[name] = {"cm": round(float(v), 1), "rule": f"{op} {t:.0f}", "passed": bool(v <= t if op == "<=" else v >= t)}
        return all(x["passed"] for x in d.values()), d


class AdultEpisode(Adult, fg.Episode):
    def __init__(self, *a):
        super().__init__(*a)
        self.start()


class PaperAdult(Adult, paper_fold.PaperEpisode):
    pushes = False

    def __init__(self, *a):
        super().__init__(*a)
        self.start()
        self.cloth_frames = collections.deque(maxlen=1)  # nobody replays paper, and a minute of it is 5 GB

    def release(self, at, floor, **kw):
        if self.drawing:  # the whole garment comes along
            v, by = self.sim.v, sorted((at[s][0][1], at[s][0][0] - self._way[s][0]) for s in at)
            v[:, 0] += np.interp(v[:, 1], *zip(*by))
            self.states.append(v.copy())
            return fg.Episode.release(self, at, floor, **kw)
        if not self.pulling:
            return super().release(at, floor, **kw)
        # an edge taken on: the crease follows half as far, so what lies between moves in proportion
        v = self.sim.v
        order = sorted(at, key=lambda s: at[s][0][1])
        # On simulated cloth (hal, adult19, long trousers, pitch robot, fold 4) a pull of 6 to 7 cm moved the leg about 3 cm at
        # the hand, 1 cm 25 cm further on, and nothing from 40 cm on. So beyond the hands the shift fades out. Longer pulls: not seen yet.
        ys, dx = [at[s][0][1] for s in order], [at[s][0][0] - self._way[s][0] for s in order]
        by = np.interp(v[:, 1], [ys[0] - FADE, *ys, ys[-1] + FADE], [0, *dx, 0])
        v[self.top_layer, 0] += by[self.top_layer]
        self.states.append(v.copy())
        fg.Episode.release(self, at, floor, **kw)

    def put_cloth(self, c):
        self.sim.v = c
        self.states.append(c.copy())


def lay_out():
    """Garment and table as this file wants them; changes fold_garment's settings for the whole process."""
    fg.TABLE.clear()
    fg.TABLE.update(TABLE)
    for k in fg.CENTRE:
        fg.CENTRE[k], fg.BASE_YAW[k] = (MIDDLE, 0.0), 0.0
    fg.UNHOOKS = 3  # one was not enough twice on thick edges (hal, adult49_roll_tall, adult50_top_tall)
    fn.FACES, fn.CLOTH_RADIUS = True, 0.1  # as in run_grab_sweep.sh
    fn.SHAPE_PRESS, fg.GRIP_FORCE = 4.0, 10.0  # harder fingers: clean in 14 of 16 cases of run_edge_sweep.sh, softer 10. 10 N slips less than 5 (grip_bench.py)
    fg.GRIP_CLOSED, fg.DROP_CLEAR = GRIP / 2, CLEAR
    fg.FAR_EDGE.clear()
    fg.LAYOUTS.clear()
    fg.POS_JITTER, fg.YAW_JITTER = 0.015, np.radians(4)  # the robot looks and lines itself up first


def lay_top(asset):
    """Where a T-shirt goes on the table: in the middle if its sleeves don't hang over the edge there, else 4 cm nearer, as the far
    side of the wider ones is out of the pitch arms' reach."""
    v = G.load("top_short", rel=G.ASSETS["top_short"][asset], size="adult").vertices
    fg.CENTRE["top_short"] = (MIDDLE - (0.0 if np.ptp(v[:, 0]) / 2 < MIDDLE - TABLE["x"][0] - 0.02 else 0.04), 0.0)


def paper(kind, asset, seed, eyes=False):
    ep = PaperAdult(G.load(kind, rel=G.ASSETS[kind][asset], size="adult"), seed)
    if eyes:
        import fold_eyes

        ep.eyes = fold_eyes.Eyes(ep, seed)
    ep.wait(0.1)
    try:
        ep.fold()
        err = ""
    except fg.Refused as e:
        err = f"refused: {e}"
    ok, d = ep.check()
    gap, low = round(ep.min_arm_gap * 1000), round(ep.min_table_gap * 1000)
    good = ok and not err and not ep.touched_itself and gap >= 0 and low >= -1 and ep.max_joint_speed <= fg.JUMP_SPEED
    return ep, good, d, err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--hand", help="other hands than stock: wide_low (18 cm hand on the low right arm), wide_250 (on both), see robot/aharobot/variants.py")
    ap.add_argument("--garment", choices=("top_short", "pant_long", "pant_short"), default="top_short")
    ap.add_argument("--assets", default="Seen_0", help="comma-separated names from garments.ASSETS, or all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--paper", action="store_true", help="check the plan and the arms' motion without cloth")
    ap.add_argument("--eyes", action="store_true", help="plan from the head camera's pictures (fold_eyes.py)")
    ap.add_argument("--grip", type=float, default=GRIP, help="m between the closed fingers")
    ap.add_argument("--force", type=float, default=None, help="N, how hard the fingers press (fold_garment.GRIP_FORCE)")
    ap.add_argument("--ends-from", nargs=2, metavar=("CUT_NPZ", "FOLD"), default=None, help="trousers: take the cloth as it lay before"
                    " this fold in a cut recording (cloth_mm, fold, event) of the same garment, and go on from there; long trousers and T-shirts from any fold, shorts only the ends")
    ap.add_argument("--before", default=None, metavar="CUT_NPZ", help="with --ends-from, if that recording itself went on from another:"
                    " the one that has the first fold")
    ap.add_argument("--ends-done", type=int, default=0, help="with --ends-from: this many ends (long trousers 0 to 2, T-shirt 0 or 1) are over already in that recording")
    ap.add_argument("--end-lift", type=float, default=Adult.end_lift, help="how high the ends are carried, as a share of how far")
    ap.add_argument("--stretch", type=float, default=10.0, help="times fold_newton's stretch stiffness; 10 is the soft end of cotton, see drag_bench.py")
    ap.add_argument("--iterations", type=int, default=fn.ITERATIONS, help="of the cloth solver; more are needed for stiffer cloth")
    ap.add_argument("--firm", action="store_true", help="what the fingers have closed on can't slip out until they open")
    ap.add_argument("--second-bite", type=float, default=0.0, metavar="M", help="after closing on an edge that is to be turned over, open, go this much further in and close again")
    ap.add_argument("--folds", type=int, default=None, help="stop after this many; 0 only lets the garment settle")
    ap.add_argument("--device", default=None)
    ap.add_argument("--vertices", type=int, default=None, help="simplify the mesh (crash tests only)")
    ap.add_argument("--substeps", type=int, default=20)
    ap.add_argument("--friction", type=float, nargs="+", default=PADS, help="see fold_garment.py; the default has"
                    " the silicone pads of the parts list on the fingers' inner faces")
    ap.add_argument("--out", type=Path, default=Path("fold_runs/adult"))
    a = ap.parse_args()
    if a.ends_from and a.garment == "pant_long" and 1 < int(a.ends_from[1]) <= 4:  # which points are which leg's shows only before the first fold
        cut = a.before or a.ends_from[0]
        if 1 not in np.load(cut, allow_pickle=False)["fold"]:
            ap.error(f"{cut} doesn't have the trousers' first fold, which folds 2 to 4 need: name a recording that does with --before")
    fg.au.use_robot(a.robot, a.hand)
    lay_out()
    fg.GRIP_CLOSED = a.grip / 2
    if a.force:
        fg.GRIP_FORCE = a.force
    fn.MU = tuple(a.friction) if a.friction else None
    names = [n for n in G.ASSETS[a.garment] if n not in G.NOT_ADULT.get(a.garment, ())] if a.assets == "all" else a.assets.split(",")
    Adult.end_lift, Adult.second_bite = a.end_lift, a.second_bite
    AdultEpisode.firm = a.firm
    fn.STRETCH, fn.ITERATIONS = a.stretch, a.iterations
    Adult.first_cut, Adult.ends_done = a.before, a.ends_done
    Adult.begin = (a.ends_from[0], int(a.ends_from[1])) if a.ends_from else None
    good = 0
    for n in names:
        if a.garment == "top_short":
            lay_top(n)
        if a.paper:
            ep, ok, d, err = paper(a.garment, n, a.seed, a.eyes)
            print(f"== {a.robot} {a.garment} {n} seed {a.seed}: {'ok' if ok else 'NO'}  " + "  ".join(f"{k} {v['cm']} ({v['rule']})" for k, v in d.items())
                  + f"  arms {ep.min_arm_gap * 1000:.0f} mm apart, touched itself: {ep.touched_itself or 'no'} (nearest {ep.min_self_gap * 1000:.0f} mm), fingers {ep.min_table_gap * 1000:.0f} mm above the table, {ep.folds_done} folds, "
                  + f"{ep.drives} drives, {len(ep.qpos_frames) / ep.sim.fps:.0f} s  {err}", flush=True)
        else:
            ok = fg.run(a.garment, a.seed, a.device, a.vertices, a.substeps, a.out if a.out.name == a.robot else a.out / a.robot, asset=n, episode=AdultEpisode, eyes=a.eyes, stop_after=a.folds)["success"]
        good += ok
    print(f"{good}/{len(names)} passed")
    return good == len(names)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
