"""One practice session: pick something up, move it, check with the robot's own sensors what
happened, record it, and go on without a person putting things back.

A task (laundry.py, dishes.py) says what to move where and what a grasp looks like. This file
runs the attempts, decides the outcome and when to stop and ask for help.

Outcomes, the first group good, the rest problems:
    moved            picked up, carried and put down where intended
    missed           the fingers closed and nothing came up
    slipped          something was between the fingers, and gone after lifting
    dropped          held after lifting, gone before the hand was at its goal
    misplaced        let go, but it isn't where it should be
    stuck_to_hand    still hanging from the open hand
    stopped          a motor stayed at its limit (caught on something, or pressing on it)
    out_of_reach     no grasp that the arms can reach, or no way there for the base
    crashed          the program failed or was interrupted
Flags on any outcome mark near misses: "doubtful" (sensors disagree), "stopped_short" (the hand
was held up on its way down), "losing_grip" (the opening changed while carrying),
"off_target", "pushed_base" (the arm shoved the robot itself along while putting something down).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .record import GOOD, Attempt, Settings, code_version, write_json
from .robot_api import Stopped
from .scan import mounted, view_pose


@dataclass
class Grasp:
    hand: str
    pick: list  # poses, the last one is where the fingers close
    lift: tuple  # pose to look at the result from
    place: list  # poses, the last one is where the fingers open
    opening: float  # m between the fingers on the way in
    features: dict  # numbers the chooser learns from
    info: dict = field(default_factory=dict)  # anything else worth saving
    carry_height: float = 1.15  # m, of the hand while driving
    bases: list | None = None  # where the base stands to pick up and to put down (tasks that drive)

    def saved(self):
        return dict(hand=self.hand, pick=self.pick, lift=self.lift, place=self.place, opening=self.opening,
                    features=self.features, info=self.info, bases=self.bases, carry_height=self.carry_height)


@dataclass
class Limits:
    attempts: int = 20
    minutes: float = 60.0
    misses_in_a_row: int = 6  # then ask a person
    stop_file: str = "STOP"  # creating this file in the session's folder ends it after the current attempt


def ride(pose, a, b):
    """Where a hand pose ends up when the base drives from a to b (x, y, yaw) with the arm still."""
    c, s = np.cos(b[2] - a[2]), np.sin(b[2] - a[2])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return R @ (np.asarray(pose[0]) - np.r_[a[:2], 0]) + np.r_[b[:2], 0], R @ pose[1]


class NeedsPerson(RuntimeError):
    """The session can't go on by itself; the message says what to do."""


class Session:
    def __init__(self, robot, task, data: Path, strategies, limits=None, settings=None, seed=0, name=None, ask=None):
        """strategies: one, or several to compare; they take turns, so that both meet the
        same conditions. ask(message) -> True to go on after a person has helped."""
        self.robot, self.task = robot, task
        self.strategies = strategies
        self.limits, self.settings = limits or Limits(), settings or Settings()
        self.rng = np.random.default_rng(seed)
        self.ask = ask or (lambda message: False)
        self.dir = Path(data) / (name or time.strftime("%Y%m%d_%H%M%S_") + task.name)
        self.dir.mkdir(parents=True, exist_ok=False)
        self.meta = dict(task=task.name, robot=robot.name, code=code_version(), home=task.home.name,
                         strategies=[s.name for s in strategies], seed=seed, began=time.strftime("%Y-%m-%d %H:%M:%S"))
        write_json(self.dir / "session.json", self.meta)
        self.results, self.holding = [], False
        self.stuck = None  # what a person has to do before the arms may move again

    def run(self, after=None):
        """after(attempt dict): called once an attempt is saved (the stand-in's referee)."""
        t0, bad = self.robot.now(), 0
        why = "done: number of attempts reached"
        n = 0  # folder number; an attempt that only asked for help doesn't count
        while len(self.results) < self.limits.attempts:
            if (self.dir / self.limits.stop_file).exists():
                why = "stopped by the STOP file"
                break
            if self.robot.now() - t0 > self.limits.minutes * 60:
                why = "time is up"
                break
            try:
                r = self.attempt(n)
                n += 1
            except NeedsPerson as e:
                n += (self.dir / f"{n:04d}").exists()
                if self.ask(str(e)):
                    self.task.reset()
                    continue
                why = f"needs a person: {e}"
                break
            if after:
                after(r)
            self.results.append(r)
            if self.stuck:
                why, self.stuck = f"needs a person: {self.stuck}", None
                if self.ask(why):
                    self.task.reset()
                    continue
                return self._end(why)  # don't move the arms
            bad = 0 if r["outcome"] == GOOD else bad + 1
            if bad >= self.limits.misses_in_a_row:
                if not self.ask(f"{bad} attempts in a row failed (last: {r['outcome']}). Have a look, then go on?"):
                    why = f"needs a person: {bad} attempts in a row failed, the last one {r['outcome']}"
                    break
                self.task.reset()
                bad = 0
        self.robot.rest()
        return self._end(why)

    def _end(self, why):
        self.meta |= dict(ended=time.strftime("%Y-%m-%d %H:%M:%S"), why=why, attempts=len(self.results),
                          outcomes={o: sum(r["outcome"] == o for r in self.results) for o in sorted({r["outcome"] for r in self.results})})
        write_json(self.dir / "session.json", self.meta)
        return self.meta

    # ------------------------------------------------------------------
    def attempt(self, n) -> dict:
        r, task = self.robot, self.task
        strategy = self.strategies[n % len(self.strategies)]
        r.rest()
        move = task.next_move(self.rng)  # may look around; raises NeedsPerson
        rec = Attempt(self.dir / f"{n:04d}", r, ["head"] + [f"{h}_wrist" for h in r.hands], self.settings,
                      dict(task=task.name, robot=r.name, home=task.home.name, strategy=strategy.name, code=self.meta["code"],
                           move=move.saved(), item=getattr(task, "item", None), when=time.strftime("%Y-%m-%d %H:%M:%S")))
        rec.stage("look")
        frame = rec.still("before")
        for name, fr in getattr(task, "seen", lambda: {})().items():  # pictures the task took to decide
            rec.keep(name, fr)
        cands = task.grasps(frame, move, self.rng)
        chance = strategy.chances([c.features for c in cands]) if cands else []
        pick, tried, t0 = None, [], time.thread_time()  # computing time: a busy computer mustn't change the choice
        for i in strategy.order([c.features for c in cands], self.rng) if cands else []:
            c = cands[i]
            ok = self._can(c)
            tried.append(dict(i=int(i), reachable=bool(ok)))
            if ok:
                pick = i
                break
            if len(tried) >= task.max_reach_checks or time.thread_time() - t0 > task.max_reach_s:
                break
        considered = dict(considered=[dict(c.saved(), chance=None if np.isnan(p) else round(float(p), 3)) for c, p in zip(cands, chance)],
                          reach_checks=tried, chosen=None if pick is None else int(pick))
        if pick is None:
            task.gave_up(move)
            return rec.finish("out_of_reach", [], evidence=dict(candidates=len(cands)), **considered)
        g = cands[pick]
        rec.cameras = ["head", f"{g.hand}_wrist"]
        ev, flags, self.holding = {}, set(), False
        try:
            outcome = self._go(rec, g, move, frame, ev, flags)
        except Stopped as e:
            rec.note("stopped", why=str(e))
            outcome, ev["stopped"] = "stopped", str(e)
            try:
                self._back_off(g)
            except NeedsPerson as e:  # save the attempt first: these are the ones worth having
                self.stuck = str(e)
                rec.still("caught")
                return rec.finish(outcome, flags, evidence=ev, **considered)
        except NeedsPerson as e:  # something is in the hand and can't be put back
            self.stuck, outcome = str(e), "out_of_reach"
            rec.still("caught")
            return rec.finish(outcome, flags, evidence=ev, **considered)
        except BaseException as e:  # a fault in the program, or Ctrl-C: keep what was recorded
            rec.finish("crashed", flags, evidence=dict(ev, crashed=repr(e)), **considered)
            raise
        self._step_back(g)
        r.rest()
        rec.stage("look after")
        after = rec.still("after")
        outcome = task.settle(outcome, frame, after, g, move, ev, flags)
        if outcome != GOOD or flags:
            self._extra_looks(rec, g)
        task.finished(outcome, g, move, after)
        return rec.finish(outcome, flags, evidence=ev, **considered)

    def _can(self, c) -> bool:
        """Whether both ends are in reach; for tasks that drive, from where."""
        r = self.robot
        if not self.task.drives:
            return r.reachable(c.hand, [*c.pick, c.lift]) and r.reachable(c.hand, c.place)
        c.bases = [None, None]
        for k, poses in enumerate((c.pick, c.place)):
            here = c.bases[0] if k else r.base()
            c.bases[k] = here if r.reachable(c.hand, poses, here) else r.stand_for(c.hand, poses, poses[-1][0][:2])
            if c.bases[k] is None:
                return False
        for c.carry_height in self.task.carry_heights:  # up, across, down: also without a drive between
            if (r.reachable(c.hand, [self._high(c), *c.place], c.bases[1])
                    and r.reachable(c.hand, [c.lift, *self._raised(c)], c.bases[0])
                    and r.route(*c.bases, c.hand, self._raised(c)[-1])):
                return r.route(r.base(), c.bases[0])
        return False

    def _high(self, g):
        """Above the goal, high enough to be driven there."""
        p, R = g.place[0]
        return np.r_[p[:2], max(p[2], g.carry_height)], R

    def _raised(self, g):
        """Straight up from the pick, then the arm as it will be above the goal, so that it
        only has to go down after the drive."""
        p, R = g.lift
        return [(np.r_[p[:2], max(p[2], g.carry_height)], R), ride(self._high(g), g.bases[1], g.bases[0])]

    def _go(self, rec, g, move, frame, ev, flags) -> str:
        r, task = self.robot, self.task
        if g.bases:
            rec.stage("drive")
            if not r.drive(g.bases[0]):
                ev["no_route"] = "to the dish"
                return "out_of_reach"
        rec.stage("reach")
        r.open_hand(g.hand, g.opening)
        for k, p in enumerate(g.pick[:-1]):
            r.move(g.hand, p, task.seconds["reach"] if k == 0 else task.seconds["down"], straight=k > 0)
        rec.still("above", f"{g.hand}_wrist")
        rec.stage("grasp")
        ev["short_by_mm"] = round(1000 * r.move(g.hand, g.pick[-1], task.seconds["down"]), 1)
        if ev["short_by_mm"] > 1000 * task.short_ok:
            flags.add("stopped_short")
        ev["opening_closed_mm"] = round(1000 * r.close_hand(g.hand), 2)
        ev["effort_before"] = self._effort(g.hand)
        if "stopped_short" in flags and hasattr(task, "held_otherwise"):
            task.held_otherwise(g, move, r.hand_pose(g.hand))
        rec.stage("lift")
        r.move(g.hand, g.lift, task.seconds["lift"])
        r.wait(0.4)
        ev["opening_lifted_mm"] = round(1000 * r.opening(g.hand), 2)
        ev["effort_lifted"] = self._effort(g.hand)
        held, why = task.in_hand(rec.still("lifted"), g, r, ev, "lifted")
        ev["held_after_lift"] = why
        if held is None:
            flags.add("doubtful")
        if held is False:
            r.open_hand(g.hand, g.opening)
            between = ev["opening_closed_mm"] - ev["opening_lifted_mm"] > task.slip_mm
            return "slipped" if between else "missed"
        self.holding = True
        rec.stage("carry")
        if g.bases:
            for p in self._raised(g):
                r.move(g.hand, p, task.seconds["carry"])
            if not r.drive(g.bases[1]):
                ev["no_route"] = "to the goal"
                ev["drive_ended_short_mm"] = round(1000 * float(np.hypot(*np.subtract(g.bases[1], r.base())[:2])))
                self._put_back(g)
                return "out_of_reach"
            stood = r.base()
            r.move(g.hand, self._high(g), task.seconds["carry"])  # takes out what the drive was off by
        for p in g.place[:-1]:
            r.move(g.hand, p, task.seconds["carry"])
        r.wait(0.2)
        ev["opening_carried_mm"] = round(1000 * r.opening(g.hand), 2)
        if abs(ev["opening_lifted_mm"] - ev["opening_carried_mm"]) > task.slip_mm:
            flags.add("losing_grip")
        held, why = task.in_hand(rec.still("carried"), g, r, ev, "carried")
        ev["held_after_carry"] = why
        if held is False:
            self.holding = False
            r.open_hand(g.hand, g.opening)
            return "dropped"
        if held is None:
            flags.add("doubtful")
        rec.stage("put down")
        r.move(g.hand, g.place[-1], task.seconds["down"])
        g.info["let_go_at"] = r.hand_pose(g.hand)
        self.holding = False
        r.open_hand(g.hand, min(r.max_opening, max(g.opening, task.release_opening)))
        r.wait(0.3)
        r.move(g.hand, g.place[-2] if len(g.place) > 1 else g.lift, task.seconds["lift"])
        if g.bases:
            ev["base_pushed_mm"] = round(1000 * float(np.hypot(*np.subtract(r.base(), stood)[:2])), 1)
            if ev["base_pushed_mm"] > 20:
                flags.add("pushed_base")
        if task.stuck(rec.still("released"), g, r, ev):
            return "stuck_to_hand"
        return GOOD  # so far; task.settle looks where it ended up

    def _effort(self, hand):
        j = self.robot.joints()
        return {n: round(float(e), 3) for n, e in zip(j["names"], j["effort"]) if n.startswith(hand)}

    def _put_back(self, g):
        """Return what is in the hand to where it was picked up. Never opens the hand elsewhere."""
        r = self.robot
        if g.bases and not r.drive(g.bases[0]):
            raise NeedsPerson("the robot can't get back to where it picked up what is in its hand; take it out")
        r.move(g.hand, g.lift, 1.5)
        if r.move(g.hand, g.pick[-1], self.task.seconds["down"]) > 0.03:
            raise NeedsPerson("the hand can't get back down to where it picked up what it holds; take it out")
        self.holding = False
        r.open_hand(g.hand, g.opening)
        for p in g.pick[-2::-1] or [g.lift]:  # out the way it came in, or the arm knocks it over
            r.move(g.hand, p, 1.5)

    def _step_back(self, g, by=0.30):
        """Away from the dish before the arm folds: the driver's map doesn't hold the dish, and a
        folding arm swept one off the counter."""
        if not g.bases:
            return
        r = self.robot
        now = r.base()
        ends = (g.pick[-1][0], g.place[-1][0])
        away = np.subtract(now[:2], min((e[:2] for e in ends), key=lambda e: np.hypot(*np.subtract(e, now[:2]))))
        to = (*(now[:2] + by * away / max(np.linalg.norm(away), 1e-6)), now[2])
        if r.route(now, to):
            r.drive(to)

    def _back_off(self, g):
        r = self.robot
        try:
            if self.holding:  # never let go of a dish in the air
                if g.bases and np.linalg.norm(np.subtract(g.bases[0][:2], r.base()[:2])) > 0.03:
                    raise NeedsPerson("the arm stopped on the way to the goal with something in its hand; take it out")
                self._put_back(g)
                return
            r.open_hand(g.hand, r.max_opening)
            p, R = r.hand_pose(g.hand)
            r.move(g.hand, (np.r_[p[:2], max(p[2], g.lift[0][2])], R), 2.0)
        except Stopped:
            raise NeedsPerson("the arm is caught on something and could not back out") from None

    def _extra_looks(self, rec, g):
        """After a problem: photograph the place where it happened from around with the wrist
        camera, so that there is enough to see what went wrong and to rebuild the situation."""
        r = self.robot
        rec.stage("extra looks")
        end = int(any(name == "put down" for _, name in rec.data["stages"]))
        spot = (g.place if end else g.pick)[-1][0]
        if g.bases and not r.drive(g.bases[end]):
            return
        mount, taken = mounted(r, g.hand), 0
        for el, az in ((75, 180), (50, 200), (50, 290), (50, 110), (50, 20), (50, 250), (30, 200)):
            pose = view_pose(r, g.hand, mount, spot, az, el, 0.32)
            if pose is None:
                continue
            try:
                if r.move(g.hand, pose, 1.2, straight=False) < 0.03:
                    rec.still(f"extra{taken}", f"{g.hand}_wrist")
                    taken += 1
            except Stopped:
                break
            if taken == 4:
                break
        r.rest()
