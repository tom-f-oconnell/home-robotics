"""Ending a chore safely: how risky what the hand holds is, the battery kept back for it, and where to put it.

Nothing here moves the robot yet. It is the part that decides, kept apart so that it can be tested on its own
(sim/safety/abort.py). A skill should ask `may_start` before it picks up something risky, and `next_action` a few
times a second once it has to stop.

    plan = AbortPlan("knife", 0.2, [Spot("knife rack", (0.9, 0.3), 8)])
    may_start(plan, battery_wh_left)             # (False, "...why not") or (True, "")
    next_action(plan, beings, battery_wh_left)   # Action("put_down", spot, alert="alarm")
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOLD_W = 115.0  # W: everything on and holding still (sim/power/README.md, with a small computer)
MOVE_W = 200.0  # W: arms and base moving, about the worst second of a chore (same place)
HOLD_MIN = 15.0  # min of waiting for somebody to move away, with the alarm on
HOME_MIN = 4.0  # min of moving: put it down, drive to the dock
MARGIN = 1.5  # for what the battery gauge, its age and the estimates above get wrong
RESERVE_WH = MARGIN * (HOLD_W * HOLD_MIN + MOVE_W * HOME_MIN) / 60

# How far everybody has to be, level, from the hand and from where it is going (m), and the heaviest the arm may carry it.
# "plain": nothing that could hurt anybody by being dropped or touched.
CLEAR = {"plain": 0.35, "heavy": 0.6, "glass": 0.6, "sharp": 1.0, "hot": 1.0, "chemical": 0.8, "string": 0.35}
HEAVY_KG = 1.0  # a dropped kilogram from a counter's height carries about 9 J
MAX_KG = 1.5  # AhaRobot's published payload

# One place is enough: a second and third on other sides hardly helped in sim/safety/abort.py, because whoever is in the way is
# mostly near the hand itself.


class StopChore(BaseException):
    """The chore has to end now. str(): "battery", "blocked" or "asked". Not an ordinary Exception: skills turn those into "this step failed, go on"."""


@dataclass(frozen=True)
class Spot:
    name: str
    xy: tuple[float, float]  # m, in the same frame as the beings
    seconds: float  # to put it down there from here


@dataclass(frozen=True)
class Being:
    xy: tuple[float, float]
    v: tuple[float, float] = (0.0, 0.0)  # m/s


@dataclass
class AbortPlan:
    kind: str
    kg: float
    spots: list[Spot]
    hand: tuple[float, float] = (0.5, 0.0)

    @property
    def clear(self) -> float:
        return max(CLEAR[self.kind], CLEAR["heavy"] if self.kg >= HEAVY_KG else 0.0)

    @property
    def risky(self) -> bool:
        return self.kind != "plain" or self.kg >= HEAVY_KG


@dataclass(frozen=True)
class Action:
    what: str  # "put_down", "hold", or "lower" (the battery's last resort: straight down, slowly, stopping on touch)
    spot: Spot | None
    alert: str  # "none", "notice" (steady light, one soft chime) or "alarm" (flashing light and sound)


def may_start(plan: AbortPlan, wh_left: float, wh_for_step: float = 5.0) -> tuple[bool, str]:
    """Before picking something up."""
    if wh_left < RESERVE_WH + wh_for_step:
        return False, f"{wh_left:.0f} Wh left, {RESERVE_WH + wh_for_step:.0f} needed"
    if plan.kg > MAX_KG:
        return False, f"{plan.kg} kg is over the {MAX_KG} kg the arm may carry"
    if not plan.spots:
        return False, "nowhere to put it down"
    return True, ""


def _blocked(plan, spot, beings, ahead=1.0) -> bool:
    """Is anybody near the hand, near the way to the spot, or about to be, going the way they are now?"""
    a, b = np.array(plan.hand, float), np.array(spot.xy, float)
    way = b - a
    for who in beings:
        for t in (0.0, ahead / 2, ahead):
            p = np.array(who.xy, float) + t * np.array(who.v, float)
            s = np.clip((p - a) @ way / max(way @ way, 1e-9), 0.0, 1.0)
            if np.hypot(*(p - a - s * way)) < plan.clear:
                return True
    return False


def next_action(plan: AbortPlan, beings, wh_left: float) -> Action:
    """Once the chore has to stop: the quickest place that is clear; if none is, hold still and sound the alarm;
    with the battery nearly gone, lower it where it is."""
    open_ = [s for s in plan.spots if not _blocked(plan, s, beings)]
    if open_:
        return Action("put_down", min(open_, key=lambda s: s.seconds), "alarm" if plan.risky else "notice")
    if wh_left < RESERVE_WH / MARGIN * 0.25:
        return Action("lower", None, "alarm")
    return Action("hold", None, "alarm" if plan.risky else "notice")
