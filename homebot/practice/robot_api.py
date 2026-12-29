"""What a practice session may use of a robot. Nothing here, in session.py or in the tasks
knows about a simulator; standin.py implements this for the simulated robots, and a driver
for the real one has to implement the same methods.

Poses are (position (3,), rotation (3, 3)) in the frame the stations are given in: the
robot's base as it stood when the session began. Rotation columns are the hand's x, y
(finger opening direction) and z (approach) axes. Hands are "left" and "right".
"""

from __future__ import annotations


class Stopped(RuntimeError):
    """The robot stopped a move by itself: a motor stayed at its limit, or someone pressed stop."""


class PracticeRobot:
    name: str  # which robot design, for the records
    hands = ("right", "left")
    max_opening: float  # m between the fingers

    # ---- moving
    def reachable(self, hand, poses, base=None) -> bool:
        """Whether the hand can go through these poses in straight lines, clear of the
        furniture in the driver's own map and of the robot itself, with the base where it is or
        at `base`. The map holds what stays put, not the laundry or the dish."""

    def stand_for(self, hand, poses, near): ...  # a base (x, y, yaw) from which the hand reaches the poses, or None

    def route(self, start, goal, hand=None, poses=None) -> bool:
        """Whether the base has a clear way from one place to another, with `hand` where it
        is after going through `poses` (given for the base at `start`), or the arms as they are."""

    def move(self, hand, pose, seconds=1.5, straight=True) -> float:
        """Go there; returns how far off the hand ended up, measured by the joint encoders (m).
        Raises Stopped if a motor stays at its limit (see effort_stop)."""

    def open_hand(self, hand, opening) -> None: ...
    def close_hand(self, hand) -> float: ...  # closes at limited speed; returns the opening left, m
    def rest(self) -> None: ...  # both arms out of the head camera's view of the work area
    def drive(self, base) -> bool: ...  # base = (x, y, yaw); False if it did not get there
    def wait(self, seconds) -> None: ...
    def stop(self) -> None: ...  # hold still now

    # ---- sensing
    def hand_pose(self, hand): ...
    def opening(self, hand) -> float: ...
    def base(self): ...  # x, y, yaw by odometry
    def now(self) -> float: ...  # s, one clock for everything recorded
    def joints(self) -> dict: ...  # {"measured": [...], "commanded": [...], "effort": [...], "names": [...]}
    def look(self, camera): ...  # "head", "right_wrist" or "left_wrist" -> vision.camera.Frame (colour, depth, pose)
    def outline(self, camera):
        """Where the robot sees itself: an image of booleans the size of look(camera)'s, from
        its joint angles and its own 3D model. Depth next to the arm can't be trusted, so the checks
        leave it out. None = not available (then false readings there can count as cloth)."""
        return None

    def picture(self, camera): ...  # colour only, cheap, for video
    def every(self, hz, callback) -> None: ...  # call back at this rate from now on, while moving too; hz=0 removes it

    # ---- what the grasp planner needs to know about the hand
    finger_reach = 0.015  # m the fingertips extend past the hand pose's origin
    hand_width = 0.20  # m, the part behind the fingers, along the opening direction
    hand_back = 0.07  # m from the hand pose's origin back to that part


ALLOWED = [n for n in vars(PracticeRobot) if not n.startswith("_")] + ["name", "max_opening"]


class OnlySensors:
    """The robot as a session sees it: the methods above and nothing else. It is wrapped
    around the stand-in so that no simulator knowledge can leak into practice code."""

    def __init__(self, robot):
        object.__setattr__(self, "_OnlySensors__r", robot)

    def __getattr__(self, name):
        if name not in ALLOWED:
            raise AttributeError(f"{name} is not part of the practice interface (robot_api.py)")
        return getattr(object.__getattribute__(self, "_OnlySensors__r"), name)
