"""When and how a skill looks, if the robot goes by its eyes (homebot/eyes.py). If it doesn't, all of these do nothing.

    def way():                                   # plans from ctx.world and drives
        ...
    fail = arriving(ctx, [item], way)            # looks on arrival, and runs `way` again if the item is not where it was thought to be
    head(ctx, item, "tool_stand")                # a look from here: first where the robot itself stands, then the things
    wrist(ctx, "right", item, poses)             # hold that hand's camera over the item
    in_hand(ctx, "left", tool, lines)            # how the tool lies in the hand, seen from that hand's own camera

What hangs or stands in a fixed place on something has location.on = that thing and from_it = its place
in that thing's frame in the tool list (manipulation.home_of). It is found by finding what it is on.
"""

from __future__ import annotations

import math
import os

import numpy as np

from . import outlines
from .core import Check, SkillResult
from .wrist_eyes import aim_head, calibrate, cam

ITEM_MOVED, BASE_MOVED = (0.0025, math.radians(1.5)), (0.015, math.radians(1.0))  # more than this, and the way is planned again
STALE = 20.0  # s: a thing last seen longer ago than this, and not seen now, is looked for again with the arms out of the way


class _Moved(Exception):
    pass


class _Missing(Exception):
    """Never seen in this run, and not seen now either: nothing to go by but a map that may be centimetres out."""


def seeing(ctx) -> bool:
    return hasattr(ctx.world, "look")


def judge(ctx):
    """The world that says whether a step worked. That is still the simulator, also for a robot that goes by its eyes."""
    return ctx.truth if getattr(ctx, "truth", None) is not None else ctx.world


def home(ctx, name):
    """Where a thing or place belongs: (pos, R), from what it stands or hangs on if the robot goes by its eyes."""
    loc = ctx.tools.get(name)["location"]
    a = math.radians(loc.get("yaw_deg", 0.0))
    Z = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    if seeing(ctx) and "on" in loc:
        q, Q = ctx.world.pose(loc["on"])
        a = math.radians(loc.get("turned_deg", 0.0))
        return q + Q @ np.asarray(loc["from_it"], float), Q @ outlines.turned(Q, a)
    return np.array(loc["pos"], float), Z


def put_down(ctx, item, z, xy=None):
    """It has been let go: it stands upright at this height, which the robot knows better than a picture shows. xy: where, if
    something there has lined it up."""
    if seeing(ctx):
        p, R = ctx.world.pose(item)
        ctx.world.place(item, [*(p if xy is None else xy)[:2], z], outlines.turned(None, math.atan2(R[1, 0], R[0, 0])))


def _held(ctx):
    return set(ctx.memory.get("held", {}).values())


def _under(ctx, names):
    """What to look for: a hanging tool is found by its stand."""
    out = []
    for n in names:
        on = ctx.tools.items.get(n, {}).get("location", {}).get("on")
        if n in _held(ctx):
            continue
        n = on or n
        if n not in out:
            out.append(n)
    return out


def _place(ctx, n, pos, R):
    w = ctx.world
    if w._nth(n) is None:
        q, Q = w.pose(n)
        turn = math.atan2(R[1, 0], R[0, 0]) - math.atan2(Q[1, 0], Q[0, 0])
        w.b.believe(w.body(n), pos[0] - q[0], pos[1] - q[1], math.atan2(math.sin(turn), math.cos(turn)))
    else:
        w.place(n, pos, R)


def _by_shape(w, frame, n, guess, sd):
    fix = w.marks().marks.find_thing(w.b.bd, frame, w.body(n), sd)
    if not (fix and fix.sure):
        return None
    return guess[0] + [fix.x, fix.y, 0], outlines.turned(None, fix.turn) @ guess[1]


def _find(ctx, frame, n, cam_name):
    w = ctx.world
    guess, before = w.pose(n), w.miss(n)
    fixed = w._nth(n) is None
    sd = (0.02, 0.02, 0.06) if n not in w.seen else (0.01, 0.01, 0.03)
    got = w.finders[n]([frame], n, guess) if n in w.finders else _by_shape(w, frame, n, guess, sd)
    if got is not None:
        _place(ctx, n, *got)
        w.seen[n] = float(w.b.d.time)
        for k, it in ctx.tools.items.items():  # what hangs on it comes along
            if fixed and it.get("location", {}).get("on") == n and k not in _held(ctx) and w._nth(k) is not None:
                w.place(k, *home(ctx, k))
    w.log.append(dict(t=round(float(w.b.d.time), 1), item=n, cam=cam_name, found=got is not None, before_mm=before, after_mm=w.miss(n)))
    if os.environ.get("HOMEBOT_LOOKS"):  # keep the pictures, half size, to see why something wasn't found
        import imageio.v2 as iio

        iio.imwrite(os.path.join(os.environ["HOMEBOT_LOOKS"], f"{w.b.d.time:06.1f}_{n}_{cam_name}_{'yes' if got else 'no'}.png"), frame.rgb[::2, ::2])
    return got is not None


def head(ctx, *names, at=None) -> dict:
    """Look with the head camera: where the robot stands, then the things. `at`: a point to look at if there are no things.
    The head is turned back afterwards: the arms' ways are checked against the head as it is."""
    if not seeing(ctx):
        return dict.fromkeys(names, True)
    from vision.aim import turn_head

    d = ctx.world.d
    was = [float(d.actuator(a).ctrl[0]) for a in ("head_pan", "head_tilt")]
    try:
        return _head(ctx, names, at)
    finally:
        turn_head(ctx.robot.ctrl, *was)


def _back(r, by, step=0.05):
    """Straight back, as far as there is room."""
    for _ in range(round(by / step)):
        x, y, a = r.base_pose()
        if r.keep_out is not None and r.keep_out(x - step * math.cos(a), y - step * math.sin(a), a) and not r.keep_out(x, y, a):
            break
        r.push_ahead(-step)
    r.push_ahead(0)


def _head(ctx, names, at):
    from vision import landmarks

    w = ctx.world
    todo = _under(ctx, names)
    M = w.marks()
    pts = [w.pose(n)[0] for n in todo] or [np.asarray(at, float)]
    mid = np.mean(pts, 0)
    before = w.b.off()
    aim_head(w, pts)
    M.calibrate()
    fix = landmarks.look(w.b, M.marks, M.camera)
    if not (fix and fix.sure):  # too little furniture in the picture: look to either side
        x, y, _ = ctx.robot.base_pose()
        ahead = (mid[:2] - [x, y]) / max(1e-6, float(np.linalg.norm(mid[:2] - [x, y])))
        for s in (0.45, -0.45):
            aim_head(w, [mid + [-ahead[1] * s, ahead[0] * s, 0]])
            fix = landmarks.look(w.b, M.marks, M.camera)
            if fix and fix.sure:
                break
        aim_head(w, pts)
    w.log.append(dict(t=round(float(w.b.d.time), 1), item="own place", cam="head_cam", found=bool(fix and fix.sure),
                      before_mm=[round(1e3 * float(np.hypot(*before[:2])), 1), 0, round(math.degrees(abs(before[2])), 2)],
                      after_mm=[round(1e3 * float(np.hypot(*w.b.off()[:2])), 1), 0, round(math.degrees(abs(w.b.off()[2])), 2)]))
    if not todo:
        return {}
    frame = w.see()
    out = {n: _find(ctx, frame, n, "head_cam") for n in todo}
    lost = [n for n in todo if not out[n] and w.b.d.time - w.seen.get(n, -1e9) > STALE]
    if lost:  # most often one of the robot's own arms is in front of it
        held = ctx.memory.get("held", {})
        if len(held) < 2:
            for h in ctx.robot.hands:  # up and back first: folding over the counter knocks things down
                if h not in held:
                    ctx.robot.raise_arm(h, 0.25)
            _back(ctx.robot, 0.35)
            ctx.robot.retract(keep=tuple(held))
            aim_head(w, pts)
            frame = w.see()
            out.update({n: _find(ctx, frame, n, "head_cam") for n in lost})
    for n in [n for n in lost if not out[n]]:
        for s in (0.25, -0.25):
            aim_head(w, [w.pose(n)[0] + [s, 0.0, 0.0]])
            if _find(ctx, w.see(), n, "head_cam"):
                out[n] = True
                break
    return out


def _near(ctx, names, far=1.2):
    x, y, _ = ctx.robot.base_pose()
    return all(np.hypot(*(ctx.world.pose(n)[0][:2] - [x, y])) < far for n in _under(ctx, names))


def _turned(a, b):
    return float(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))


def _room_to_drive(r, step=0.05, times=4):
    """A look can show that the robot stands nearer to the furniture than its drives are planned to go: then straight back first."""
    for _ in range(times):
        if r.keep_out is None or not r.keep_out(*r.base_pose()):
            return
        r.push_ahead(-step)
    r.push_ahead(0)


def arriving(ctx, names, way, at=None, times=3):
    """Run way(), which plans and drives. After each drive in it the robot looks for `names`, and way() starts from the top if they, or
    the robot itself, are not where they were thought to be. So way() must not have picked anything up before its last drive."""
    if not seeing(ctx):
        return way()
    r, w = ctx.robot, ctx.world
    drive_to, arrived = r.drive_to, w.arrived
    todo = _under(ctx, names)
    if todo and (_near(ctx, names) or any(n not in w.seen for n in todo)):  # once close, an arm may be in front of it
        head(ctx, *names, at=at)
    elif w.b.unsure[0] > 0.012 or w.b.unsure[2] > math.radians(1):  # before setting off, where am I?
        head(ctx, at=at if at is not None else np.mean([w.pose(n)[0] for n in todo], 0))
    for k in range(times):
        def then_look(*a, last=k == times - 1, **kw):
            _room_to_drive(r)
            ok = drive_to(*a, **kw)
            if ok:
                was, base = {n: w.pose(n) for n in _under(ctx, names)}, np.array(r.base_pose())
                head(ctx, *names, at=at)
                unseen = [n for n in was if n not in w.seen]
                if unseen:
                    raise _Missing(unseen)
                off = [(float(np.linalg.norm(w.pose(n)[0] - q)), _turned(Q, w.pose(n)[1])) for n, (q, Q) in was.items()]
                d = np.array(r.base_pose()) - base
                if not last and (any(a > ITEM_MOVED[0] or b > ITEM_MOVED[1] for a, b in off) or np.hypot(*d[:2]) > BASE_MOVED[0] or abs(d[2]) > BASE_MOVED[1]):
                    raise _Moved
            return ok

        r.drive_to, w.arrived = then_look, lambda: None  # one look places the robot and the things together
        try:
            return way()
        except _Moved:
            continue
        except _Missing as e:
            return SkillResult(False, [Check("seen", False, e.args[0], source="robot", real_robot="head camera")], "not_seen")
        finally:
            r.drive_to, w.arrived = drive_to, arrived


def wrist(ctx, hand, item, poses=(), go=None) -> bool:
    """Look at the item with the camera on this hand, from where the hand is or from the first of `poses` from which it is found.
    go(pose) brings the hand to a pose."""
    if not seeing(ctx):
        return True
    for pose in poses or (None,):
        if pose is not None:
            if ctx.robot.reachable_here({hand: [pose]}, ignore=ctx.world.bodies(item), tol=0.02) is None:
                continue
            go(pose)
        ctx.robot.wait(0.15)
        if _find(ctx, ctx.world.see(cam(hand)), item, cam(hand)):
            return True
    return False


def in_hand(ctx, hand, tool, lines, reach=0.006, turn=math.radians(6), least=0.45) -> bool:
    """Correct how the tool lies in the hand, from that hand's own camera. lines: outlines of it that show there.
    The fingers closed on it, so it can't be far off: a place some mm away has to fit clearly better (once a wrong one 6 mm away won)."""
    if not seeing(ctx):
        return True
    w = ctx.world
    before, (p, R) = w.miss(tool), w.pose(tool)
    f = outlines.slide([w.see(cam(hand))], lines, p, R, reach=reach, turn=turn, step=0.001, judge=lambda q: -60.0 * float(np.linalg.norm(q - p)))
    ok = f is not None and f.share > least
    if ok:
        w.place(tool, f.pos, outlines.turned(R, f.yaw))
    w.log.append(dict(t=round(float(w.b.d.time), 1), item=f"{tool} in the hand", cam=cam(hand), found=ok, share=f and round(f.share, 2), before_mm=before, after_mm=w.miss(tool)))
    return ok


__all__ = ["arriving", "calibrate", "head", "home", "in_hand", "judge", "put_down", "seeing", "wrist"]
