"""The whole robot takes bowls out of a dishwasher rack and puts them on their shelf, for bowls put in the
rack in different ways (placements.py finds the ways). With --load it first puts them in itself.

    MUJOCO_GL=egl python sim/bowl_placement/robot_bowls.py --robot tall_onepost --bowl bowl_white --place edge --seeds 0 1 2

--place edge: standing nearly on edge between the tines, at the spot that suits this bowl (SPOTS); down: upside down;
flat: the same, at random places;
careless: any attitude with the opening below level, anywhere it goes; plates: one bowl, up to 40 degrees from upside
down, beside plates that stand in all the tines left of it. Real dishwasher, lower rack, with
the plates that still fit beside the bowls. The low right arm takes a bowl by the rim, by the foot or, with
wide fingers, across; it stands it on the counter; the high left arm puts it on a 1.55 m shelf
(sim/design_study/unload_onepost.py and first_shelf.py). Positions are the simulator's.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np
import hook as H
import placements as P

sys.path.insert(0, str(P.REPO / "sim" / "design_study"))
import unload_onepost as uo  # noqa: E402

variants = P.variants
fs, al, g, scene, st = uo.fs, uo.al, uo.g, uo.scene, uo.st
from planning import ArmPlanner  # noqa: E402
from self_check import judge  # noqa: E402

X, Y, Z = np.eye(3)

# Standing on edge in the real lower rack: (tilt, heading, y in the rack), found with placements.py: the place where
# this bowl stays on edge most often when it is put down up to 1 cm and 6 degrees off.
SPOTS = {"simple": (121, 0, 0.0), "bowl_white": (121, 0, -0.14), "bowl_patterned": (121, -90, 0.08), "bowl_turquoise": (114, 0, 0.02)}
DOWN = ((0.0, 0.0), (0.17, 0.0))  # (x, y) of two bowls upside down
AIM = 14  # degrees further over than SPOTS when the robot puts a bowl in itself
ROOM = 0.025  # m between the low arm and the rack's wires when a bowl goes in: the hand ends up to 11 mm off and is corrected
FIRM = os.environ.get("HOMEBOT_GRIP_FIRM", "1") != "0"  # see press()
LET_GO = 0.015  # m each finger opens to let go of a rim: further, and the finger inside pushes the bowl along by its wall
STANDS = ((-90, 0.158, 0.16), (-90, 0.158, 0.03), (-90, 0.158, -0.10))  # one behind the other at the rack's right; placements.STAND_AT with --place stand: printed stands that hold a bowl on edge
XS = {0: (-0.02, 0.10), -90: (0.0, 0.17)}  # x of two bowls in the rack


def starts(bowl, place, seed, n=2):
    """[(tilt, heading, x, y)] for n bowls."""
    rng = np.random.default_rng(seed)
    if place == "plates":
        return [None, (180 - 40 * rng.random(), rng.uniform(-180, 180), 0.15 + rng.uniform(-0.01, 0.02), rng.uniform(-0.13, 0.13))]
    if place == "flat":
        return [(180, 0, (-0.02, 0.15)[k] + rng.uniform(-0.03, 0.03), rng.uniform(-0.13, 0.13)) for k in range(n)]
    if place == "careless":
        return [(180 - 80 * rng.random(), rng.uniform(-180, 180), (0.0, 0.16)[k] + rng.uniform(-0.02, 0.02), rng.uniform(-0.14, 0.14)) for k in range(n)]
    if place == "stand":
        P.use_bowl(bowl)
        shape = P.Shape(bowl)
        e = rng.uniform(-1, 1, (len(STANDS), 4))
        return [(P.STAND_TILT + 6 * e[k, 0], h + 6 * e[k, 1], *(P.stand_spot(shape, h, x, y) + 0.01 * e[k, 2:])) for k, (h, x, y) in enumerate(STANDS)]
    t, h, y = SPOTS[bowl] if place == "edge" else (180, 0, 0.0)
    e = rng.uniform(-1, 1, (n, 4))
    xs = XS[h] if place == "edge" else (0.0, 0.17)
    return [(t + 6 * e[k, 0], h + 6 * e[k, 1], xs[k] + 0.01 * e[k, 2], y + 0.01 * e[k, 3]) for k in range(n)]


def press(m, firm=FIRM):
    """Fingers told to shut press with the servo's full force (40 N between both) on anything from 4 mm up. As modelled they only do so on wide
    things: the force is a spring's, 2 N per mm of half thickness, 2.4 N a finger on a 5 mm rim. The real servo keeps pushing."""
    for s in "rl":
        a = m.actuator(f"{s}_gripper")
        if firm:
            k = float(a.forcerange[1]) / 0.002
            a.biasprm[2] *= np.sqrt(k / a.gainprm[0])
            a.gainprm[0], a.biasprm[1] = k, -k


def centre(ctrl, side, times=4) -> np.ndarray:
    """The closed hand gives way sideways (in the fingers' opening direction) to where the bowl has pushed it, as its joints tell, so that both fingers
    press alike. Else the one that came first pushes the stiff arm, and the bowl slips out on the way up. Returns how far the target moved (m)."""
    m, d, d2 = ctrl.m, ctrl.d, mujoco.MjData(ctrl.m)
    adr, c2 = ctrl.qadr[side], al.Controller(ctrl.m, d2)
    moved = np.zeros(3)
    for _ in range(times):
        d2.qpos[:] = d.qpos
        d2.qpos[adr] = told = np.array([d.ctrl[a] for a in ctrl.aids[side]])
        mujoco.mj_kinematics(m, d2)
        p, R = g.tcp_pose(m, d2, side)
        off = (g.tcp_pose(m, d, side)[0] - p) @ R[:, 1] * R[:, 1]
        if np.linalg.norm(off) < 0.0005:
            break
        q, err = c2._ik_once(side, p + off, False, 80, None, R)
        if err > 0.004 or np.abs(q - told).max() > 0.15:
            break
        ctrl.move_joints(side, q, 0.2)
        moved += off
    return moved


def build(robot, bowl, seed, poses, hand="stock", place=True, plates_to=-0.10):
    """unload_onepost.py's scene with the lower rack out, bowls set down in it (or parked on the counter)."""
    P.use_bowl(bowl)
    scene.use_dishwasher("real")
    scene.set_cupboard_height(1.55, 0.28)
    al.GRIPPER = None if hand == "stock" else hand
    real = scene.sample_layout

    def layout(s, fill=1.0):
        lay = real(s, fill)
        lay.items = [i for i in lay.items if i.where == "dishwasher_lower" and i.type.endswith("plate") and i.pos[0] < plates_to]
        lay.items += [scene.PlacedItem(f"bowl_{k}", "bowl", np.array([0.0, 0.0, 1.0 + 0.3 * k]), np.array([1.0, 0, 0, 0]), "dishwasher_lower")
                      for k in range(len(poses))]
        return lay

    scene.sample_layout, attach = layout, al.attach_robot
    al.attach_robot = lambda xml: attach(xml, al.WRIST_CONTROLLER)  # the wrist range AhaRobot's own controller allows
    try:
        env = uo.build(robot, seed, False)
    finally:
        scene.sample_layout, al.attach_robot = real, attach
    m, d = env.model, env.data
    for k in range(len(poses)):
        P.put(m, d, k, np.array([-3.0 - 0.3 * k, -3.0, 0.01]), np.eye(3))
    press(m)
    shape = P.Shape(bowl)
    if place:
        mujoco.mj_forward(m, d)
        o = d.xpos[m.body("lower_rack").id].copy()
        for k, (t, h, x, y) in ((k, p) for k, p in enumerate(poses) if p):
            R = P.attitude(t, h)
            p = P.lower(m, d, k, o[:2] + [x, y], R, shape.h, o[2] + 0.30)
            if p is not None:
                P.put(m, d, k, p, R)
                P.run(m, d, 1.0)
    return env, shape


class HandCheck:
    """The hand alone beside the same bowls in the same rack, to leave out grips it has no room for:
    planning the arm for each of them takes long, and the planner doesn't look at the bowl itself."""

    def __init__(self, bowl, hand, n=2, rack="real_lower"):
        self.m, self.d, self.hand, _ = P.build(rack, n, hand)
        scene.set_cupboard_height(1.55, 0.28)
        self.n = n

    def grips(self, m, d, k, shape, rims=(None,), margin=0.0, opens=(0.022,)):
        for j in range(self.n):
            P.put(self.m, self.d, j, *P.pose(m, d, j))
        mujoco.mj_forward(self.m, self.d)
        return [q for rim in rims for q in P.clear_grips(self.m, self.d, self.hand, k, shape, rim=rim, margin=margin, opens=opens)]

    def easy(self, grips, k):
        """Of the grips() just found, those where the fingers can also close without meeting a wire, even if the hand is 4 mm too deep
        or not deep enough. A finger that stops at a wire lets the bowl slip."""
        rt, out = scene.ITEM_TYPES["bowl"].dims[1], []
        d2 = mujoco.MjData(self.m)
        mujoco.mj_copyData(d2, self.m, self.d)
        P.put(self.m, d2, k, np.array([-3.0, -3.0, 0.5]), np.eye(3))  # the fingers are meant to touch this one
        hand = P.hb.Hand(self.m, d2)
        for grip in grips:
            q, Q, o = grip[0], grip[1], grip[4]
            for w, deep in [(w, z) for w in np.linspace(o, min(rt, o), 4) for z in (-0.004, 0.004)] if grip[3] == "across" else ():
                hand.put(q + deep * Q[:, 2], Q, w)
                if P.touching(self.m, d2):
                    break
            else:
                out.append(grip)
        return out


FLIP = np.diag([-1.0, -1.0, 1.0])  # the same grip with the hand rolled half a turn


def in_bowl(p, R, q, Q):
    """A TCP pose in the frame of a bowl at (p, R)."""
    return R.T @ (q - p), R.T @ Q


class SetDown:
    """Can the arm stand the bowl on the counter with this grip, the right way up or (up=False) upside down? Asked before gripping, because the
    hand often comes round only one way. A bowl is round, so only the hand's lean and roll matter."""

    def __init__(self, ctrl):
        self.ctrl, self.known = ctrl, {}
        self.d2 = mujoco.MjData(ctrl.m)
        self.c2 = al.Controller(ctrl.m, self.d2)
        self.bowls = [n for n in (ctrl.m.body(b).name for b in range(ctrl.m.nbody)) if n.startswith("bowl_")]  # a whole load may have only one

    def __call__(self, q, Q, up=True) -> bool:
        a = np.arctan2(q[1], q[0])
        turn = g.rot_about(Z, -a)
        q, Q = turn @ q, turn @ Q
        if not up:
            h, over = scene.ITEM_TYPES["bowl"].dims[2], g.rot_about(X, np.pi)
            q, Q = over @ q + [0, 0, h], over @ Q
        key = tuple(np.round(np.r_[q * 100, Q[:, 1:].ravel() * 8]).astype(int))
        if key not in self.known:
            self.known[key] = self._try(q, Q)
        return self.known[key]

    def _try(self, q, Q):
        if Q[2, 2] > -0.15:
            return False
        rng = np.random.default_rng(0)
        for k in range(90):
            Rz = g.rot_about(Z, rng.uniform(-np.pi, np.pi))
            if (Rz @ Q)[1, 2] < -0.3:  # from behind the counter
                continue
            self.d2.qpos[:] = self.ctrl.d.qpos
            b, err, good = fs.base_arm_ik(self.c2, self.d2, np.array([al.STAGE[0], 0.17, scene.COUNTER_Z + 0.004]) + Rz @ q, Rz @ Q, rng, iters=80)
            if err < 0.004 and good and not al.chassis_blocked(*b[:3]):
                mujoco.mj_forward(self.ctrl.m, self.d2)
                if not g.robot_collisions(self.ctrl.m, self.d2, self.bowls, self_collide=True):
                    return True
        return False


UP = 0.24  # m straight up out of the rack


def rise(dz) -> np.ndarray:
    """From a bowl's place to dz above it on its way in or out: the first 10 cm along its rim's plane if it's in a stand, or it would meet the bowl behind."""
    return dz * Z - (min(dz, 0.10) / np.tan(np.radians(180 - P.STAND_TILT)) * Y if P.STAND_AT else 0.0)


def beside(heading) -> np.ndarray:
    """On its way in a bowl keeps this much further from the V that its rim will lean against, until the last 3 cm: a few degrees or mm off, it would catch on the V."""
    return -0.008 * P.stand_frame(heading)[:, 0] if P.STAND_AT else np.zeros(3)


def rims(depths) -> list:
    """More ways than usual to pinch a rim, for the little room in a stand: how deep the rim is between the pads (m), every 5 degrees round it, the hand leaning in steps of 10."""
    return [dict(n=72, depth=u, lean=tuple(range(-90, 91, 10))) for u in depths]


def take_out(ctrl, env, name, shape, notes, seed=0, kinds=("across", "rim", "foot")):
    """Any grip that the hand has room for and that the arm can go on with, one kind after the other."""
    m, d, S = env.model, env.data, fs.S
    b = m.body(name).id
    stage = "no room for the hand"
    p, R = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
    for margin in (0.006, 0.003, 0.0) if P.STAND_AT else (0.0,):  # the arm ends a few mm off, and a finger may land on the bowl or the stand
        for opens in ((0.022,), (0.032, 0.040)) if P.STAND_AT else ((0.022,),):  # the inner finger of a narrow hand soon meets the wall of a round bowl
            grips = env.check.grips(m, d, int(name[-1]), shape, rims((0.020, 0.014)) if P.STAND_AT else (None,), margin, opens)
            if len([q for q in grips if q[3] != "foot"]) >= (20 if P.STAND_AT and opens[0] < 0.03 else 4):
                break
        else:
            continue
        break
    # not the same again that has just failed, and rather one with room to close
    new = [q for q in grips if not any(np.linalg.norm(q[0] - f) < 0.015 and np.trace(q[1].T @ F) > 1 + 2 * np.cos(np.radians(12)) for f, F in env.failed.get(name, ()))]
    grips = new or grips
    easy = env.check.easy(grips, int(name[-1]))
    notes.append(f"{len(grips)} grips, {len(easy)} with room to close")
    found = grips
    at_rim = [q for q in found if not isinstance(q[3], str)]
    sets = []
    for k in kinds:
        if k == "rim" and at_rim:  # one opening of the fingers after the other
            sets += [(k, [q for q in at_rim if q[4] == o]) for o in sorted({q[4] for q in at_rim})]
        else:
            sets += [(k, easy)] * (k == "across" and bool(easy)) + [(k, found)]
    for kind, grips in sets:
        mine = [q for q in grips if (q[3] if isinstance(q[3], str) else "rim") == kind]
        if kind != "foot":  # held by the rim a bowl can only be let go the right way up; held across, either way
            mine = [(q, Q @ F, a, how, o) for q, Q, a, how, o in mine for F in (np.eye(3), FLIP)
                    if env.set_down(*in_bowl(p, R, q, Q @ F), up=kind == "rim") or kind == "across" and env.set_down(*in_bowl(p, R, q, Q @ F))]
        if not mine:
            notes.append(f"{kind}: none")
            continue
        o = mine[0][4]
        g.set_gripper(ctrl, S, o)  # so that the plan is checked with the fingers this far apart
        options = [[(q - 0.10 * Q[:, 2] + 0.12 * Z, Q), (q - 0.10 * Q[:, 2], Q), (q, Q), *([(q + rise(0.10), Q)] if P.STAND_AT else []), (q + rise(UP), Q)] for q, Q, *_ in mine]
        tight = []

        def fine(base, qs, opt) -> bool:
            if opt % 2 and kind != "foot":
                return False
            if not P.STAND_AT:
                return True
            tight.append((free := room(ctrl, base, qs[1:3]), base.copy(), [None if q is None else q.copy() for q in qs], opt))
            return free > ROOM  # else the forearm can catch the rack on the way in

        for ignore in ([name], [i.name for i in env.layout.to_unload]):
            pl = fs.plan(ctrl, options, 2, ignore, stats := {}, tries=3000 if P.STAND_AT else 1500, anywhere=True, seed=seed, accept=fine)
            if pl is None and tight:  # none with that much room: the one with most
                pl = max(tight, key=lambda f: f[0])[1:]
            if pl:
                break
        if pl is None:
            notes.append(f"{kind}: {len(mine)} clear, no pose {dict(sorted(stats.items(), key=lambda kv: -kv[1])[:4])}")
            stage = "plan pick"
            continue
        base, qs, opt = pl
        clear = al.clear_y() - 0.35
        g.drive_base(ctrl, base[0], clear, base[2], clear_y=clear, keep_out=al.chassis_blocked)
        fs.raise_to(ctrl, qs[0], 3.0)
        g.drive_base(ctrl, *base, clear_y=clear, keep_out=al.chassis_blocked)
        z0, want = d.xpos[b][2], options[opt // 2][2][0]
        for q, s in zip(qs[:3], (0.5, 1.0, 1.2)):
            fs.go(ctrl, q, s)
        if np.linalg.norm(g.tcp_pose(m, d, S)[0] - want) > 0.02:
            stage = "a finger landed on something"
            at = g.tcp_pose(m, d, S)[0] - want
            notes.append(f"{1000 * room(ctrl, base, qs[1:3]):.0f} mm from the rack as planned, stopped {np.round(1000 * at).astype(int).tolist()} mm off by {[x for f in g.FINGERS[S] for x in touched(m, d, f)]}")
        else:
            g.close_gripper(ctrl, S)
            if kind == "across":
                by = centre(ctrl, S)
                notes.append(f"gave way {1000 * np.linalg.norm(by):.0f} mm to centre the hand")
            stage = "fingers not both on it"
            if g.holding(m, d, S, name):
                if kind == "across":
                    al.SIDE = S
                    al.straight(ctrl, (g.tcp_pose(m, d, S)[0] + 0.05 * Z, g.tcp_pose(m, d, S)[1]), 0.8)  # out of the tines from where it is now
                for q in qs[3:]:
                    fs.go(ctrl, q, 2.5 / len(qs[3:]))
                ctrl.run(0.3)
                stage = "held" if g.holding(m, d, S, name) and d.xpos[b][2] > z0 + UP - 0.10 else "slipped while lifting"
        notes.append(f"{kind}: {len(mine)} clear, {stage}")
        if stage == "held":
            env.grip = kind
            if env.eyes:
                env.eyes.held(name)
            return stage
        env.failed.setdefault(name, []).extend((mine[opt // 2][0], mine[opt // 2][1] @ F) for F in (np.eye(3), FLIP))
        g.set_gripper(ctrl, S, o, seconds=0.5)
        fs.go(ctrl, qs[1], 1.0)
        fs.go(ctrl, qs[0], 1.0)
        ctrl.run(0.5)
        if env.eyes or np.linalg.norm(d.xpos[b] - p) > 0.01:  # it has moved: look again
            return stage
    return stage


def tip_up(ctrl, env, name, shape, notes, ways=6) -> str:
    """With a lip on a finger (variants.HOOK): reach under the rim of an upside-down bowl, tip it until it leans on edge
    against the tines, and leave. Each way round is first tried out in a small simulation of the hand alone."""
    m, d, S = env.model, env.data, fs.S
    k, b = int(name[-1]), m.body(name).id
    c, chk = env.check, env.hook
    if chk is None:
        chk = env.hook = H.build("real_lower", env.hand, variants.HOOK, c.n)
        scene.set_cupboard_height(1.55, 0.28)
        mujoco.mj_forward(chk[0], chk[1])
        env.hook_start = mujoco.MjData(chk[0])
        mujoco.mj_copyData(env.hook_start, chk[0], chk[1])
    hm, hd, hand, _ = chk
    start = env.hook_start
    for j in range(c.n):
        P.put(hm, start, j, *P.pose(m, d, j))
    mujoco.mj_forward(hm, start)
    good, why = [], {}
    kind = variants.HOOK
    for up_to, (slope, under), a in [(u, w, a) for u in (69, 60) for w in H.ways(kind) for a in np.arange(36) * np.pi / 18]:
        if len(good) >= ways:
            break
        mujoco.mj_copyData(hd, hm, start)
        w = H.tip(hm, hd, shape, kind, a, slope, under, up_to, k=k)
        if w is None:
            path = H.tip.path + H.way_out()
            H.leave(hm, hd)
            t = P.tilt_of(P.pose(hm, hd, k)[1])
            w = "falls back"
            if 85 < t < 135:
                n = sum(not isinstance(q[3], str) for q in P.clear_grips(hm, hd, hand, k, shape))
                w = "leaves no rim grip"
                if n:
                    good.append(path)
                    w = "good"
        why[w] = why.get(w, 0) + 1
    notes.append(f"tipping, tried out: {why}")
    if not good:
        return "no way to tip it"
    g.close_gripper(ctrl, S)
    options = [[p[0], p[1], p[2], *p[3:-2:4], p[-3], *p[-2:]] for p in good]
    n = min(len(o) for o in options)
    options = [o for o in options if len(o) == n]
    stats = {}
    pl = fs.plan(ctrl, options, 2, [name], stats, tries=3000, anywhere=True, accept=lambda base, qs, opt: opt % 2 == 0)
    if pl is None:
        notes.append(f"tipping: no pose {dict(sorted(stats.items(), key=lambda kv: -kv[1])[:4])}")
        return "plan tipping"
    base, qs, _ = pl
    clear = al.clear_y() - 0.35
    g.drive_base(ctrl, base[0], clear, base[2], clear_y=clear, keep_out=al.chassis_blocked)
    fs.raise_to(ctrl, qs[0], 3.0)
    g.drive_base(ctrl, *base, clear_y=clear, keep_out=al.chassis_blocked)
    for i, q in enumerate(qs):
        fs.go(ctrl, q, 1.2 if i in (1, 2) else 0.6)
        if i == n - 3:
            notes.append(f"tipping: at {P.tilt_of(d.xmat[b].reshape(3, 3)):.0f} at the top")
    ctrl.run(0.6)
    t = P.tilt_of(d.xmat[b].reshape(3, 3))
    notes.append(f"tipping: left at {t:.0f}")
    return "tipped" if 80 < t < 140 else "it fell back"


def to_counter(ctrl, env, name, notes):
    """Held by the rim the bowl goes down the right way up; else unload_onepost's way, as it is."""
    m, d = env.model, env.data
    b = m.body(name).id
    if env.grip == "foot":
        return uo.to_counter(ctrl, env, name, "bowl", notes)
    rel = g.grasp_transform(m, d, fs.S, name)
    # it may have swung in the pinch, and then the arm can't stand it quite level: it drops flat when let go
    ways = (np.eye(3), g.rot_about(X, np.pi)) if env.grip == "across" else (np.eye(3),)
    ways = [(W, t, a) for W in ways for t in np.radians([0, 12, -12, 22, -22]) for a in np.arange(16) * np.pi / 8]
    if env.high_hand != "stock" or env.grip != "across":
        for about in (None, rel[1].T @ X, rel[1].T @ Z):  # the hand leaning another way, if the arm can't do it so
            done = _set_down(ctrl, env, name, notes, rel, ways, about=about)
            if done != "plan set-down":
                break
        return done
    # the high hand can't go round it: leave it the right way up, its rim free
    done = _set_down(ctrl, env, name, notes, rel, ways, y=TURN_AT_Y)
    return turn_up(ctrl, env, name, notes) if done == "on counter" and d.xmat[b][8] < 0 else done


TURN_AT_Y = 0.040  # m from the counter's front edge to the bowl's middle, so that the hand can come from below the edge. Worked from 36 to 45 mm, not from 47


def turn_up(ctrl, env, name, notes) -> str:
    """Turn an upside-down bowl at the counter's edge the right way up, as roll_over in aharobot_loading.py does on the way into the rack:
    the low hand takes it across, pointing 20 degrees up from below the edge, rolls half a turn and sets it down pointing 20 degrees down."""
    m, d, S = env.model, env.data, fs.S
    b = m.body(name).id
    c, rt = d.xpos[b].copy(), scene.ITEM_TYPES["bowl"].dims[1]
    lo, hi = m.jnt_range[ctrl.jids[S][5]]
    opening = min(al.hand_open(m), rt + 0.02)
    options = []
    for e, yaw, roll in [(e, y, r) for y in np.radians([0, 20, -20]) for e in np.radians([20, 16]) for r in np.radians([7, -7, 0])]:
        a = g.rot_about(Z, yaw) @ [0, np.cos(e), np.sin(e)]
        R = g.tcp_frame(a, g.rot_about(a, roll) @ g.rot_about(Z, yaw) @ X)  # the wrist can't turn a full half turn: start a little the other way
        q = np.array([c[0], c[1], scene.COUNTER_Z + 0.030])
        options.append([(q - 0.13 * a, R), (q, R), (q + 0.12 * Z, R)])
    spare = lambda q6: min(q6 + np.pi - hi, lo - (q6 - np.pi))  # noqa: E731  what the wrist lacks for half a turn
    uo.rest(ctrl, env.robot, "r")
    g.set_gripper(ctrl, S, opening)
    for lack in (18, 25):
        pl = fs.plan(ctrl, options, 1, [name], stats := {}, tries=2000, accept=lambda base, qs, opt: spare(qs[1][5]) < np.radians(lack))
        if pl:
            break
    else:
        notes.append(f"turning it up: no pose {dict(sorted(stats.items(), key=lambda kv: -kv[1])[:4])}")
        return "on counter"
    base, qs, opt = pl
    clear = al.clear_y()
    g.drive_base(ctrl, base[0], clear, base[2], clear_y=clear, keep_out=al.chassis_blocked)
    g.set_gripper(ctrl, S, 0.0)
    fs.raise_to(ctrl, qs[0], 3.0)
    g.drive_base(ctrl, *base, clear_y=None)
    g.set_gripper(ctrl, S, opening)
    q, R = options[opt // 2][1]
    R = R if opt % 2 == 0 else R @ FLIP
    al.SIDE = S
    al.straight(ctrl, (q, R), 2.5)  # the fingers pass within a centimetre of the bowl
    g.close_gripper(ctrl, S)
    al.straight(ctrl, (q + 0.12 * Z, R), 1.5)
    ctrl.run(0.3)
    if not g.holding(m, d, S, name):
        notes.append("turning it up: not held")
        return "on counter" if abs(d.xmat[b][8]) > 0.95 and d.xpos[b][2] > scene.COUNTER_Z - 0.02 else "set down"
    rel = g.grasp_transform(m, d, S, name)
    done = _set_down(ctrl, env, name, notes, rel, [(np.eye(3), t, a) for t in np.radians([0, 8, -8, 16, -16, 22, -22]) for a in np.arange(16) * np.pi / 8],
                     about=rel[1].T @ Z)
    notes.append(f"turning it up: {done}, axis z {d.xmat[b][8]:.2f}")
    return done


def _set_down(ctrl, env, name, notes, rel, ways, y=0.17, about=None):
    """Put the held bowl on the counter one of these ways: (turned over or not, lean, heading).
    y: how far from the front edge. about: lean about this axis in the bowl's frame, not about the fingers' opening direction."""
    m, d = env.model, env.data
    b = m.body(name).id
    hinge, options = rel[1].T @ Y if about is None else about, []
    for W, lean, a in ways:
        iR = g.rot_about(Z, a) @ W @ g.rot_about(hinge, lean)
        if abs(iR[2, 2]) < 0.9:
            continue
        ip = np.array([al.STAGE[0], y, scene.COUNTER_Z + 0.004 - st.item_low(m, d, b, iR)])
        poses = [g.tcp_for_item(rel, q, iR) for q in (ip + 0.05 * Z - 0.10 * Y, ip + 0.05 * Z, ip)]
        p1, R1 = poses[-1]
        if R1[2, 2] > -0.1:
            continue
        options.append([*poses, (p1 - 0.10 * R1[:, 2], R1)])
    stats = {}
    pl = fs.plan(ctrl, options, 2, [name], stats, held=True, tries=4000, may_turn=True) if options else None
    if pl is None:
        notes.append(f"no pose sets it down {dict(sorted(((k, v) for k, v in stats.items()), key=lambda kv: -kv[1])[:5])}")
        return "plan set-down"
    base, qs, _ = pl
    clear = al.clear_y() - 0.35
    g.drive_base(ctrl, base[0], clear, base[2], speed=0.10, clear_y=clear, keep_out=al.chassis_blocked)
    if not g.holding(m, d, fs.S, name):
        notes.append("dropped while driving")
        return "carry"
    fs.raise_to(ctrl, qs[0], max(3.0, np.abs(qs[0][1:] - d.qpos[ctrl.qadr[fs.S]][1:]).max() / 0.5))
    if not g.holding(m, d, fs.S, name):
        notes.append("dropped while turning it")
        return "carry"
    g.drive_base(ctrl, *base, clear_y=None, speed=0.10)
    for q, s in zip(qs[:3], (0.5, 1.5, 1.2)):
        fs.go(ctrl, q, s)
    g.set_gripper(ctrl, fs.S, 0.022 if env.grip == "rim" else al.hand_open(m), seconds=0.8)
    fs.go(ctrl, qs[3], 1.2)
    g.drive_base(ctrl, base[0], -1.1, base[2], clear_y=None)
    fs.run_awake(ctrl, 0.5)
    low = d.xpos[b][2] + st.item_low(m, d, b, d.xmat[b].reshape(3, 3))
    return "on counter" if abs(d.xmat[b][8]) > 0.95 and abs(low - scene.COUNTER_Z) < 0.015 else "set down"


def pick_high(ctrl, env, name, shape, notes, seed=0) -> bool:
    """The high arm takes the bowl off the counter with the hand sloping towards the cupboard, so that it can stay out of the shelf."""
    m, d, S = env.model, env.data, fs.S
    b = m.body(name).id
    into = lambda q: q[1][1, 2] > 0.35 and q[1][2, 2] < -0.25  # noqa: E731
    grips = [q for q in env.check_high.grips(m, d, int(name[-1]), shape) if q[3] != "foot" and into(q)]
    # a hand turned the other way up on the rim has its wrist against the next shelf: half the grips, and no way in for the arm
    wrist_up = lambda q: (q[0], q[1] if q[1][2, 0] > 0 else q[1] @ np.diag([-1.0, -1.0, 1.0]), *q[2:])  # noqa: E731
    for kind in ("across", "rim, hand fairly level", "rim"):
        mine = [q if kind == "across" else wrist_up(q) for q in grips if (q[3] == "across") == (kind == "across") and (kind == "across" or abs(q[1][2, 0]) > 0.2)
                and (kind != "rim, hand fairly level" or q[1][2, 2] > -0.85)]
        if not mine:
            continue
        o = mine[0][4]
        g.set_gripper(ctrl, S, o)
        options = [[(q - 0.10 * Q[:, 2] + 0.12 * Z, Q), (q - 0.10 * Q[:, 2], Q), (q, Q), (q + 0.15 * Z, Q)] for q, Q, *_ in mine]
        pl = fs.plan(ctrl, options, 2, [name], stats := {}, tries=4000, seed=seed, accept=lambda base, qs, opt, k=kind: k == "across" or opt % 2 == 0)
        if pl is None:
            notes.append(f"high arm, {kind}: no pose {dict(sorted(stats.items(), key=lambda kv: -kv[1])[:4])}")
            continue
        base, qs, _ = pl
        g.drive_base(ctrl, base[0], -1.1, base[2], clear_y=-1.1, keep_out=al.chassis_blocked)
        fs.raise_to(ctrl, qs[0], 3.0)
        g.set_gripper(ctrl, S, o)
        g.drive_base(ctrl, *base, clear_y=None)
        z0 = d.xpos[b][2]
        for q, s in zip(qs[1:3], (1.0, 1.2)):
            fs.go(ctrl, q, s)
        g.close_gripper(ctrl, S)
        if kind == "across":
            centre(ctrl, S)
        fs.go(ctrl, qs[3], 1.2)
        ctrl.run(0.3)
        if g.holding(m, d, S, name) and d.xpos[b][2] > z0 + 0.05:
            notes.append(f"high arm, {kind}: held")
            return True
        notes.append(f"high arm, {kind}: lost it when lifting")
        g.set_gripper(ctrl, S, o)
        fs.go(ctrl, qs[1], 1.0)
        fs.go(ctrl, qs[0], 1.0)
        return False
    return False


def room(ctrl, base, qs) -> float:
    """How far the low arm, without its fingers, stays from the lower rack's wires in these poses, in metres (at most 5 cm)."""
    m, d2 = ctrl.m, mujoco.MjData(ctrl.m)
    d2.qpos[:] = ctrl.d.qpos
    d2.qpos[[m.joint(j).qposadr[0] for j in ("base_x", "base_y", "base_yaw")]] = base
    solid = [i for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i]]
    links = [i for i in solid if (n := m.body(m.geom_bodyid[i]).name).startswith("link_r") and n not in g.FINGERS["r"]]
    rack = [i for i in solid if m.body(m.geom_bodyid[i]).name == "lower_rack"]
    least = 0.05
    for q in qs:
        d2.qpos[ctrl.qadr[fs.S]] = q
        mujoco.mj_kinematics(m, d2)
        for i in links:
            near = [j for j in rack if np.linalg.norm(d2.geom_xpos[i] - d2.geom_xpos[j]) < m.geom_rbound[i] + m.geom_rbound[j] + least]
            for j in near:
                least = min(least, mujoco.mj_geomDistance(m, d2, i, j, least, None))
    return least


def leave_rim(ctrl, name, shape, depth=0.020, up=0.045) -> bool:
    """The open hand lets go of a rim without touching the bowl: fingers evenly on either side of the wall as the bowl lies now
    (it swings or settles when let go), then off it along the wall."""
    m, d, S = ctrl.m, ctrl.d, fs.S
    p, R = P.pose(m, d, int(name[-1]))
    q, Q = g.tcp_pose(m, d, S)
    v = R.T @ (q - p)
    e = np.array([*v[:2], 0]) / np.hypot(*v[:2])
    r, z, s = shape.wall(depth)
    along = R @ (Z + s * e) / np.hypot(1, s)
    nrm = np.cross(R @ np.cross(Z, e), along)
    mid = p + R @ (r * e + z * Z)
    jaw = Q[:, 1] * np.sign(Q[:, 1] @ nrm)
    ax = np.cross(jaw, nrm)
    a = np.arcsin(np.clip(np.linalg.norm(ax), 0, 1))
    Q1 = g.rot_about(ax / (np.linalg.norm(ax) + 1e-9), min(a, 0.3)) @ Q
    q1 = q - nrm * ((q - mid) @ nrm)
    c2, d2 = None, mujoco.MjData(m)
    mujoco.mj_copyData(d2, m, d)
    c2 = al.Controller(m, d2)
    now = d.qpos[ctrl.qadr[S]].copy()
    for at, turned in ((q1, Q1), (q1, Q), (q, Q)):  # the arm can't always turn the hand as well
        first = fs.follow(c2, d2, now, (at, turned), step=0.01)
        then = first and fs.follow(c2, d2, first[-1], (at + up * along, turned), step=0.01)
        if then:
            break
    else:
        return False
    fs.go(ctrl, first[-1], 0.8)
    for x in then:
        fs.go(ctrl, x, 0.25)
    return True


def touched(m, d, name) -> list:
    """What the arms and the bowl touch, other than each other."""
    of = lambda i: (m.geom(i).name or "") + "@" + m.body(m.geom_bodyid[i]).name  # noqa: E731
    pairs = {tuple(sorted(of(i) for i in c.geom)) for c in d.contact[: d.ncon]}
    mine = lambda s: s.endswith("@" + name) or "link_" in s or "gripper" in s or "finger" in s  # noqa: E731
    return sorted(f"{a} on {b}" for a, b in pairs if mine(a) != mine(b))[:5]


def about_rim(shape, t, t2, h):
    """How far the bowl's origin moves when it is turned from tilt t to t2 about the rim's lowest point."""
    def low(t):  # from the origin
        R, a = P.attitude(t, h), np.linspace(0, 2 * np.pi, 361)
        ring = np.c_[shape.ro[-1] * np.cos(a), shape.ro[-1] * np.sin(a), np.full(361, shape.h)] @ R.T
        return ring[ring[:, 2].argmin()]
    return low(t) - low(t2)


def seats_in_stand(chk, k, shape, o, t, h, x, y) -> dict:
    """{tilt: the bowl's place} for the tilts at which it can slide down to its rest in the stand at x, y. The other bowls are taken away: it slides in past them."""
    m, d, b = chk.m, chk.d, chk.m.body(f"bowl_{k}").id
    for j in range(chk.n):
        P.put(m, d, j, np.array([3.0 + j, 3.0, 1.0]), np.eye(3))
    top = P.lower(m, d, k, o[:2] + [x, y], R := P.attitude(t, h), shape.h, o[2] + 0.30)
    if top is None:  # something is in the way right above, such as the upper rack
        return {}
    P.put(m, d, k, top, R)
    P.run(m, d, 1.0)  # it finds its own place
    rest, R = P.pose(m, d, k)
    out, least = {}, {}
    for t2 in (t, t + 3, t - 3, t + 6, t - 6):
        p = rest + about_rim(shape, P.tilt_of(R), t2, h)
        for up in np.arange(0.001, 0.04, 0.002):  # up along the stand's slope until it's free; it slides, so a light touch is fine
            P.put(m, d, k, p + rise(up), P.attitude(t2, h))
            mujoco.mj_fwdPosition(m, d)
            if not P.touches(m, d, b, tol=0.0015):
                break
        out[t2], least[t2] = p + rise(up), up
    return {t2: p for t2, p in out.items() if least[t2] < 0.01} or {min(least, key=least.get): out[min(least, key=least.get)]}


def put_in(ctrl, env, name, shape, spot, notes, seed=0) -> str:
    """The low arm takes a bowl that stands the right way up on the counter and puts it in the rack at `spot`
    (tilt, heading, x, y), with a grip that the hand has room for there, so that it can let go and later take it out again."""
    m, d, S = env.model, env.data, fs.S
    b, k = m.body(name).id, int(name[-1])
    chk = env.check
    o = d.xpos[m.body("lower_rack").id].copy()
    t, h, x, y = spot
    P.put(chk.m, chk.d, k, np.array([3.0, 3.0, 1.0]), np.eye(3))
    for j in range(chk.n):
        if j != k:
            P.put(chk.m, chk.d, j, *P.pose(m, d, j))
    ways, aim = [], t  # (tilt, place, attitude, grips that the hand has room for)
    seats = seats_in_stand(chk, k, shape, o, t, h, x, y) if P.STAND_AT else {}
    near = [t for t in seats if t > P.STAND_TILT - 3.5] if seed < 1 else []
    near = near or list(seats)  # let go much more upright than it rests, a bowl can roll out on a finger that sticks
    for opens, margin, t in [(o, mg, t) for o in (((0.022, 0.032), (0.032, 0.022))[seed % 2] if P.STAND_AT else (0.022,)) for mg in (0.008, 0.004) for t in (near if P.STAND_AT else (aim, aim - 7, aim + 7, aim - 14))]:  # a little further over or less, if the hand needs it
        if ways and ways[0][4] != opens:
            break  # the other opening of the fingers only if there's no way with this one, or on the next try
        R = P.attitude(t, h)
        if P.STAND_AT:
            for j in range(chk.n):
                P.put(chk.m, chk.d, j, np.array([3.0 + j, 3.0, 1.0]), np.eye(3))
            p = seats[t]
        else:
            p = P.lower(chk.m, chk.d, k, o[:2] + [x, y], R, shape.h, o[2] + 0.30)
        for j in range(chk.n):
            if j != k:
                P.put(chk.m, chk.d, j, *P.pose(m, d, j))
        if p is None:
            continue
        P.put(chk.m, chk.d, k, p, R)
        mujoco.mj_forward(chk.m, chk.d)
        grips = [q for rim in (rims((0.020, 0.014) if seed else (0.020,)) if P.STAND_AT else [None]) for q in P.clear_grips(chk.m, chk.d, chk.hand, k, shape, margin=margin, rim=rim, opens=(opens,)) if q[3] != "foot"]
        grips = [q for q in grips if (name, q[2], q[3]) not in env.no_way]  # held like that it had no way in
        if grips:
            ways.append((t, p, R, grips, opens))
            if not P.STAND_AT or margin == 0.004:
                break
    p0, R0 = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
    options, keep, which = [], [], []
    for way in ways:
        t, p, R, grips, _ = way
        for grip in grips:
            q, Q, *_, op = grip
            for F in (np.eye(3), FLIP):
                rel = in_bowl(p, R, q, Q @ F)
                if not env.set_down(*rel):
                    continue
                for a in np.arange(12) * np.pi / 6:  # round bowl: any way round on the counter
                    T = R0 @ g.rot_about(Z, a)
                    q1, Q1 = p0 + T @ rel[0], T @ rel[1]
                    if Q1[2, 2] < -0.1:
                        options.append([(q1 - 0.10 * Q1[:, 2] + 0.16 * Z, Q1), (q1 - 0.10 * Q1[:, 2], Q1), (q1 - 0.05 * Q1[:, 2], Q1), (q1 - 0.02 * Q1[:, 2], Q1), (q1, Q1), (q1 + 0.15 * Z, Q1)])
                        keep.append((q, Q @ F, op))
                        which.append((grip, way, F[0, 0]))
    if not options:
        return "no way in" if P.STAND_AT and seed < 1 else "no grip that works on the counter and in the rack"
    op = keep[0][2]
    d2, known = mujoco.MjData(m), {}
    c2 = al.Controller(m, d2)

    def fits(opt) -> bool:
        """Can the arm still bring the bowl to its place, held as it was picked and also once it has swung in slippery fingers until its middle hangs under the pinch?"""
        q, Q = options[opt // 2][4]
        grip, (t, *_), flip = which[opt // 2]
        key = t, *grip[0], grip[2], grip[3], flip  # the same whichever way round the bowl stands on the counter
        if key not in known:
            jaw, v = Q[:, 1], p0 + shape.h / 2 * R0[:, 2] - q
            v, down = v - (v @ jaw) * jaw, -Z + jaw[2] * jaw
            rng = np.random.default_rng(0)

            def reaches(a) -> bool:
                T = g.rot_about(jaw, a)
                rel = Q.T @ (T @ (p0 - q)), Q.T @ T @ R0
                for i in range(72):
                    t1 = near[i // 24 % len(near)]
                    at, Q1 = g.tcp_for_item(rel, seats[t1] + rise(0.006), P.attitude(t1, h) @ g.rot_about(Z, i * np.pi / 12))
                    if Q1[2, 2] > -P.STEEPEST:
                        continue
                    d2.qpos[:] = d.qpos
                    b_, err, good = fs.base_arm_ik(c2, d2, at, Q1, rng, iters=80, anywhere=True)
                    if err < 0.004 and good and not al.chassis_blocked(*b_[:3]):
                        return True
                return False

            known[key] = reaches(np.arctan2(np.cross(v, down) @ jaw, v @ down)) and reaches(0.0)
        return known[key]

    if P.STAND_AT:  # first find some grips that work in the rack, then how to take the bowl like that
        good = []
        for i in np.random.default_rng(seed).permutation(len(which)):
            if fits(2 * i):
                good.append(i)
            if sum(known.values()) == 6:
                break
        notes.append(f"in: {sum(known.values())} of {len(known)} grips tried reach the stand")
        if not good:
            return "no way in"
        options, keep, which = [options[i] for i in good], [keep[i] for i in good], [which[i] for i in good]
    g.set_gripper(ctrl, S, op)
    pl = fs.plan(ctrl, options, 4, [], stats := {}, tries=3000, anywhere=True, seed=seed, cost=[max(0.0, P.STAND_TILT - w[1][0]) if P.STAND_AT else 0.0 for w in which for _ in range(2)], accept=lambda base, qs, opt: opt % 2 == 0 and (not P.STAND_AT or fits(opt)))  # not ignoring the bowl: the arm is low here
    if pl is None:
        notes.append(f"in: no pose picks it {dict(sorted(stats.items(), key=lambda kv: -kv[1])[:4])}")
        return "plan pick (loading)"
    base, qs, opt = pl
    clear = al.clear_y() - 0.35
    g.drive_base(ctrl, base[0], clear, base[2], clear_y=clear, keep_out=al.chassis_blocked)
    fs.raise_to(ctrl, qs[0], 3.0)
    g.drive_base(ctrl, *base, clear_y=clear, keep_out=al.chassis_blocked)
    for q, s in zip(qs[:5], (0.5, 1.0, 0.8, 0.6, 0.6)):
        fs.go(ctrl, q, s)
    (grip, (t, p, R, grips, _), _), picked = which[opt // 2], qs
    miss = np.linalg.norm(g.tcp_pose(m, d, S)[0] - options[opt // 2][4][0])
    moved = np.linalg.norm(d.xpos[b] - p0)
    g.close_gripper(ctrl, S)
    was = g.holding(m, d, S, name)
    fs.go(ctrl, qs[5], 1.5)
    notes.append(f"in: hand {miss * 1000:.0f} mm off, bowl pushed {moved * 1000:.0f} mm, {'closed on it' if was else 'not on it'}")
    if not g.holding(m, d, S, name):
        return "not held (loading)"
    last = 2 if P.STAND_AT and seed < 3 else 4  # there's another grip to try

    def give_up() -> str:
        """Back to the counter with it, to hold it another way next time."""
        g.drive_base(ctrl, base[0], -1.1, base[2], clear_y=None, speed=0.10)
        env.grip, env.no_way = "rim", env.no_way | {(name, q[2], q[3]) for q in grips if q[3] == grip[3] and abs(q[2] - grip[2]) < 16}
        return "no way in" if to_counter(ctrl, env, name, notes) == "on counter" else "plan putting in"

    for again in range(last + 1):
        options, turned, cost = [], [], []
        rel = g.grasp_transform(m, d, S, name)  # it has swung in the pinch, so any way round that the arm can reach will do
        for t2 in (near if seed < 2 and again == 0 else seats) if P.STAND_AT else (t, t + 10, t - 10):
            for a in np.arange(24) * np.pi / 12:
                iR = P.attitude(t2, h) @ g.rot_about(Z, a)
                there = seats[t2] if P.STAND_AT else p
                poses = [g.tcp_for_item(rel, there + rise(dz) + (beside(h) if dz > 0.03 else 0), iR) for dz in (UP + 0.02, 0.10, 0.006)]
                if poses[-1][1][2, 2] < -P.STEEPEST:
                    options.append([*poses, (poses[-1][0] - 0.10 * poses[-1][1][:, 2], poses[-1][1])])
                    turned.append((there, iR))
                    cost.append(max(0.0, P.STAND_TILT - t2) if P.STAND_AT else 0 if t2 == t else 1.5)  # rad of arm travel
        if not options:  # it has swung so far that no way of holding it there is left
            return give_up() if again else "the hand would point up (loading)"
        tight = []

        def roomy(base, qs, opt):
            tight.append((free := room(ctrl, base, qs[1:3]), base.copy(), [None if q is None else q.copy() for q in qs], opt))
            return free > ROOM

        for tries in (1200, 3000) if seed >= 2 or again else (1200,):  # at first rather hold it another way; the second time only if an arm can hold it there at all
            pl = fs.plan(ctrl, options, 2, [name], stats := {}, held=True, tries=tries, may_turn=True, anywhere=True, accept=roomy, cost=cost, seed=seed + 10 * again + tries)
            if pl or tight or stats.get("no reach", 0) > 0.995 * tries:
                break
        if pl is None and tight:  # none with that much room: the one with most
            pl = max(tight, key=lambda f: f[0])[1:]
        if pl is None:
            notes.append(f"in: no pose puts it in {dict(sorted(stats.items(), key=lambda kv: -kv[1])[:4])}")
            if again == 0:  # back onto the counter, to hold it another way
                env.no_way |= {(name, q[2], q[3]) for q in grips if q[3] == grip[3] and abs(q[2] - grip[2]) < 16}
                fs.go(ctrl, picked[4], 1.5)
                g.open_slowly(ctrl, S, op)
                for q in picked[3:0:-1]:
                    fs.go(ctrl, q, 0.6)
                fs.go(ctrl, picked[0], 1.0)
                ctrl.run(0.5)
                return "no way in"
            return give_up()
        base, qs, opt = pl
        g.drive_base(ctrl, base[0], clear, base[2], speed=0.10, clear_y=clear, keep_out=al.chassis_blocked)
        fs.raise_to(ctrl, qs[0], max(3.0, np.abs(qs[0][1:] - d.qpos[ctrl.qadr[S]][1:]).max() / 0.5))
        if not g.holding(m, d, S, name):
            return "dropped on the way (loading)"
        g.drive_base(ctrl, *base, clear_y=None, speed=0.10)
        for q, s in zip(qs[:2], (0.5, 2.0)):
            fs.go(ctrl, q, s)
        ctrl.run(0.3)
        d2 = mujoco.MjData(m)  # what the hand is off by, and how the bowl hangs now: correct both on the way down
        mujoco.mj_copyData(d2, m, d)
        at, turn = g.tcp_pose(m, d, S)
        off, turn = at - options[opt][1][0], turn @ options[opt][1][1].T
        path, now = [], g.grasp_transform(m, d, S, name)
        for to in ([rise(0.03) + beside(h)] if P.STAND_AT else []) + [0.001 * Z]:
            q2, Q2 = g.tcp_for_item(now, turned[opt][0] + to, turned[opt][1])
            leg = fs.follow(al.Controller(m, d2), d2, path[-1] if path else qs[1], (q2 - off, turn.T @ Q2))
            if not leg:
                path = None
                break
            path, bend = path + leg, len(path)
        if path and any(fs.near_itself(ctrl, d2, q) for q in path):
            path = None
        free = room(ctrl, base, path[-1:]) if path else -1.0
        if free > 0.008 or again == last:
            if path and bend:
                fs.go(ctrl, path[bend - 1], 1.5)
            fs.go(ctrl, path[-1] if path else qs[2], 0.8 if path and bend else 1.8)
            notes.append(f"in: hand {1000 * np.linalg.norm(off):.0f} mm and {np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1))):.0f} deg off above the rack, {f'corrected, {1000 * free:.0f} mm from the rack' if path else 'not corrected'}")
            was = P.tilt_of(d.xmat[b].reshape(3, 3)), 1000 * (d.xpos[b] - turned[opt][0])
            there = np.linalg.norm(was[1]) < (26 if P.STAND_AT and again else 14)  # let go 14 to 26 mm short, 69 of 73 slid into the stand by themselves; but rather without
            if not there:
                notes.append(f"in: {np.linalg.norm(was[1]):.0f} mm from its place, stopped by {touched(m, d, name)}")
            if there or not g.holding(m, d, S, name) or again == last and last == 4:
                break
            fs.go(ctrl, qs[1], 1.0)
        # the bowl has swung in the fingers, and straightening it would turn the hand into the rack, or something was in the way: plan anew from how it hangs
        fs.go(ctrl, qs[0], 1.0)
        g.drive_base(ctrl, base[0], clear, base[2], speed=0.10, clear_y=None)
        if again == last:  # let go here, it would lie where the next one goes
            return give_up()
    g.open_slowly(ctrl, S, min(op + 0.004, al.hand_open(m)), seconds=1.5)
    ctrl.run(0.5)
    then = P.tilt_of(d.xmat[b].reshape(3, 3))
    off_rim = leave_rim(ctrl, name, shape)
    notes.append(f"in: hand leaves along the wall: {off_rim}")
    fs.go(ctrl, qs[3], 1.5 if off_rim else 2.5)
    ctrl.run(0.8)
    notes.append(f"in: aimed at {P.tilt_of(turned[opt][1]):.0f}, tilt {was[0]:.0f} and off by {was[1].round().astype(int).tolist()} mm before letting go, "
                 f"{then:.0f} after, {P.tilt_of(d.xmat[b].reshape(3, 3)):.0f} with the hand away")
    return "in"


class Loader:
    """Puts bowls in their stands as part of a whole load (sim/dishwasher_loading/scripts/full_load.py --stand)."""

    def __init__(self, ctrl, env, robot, bowl, hand, n):
        kept = scene.CAB_Z
        env.check, env.failed, env.no_way, env.hand, env.robot = HandCheck(bowl, hand, n), {}, set(), hand, robot
        env.high_hand = "stock" if hand == "wide_low" else hand  # to_counter needs it when a bowl has no way in
        scene.CAB_Z = kept
        self.ctrl, self.env, self.robot, self.shape = ctrl, env, robot, P.Shape(bowl)
        env.set_down = SetDown(ctrl)
        m = ctrl.m
        servo = lambda: [(m.actuator(f"{s}_gripper").gainprm.copy(), m.actuator(f"{s}_gripper").biasprm.copy()) for s in "rl"]  # noqa: E731
        self.soft = servo()
        press(m)
        self.firm = servo()
        self._servo(self.soft)

    def _servo(self, v):
        for s, (gain, bias) in zip("rl", v):
            a = self.ctrl.m.actuator(f"{s}_gripper")
            a.gainprm[:], a.biasprm[:] = gain, bias

    def put(self, name) -> tuple[str, list]:
        """Takes bowl_k from the counter to stand k."""
        k, notes, planner = int(name[-1]), [], self.ctrl.planner
        uo.use_arm("r")
        self._servo(self.firm)
        self.ctrl.planner = None
        try:
            for again in range(4):
                stage = put_in(self.ctrl, self.env, name, self.shape, (P.STAND_TILT, STANDS[k][0], *P.stand_spot(self.shape, *STANDS[k])), notes, again)
                if not stage.startswith(("plan pick", "not held", "no way in", "no grip")):
                    break
            uo.rest(self.ctrl, self.robot, "r")
        finally:
            self.ctrl.planner = planner
            self._servo(self.soft)
        return stage, notes


def on_tines(env, k, shape, xy) -> float:
    """Height above the rack's origin at which an upside-down bowl's rim meets the tines at xy, level or leaning a little."""
    chk, d = env.check, env.data
    for j in range(chk.n):
        P.put(chk.m, chk.d, j, *(P.pose(env.model, d, j) if j != k else (np.array([3.0, 3.0, 1.0]), np.eye(3))))
    o, out = d.xpos[env.model.body("lower_rack").id], []
    rim = np.c_[shape.ro[-1] * np.cos(a := np.linspace(0, 2 * np.pi, 36)), shape.ro[-1] * np.sin(a), np.full(36, shape.h)]
    for tilt, heading in ((180, 0), (168, 0), (168, 90), (168, 180), (168, -90)):
        R = P.attitude(tilt, heading)
        p = P.lower(chk.m, chk.d, k, o[:2] + xy, R, shape.h, o[2] + 0.30)
        if p is not None:
            out.append((p + rim @ R.T)[:, 2].min() - o[2])
    return float(max(out)) if out else al.rack_floor_top()


def unload(robot, bowl, place, seed, hand="stock", counter_only=False, on_step=None, load=False, vision=False):
    P.STAND_AT = STANDS if place == "stand" else ()
    env, shape = build(robot, bowl, seed, spots := starts(bowl, place, seed), hand, not load, {"plates": 0.05, "stand": 0.06}.get(place, -0.10))
    n = len(spots)
    env.check, env.hook, env.hand, env.failed, env.no_way = HandCheck(bowl, hand, n), None, hand, {}, set()
    env.robot, env.high_hand = robot, "stock" if hand == "wide_low" else hand
    env.check_high = env.check if env.high_hand == hand else HandCheck(bowl, env.high_hand, n)
    m, d = env.model, env.data
    real_m, real_d = m, d  # for the score, and for putting bowls down by magic
    env.eyes = None
    if vision:  # from here on m and d are what the robot believes
        import bowl_eyes as be

        b_ = be.BowlBelief(m, d, [f"bowl_{k}" for k in range(n)], seed)
        m, d = env.model, env.data = b_.bm, b_.bd
    ctrl = al.Controller(m, d, on_step=on_step)
    ctrl.run(0.5)
    if vision:
        b_.eyes = be.Eyes(b_, seed)
        env.eyes = be.BowlEyes(ctrl, b_, shape, seed)
        uo.rest(ctrl, robot, "l"), uo.rest(ctrl, robot, "r")
        env.eyes.settle_camera()

    def put(k, p, R):
        P.put(real_m, real_d, k, p, R)
        if vision:
            b_.see(f"bowl_{k}", be.GONE + [k, 0, 0], np.eye(3))
            b_.refresh()

    def real(k):
        return P.pose(real_m, real_d, k)

    def away(k):
        put(k, np.array([-3.0 - 0.3 * k, -3.0, 0.01]), np.eye(3))

    env.set_down = SetDown(ctrl)
    rows, went_in = [], {}
    if load:
        uo.use_arm("r")
        for k in range(n):  # exactly at the spot: the noise is the arm's own
            t, h, y = SPOTS[bowl]
            if place != "stand":
                spot = (t + AIM, h, XS[h][k], y)
            else:
                spot = (P.STAND_TILT, STANDS[k][0], *P.stand_spot(shape, *STANDS[k]))
                y = spot[3]
            notes = []
            put(k, np.array([al.STAGE[0] + spots[k][2] * 0.5, 0.17 + 0.5 * (spots[k][3] - y), scene.COUNTER_Z + 0.002]), np.eye(3))
            ctrl.run(0.5)
            if place == "down":
                put(k, np.array([al.STAGE[0], 0.17, scene.COUNTER_Z + 0.002]) + [*np.random.default_rng([seed, k]).uniform([-0.10, -0.04], [0.10, 0.06]), 0], np.eye(3))
                ctrl.run(0.5)
                # aharobot_loading.py's way for hands that open wide enough
                name = f"bowl_{k}"
                it = next(i for i in env.layout.items if i.name == name)
                env.layout.rack_targets = getattr(env.layout, "rack_targets", {})
                env.layout.rack_targets[name] = scene.PlacedItem(name, "bowl", np.array([*DOWN[k], 0.0]), np.array([0.0, 1, 0, 0]), "dishwasher_lower")
                for again in range(2 if vision else 1):  # by camera a grip misses now and then, and leaves the bowl standing there
                    al.SIDE = "r"
                    was = al.rack_floor_top, al.PLANNER
                    al.PLANNER, ctrl.planner = True, ArmPlanner(ctrl)  # without it the forearm swings into the open fingers
                    ctrl.planner.park("l")
                    al.rack_floor_top = (lambda up=on_tines(env, k, shape, DOWN[k]): up)
                    tr = al.Trial(name, "bowl")
                    try:
                        if vision:
                            al.EYES = be.LoadEyes(env.eyes, seed)
                        al.roll_over(ctrl, env, it, "bowl", tr)
                    except be.seeing.NotSeen if vision else () as e:
                        tr.notes.append(str(e))
                    finally:
                        al.EYES = None
                        (al.rack_floor_top, al.PLANNER), ctrl.planner = was, None
                    uo.rest(ctrl, robot, "l")
                    stage = "in" if tr.stage == "done" else tr.stage
                    notes += [str(n) for n in tr.notes]
                    if stage != "side pick":
                        break
                    uo.rest(ctrl, robot, "r")
            for again in range(4 if place != "down" else 0):
                stage = put_in(ctrl, env, f"bowl_{k}", shape, spot, notes, again)
                if not stage.startswith(("plan pick", "not held", "no way in", "no grip")):
                    break
            uo.rest(ctrl, robot, "r")
            q, Rk = real(k)
            low = q[2] < scene.COUNTER_Z - 0.2
            went_in[f"bowl_{k}"] = dict(load_looks=env.eyes.log if vision else None, load=stage, in_rack=bool(stage == "in" and low), load_tilt=round(P.tilt_of(Rk)), load_notes=notes)
            if vision:
                env.eyes.log = []
            if not went_in[f"bowl_{k}"]["in_rack"]:
                away(k)
            print(json.dumps(went_in[f"bowl_{k}"]), flush=True)
        for k in range(n):  # as the dishwasher would run
            went_in[f"bowl_{k}"]["wash_tilt"] = round(P.tilt_of(real(k)[1]))
    look = lambda doubt=None: env.eyes.rack([f"bowl_{k}" for k in range(n) if k not in gone], doubt)  # noqa: E731
    gone = {k for k in range(n) if spots[k] is None or load and not went_in[f"bowl_{k}"]["in_rack"]}
    for name in [f"bowl_{k}" for k in reversed(range(n))]:  # the one with its open side free first
        b, notes, t0, k = m.body(name).id, [], time.time(), int(name[-1])
        if spots[k] is None:
            continue
        row = dict(robot=robot, bowl=bowl, hand=hand, hook=variants.HOOK, mu=variants.GRIP_MU, place=place, vision=vision, seed=seed, item=name, tilt=round(P.tilt_of(real(k)[1]))) | went_in.get(name, {})
        if load and not row["in_rack"]:
            rows.append(judge(row | dict(ok=False, stage="loading: " + row["load"]), parts=["bowl"]))
            print(json.dumps(rows[-1]), flush=True)
            continue
        uo.use_arm("r")
        if vision:
            uo.rest(ctrl, robot, "r")
            look()
        for again in range(5 if P.STAND_AT else 3):
            if vision and np.linalg.norm(P.pose(m, d, k)[0][:2]) > 3:
                stage = "not seen"
                break
            if variants.HOOK and P.tilt_of(d.xmat[b].reshape(3, 3)) > 135:
                notes.append(done := tip_up(ctrl, env, name, shape, notes))
                if done == "no way to tip it":
                    stage = done
                    break
            stage = take_out(ctrl, env, name, shape, notes, again, ("across", "rim") if variants.HOOK else ("across", "rim", "foot"))
            if stage == "held":
                break
            if vision and stage not in ("plan pick", "no room for the hand") and again < 2:
                uo.rest(ctrl, robot, "r")
                look(name)
        gone.add(k)
        if stage == "held":
            row["out"] = True
            stage = to_counter(ctrl, env, name, notes)
        g.set_gripper(ctrl, "r", 0.05)
        uo.rest(ctrl, robot, "r")
        if vision and stage in ("on counter", "set down"):
            stage = {"level": "on counter", "tilted": "set down", None: "not seen on the counter"}[env.eyes.counter(name)]
        ok = stage == "on counter"
        q, Q = real(k)
        row["counter"] = bool(ok and abs(Q[2, 2]) > 0.95 and abs(q[2] - scene.COUNTER_Z - (0 if Q[2, 2] > 0 else shape.h)) < 0.015)
        if ok and not counter_only:
            uo.use_arm("l")
            tr = al.Trial(name, "bowl")
            it = next(i for i in env.layout.items if i.name == name)
            # upside down with the stock hand only its foot can be held: first_shelf.py's pick
            foot = d.xmat[b][8] < 0 and env.high_hand == "stock"
            if foot:
                ok = fs.pick(ctrl, env, it, "bowl", tr)
            else:
                for again in range(3):
                    if ok := pick_high(ctrl, env, name, shape, notes, again):
                        break
                    if vision and not notes[-1].endswith("}"):  # it did more than plan
                        uo.rest(ctrl, robot, "l")
                        if env.eyes.counter(name) != "level":
                            break
            ok = bool(ok and fs.put_on_shelf(ctrl, env, it, "bowl", tr, "shelf_0_0", release=al.hand_open(m) if d.xmat[b][8] < 0 and not foot else 0.05 if foot else LET_GO,
                                               leave=None if d.xmat[b][8] < 0 else lambda: leave_rim(ctrl, name, shape),
                                               **(dict(pushes=(-0.018, -0.022, -0.006)) if vision else {})))  # it doesn't see how far in it is
            if vision:  # whatever the robot thinks
                zone, (q, Q) = scene.make_zones()["shelf_0_0"], real(k)
                ok = bool(zone.lo[0] < q[0] < zone.hi[0] and zone.lo[1] - 0.005 < q[1] - scene.ITEM_TYPES["bowl"].dims[1] and q[1] < zone.hi[1]
                          and zone.lo[2] - 0.01 < q[2] < zone.hi[2] and abs(Q[2, 2]) > 0.95)
            row["shelf"], stage = ok, "shelf: " + tr.stage
            notes += tr.notes
            g.set_gripper(ctrl, "l", 0.05)
            uo.rest(ctrl, robot, "l")
        if vision:
            row["looks"], env.eyes.log = env.eyes.log, []
        away(k)  # each has the shelf to itself
        rows.append(judge(row | dict(ok=ok, stage=stage, notes=notes, wall_s=round(time.time() - t0)), parts=["bowl"]))
        print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--bowl", default="bowl_white", choices=P.BOWLS)
    ap.add_argument("--hand", default="stock", choices=variants.GRIPPERS)
    ap.add_argument("--place", default="edge", choices=("edge", "stand", "down", "flat", "careless", "plates"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--vision", action="store_true", help="the robot finds itself and the bowls with its head camera (bowl_eyes.py)")
    ap.add_argument("--load", action="store_true", help="the robot first puts the bowls in at their spots on edge")
    ap.add_argument("--counter-only", action="store_true")
    ap.add_argument("--hook", choices=("side", "back"), help="a lip on a finger of the low hand, to tip upside-down bowls up first")
    ap.add_argument("--aim", type=float, default=AIM)
    a = ap.parse_args()
    if a.vision and a.load and a.place != "down":
        ap.error("--vision --load only goes with --place down")
    globals()["AIM"] = a.aim
    variants.HOOK = a.hook
    for s in a.seeds:
        unload(a.robot, a.bowl, a.place, s, a.hand, a.counter_only, load=a.load, vision=a.vision)


if __name__ == "__main__":
    main()
