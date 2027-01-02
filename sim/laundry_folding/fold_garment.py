"""AhaRobot folds LeHome's garments in Newton, scored with LeHome's pass/fail rules.

One episode: a LeHome garment (long or short top, long or short trousers) is dropped on
the table at a random offset and angle, settles, and is folded by a scripted two-arm
routine. Each step of the routine is planned from where the garment's key points are at
that moment (privileged state, like a scripted expert, not a camera-based policy). At the
end the garment is scored with the same distance rules LeHome uses (garments.py).

    # one episode, CPU, garment simplified to ~1500 vertices (slow but works anywhere)
    python sim/laundry_folding/fold_garment.py --garment top_short --seed 0 --device cpu --vertices 1500
    # full-resolution garment on a GPU
    python sim/laundry_folding/fold_garment.py --garment top_long --seed 0 --device cuda:0
    # several seeds, results appended to fold_results.csv
    python sim/laundry_folding/fold_garment.py --garment pant_long --seeds 0-9 --device cuda:0

Output per episode: <out>/<garment>_<seed>.npz (same format as fold_newton.py, so
render_npz.py can render it) and a line in <out>/fold_results.csv.

The arms are moved kinematically along IK-planned joint paths (see fold_newton.py and
the README for what that leaves out).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fold_newton as fn  # noqa: E402
import garments as G  # noqa: E402

au = fn.au
sys.path.insert(0, str(fn.ROOT / "robot" / "aharobot"))
import grasping as gr  # noqa: E402
from self_check import GUARD, WRIST_GUARD, WRIST_TOUCH  # noqa: E402

CM = fn.CM
TT = fn.TABLE_TOP
# Where each garment is laid out (robot base at the origin). At table height AhaRobot's
# SCARA-style arms reach only to about x = 0.55-0.6 m, and less on the far side of the
# body (each arm's reach map is in the README), so every grab and drop point has to
# stay inside that.
CENTRE = {"top_long": (0.44, 0.0), "top_short": (0.40, -0.04), "pant_long": (0.36, 0.0), "pant_short": (0.48, 0.0)}
# Short trousers: waist and leg ends are laid on the far edge, and the pitch arms reach
# only to about 0.55 m there. So larger ones are moved nearer, as far as the table allows.
# Long tops: the same for the shoulders. When the shirt happened to lie 4 cm further away
# (seed 1), the pitch arms refused the last fold of 8 of the 11.
FAR_EDGE = {"pant_short": 0.54, "top_long": 0.59}  # m, no part of the garment beyond this
# --edge-out: the finished fold ends with one edge sticking out over the table's edge, so that a hand
# can take hold of it. Only the open edge can (the one the last fold is laid onto: nothing is
# grabbed there). The folded edge can't: the cloth beyond it has to lie on the table to be
# picked up. Tops with long sleeves and short trousers are turned round, so that they are folded
# toward the robot and stick out over the table's front edge. Short tops and long trousers
# are folded sideways: they stick out over its left edge, where the robot has to drive to.
TABLE = {k: tuple(v) for k, v in fn.TABLE.items()}  # as it is without --edge-out
NEAR_EDGE = 0.25  # m, but never nearer than this (the table starts at 0.22)
POS_JITTER = 0.03  # m, uniform in x and y
YAW_JITTER = np.radians(10)
# Garment frame -> world yaw. Long top: collar away from the robot, garment's left on the
# robot's left. Short top: sideways, collar on the robot's left, so that each long side
# lies across in front of the robot with one hand at each end (it is folded in thirds
# lengthwise; see fold()). Trousers lie sideways too: long ones with the waist on the
# robot's left (their 38 cm length doesn't fit in reach front to back), short ones with
# their left side toward the robot, folded near half onto far half.
BASE_YAW = {"top_long": -np.pi / 2, "top_short": 0.0, "pant_long": 0.0, "pant_short": 0.0}
# Other ways the garment may lie in front of the robot (centre x, y in m; turned by, degrees), for
# --layout auto: the first of [as above, *these] that both arms can fold without cloth. On a real
# robot this is where it stands and which way it faces the table. As above, the pitch arms'
# hands don't both fit on any short top's hem and can't reach all of the two largest.
LAYOUTS = {"top_short": [(0.34, y, turn) for y, turn in (
    (0.06, -30), (0.03, -30), (0.06, -20), (0.03, -40), (0.12, -20), (0.09, -30), (0.09, -20), (0.03, -20), (0.045, -30))]}
HEM_FIRST_LAYOUT = (0.34, 0.0, -90)  # x, y, degrees; as near as LAYOUT_NEAR allows (x 0.34 is what asks for that)
LAYOUT_GAP = 0.008  # m the arms must stay apart in that check
LAYOUT_NEAR = 0.23  # m, x of the garment's near side in LAYOUTS (the table starts at 0.22)

# Bending stiffness. 5.0 (as for the towel) is what the short top passed with at full
# resolution on an RTX 3090. 1.0 helped on the simplified ~1000-vertex meshes used for CPU
# tests, where folds sprang back open, but stiffness doesn't carry over between mesh
# resolutions, so tune with --bend on the full meshes.
BEND_KE = 5.0
# Our neatness bar (not LeHome's): the folded garment fills at least this much of its
# bounding rectangle and 95% of it lies within this height of the table.
NEAT_FILL = 0.8
NEAT_PILE_CM = 4.0
CAUGHT_MAX = 3  # more cloth vertices than this near a finger after letting go = still hanging on
TRACE_EVERY = 10  # frames between trace samples (6 a second)
GAP_EVERY = 2  # frames between arm-against-arm distance checks
HANDS_CLEAR = 0.015  # m, wanted between the arms when both hands work on one fold
# hand yaws tried for a two-hand fold, measured from "fingers open along the cloth's edge"
TIP_TURNS = np.radians([0, 15, -15, 30, -30, 45, -45, 60, -60])  # the same for a hand that goes in under an edge, see carry(tip=)
GRIP_FORCE = 2.0  # N: with fn.FACES the fingers stop closing where the cloth pushes back this hard. The real ones can do about 40 N, but
# the simulated cloth lets the fingers through somewhere above 7 N (edge_bench.py, a trouser edge, 2026-12-31)
TOUCH = 1.0  # N on the cloth at which a hand coming straight down stops
CLOSE_STEP = 0.0004  # m per frame and finger, a quarter of that once the cloth pushes back
STEADY = 40  # frames in which a finger has moved less than 0.6 CLOSE_STEP: it has closed. With 12, a hand lifted off while the cloth
# still held the fingers 17 mm apart for a moment, and lost a sleeve (run_edge_sweep.sh, case 20)
SWING = 0.8  # rad, most a joint may turn between two points of the plan
TIP_BACK = 0.05  # m, it comes down this far outside the edge
HAND_TURNS = np.radians([0, 30, -30, 60, -60, 90])
PLAN_STEPS = 3  # points checked on each straight stretch of a fold's path when choosing how the hands face
ARM_GAP_MAX = 0.3  # m, distances beyond this aren't measured
# An arm joint moving faster than this in any frame is a jump, not a motion: Newton moves
# the robot kinematically, so nothing stops the arm from changing posture between two
# frames. Up to 2026-12-29 it did: at the end of a move the IK was free to pick the hand
# turned 180 degrees the other way round, and the wrist then spun half a turn in 3 frames
# (40 to 70 rad/s, the hand moving at 3 to 4 m/s) and threw the cloth out of the fingers.
# Planned moves here stay under about 4 rad/s. A run with a jump doesn't count.
# Short top, folding a long side in: the path each hand takes from grab to drop.
#   "arc"   round the fold line, no further from it than the strip is wide there
#   "over"  as up to 2026-12-29: straight up by the strip's width plus 0.8 cm, across 1 cm
#           higher still, and down. With the drop 2.5 cm higher than the grab that put the
#           hand 7 cm above the table over the fold line with a 4 cm strip in it, so the
#           whole side of the shirt came off the table and was carried across, not folded:
#           the sleeve arrived as a wad, the right way up, and spread back out when let go.
SIDE_PATHS = ("arc", "over")
HEM_HANDS = 2  # short top: hands that carry the hem to the shoulders (1 = as up to 2026-12-29)
# How far the fingers' opening direction is turned from along the cloth's edge, degrees, in
# the folds that go through pick_place. 0 is what every 3090 run so far used. On the grasp
# bench 45 and 90 (across the edge) gather the cloth less but fold no better (README). Turned, the
# hand grabs at most 1.2 cm in from the edge, as on the bench, so that with the fingers 4 cm
# open one of them comes down outside the edge and not on the cloth.
OPENINGS = (0, 45, 90)
# How a trouser leg is carried over: "low" (up 7 cm, straight across, 3 cm higher half-way) or
# "peak": slantwise up to half the leg's length above the crease, then down steeply. On its way
# down, a hand that is further forward than the loose cloth under it allows pulls the crease 2 to
# 4 cm to the waist, and the crotch turns over with it (leg_bench.py). A round arc did that more
# than "low" (3090, 2026-12-29: 9 of 24 against 17 of 24) and is gone.
LEG_PATHS = ("peak", "low")
# m short of the waistband that the cuff is let go; --leg-short. This matters most: with 0.012
# "low" passed 17 of 24, with 0.03 23 of 24 and "peak" 24 of 24 (3090, both designs, seed 0).
LEG_SHORT = 0.03
# Long top, hem to shoulders: the hands go no further apart than this times the hem's own
# width. Pulled wider, the hem springs back when let go (Seen_5: 5 to 6 cm).
# --hem-first: how far past its mirrored place the hand carries a sleeve end. The ends spring back once let go, but this isn't
# the lever: with pads 3 cm passed 9 of 20 and 1.5 cm 11 of 20, and the sleeve ends finished no closer on average (docs/runs/hemfirst4_1230).
# On the pitch arms, the only ones that fold this way by default, both passed 6 of 10; 3 cm is kept as the one also run at the usual friction.
HEM_FIRST_PAST = 0.03
HEM_STRETCH = 1.1
DRAW_HOLD = 2.5  # s
# Spreading the hands less, only to the hem's flat width, was tried and removed: 12 of 22 against 14 (hal, 2026-12-30,
# docs/runs/hemflat_pads_1230). The corners come in by about 4 cm when the hands open either way.
TURNED_INSET = 0.012  # m
# --square: the folded edge of the last fold of long tops and short trousers parallel to the table's front, for a table
# with a pull-out shelf (sim/clothes_storage), whose front is straight.
#   "aim"   the two hands' drops are moved so that both halves of the crease come equally near the robot
#   "even"  that, and before letting go the crease is looked at: the hand on the side where it lies nearer the
#           robot goes on, away from the robot, by twice the difference (the crease follows by half)
SQUARES = ("off", "aim", "even")
SQUARE_MAX = 0.03  # m a drop is moved at most by each of the two
SQUARE_OK = 0.005  # m of difference that is left alone
REPLAY_TOL = 1e-3  # --resume: arm commands may differ this much (rad or m) from the recorded ones
JUMP_SPEED = 10.0
ARM_ROOM = 0.02  # m, between the arms on the way to the cloth, if there is such a way
ARM_OVERLAP_TOL = 0.0  # m, the arms may overlap this much before a run is thrown out
SELF_CLEAR = 0.008  # m, wanted between any two parts of the robot at the points a fold is planned from; on the way it may be self_check.GUARD
REACH_MISS = 0.005  # m: a hand ending a move further than this from where it was sent gets a note in the trace
GRIP_OPEN = 0.02  # per finger: a 4 cm gap; these garments are only 20-50 cm across
GRIP_CLOSED = fn.GRIP_CLOSED
GRIP_RELEASE = 0.035  # open wide before lifting away (towel lesson)
GRIP_SLACK = GRIP_OPEN  # the width the hand came down with ("two_stage" release, and to back a finger out)
RELEASE_CLEAR = 0.03  # m the hand rises before it opens wide in the "two_stage" and "high" releases
# Where the hand stops to let go: fingertips this far above the cloth already lying at the
# drop point. The cloth it carries hangs below the fingertips and needs that room (cloth
# stays 0.8 cm off the fingers in this simulation, and 0.2 cm off other cloth). Up to
# 2026-12-29 the height was set for the TCP, 1.2 cm above that cloth, and the fingertips
# reach fn.FINGER_REACH past the TCP: they ended 3 mm inside the top layer, about 1 cm
# deep in the stack once the carried cloth was there too. --drop-clear -0.003 gives that
# old behaviour.
DROP_CLEAR = 0.012
HOOK_ABOVE = 0.037  # m above the cloth a fold was laid on: cloth this high near a hand that let go came up with it
# More cloth vertices than this up with the hand = hooked. The number is for LeHome's full
# meshes (10-15k vertices); Episode.hook_max scales it down for simplified ones.
HOOK_MAX = 2
RELEASE_MODES = ("in_place", "two_stage", "high")
BACK_OUT, BACK_OUT_TO = 0.065, 0.12  # m back after a pull: 2.5 cm in, and the open finger 3.5 cm further; not nearer to the robot than this
UNHOOKS = 1  # --unhooks: times in one release a hand may go back down to free cloth that came up with it
# How far short of the shoulders the long top's hem corners are laid down. The grab is
# 1.2 cm in from the corner, so the corner itself ends 2.3 cm short (LeHome allows 7.2).
# With 1.2 cm the drop was out of reach with the wrists clear on 1 start in 3.
TOP_HEM_SHORT = 0.035
# TCP height above the table when grabbing cloth that lies on it. Newton moves the robot
# kinematically and collides it only with the cloth, so nothing stops the fingers from
# going into the table top, and up to 2026-12-29 they did: every grab had the TCP 4 mm
# above the table, which puts the fingertips (fn.FINGER_REACH beyond the TCP) 1.1 cm
# inside it. The default now keeps them 1 mm above; --grab-height 0.004 gives the old
# behaviour. Each run reports the lowest the fingertips went (table_gap_mm), and a run
# where they went into the table doesn't count.
GRAB_HEIGHT = fn.FINGER_REACH + 0.001
# The robot refuses a motion that would miss by more than this, put its fingers into the table,
# bring its arms together or make one jump. A fold is checked before a hand touches the cloth
# (carry()), and every single move again before it starts (_safe()).
REFUSE_MISS = 0.010  # m
SIDE_INSETS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05)  # m further in to take a short top's sleeve if it is out of reach
TABLE_TOL = 0.001  # m the fingertips may dip below the table top before a run stops counting
FOLD_MISS = 0.04  # m: cloth that ends further than this from where the hand let go of it didn't stay
PARK = {"r": np.array([0.30, -0.32, TT + 0.15]), "l": np.array([0.30, 0.32, TT + 0.15])}


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# --- what a kinematically driven robot can do and a real one can't, measured in MuJoCo ----
# (also used by check_recording.py on recordings made before these checks existed)
class Refused(RuntimeError):
    """The robot won't do this motion (see REFUSE_MISS)."""


def finger_meshes(m):
    """[(geom, body name, mesh vertices in the geom's frame)] for the fingers' collision meshes."""
    out = []
    for gi in range(m.ngeom):
        bn = m.body(m.geom_bodyid[gi]).name
        if bn[:-2] in ("link_r", "link_l") and bn[-2] == "7" and m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[gi]
            a0, n0 = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            out.append((gi, bn, np.array(m.mesh_vert[a0:a0 + n0], float)))
    return out


def arm_pairs(m):
    """Every pair of collision shapes with one on each arm (the lift links left out)."""
    arm = {s: [g for g in range(m.ngeom) if m.geom_contype[g]
               and m.body(m.geom_bodyid[g]).name.startswith(f"link_{s}")
               and m.body(m.geom_bodyid[g]).name != f"link_{s}1"] for s in "rl"}
    return [(a, b) for a in arm["r"] for b in arm["l"]]


def arms_closest(m, d, pairs):
    """Smallest distance between the two arms (negative = they overlap by that much) and
    the two links involved, for the pose in d (after mj_kinematics)."""
    best = (ARM_GAP_MAX, "", "")
    for a, b in pairs:
        dist = mujoco.mj_geomDistance(m, d, a, b, best[0], None)
        if dist < best[0]:
            best = (dist, m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name)
    return best


def fingers_lowest(d, meshes, table_top):
    """Height of the fingers' lowest point above the table top (negative = inside it) and
    the finger it is on, for the pose in d (after mj_kinematics)."""
    best = (np.inf, "")
    for gi, bn, verts in meshes:
        low = float((d.geom_xpos[gi][2] + verts @ d.geom_xmat[gi].reshape(3, 3)[2]).min()) - table_top
        if low < best[0]:
            best = (low, bn)
    return best


# Episode.drag_back: lay the flap this much past its target, lower the fingertips to
# DRAG_CLEAR above the cloth, draw it back onto the target, rise to DROP_CLEAR and let go. On
# the grasp bench (5 mm mesh, stock fingers) 3 cm brought the worst corner of the edge from
# 5.0 to 2.7 cm of its place (6 tries each), the middle stayed about the same. On whole FoldNet
# shirts it didn't help (0 of 6 passed, 2 of 6 without), so it is off.
DRAG_CLEAR = 0.006


def tipped_frame(odir, lean=0.0):
    """The hand's frame, pointing down but tipped by `lean` toward the horizontal direction `odir`, in which its fingers open."""
    v = np.asarray(odir, float) / np.linalg.norm(odir)
    return gr.tcp_frame(np.sin(lean) * v - np.cos(lean) * np.array([0, 0, 1.0]), v)


def press_on(g, push):
    """Where a finger goes next (m from the middle) when the cloth pushes back with `push` N: it closes until that is about GRIP_FORCE,
    and gives way above it. A real gripper presses on like this while it carries. Frozen where it first met 2 N, the simulated one lost
    the cloth as it lifted, because the wad between the fingers got thinner (hal, adult14)."""
    if push < 0.75 * GRIP_FORCE:
        return max(GRIP_CLOSED, g - CLOSE_STEP * (1.0 if push < 0.1 * GRIP_FORCE else 0.4))  # at full speed all along it overshot to 20 N
    return g + CLOSE_STEP * min(1.0, push / GRIP_FORCE / 6) if push > 1.5 * GRIP_FORCE else g


class Episode:
    firm = False  # ASSUMED grip: closed fingers keep their cloth up to fold_newton's hold_limit
    SIZE = "doll"  # see garments.SIZES
    tip = 0.0  # rad, how far carry(under_edge=True) tips the hands

    def __init__(self, kind: str, seed: int, device: str | None, vertices: int | None, substeps: int,
                 bend: float = BEND_KE, asset: str | None = None, edge_out: float = 0.0):
        self.kind = kind
        self.g = G.load(kind, target_vertices=vertices, rel=G.ASSETS[kind][asset] if asset else None, size=self.SIZE)
        rng = np.random.default_rng(seed)
        yaw = BASE_YAW[kind] + (np.pi if edge_out and kind == "top_long" else 0.0) + rng.uniform(-YAW_JITTER, YAW_JITTER)
        off = np.array(CENTRE[kind]) + rng.uniform(-POS_JITTER, POS_JITTER, 2)
        v = self.g.vertices @ rotz(yaw).T
        v[:, :2] += off - 0.5 * (v[:, :2].min(0) + v[:, :2].max(0))
        if self.kind in FAR_EDGE:
            dx = max(min(FAR_EDGE[self.kind] - v[:, 0].max(), 0.0), min(NEAR_EDGE - v[:, 0].min(), 0.0))
            v[:, 0] += dx
            off[0] += dx
        dx = LAYOUT_NEAR - v[:, 0].min()
        if self.kind in LAYOUTS and CENTRE[kind][0] == LAYOUTS[self.kind][0][0] and dx > 0:
            v[:, 0] += dx  # one of LAYOUTS: as near the robot as the table's edge allows
            off[0] += dx
        fn.TABLE.update(TABLE)
        self.edge_out = edge_out
        if edge_out and kind in ("top_long", "pant_short"):
            dx = TABLE["x"][0] - edge_out - v[:, 0].min()
            v[:, 0] += dx
            off[0] += dx
        elif edge_out:  # the garment lies as always; the table ends sooner
            fn.TABLE["y"] = (TABLE["y"][0], float(v[:, 1].max()) - edge_out)
        v[:, 2] += TT + 0.012 - v[:, 2].min()
        self.v0 = v
        self.seed, self.yaw, self.off = seed, yaw, off
        self.hook_max = max(1, round(HOOK_MAX * len(v) / 12000))

        self.sim = self._make_sim(v, device, substeps, bend)
        # MuJoCo copy of the robot for IK
        self.m = mujoco.MjModel.from_xml_path(str(au.SCENE_XML))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key("home").id)
        for s in "rl":
            self.d.qpos[self.m.joint(f"joint_{s}1").qposadr[0]] = 0.9
        mujoco.mj_forward(self.m, self.d)
        self.ctrl = au.Controller(self.m, self.d)
        self.names = au.ARM_JOINTS["r"] + au.ARM_JOINTS["l"]
        self.mj_names = [self.m.joint(i).name for i in range(self.m.njnt)]
        home = self.m.key("home").qpos
        self.pose = {n: float(home[self.m.jnt_qposadr[i]]) for i, n in enumerate(self.mj_names)
                     if n in self.sim.joint_index}
        self.grip = {"r": GRIP_OPEN, "l": GRIP_OPEN}
        self.pressing = {}  # hands that press on what they hold, see press_on(): N at the moment
        self.lean = {"r": 0.0, "l": 0.0}  # rad, how far each hand is tipped from pointing straight down, toward its opening direction
        self.lean_sign, self.tip_dir, self._reach_below = {}, {}, {}
        self.eyes = None  # fold_eyes.Eyes, with --eyes
        self.worst_ik = 0.0
        self.way_round = set()  # hands whose opening direction is fixed, sign included
        self.release_mode = RELEASE_MODES[0]
        self.unhooks, self.back_out = UNHOOKS, {}
        self.grab_height = GRAB_HEIGHT
        self.drop_clear = DROP_CLEAR
        self.drag_back = 0.0  # m, see carry(); set by a fold routine for the folds it suits
        self.side_path = SIDE_PATHS[0]
        self.hem_hands = HEM_HANDS
        self.hem_first = False
        self.square = SQUARES[0]  # see SQUARES
        self.peak_height = 0.5  # of the way from grab to drop: how high `peak` goes; half = as high as the flap is long
        self.opening = 0  # degrees, see OPENINGS
        self.leg_path, self.leg_short, self.hem_clamp = LEG_PATHS[0], LEG_SHORT, True  # see LEG_PATHS, HEM_STRETCH
        # finger collision meshes, to measure how close the fingertips come to the table
        self.finger_meshes = finger_meshes(self.m)
        self.min_table_gap, self.min_table_gap_at = np.inf, (0.0, "")
        self.most_sunk, self.most_sunk_at = 0, 0.0  # cloth points inside the table
        self.retries_left = self.retries = self.fold_misses = 0
        for s in "rl":
            self.d.qpos[self.ctrl.qadr[s]] = self.ctrl.ik(s, PARK[s], down=True, iters=400)
        self.q = {s: self.d.qpos[self.ctrl.qadr[s]].copy() for s in "rl"}
        self.q_park = {s: q.copy() for s, q in self.q.items()}
        self.q_last = None
        self.max_joint_speed, self.max_joint_speed_at = 0.0, (0.0, "")
        self.sim.set_robot_pose(self._pose())
        self.qpos_frames, self.cloth_frames = [], []
        self.worst_ik = 0.0  # parking poses don't count
        self.shake_offs = 0
        self.stage = "settle"
        # arm against arm: Newton moves the robot kinematically and only collides it with
        # the cloth, so nothing stops one wrist passing through the other. Measure it.
        self.arm_pairs = arm_pairs(self.m)
        self.min_arm_gap, self.min_arm_gap_at = 1.0, (0.0, "", "")
        self.min_self_gap, self.touched_itself = 1.0, None  # any two parts of the robot, see robot/aharobot/self_check.py
        self.events, self.samples = [], []  # the run's trace (see run())
        self.stop_after = None  # debugging: stop after this many folds
        self.only_folds = None  # debugging: do only these folds (numbered from 1)
        self.folds_done = 0
        # --resume: (cloth frames, arm commands) of an earlier recording, replayed up to
        # frame replay_until instead of being simulated (see frame())
        self.replay, self.replay_until, self.replay_off, self.frames_replayed = None, 0, 0.0, 0
        self.t0 = time.perf_counter()

    def _make_sim(self, v, device, substeps, bend):
        def add_cloth(builder, prm):
            prm = {**prm, "edge_ke": bend}
            builder.add_cloth_mesh(
                vertices=[wp.vec3(*(p * CM)) for p in v],
                indices=self.g.triangles.reshape(-1).tolist(),
                rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0),
                density=0.02, scale=1.0, **prm,
            )

        wp.init()
        return fn.FoldSim(self.kind, device, substeps=substeps, add_cloth=add_cloth)

    # --- robot -----------------------------------------------------------------------
    def _track(self, side, pos, opening_dir, final=True, lean=0.0):
        """Joints for the next point on a path. The IK starts from the pose the arm is in and
        is not restarted from other postures, and the hand is not offered the other way
        round, so the answer can't jump: where the arm can't follow, the error shows up in
        worst_ik instead."""
        iters = 200 if final else 60
        if opening_dir is None:
            q, _ = self.ctrl._ik_once(side, pos, True, iters, None)
        else:
            R = tipped_frame(opening_dir, lean)
            q, _ = self.ctrl._ik_once(side, pos, False, iters, None, R)
        self.d.qpos[self.ctrl.qadr[side]] = q
        mujoco.mj_kinematics(self.m, self.d)
        if final:
            miss = float(np.linalg.norm(self.d.site(f"{side}_tcp").xpos - pos))
            self.worst_ik = max(self.worst_ik, miss)
            if miss > REACH_MISS:
                self.note("reach miss", side=side, mm=round(miss * 1000, 1), wanted=np.asarray(pos, float))
        return q

    def _pose(self):
        p = dict(self.pose)
        for s in "rl":
            p.update(dict(zip(au.ARM_JOINTS[s], self.q[s])))
            p[f"joint_{s}7r"] = self.grip[s]
            p[f"joint_{s}7l"] = -self.grip[s]
        return p

    def frame(self):
        p = self._pose()
        row = [p.get(n, 0.0) for n in self.mj_names]
        i = len(self.qpos_frames)
        if i < self.replay_until:
            self._replay_frame(i, row)
        else:
            self.sim.set_robot_target(p)
            self.sim.step()
            self.cloth_frames.append(self.sim.state_0.particle_q.numpy() / CM)
            for s in self.pressing:
                self.pressing[s] = self.sim.squeeze(s)
                self.grip[s] = press_on(self.grip[s], self.pressing[s])
        sunk = len(fn.in_table(self.cloth_frames[-1], fn.TABLE["x"], fn.TABLE["y"]))
        if sunk > self.most_sunk:
            self.most_sunk, self.most_sunk_at = sunk, self.now()
        self.qpos_frames.append(row)
        n = len(self.qpos_frames)
        if n == self.replay_until:
            self._take_over(p)
        if self.q_last is not None:
            for s in "rl":  # the five turning joints (the first is the lift)
                v = float(np.abs(self.q[s][1:] - self.q_last[s][1:]).max()) * self.sim.fps
                if v > self.max_joint_speed:
                    self.max_joint_speed, self.max_joint_speed_at = v, (self.now(), s)
        self.q_last = {s: self.q[s].copy() for s in "rl"}
        if n % GAP_EVERY == 0:
            gap, a, b = self.arm_gap()
            if gap < self.min_arm_gap:
                self.min_arm_gap, self.min_arm_gap_at = gap, (self.now(), a, b)
            near, who = self.ctrl.self_check.gap(self.d)
            bend, s = self.ctrl.self_check.wrist(self.d.qpos)
            if self.touched_itself is None and (near <= 0 or bend > WRIST_TOUCH):
                a, b = who if near <= 0 else (f"link_{s}4", f"link_{s}6")
                self.touched_itself = dict(between=[a, b], at_s=self.now())
            self.min_self_gap = min(self.min_self_gap, near)
            # arm_gap() has just run the kinematics for the current pose
            low, bn = fingers_lowest(self.d, self.finger_meshes, TT)
            if low < self.min_table_gap:
                self.min_table_gap, self.min_table_gap_at = low, (self.now(), bn)
        if n % TRACE_EVERY == 0:
            self.samples.append(self._sample())
        if n % 120 == 0 and n > self.replay_until:
            el = time.perf_counter() - self.t0
            print(f"  {n / self.sim.fps:.0f} s simulated, {el / (n - self.frames_replayed):.2f} s/frame", flush=True)

    def _replay_frame(self, i, row):
        """One frame of --resume's replay: nothing is simulated, the cloth is put where the
        recording has it after this frame. Everything that decides what the arms do reads
        the cloth from the simulator's state, so the run makes the same decisions again;
        the arm commands that come out are compared with the recorded ones, and the run
        stops if they differ (other settings, or other code, before the resume point)."""
        cloth, qpos = self.replay
        off = float(np.abs(np.asarray(row) - qpos[i]).max())
        if off > REPLAY_TOL:
            raise SystemExit(
                f"--resume: at {i / self.sim.fps:.2f} s the arms are asked for something else than in the "
                f"recording (a joint differs by {off:.4f} rad or m). Before the resume point the run has to "
                "be the same as the recorded one: same garment, seed and settings, and a resume time before "
                "the first step that the changed setting touches.")
        self.replay_off = max(self.replay_off, off)
        self.sim.state_0.particle_q.assign(cloth[i] * CM)
        self.cloth_frames.append(cloth[i].copy())

    def _take_over(self, p):
        """End of --resume's replay: give the cloth the speed it had between the last two
        recorded frames, put the simulator's robot where the arms are, and simulate from
        the next frame on."""
        cloth, _ = self.replay
        self.sim.state_0.particle_qd.assign((cloth[-1] - cloth[-2]) * (self.sim.fps * CM))
        self.sim.set_robot_pose(p)
        self.frames_replayed = len(cloth)
        self.note("resumed", frames_replayed=len(cloth), arm_commands_off_by=round(self.replay_off, 6))
        self.replay = None
        self.t0 = time.perf_counter()  # s/frame from here on is for simulated frames

    # --- trace -----------------------------------------------------------------------
    def now(self):
        return round(len(self.qpos_frames) / self.sim.fps, 2)

    def hand(self, side):
        """TCP position, rotation (columns: x, opening axis, approach) for the arm's current joints."""
        self.d.qpos[self.ctrl.qadr[side]] = self.q[side]
        mujoco.mj_kinematics(self.m, self.d)
        st = self.d.site(f"{side}_tcp")
        return st.xpos.copy(), st.xmat.reshape(3, 3).copy()

    def widest_and_shut(self, sides, q):
        """arm_gap() for `q` with these hands' fingers wide open and closed, the smaller one: a
        finger can touch the other arm either way. Less than HANDS_CLEAR if an arm comes closer than SELF_CLEAR to the robot's body."""
        now, out = self.grip, []
        for g in (max(GRIP_OPEN, GRIP_RELEASE), GRIP_CLOSED):
            self.grip = {**now, **{s: g for s in sides}}
            out += [self.arm_gap(q)[0], self.self_gap()[0] + HANDS_CLEAR - SELF_CLEAR]
        self.grip = now
        return min(out)

    def arm_gap(self, q=None):
        """Smallest distance between the two arms' collision shapes (negative = they overlap
        by that much) and the two links involved, for joint values {side: q} (default: now)."""
        q = q or self.q
        for s in "rl":
            self.d.qpos[self.ctrl.qadr[s]] = q[s]
            for f, sg in (("r", 1.0), ("l", -1.0)):
                self.d.qpos[self.m.joint(f"joint_{s}7{f}").qposadr[0]] = sg * self.grip[s]
        mujoco.mj_kinematics(self.m, self.d)
        return arms_closest(self.m, self.d, self.arm_pairs)

    def self_gap(self):
        """The same for any two parts of the robot, for the pose arm_gap() was last asked about; a wrist bent too far counts as touching."""
        bend, s = self.ctrl.self_check.wrist(self.d.qpos)
        return (0.0, (f"link_{s}4", f"link_{s}6")) if bend > WRIST_GUARD else self.ctrl.self_check.gap(self.d)

    def _sample(self):
        """One line of the trace: time, stage, key points, both hands (mm and degrees)."""
        row = {"t": self.now(), "stage": self.stage, "keys": np.round(self.keys() * 1000).astype(int).tolist(),
               "arm_gap_mm": round(self.arm_gap()[0] * 1000)}
        for s in "rl":
            p, R = self.hand(s)
            row[s] = {"tcp": np.round(p * 1000).astype(int).tolist(), "grip_mm": round(self.grip[s] * 2000, 1),
                      "tilt_deg": round(float(np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1)))), 1)}
        return row

    def note(self, name, **kw):
        """Add an event to the trace (numpy values are rounded to mm)."""
        ev = {"t": self.now(), "stage": self.stage, "event": name}
        for k_, v in kw.items():
            if isinstance(v, np.ndarray):
                v = np.round(v * 1000).astype(int).tolist()
            elif isinstance(v, (np.floating, np.integer)):
                v = float(v)
            ev[k_] = v
        self.events.append(ev)
        # one line in the log too, so a long run can be followed while it is going
        small = {k_: v for k_, v in ev.items() if k_ not in ("t", "stage", "event", "keys", "cloth_by_hand")}
        print(f"  {ev['t']:6.2f} s  {self.stage}: {name}  {json.dumps(small, separators=(',', ':'), default=str)[:300]}",
              flush=True)

    def wait(self, seconds):
        for _ in range(int(seconds * self.sim.fps)):
            self.frame()

    def tcp(self, side):
        self.d.qpos[self.ctrl.qadr[side]] = self.q[side]
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site(f"{side}_tcp").xpos.copy()

    def move(self, seconds, targets: dict, grips: dict | None = None, step: int = 3, leans: dict | None = None):
        """Move the named arms' TCPs in straight lines to {side: (pos, opening_dir or None)}
        and the grippers to `grips`, with a smooth speed profile. IK on waypoints every
        `step` frames, each started from the last, joint interpolation in between: plain
        joint interpolation swings these SCARA-style arms along arcs through the cloth.
        If the hand has to turn to its new finger direction, it turns over the whole move
        (the shorter way, unless carry() has fixed which way round this hand works)."""
        p0 = {s: self.tcp(s) for s in targets}
        self._command(grips)
        yaw0, turn = {}, {}
        for s, (pos, odir) in targets.items():
            if odir is None:
                continue
            y = self.hand(s)[1][:, 1]
            yaw0[s] = float(np.arctan2(y[1], y[0]))
            turn[s] = float((np.arctan2(odir[1], odir[0]) - yaw0[s] + np.pi) % (2 * np.pi) - np.pi)
            if s not in self.way_round and abs(turn[s]) > np.pi / 2:
                turn[s] = float((turn[s] + 2 * np.pi) % (2 * np.pi) - np.pi)  # the other way round is nearer
        g0, g1 = dict(self.grip), {**self.grip, **(grips or {})}
        l0, l1 = dict(self.lean), {**self.lean, **(leans or {})}
        n = max(1, int(round(seconds * self.sim.fps)))
        knots = sorted(set(list(range(step, n, step)) + [n]))
        q_prev, plan = dict(self.q), []
        for k in knots:
            a = 0.5 - 0.5 * np.cos(np.pi * k / n)
            q_k = dict(q_prev)
            for s, (pos, odir) in targets.items():
                self.d.qpos[self.ctrl.qadr[s]] = q_prev[s]
                if odir is not None:
                    ang = yaw0[s] + a * turn[s]
                    odir = np.array([np.cos(ang), np.sin(ang), 0.0])
                q_k[s] = self._track(s, p0[s] + a * (np.asarray(pos, float) - p0[s]), odir, final=(k == n),
                                     lean=l0[s] + a * (l1[s] - l0[s]))
            plan.append(q_k)
            q_prev = q_k
        self._safe(plan, knots, {s: pos for s, (pos, _) in targets.items()}, g1)
        f_prev, q_prev = 0, dict(self.q)
        for k, q_k in zip(knots, plan):
            for f in range(f_prev + 1, k + 1):
                b = (f - f_prev) / (k - f_prev)
                ag = 0.5 - 0.5 * np.cos(np.pi * f / n)
                for s in "rl":
                    self.q[s] = q_prev[s] + b * (q_k[s] - q_prev[s])
                    if s not in self.pressing:
                        self.grip[s] = g0[s] + ag * (g1[s] - g0[s])
                self.frame()
            f_prev, q_prev = k, q_k
        self.lean = l1

    def below_tcp(self, side, lean, g):
        """How far the lowest point of the fingers is below the TCP, for a hand tipped by `lean` with each finger `g` from the middle."""
        if side not in self._reach_below:
            keep, out = self.d.qpos.copy(), []
            for gi, bn, verts in self.finger_meshes:
                if not bn.startswith(f"link_{side}7"):
                    continue
                at = []
                for w in (0.0, 0.01):
                    for f, sg in (("r", 1.0), ("l", -1.0)):
                        self.d.qpos[self.m.joint(f"joint_{side}7{f}").qposadr[0]] = sg * w
                    mujoco.mj_kinematics(self.m, self.d)
                    st = self.d.site(f"{side}_tcp")
                    R = st.xmat.reshape(3, 3)
                    at.append((verts @ self.d.geom_xmat[gi].reshape(3, 3).T + self.d.geom_xpos[gi] - st.xpos) @ R)
                out.append((at[0], (at[1] - at[0])[0] / 0.01))
            self.d.qpos[:] = keep
            mujoco.mj_kinematics(self.m, self.d)
            self._reach_below[side] = out
        up = tipped_frame([1.0, 0, 0], lean)[2]
        return -min(float(((v + g * ax) @ up).min()) for v, ax in self._reach_below[side])

    def touch_down(self, at):
        """Open hands go straight down to {side: (lowest TCP, opening direction)}, each until the cloth presses back with TOUCH N.
        How far above the lowest each stopped, m."""
        above = {s: float(self.tcp(s)[2] - at[s][0][2]) for s in at}
        busy = list(at)
        while busy:
            for s in busy:
                above[s] = max(0.0, above[s] - (0.001 if above[s] > 0.012 else 0.0003))
            self.move(1 / self.sim.fps, {s: (at[s][0] + [0, 0, above[s]], at[s][1]) for s in busy}, step=1)
            busy = [s for s in busy if above[s] > 0 and self.sim.press(s) < TOUCH]
        return above

    def close(self, at, tip):
        """Close hands that went in under an edge: {side: (where the TCP would be if it were the lowest point, opening direction)}. They
        press until the cloth pushes back with about GRIP_FORCE and go on pressing until they are told to open, as a real gripper's motor
        does. Closed to a fixed gap, they went through the cloth."""
        push, was, n = dict.fromkeys(at, 0.0), {s: [self.grip[s]] for s in at}, 0
        while n < 3 * self.sim.fps:
            g = {s: press_on(self.grip[s], push[s]) for s in at}
            self.move(1 / self.sim.fps, {s: (at[s][0] + [0, 0, self.below_tcp(s, tip, g[s])], at[s][1]) for s in at}, g, step=1)
            n += 1
            for s in at:
                push[s] = self.sim.squeeze(s)
                was[s].append(self.grip[s])
            if all(g[s] <= GRIP_CLOSED or len(was[s]) > STEADY and np.ptp(was[s][-STEADY:]) < 0.6 * CLOSE_STEP for s in at):
                break
        self.pressing.update(push)
        self.note("stopped closing", gap_mm={s: round(self.grip[s] * 2000, 1) for s in at}, push_N={s: round(push[s], 2) for s in at})

    second_bite = 0.0  # m, see bite_again(); adult_fold.py --second-bite

    def bite_again(self, grab, drop, entry, above, odir, tip, grip_open):
        """Open once more, go further in and close again. On a strip's light corner (two layers) the hand pushed the edge 5 cm ahead of
        itself instead of going under it, and closed on its last centimetre; on the next turn the layers slid out (hal, adult56b_top_tall)."""
        on = {s: np.r_[(drop[s] - grab[s])[:2], 0.0] for s in grab}
        on = {s: self.second_bite * v / (np.linalg.norm(v) + 1e-9) for s, v in on.items()}
        try:
            self.move(0.5, {s: (entry[s], odir[s]) for s in grab}, {s: grip_open for s in grab})
            self.move(0.5, {s: (entry[s] + on[s], odir[s]) for s in grab})
        except Refused:  # no room further in: close where it is
            on = dict.fromkeys(grab, 0.0)
        self.note("second bite", further_in_mm={s: round(1000 * float(np.linalg.norm(on[s]))) for s in grab})
        self.close({s: (grab[s] + on[s] + [0, 0, above[s] - self.below_tcp(s, tip, GRIP_CLOSED)], odir[s]) for s in grab}, tip)

    def _command(self, grips):
        """A hand told how far to open stops pressing on."""
        for s in grips or ():
            self.pressing.pop(s, None)

    arm_room = -ARM_OVERLAP_TOL  # m, arms coming closer than this isn't safe; carry() first looks for a way with more room
    other_ways = False  # a move that isn't safe isn't the end: carry() has other ways to try

    def _safe(self, plan, knots, ends, grips):
        """Raise Refused if the arms would come together, the fingers go into the table, an arm
        jump, or a hand end far from {side: position}, along `plan` ({side: joints} at frames `knots`), the fingers
        going to `grips` meanwhile, as move() does it."""
        why, q_prev, k_prev, grip_now = "", self.q, 0, self.grip
        self.arm_gap()
        room = min(GUARD, self.self_gap()[0])  # a pose that is too close may be left, but not made worse
        for q, k in zip(plan, knots):
            f = 0.5 - 0.5 * np.cos(np.pi * k / knots[-1])
            self.grip = {s: grip_now[s] + f * (grips[s] - grip_now[s]) for s in "rl"}
            gap, a, b = self.arm_gap(q)
            low, finger = fingers_lowest(self.d, self.finger_meshes, TT)
            fast = max(float(np.abs(q[s][1:] - q_prev[s][1:]).max()) for s in "rl") * self.sim.fps / (k - k_prev)
            q_prev, k_prev = q, k
            if gap < -ARM_OVERLAP_TOL:
                why = f"arms would overlap by {-gap * 1000:.0f} mm ({a} and {b})"
            elif gap < self.arm_room:
                why = f"arms would pass {gap * 1000:.0f} mm apart ({a} and {b})"
            elif (own := self.self_gap())[0] < room - 0.0005:
                why = f"{own[1][0]} and {own[1][1]} would be {own[0] * 1000:.0f} mm apart"
            elif low < -TABLE_TOL:
                why = f"{finger} would go {-low * 1000:.0f} mm into the table"
            elif fast > JUMP_SPEED:
                why = f"an arm would jump ({fast:.0f} rad/s)"
            if why:
                break
        if not why:
            for s, pos in ends.items():
                miss = float(np.linalg.norm(self.d.site(f"{s}_tcp").xpos - np.asarray(pos, float)))
                if miss > REFUSE_MISS:
                    why = f"{'right' if s == 'r' else 'left'} hand would stop {miss * 1000:.0f} mm short"
        self.grip = grip_now
        self.arm_gap()  # puts the arms in self.d back as they are
        if why:
            self.note("trying another way" if self.other_ways else "refused", why=why)
            raise Refused(why)

    def move_joints(self, seconds, targets: dict, grips: dict | None = None, rise=0.0):
        """Move the named arms to joint values {side: q} by interpolating the joints, with a
        smooth speed profile; slower than asked if a joint would have to turn faster than
        2 rad/s on average. Only used above the cloth (from parked to above a grab): the
        hand stays pointing down and its height goes steadily from one to the other, but the
        path in between is an arc, not a line. `rise`: how much higher (m) the lifts go half-way."""
        q0 = {s: self.q[s].copy() for s in targets}
        q1 = {s: np.asarray(targets[s], float) for s in targets}
        self._command(grips)
        g0, g1 = dict(self.grip), {**self.grip, **(grips or {})}
        far = max(float(np.abs(q1[s][1:] - q0[s][1:]).max()) for s in targets)
        n = max(1, int(round(max(seconds, far / 2.0) * self.sim.fps)))
        knots = sorted({*range(3, n, 3), n})

        def at(f, s):
            a = 0.5 - 0.5 * np.cos(np.pi * f / n)
            q = q0[s] + a * (q1[s] - q0[s])
            q[0] = min(q[0] + rise * np.sin(np.pi * a), max(q[0], self.m.joint(au.ARM_JOINTS[s][0]).range[1]))
            return q

        self._safe([{**self.q, **{s: at(k, s) for s in targets}} for k in knots], knots, {}, g1)
        for f in range(1, n + 1):
            a = 0.5 - 0.5 * np.cos(np.pi * f / n)
            for s in targets:
                self.q[s] = at(f, s)
            for s in "rl":
                if s not in self.pressing:
                    self.grip[s] = g0[s] + a * (g1[s] - g0[s])
            self.frame()

    # --- garment state ---------------------------------------------------------------
    def cloth(self):
        return self.sim.state_0.particle_q.numpy() / CM

    def keys(self):
        return self.cloth()[self.g.check_points]

    def plan_keys(self):
        """The key points a fold is planned from: the simulator's or, with --eyes, the head camera's."""
        if self.eyes is None:
            return self.keys()
        p = self.eyes.keys(self)
        if p is None:
            raise Refused("the camera sees no garment on the table")
        return p

    def plan_cloth(self):
        """The cloth's points a fold is planned from. With --eyes: the upper side only, its height from the camera's depth."""
        if self.eyes is None:
            return self.cloth()
        if self.eyes.look(self) is None:
            raise Refused("the camera sees no garment on the table")
        return self.eyes.cloth()

    def check(self):
        """(is it folded, {what was measured: value, limit, passed}): LeHome's rule."""
        return G.check(self.kind, self.keys(), self.g.thresholds_cm)

    def top_at(self, xy, r=0.03):
        """Height of the highest cloth within r of xy (the table if none)."""
        c = self.plan_cloth()
        near = np.linalg.norm(c[:, :2] - xy, axis=1) < r
        return float(c[near, 2].max()) if near.any() else TT

    def centre(self):
        return self.plan_cloth()[:, :2].mean(0)

    # --- primitives ------------------------------------------------------------------
    def pick_place(self, picks: dict, places: dict, inset=0.012, lift=0.07, short=0.012, min_gap=None,
                   path="low"):
        """Fold: pick the cloth at points {side: xyz} (moved `inset` toward the garment
        centre so the fingers close on cloth, not past the edge) and lay it down at
        {side: xyz}, `short` of the target, with whichever arms are named; the others stay
        put. A fold mirrors the flap, so short == inset puts the picked point on target."""
        c = self.centre()
        if self.opening:
            short += min(inset, TURNED_INSET) - inset  # what is picked still lands where it did
            inset = min(inset, TURNED_INSET)
        grab, drop, odir = {}, {}, {}
        for s, p in picks.items():
            inward = np.r_[c - p[:2], 0.0]
            inward /= np.linalg.norm(inward) + 1e-9
            gp = np.array(p, float) + inset * inward
            grab[s] = gp
            # fingers open along the edge, not across it: across, the far finger shoves the
            # cloth on the way down and pushes into the fold on release (towel tests). The
            # grasp bench, letting go above the cloth, says otherwise: see OPENINGS
            odir[s] = rotz(np.radians(self.opening)) @ np.array([-inward[1], inward[0], 0.0])
            tgt = np.array(places[s], float)
            back = np.r_[(gp - tgt)[:2], 0.0]
            back /= np.linalg.norm(back) + 1e-9
            drop[s] = tgt + short * back
        return self.carry(grab, drop, odir, lift, min_gap=min_gap, peak=path == "peak")

    def carry(self, grab: dict, drop: dict, odir: dict, lift=0.07, rise=0.03, grip_open=GRIP_OPEN, again=False,
              arc=None, min_gap=None, peak=False, soft=False, under_edge=False, tip=None):
        """One fold: grab the cloth at {side: xyz} with the fingers opening along
        {side: direction}, lift it by `lift` (a number or {side: m}), carry it over
        (`rise` higher still at the half-way point), lay it down at {side: xyz} and take
        the hands back to their parking places. Then it checks where the cloth it had hold
        of ended up; with --retries, a hand whose cloth ended far from where it was put
        goes back for it once.

        `arc`: {side: m}. For a flap narrower than the hand would lift it: instead of up,
        across and down, the hand goes from grab to drop along an arc that is this much
        above the straight line between them at the top, so that the flap turns over about
        the fold line and the cloth on the other side of the line stays on the table.

        `peak`: the way for a long flap, see LEG_PATHS.

        `under_edge`: `odir` is then the horizontal way into the cloth from its edge. The hand is tipped that way by `tip` (rad, default self.tip),
        comes down outside the edge and goes in along the table, so that one finger passes under all the layers. It is upright
        again where it lets go. With `tip` 0 it comes straight down, one finger on each side of the edge, until the cloth presses back. With fingers that can't go through cloth, a pinch from straight above doesn't hold two layers
        (run_grab_sweep.sh, 2026-12-31).

        A fold the arms can't do safely is refused before the cloth is touched: Refused is
        raised or, with `soft`, False returned.

        `min_gap` (m): don't start, and return False, if the arms would come closer to each
        other than this."""
        call = {k: v for k, v in locals().items() if k != "self"}
        if not again and self.only_folds and self.folds_done + 1 not in self.only_folds:
            self.folds_done += 1
            return True
        asked = {s: np.array(drop[s], float) for s in grab}
        sides = list(grab)
        lift = lift if isinstance(lift, dict) else {s: lift for s in sides}
        grab = {s: np.array(grab[s], float) for s in sides}
        drop = {s: np.array(drop[s], float) for s in sides}
        square = self.square != "off" and len(sides) == 2 and self.kind in ("top_long", "pant_short") and not again
        if square:
            line = np.mean([0.5 * (grab[s][0] + drop[s][0]) for s in sides])
            for s in sides:
                drop[s][0] += np.clip(2 * line - grab[s][0] - drop[s][0], -SQUARE_MAX, SQUARE_MAX)
        top = {}
        floor = {s: grab[s][2] for s in sides}
        thick = {s: self.top_at(grab[s][:2]) - floor[s] for s in sides}  # of what is taken: it lies that much higher afterwards
        tip = self.tip if tip is None else tip
        back = TIP_BACK if tip else 0.0
        entry = {}  # under_edge: the TCP on the way in, with the fingers open; `grab` is where it is once they are shut
        for s in sides:
            grab[s][2] = max(TT + self.grab_height, grab[s][2] - 0.004)
            if under_edge:
                on = max(TT, floor[s])  # what the lower finger slides on: the table, or cloth it must not pick up
                grab[s][2] = on + 0.001 + self.below_tcp(s, tip, GRIP_CLOSED)
                entry[s] = np.r_[grab[s][:2], on + 0.001 + self.below_tcp(s, tip, grip_open)]
            # Let go with the fingertips just above the cloth already lying there (see
            # DROP_CLEAR). Lower, they sink into the stack of layers, cloth gets trapped
            # around them, and lifting away pulls the fold back open.
            if self.drag_back:  # first this much past the target, see DRAG_CLEAR
                on = np.r_[(drop[s] - grab[s])[:2], 0.0]
                drop[s] += self.drag_back * on / (np.linalg.norm(on) + 1e-9)
            top[s] = self.top_at(drop[s][:2])
            drop[s][2] = max(top[s] + fn.FINGER_REACH + self.drop_clear, TT + self.grab_height)
        if arc:
            # points on the arc a quarter, half and three quarters of the way round
            f = [0.5 - 0.5 * np.cos(a) for a in (np.pi / 4, np.pi / 2, 3 * np.pi / 4)]
            h = [np.sin(a) for a in (np.pi / 4, np.pi / 2, 3 * np.pi / 4)]
            via = {s: [grab[s] + f_ * (drop[s] - grab[s]) + [0, 0, arc[s] * h_] for f_, h_ in zip(f, h)]
                   for s in sides}
        elif peak:
            via = {}
            for s in sides:
                on = np.r_[(drop[s] - grab[s])[:2], 0.0]
                far = np.linalg.norm(on)
                via[s] = [grab[s] + (0.5 - 0.01 / far) * on + [0, 0, self.peak_height * far], grab[s] + 0.75 * on + [0, 0, 0.32 * self.peak_height * far]]
        else:
            via = {s: [grab[s] + [0, 0, lift[s]], 0.5 * (grab[s] + drop[s]) + [0, 0, lift[s] + rise]] for s in sides}
        self.stage = f"fold {self.folds_done + 1}" + (" again" if again else "")
        hover = {s: grab[s] + [0, 0, 0.06] for s in sides}
        self.back_out = {}
        if under_edge and getattr(self, "drawing", False):  # the cloth wasn't turned over, so a finger is still under it: see release()
            self.back_out = {s: np.array([max(BACK_OUT_TO, drop[s][0] - BACK_OUT) - drop[s][0], 0.0, 0.0]) for s in sides}
        away = {s: drop[s] + self.back_out.get(s, 0.0) + [0, 0, 0.08] for s in sides}  # as far as release() lifts
        self.grabs, self.slid_on, self.from_side = grab, floor, under_edge
        k = len(via[sides[0]])
        tilt = [tip * (1 - (i + 1) / (k + 1)) for i in range(k)] if under_edge else [0.0] * k  # on the way over
        if under_edge:
            def way(s):
                return lambda ahead: [entry[s] - back * ahead + [0, 0, 0.06], entry[s] - back * ahead, entry[s], grab[s], *via[s], drop[s], *([drop[s] + self.back_out[s]] if self.back_out else []), away[s]]

            odir, gap, turned, q_hover = self._plan_hands({s: way(s) for s in sides}, odir, leans=[tip] * 4 + tilt + [0.0] * (3 if self.back_out else 2),
                                                           opened=[grip_open] * 3 + [GRIP_CLOSED] * (k + 1) + [GRIP_RELEASE] * (3 if self.back_out else 2))
            hover = {s: way(s)(self.tip_dir[s])[0] for s in sides}
        else:
            odir, gap, turned, q_hover = self._plan_hands(
                {s: [hover[s], grab[s], *via[s], drop[s], away[s]] for s in sides}, odir)
        if min_gap is not None and gap < min_gap:
            self.note("not tried", planned_arm_gap_mm=round(gap * 1000), wanted_mm=round(min_gap * 1000))
            return False
        if self.plan_problem:
            self.note("refused" if not soft else "not tried", why=self.plan_problem)
            if soft:
                return False
            raise Refused(self.plan_problem)
        self.way_round = set(sides)  # from here to the end of release() each hand keeps this way round
        self.note("plan", **{f"grab_{s}": grab[s] for s in sides}, **{f"drop_{s}": drop[s] for s in sides},
                  **{f"opening_{s}": np.asarray(odir[s], float) for s in sides},
                  planned_arm_gap_mm=round(gap * 1000), hands_turned_deg=turned,
                  **({"arc_top_mm": {s: round(arc[s] * 1000) for s in sides}} if arc else {}),
                  cloth_at_drop_mm={s: round((top[s] - TT) * 1000) for s in sides},
                  fingertips_stop_mm={s: round((drop[s][2] - fn.FINGER_REACH - TT) * 1000) for s in sides})
        leaning = {s: self.lean_sign[s] * tip for s in sides}
        ups = (0.0, 0.06, 0.15, 0.25)  # all joints turning at once can dip a tipped hand into the table, or bring the hands together
        both = [sides]
        ways = [(0.0, ARM_ROOM, o) for o in (both, [[s] for s in sides], [[s] for s in sides[::-1]])] * (len(sides) > 1)  # together, or one hand after the other
        ways += [(up, -ARM_OVERLAP_TOL, both) for up in ups]
        for way_ in ways:
            up, self.arm_room, order = way_
            self.other_ways = way_ != ways[-1]
            try:
                if up < 0.1:
                    for some in order:
                        self.move_joints(1.5, {s: q_hover[s] for s in some}, {s: grip_open for s in some}, rise=up)
                else:  # first get there with the lifts higher, then straight down
                    q_up = {s: np.r_[min(q[0] + up, max(q[0], self.m.joint(au.ARM_JOINTS[s][0]).range[1])), q[1:]] for s, q in q_hover.items()}
                    self.move_joints(1.5, q_up, {s: grip_open for s in sides}, rise=0.06)
                    self.move_joints(0.5, q_hover)
                break
            except Refused:
                if not self.other_ways:
                    # A hand can be at its parking place with the arm folded another way than it usually is there. From there the left arm
                    # would have touched itself on every way to the next grab (hal, adult59_leg_tall).
                    other = {s: self.q_park[s] for s in "rl" if np.abs(self.q[s][1:] - self.q_park[s][1:]).max() > 0.3}
                    if not other:
                        raise
                    self.note("back to the usual pose", sides="".join(other))
                    self.arm_room = -ARM_OVERLAP_TOL
                    self.move_joints(1.5, other)
                    return self.carry(**call)
            finally:
                self.other_ways, self.arm_room = False, -ARM_OVERLAP_TOL
        for s in sides:
            self.worst_ik = max(self.worst_ik, float(np.linalg.norm(self.tcp(s) - hover[s])))
        if under_edge:
            self.lean = {**self.lean, **leaning}
            self.move(0.8, {s: (hover[s] - [0, 0, 0.06 if tip else 0.045], odir[s]) for s in sides})
            above = dict.fromkeys(sides, 0.0)
            if tip:
                self.move(1.0, {s: (entry[s], odir[s]) for s in sides})
            else:
                above = self.touch_down({s: (entry[s], odir[s]) for s in sides})
            self.note("under the edge", tipped_deg=round(np.degrees(tip)), above_mm={s: round(above[s] * 1000, 1) for s in sides})
        else:
            self.move(1.0, {s: (grab[s], odir[s]) for s in sides})
        # a tipped hand comes down a little as its lower finger rises, which so stays on the table
        if under_edge:
            self.close({s: (grab[s] + [0, 0, above[s] - self.below_tcp(s, tip, GRIP_CLOSED)], odir[s]) for s in sides}, tip)
            if self.second_bite and peak:
                self.bite_again(grab, drop, entry, above, odir, tip, grip_open)
        else:
            self.move(0.8, {}, {s: GRIP_CLOSED for s in sides})
        held = {s: self.held_ids(s) for s in sides}
        if self.firm:
            self.note("gripped", points={s: self.grip_firmly(s) for s in sides})
        self.note("closed", near_fingers={s: self.caught(s) for s in sides}, held={s: len(held[s]) for s in sides},
                  **self.cloth_by(sides))
        self.move(2.0 if peak else 1.0, {s: (via[s][0], odir[s]) for s in sides}, leans={s: self.lean_sign[s] * tilt[0] for s in sides})
        self.note("lifted", near_fingers={s: self.caught(s) for s in sides}, keys=self.keys())
        for i in range(1, len(via[sides[0]])):
            self.move(1.0 if arc else 1.2 if peak else 1.5, {s: (via[s][i], odir[s]) for s in sides}, leans={s: self.lean_sign[s] * tilt[i] for s in sides})
        self.move(1.0 if arc else 1.5, {s: (drop[s], odir[s]) for s in sides}, leans={s: 0.0 for s in sides})
        self.note("at drop", near_fingers={s: self.caught(s) for s in sides}, keys=self.keys(),
                  **self.cloth_by(sides))
        if getattr(self, "drawing", False):
            # Pulled along its length, a strip's far end had not moved yet when the hands arrived; as they opened, the near end sprang back by
            # 3 cm and the far end came on by 5 (hal, adult44_roll_legs_tall). So hold on until the cloth has come after.
            self.wait(DRAW_HOLD)
            self.note("held on", near_fingers={s: self.caught(s) for s in sides}, keys=self.keys())
        if square and self.square == "even":
            drop = self.even_out(drop, odir)
        if self.drag_back:
            low = {s: drop[s] - [0, 0, self.drop_clear - DRAG_CLEAR] for s in sides}
            back = {s: np.r_[(grab[s] - drop[s])[:2], 0.0] for s in sides}
            back = {s: self.drag_back * b / (np.linalg.norm(b) + 1e-9) for s, b in back.items()}
            self.move(0.4, {s: (low[s], odir[s]) for s in sides})
            self.move(0.6, {s: (low[s] + back[s], odir[s]) for s in sides})
            drop = {s: drop[s] + back[s] for s in sides}
            self.move(0.4, {s: (drop[s], odir[s]) for s in sides})
            self.note("dragged back", keys=self.keys())
        if self.firm:
            self.note("held", hardest_pull_N={s: round(self.sim.pulled.get(s, 0.0), 2) for s in sides},
                      limit_N=self.sim.hold_limit, lost=[s for s in sides if s not in self.sim.holds])
        self.release({s: (drop[s], odir[s]) for s in sides}, {s: top[s] + max(HOOK_ABOVE, thick[s] + 0.02) for s in sides})
        self.note("let go", near_fingers={s: self.caught(s) for s in sides}, keys=self.keys(),
                  cloth_top_near_hand_mm={s: round((self.cloth_near(s)[1] - TT) * 1000) for s in sides})
        # Did the cloth stay where it was put? Where the bit each hand held is, against
        # where the hand let go of it: right after letting go, and again once the hands
        # are back at their parking places, which is the one that counts. In the 3090
        # videos a sleeve was laid down and then left with the hand as it went to park; a
        # check made before the hand has gone doesn't see that.
        self.wait(0.3)

        def off_now():
            c = self.cloth()
            return {s: float(np.linalg.norm((c[held[s]].mean(0) - drop[s])[:2])) for s in sides if len(held[s]) >= 3}

        at_once = off_now()
        self.park("".join(sides))
        off = off_now()
        missed = [s for s in off if off[s] > FOLD_MISS]
        self.note("fold result", off_mm={s: round(v * 1000) for s, v in off.items()},
                  off_before_hand_left_mm={s: round(v * 1000) for s, v in at_once.items()}, missed=missed,
                  nothing_held=[s for s in sides if s not in off])
        self.fold_misses += len(missed) if not again else 0
        if missed and not again and self.retries_left > 0:
            self.retries_left -= 1
            self.retries += 1
            c = self.cloth()
            self.carry({s: c[held[s]].mean(0) for s in missed}, {s: asked[s] for s in missed},
                       {s: odir[s] for s in missed}, lift={s: max(lift[s], 0.05) for s in missed}, rise=rise,
                       grip_open=grip_open, again=True)
        if not again:
            self.folds_done += 1
        return True

    def even_out(self, drop: dict, odir: dict):
        """See SQUARES. Returns where the hands are afterwards."""
        c = self.cloth()
        near = {s: float(c[np.abs(c[:, 1] - drop[s][1]) < 0.02, 0].min()) for s in drop}
        s, other = sorted(near, key=near.get)
        lag = near[other] - near[s]
        moved = 0.0
        if lag > SQUARE_OK:
            for part in (1.0, 0.6, 0.3):  # as far as the arm reaches
                to = drop[s] + [part * min(2 * lag, SQUARE_MAX), 0, 0]
                up = to + [0, 0, 0.08]  # release() goes up from there
                q0 = self.d.qpos[self.ctrl.qadr[s]].copy()
                self.d.qpos[self.ctrl.qadr[s]] = self.q[s]
                miss, gap = 0.0, np.inf
                for p in (to, up):
                    q, e = self.ctrl._ik_once(s, p, False, 80, None, gr.tcp_frame([0, 0, -1.0], odir[s]))
                    self.d.qpos[self.ctrl.qadr[s]] = q
                    miss, gap = max(miss, e), min(gap, self.widest_and_shut([s, other], {**self.q, s: q}))
                self.d.qpos[self.ctrl.qadr[s]] = q0
                if miss < 0.004 and gap >= HANDS_CLEAR / 2:
                    moved = float(to[0] - drop[s][0])
                    drop = {**drop, s: to}
                    self.move(1.0, {s: (to, odir[s])})
                    break
        self.note("evened out", crease_mm={k: round(v * 1000) for k, v in near.items()}, hand=s, moved_mm=round(moved * 1000), keys=self.keys())
        return drop

    def _plan_hands(self, way: dict, odir: dict, leans=None, opened=None):
        """Which way should each hand face for this fold, and in which arm posture?

        A parallel gripper is the same turned 180 degrees about its axis, and often only one
        of the two is within the wrist's range for the whole fold. The wrist housing also
        sits on one side of the fingers and is 20 cm wide along the opening axis, so two
        hands closer together than that run into each other unless they are turned.

        For each hand, try the fingers opening along the cloth's edge, both ways round, then
        turned 30, 60 and 90 degrees. Each candidate is followed along the whole fold
        (`way`: {side: the positions the hand goes through, in order}) with IK that starts
        each point from the one before, exactly as move() will, so a candidate counts only
        if the arm can go all the way without changing posture. Of those, take the least
        turned with the arms at least HANDS_CLEAR apart (for a one-hand fold: apart from
        the other arm where it is parked). If none manages that, take the widest gap (the
        run then reports the overlap).

        With `leans` (rad at each position, toward `odir`), `odir` is the way the hand goes in under an edge, and
        way[side] is a function of the turned direction. It sets lean_sign and tip_dir. `opened`: each
        finger's distance from the middle at each position, where that isn't what it is now.

        Returns ({side: opening direction, sign included}, gap in m, {side: degrees turned},
        {side: joint values at the first position})."""
        sides = list(way)
        q_now = {s: self.q[s].copy() for s in "rl"}
        cands = {}
        for s in sides:
            cands[s] = []
            turns = list(HAND_TURNS)
            if leans is not None:
                # an arm that bends in one upright plane (pitch) can tip its hand only straight away from its shoulder
                u, v = np.asarray(odir[s], float), self.grabs[s] - self.d.xanchor[self.ctrl.jids[s][1]]
                turns = list(TIP_TURNS)
                straight = np.arctan2(u[0] * v[1] - u[1] * v[0], u[:2] @ v[:2])
                if abs(straight) < TIP_TURNS.max():  # else it would come from the cloth's side of the edge
                    turns.append(straight)
            for turn in turns:
                ahead = rotz(turn) @ np.asarray(odir[s], float)
                pts = [np.asarray(p, float) for p in (way[s] if leans is None else way[s](ahead))]
                for sgn in (1.0, -1.0):
                    v = sgn * ahead
                    tilt = [0.0] * len(pts) if leans is None else [sgn * x for x in leans]
                    R = tipped_frame(v, tilt[0])
                    self.d.qpos[self.ctrl.qadr[s]] = q_now[s]
                    q, err = self.ctrl.ik_pose(s, pts[0], R, iters=300)  # may start from another posture
                    qs = [q]
                    for a, b, la, lb in zip(pts[:-1], pts[1:], tilt[:-1], tilt[1:]):
                        for f in np.linspace(0, 1, PLAN_STEPS + 1)[1:]:
                            self.d.qpos[self.ctrl.qadr[s]] = qs[-1]
                            q, e = self.ctrl._ik_once(s, a + f * (b - a), False, 80, None, tipped_frame(v, la + f * (lb - la)))
                            qs.append(q)
                            err = max(err, e)
                    travel = float(np.abs(qs[0][1:] - q_now[s][1:]).max())
                    cands[s].append((abs(float(turn)), v, qs, err, travel, sgn, ahead))
            reach = [c for c in cands[s] if c[3] < (0.004 if leans is None else 0.010)]  # tipped: mostly degrees, 10 is 2
            if leans is not None:  # rather not one where the arm folds over between two of these points
                reach = [c for c in reach if np.abs(np.diff([q[1:] for q in c[2]], axis=0)).max() < SWING] or reach
            cands[s] = reach or [min(cands[s], key=lambda c: c[3])]
        a = sides[0]
        b = sides[1] if len(sides) == 2 else None
        if b is None:
            pairs = sorted((c[0], i, 0) for i, c in enumerate(cands[a]))
        else:
            pairs = sorted((ca[0] + cb[0], i, j) for i, ca in enumerate(cands[a]) for j, cb in enumerate(cands[b]))
        best, widest, level = None, None, None
        for turned, i, j in pairs:
            if best is not None and turned > level + 1e-9:
                break  # a less turned choice already keeps the arms clear
            ca = cands[a][i]
            if b is None:
                gap = min(self.widest_and_shut(sides, {**q_now, a: q}) for q in ca[2])
                key = (-ca[4], gap)  # least swinging round to get there, then the wider gap
            else:
                cb = cands[b][j]
                gap = min(self.widest_and_shut(sides, {**q_now, a: qa, b: qb}) for qa, qb in zip(ca[2], cb[2]))
                key = (gap, -(ca[4] + cb[4]))
            if widest is None or gap > widest[0]:
                widest = (gap, i, j)
            if gap >= HANDS_CLEAR and (best is None or key > best[0]):
                best, level = (key, gap, i, j), turned
        gap, i, j = best[1:] if best else widest
        chosen = {a: cands[a][i]} if b is None else {a: cands[a][i], b: cands[b][j]}
        self.lean_sign, self.tip_dir = {s: c[5] for s, c in chosen.items()}, {s: c[6] for s, c in chosen.items()}
        self.plan_problem = ""
        grip_now = self.grip
        miss, low = max(c[3] for c in chosen.values()), np.inf
        for k in range(len(chosen[a][2])):
            if opened:
                g = float(np.interp(k / PLAN_STEPS, np.arange(len(opened)), opened))
                self.grip = {**grip_now, **{s: g for s in sides}}
            self.arm_gap({**q_now, **{s: c[2][k] for s, c in chosen.items()}})
            low = min(low, fingers_lowest(self.d, self.finger_meshes, TT)[0])
        self.grip = grip_now
        if miss > REFUSE_MISS:
            self.plan_problem = f"out of reach by {miss * 1000:.0f} mm"
        elif low < -TABLE_TOL:
            self.plan_problem = f"fingers would go {-low * 1000:.0f} mm into the table"
        elif gap < -ARM_OVERLAP_TOL:
            self.plan_problem = f"arms would overlap by {-gap * 1000:.0f} mm"
        for s in "rl":
            self.d.qpos[self.ctrl.qadr[s]] = q_now[s]
        return ({s: c[1] for s, c in chosen.items()}, gap, {s: round(np.degrees(c[0])) for s, c in chosen.items()},
                {s: c[2][0] for s, c in chosen.items()})

    def caught(self, side, r=0.012):
        """Cloth vertices within r of either finger of `side` (each finger as a 5 cm
        segment back from its tip)."""
        self.d.qpos[self.ctrl.qadr[side]] = self.q[side]
        mujoco.mj_kinematics(self.m, self.d)
        p = self.d.site(f"{side}_tcp").xpos
        R = self.d.site(f"{side}_tcp").xmat.reshape(3, 3)
        c = self.cloth()
        n = 0
        for sgn in (1.0, -1.0):
            a = p + sgn * self.grip[side] * R[:, 1]
            b = a - 0.05 * R[:, 2]
            ab = b - a
            t = np.clip((c - a) @ ab / (ab @ ab), 0, 1)
            n += int((np.linalg.norm(c - (a + t[:, None] * ab), axis=1) < r).sum())
        return n

    def held_ids(self, side, r=0.012):
        """Indices of the cloth vertices between and beside the fingers of `side`."""
        p, R = self.hand(side)
        c = self.cloth()
        rel = (c - p) @ R  # in the hand's frame: x across the pads, y opening, z approach
        return np.flatnonzero((np.abs(rel[:, 0]) < 0.016) & (np.abs(rel[:, 1]) < self.grip[side] + r)
                              & (rel[:, 2] > -0.03) & (rel[:, 2] < 0.02))

    def grip_firmly(self, side):
        """Fix the cloth between the pads to the hand until it opens or is pulled too hard (fold_newton.hold)."""
        p, R = self.hand(side)
        rel = (self.cloth() - p) @ R
        ids = np.flatnonzero((np.abs(rel[:, 0]) < 0.010) & (np.abs(rel[:, 1]) < self.grip[side] + 0.002)
                             & (rel[:, 2] > -0.02) & (rel[:, 2] < fn.FINGER_REACH))
        self.sim.hold(side, ids, self.grip[side])
        return len(ids)

    def cloth_near(self, side, r=0.05):
        """Cloth under and around a hand: how many vertices lie within r of the TCP seen
        from above, and the height of the highest one (the table if none)."""
        p, _ = self.hand(side)
        c = self.cloth()
        near = np.linalg.norm(c[:, :2] - p[:2], axis=1) < r
        return int(near.sum()), (float(c[near, 2].max()) if near.any() else TT)

    def cloth_by(self, sides, most=400):
        """For the trace: the cloth around each hand in the hand's own frame, so that how it
        sat in and on the fingers can be read without the video. mm; x across the finger
        pads, y along the opening (the fingers are at y = -grip/2 and +grip/2), z the way
        the fingers point (0 at the TCP, negative up the fingers; the fingertips are at
        fn.FINGER_REACH = 15 mm). Vertices in a box 6 x 12 x 11.5 cm around the fingers,
        down to 3 cm past the fingertips, thinned evenly to `most`."""
        out = {"grip_mm": {s: round(self.grip[s] * 2000, 1) for s in sides}, "cloth_by_hand": {}}
        c = self.cloth()
        for s in sides:
            p, R = self.hand(s)
            rel = (c - p) @ R
            idx = np.flatnonzero((np.abs(rel[:, 0]) < 0.03) & (np.abs(rel[:, 1]) < 0.06)
                                 & (rel[:, 2] > -0.07) & (rel[:, 2] < 0.045))
            if len(idx) > most:
                idx = idx[np.linspace(0, len(idx) - 1, most).astype(int)]
            out["cloth_by_hand"][s] = np.round(rel[idx] * 1000).astype(int).tolist()
        return out

    def hooked(self, side, floor, r=0.05):
        """Cloth that has come up with a hand that has let go: how many cloth vertices
        within r of the hand (seen from above) are higher than `floor`, a height that
        cloth lying on the stack doesn't reach."""
        p, _ = self.hand(side)
        if self.eyes is not None:
            return self.eyes.hanging(self, p[:2], floor, r)
        c = self.cloth()
        return int(((np.linalg.norm(c[:, :2] - p[:2], axis=1) < r) & (c[:, 2] > floor)).sum())

    def release(self, at: dict, floor: dict, lift=0.08, step=0.02):
        """Let go and leave without taking the cloth along. `at`: {side: (where the hand
        stopped, opening direction)}; `floor`: {side: height}, cloth near the hand above
        which has come up with it.

        What went wrong before, in the full-resolution runs and in mine on the CPU: the
        hand stopped with its fingertips inside the stack of cloth (see DROP_CLEAR), and
        then either opened wide there, ploughing through the layers and putting a
        fingertip under an edge, or (2026-12-29, "two_stage") opened only to the width it
        had come down with and rose 3 cm before opening wide. That width doesn't free the
        cloth: what was gathered between the pads stays wedged between them, so the rising
        hand took the end of the flap up with it, stood a 4 cm flap on its edge, and it
        tipped back out (short top, full resolution: the sleeve end went back 4 cm).

        Now the hand stops with its fingertips above the stack, and (self.release_mode):
          "in_place"   opens wide right there, so the cloth drops the last centimetre
                       onto the stack with nothing touching it, waits a moment, and
                       lifts away.
          "two_stage"  opens to the width the hand came down with, lifts RELEASE_CLEAR,
                       opens wide there, lifts away.
          "high"       lifts RELEASE_CLEAR with the cloth still pinched, opens wide there.
        In every mode the result is then checked by what the cloth did: if cloth has come
        up with the hand, go back down, close to the narrow opening (which backs a finger
        out from under an edge), lift and open again. Each such attempt is counted in
        shake_offs, and --unhooks says how many a release may make.

        After a pull (self.back_out) the lower finger is still under the edge it went in at, so the hand first
        leaves the way it came in, along the table. Rising straight up, it took a thick near edge 14 cm up with it
        (hal, adult50_top_tall, fold 3).

        (Until 2026-12-29 later attempts also shook the hand 1.5 cm sideways at the
        stack. That knocked cloth back, 1.8 cm on the full-resolution short top and 10 cm
        on a coarse long top, and near the edge of the arm's reach the shake itself
        couldn't be followed and the hand strayed 2.6 cm. It is gone.)"""
        sides = list(at)
        base = {s: np.array(at[s][0], float) for s in sides}
        odir = {s: at[s][1] for s in sides}

        def go(dz, seconds, only=None):
            self.move(seconds, {s: (base[s] + [0, 0, dz], odir[s]) for s in (only or sides)})

        def report(name, dz):
            n = {s: self.hooked(s, floor[s]) for s in sides}
            self.note(name, up_mm=round(dz * 1000), near_fingers={s: self.caught(s) for s in sides},
                      cloth_up_with_hand=n,
                      cloth_top_near_hand_mm={s: round((self.cloth_near(s)[1] - TT) * 1000) for s in sides},
                      **self.cloth_by(sides))
            return [s for s in sides if n[s] > (self.hook_max if self.eyes is None else self.eyes.hung)]

        mode = self.release_mode
        if mode == "in_place":
            self.move(0.8, {}, {s: GRIP_RELEASE for s in sides})
            self.wait(0.2)
            report("opened where it stopped", 0.0)
            if self.eyes is None:  # a thick fold is that high without the hand's help; cloth that hangs on it gets as high as the risen fingertips
                floor = {s: max(floor[s], min(self.cloth_near(s)[1] + 0.015, base[s][2] - fn.FINGER_REACH + lift - 0.01)) for s in sides}
            if self.back_out:
                base = {s: base[s] + self.back_out[s] for s in sides}
                go(0.0, 0.8)
                report("backed out", 0.0)
        else:
            if mode == "two_stage":
                self.move(0.5, {}, {s: GRIP_SLACK for s in sides})
            go(RELEASE_CLEAR, 0.6)
            self.move(0.5, {}, {s: GRIP_RELEASE for s in sides})
            self.wait(0.2)
            report("opened above the stack", RELEASE_CLEAR)
        z = 0.0 if mode == "in_place" else RELEASE_CLEAR
        tries = 0
        while z < lift - 1e-6:
            z = min(lift, z + step)
            go(z, 0.4)
            hung = report("release step", z)
            if z < 0.04 or not hung:
                continue
            if tries >= self.unhooks:
                self.note("left hooked", sides=hung, unhooks_allowed=self.unhooks)
                continue
            # cloth is coming up with these hands
            tries += 1
            self.shake_offs += 1
            self.note("unhook", attempt=tries, sides=hung)
            go(0.0, 0.6, only=hung)
            self.move(0.4, {}, {s: GRIP_SLACK for s in hung})
            go(RELEASE_CLEAR, 0.6, only=hung)
            self.move(0.4, {}, {s: GRIP_RELEASE for s in hung})
            z = RELEASE_CLEAR
        self.way_round = set()

    def _can_park(self, s):
        """Can the arm follow the straight line to its parking place from the posture it is in?"""
        q0, p0, q = self.d.qpos[self.ctrl.qadr[s]].copy(), self.tcp(s), self.q[s]
        ok = True
        for f in np.linspace(0, 1, 13)[1:]:
            self.d.qpos[self.ctrl.qadr[s]] = q
            q1, err = self.ctrl._ik_once(s, p0 + f * (PARK[s] - p0), True, 80, None, None)
            ok &= bool(err < 0.004 and np.abs(q1[1:] - q[1:]).max() < 0.6)
            q = q1
        self.d.qpos[self.ctrl.qadr[s]] = q0
        return ok

    def park(self, sides="rl"):
        """Send the named hands back to their parking places (those not there already)."""
        away = "".join(s for s in sides if np.linalg.norm(self.tcp(s) - PARK[s]) > 1e-3)
        self.lean = {**self.lean, **{s: 0.0 for s in away}}
        if away:
            straight = [s for s in away if self._can_park(s)]
            if straight:
                miss = self.worst_ik
                self.other_ways = True
                try:
                    self.move(1.2, {s: (PARK[s], None) for s in straight})
                except Refused:  # nothing has moved yet
                    self.worst_ik, straight = miss, []
                finally:
                    self.other_ways = False
            if len(straight) < len(away):  # the straight line ends in a posture the arm can't take
                self.move_joints(1.2, {s: self.q_park[s] for s in away if s not in straight})
            self.note("parked", sides=away, keys=self.keys(),
                      level_share=round(fn.flat_share(self.cloth(), self.sim.model.tri_indices.numpy()), 3))
        if self.stop_after and self.folds_done >= self.stop_after:
            raise StopIteration(f"stopped after {self.folds_done} folds (--stop-after)")

    # --- routines --------------------------------------------------------------------
    def fold_side(self, right: bool, a: float):
        """Short top: fold one long side in, sleeve and all, about a line `a` from the
        centre line. One hand holds the hem end of the strip and the other the sleeve near
        its tip; both turn it over about the fold line together."""
        p = self.plan_keys()
        hem, slv, sho = (p[5], p[3], p[1]) if right else (p[4], p[2], p[0])
        other_hem = p[4] if right else p[5]
        u = np.r_[(sho - hem)[:2], 0.0]
        u /= np.linalg.norm(u)  # along the side, toward the collar
        n = np.array([-u[1], u[0], 0.0])  # across, toward the middle of the garment
        if n @ np.r_[(other_hem - hem)[:2], 0.0] < 0:
            n = -n
        half = 0.25 * (np.linalg.norm((p[4] - p[5])[:2]) + np.linalg.norm((p[0] - p[1])[:2]))
        line = hem + (half - a) * n  # a point on the fold line (which runs along u)
        for further in SIDE_INSETS:
            if self._side(right, a, line, {"r": hem - 0.004 * n + 0.015 * u,  # on the strip, 1.5 cm up from the hem
                                           "l": slv + (0.002 + further) * n + 0.018 * u},  # on the sleeve, clear of its edges
                          u, n, soft=further != SIDE_INSETS[-1]):
                return

    def _side(self, right, a, line, grab, u, n, soft):
        drop, lift, arc = {}, {}, {}
        for s_, g in grab.items():
            out = float((line - g) @ n)  # how far outside the fold line the hand grabs
            drop[s_] = g + 2 * out * n
            lift[s_] = out + 0.008
            # The strip is `out` wide where this hand holds it, so the hand may not go
            # further than that from the fold line or it takes the cloth beyond the line
            # along (SIDE_PATHS). The arc's top is a little under `out` above the line from
            # grab to drop: that line itself rises, by as much as the drop is higher.
            arc[s_] = max(out - 0.005, 0.004)
        self.note("side fold", right=right, fold_line_from_centre_mm=round(a * 1000),
                  outside_line_mm={s_: round(float((line - g) @ n) * 1000) for s_, g in grab.items()})
        return self.carry(grab, drop, {s_: u for s_ in grab}, lift=lift, rise=0.01,
                          arc=arc if self.side_path == "arc" else None, soft=soft)

    def fold_hem_first(self):
        """Short top the other way round: the hem onto the shoulders while the shirt is
        still at its full width, so that both hands fit on it even on the pitch arms, then
        each side in with one hand."""
        p = self.plan_keys()
        t = [x / 100 for x in self.g.thresholds_cm]
        a = (np.linalg.norm((p[4] - p[5])[:2]) + t[4] + np.linalg.norm((p[2] - p[3])[:2]) + t[1]) / 8  # as in fold()
        near = {"l": 4, "r": 5} if p[4][1] > p[5][1] else {"l": 5, "r": 4}
        self.pick_place({s: p[i] for s, i in near.items()}, {s: p[i - 4] for s, i in near.items()}, short=TOP_HEM_SHORT)
        self.park()
        # Both sides are folded about lines fixed now: the first one takes its shoulder along, and
        # lines drawn afterwards from the shoulders were up to 25 degrees askew (hal, 2026-12-30:
        # the second sleeve ended 4 to 7 cm too far out on two shirts).
        p = self.plan_keys()
        mid, across = 0.5 * (p[0] + p[1]), np.r_[(p[0] - p[1])[:2], 0.0]
        wide = np.linalg.norm(across)
        across /= wide
        for right in (False, True):
            p, c = self.plan_keys(), self.plan_cloth()
            slv, n = (p[3], across) if right else (p[2], -across)  # n: toward the middle
            u = np.array([-n[1], n[0], 0.0])
            if (c.mean(0) - mid) @ u < 0:
                u = -u  # from the shoulders toward the crease
            rel = c - mid
            long = float((rel @ u).max())
            tip = float((slv - mid) @ n)
            past = 0.0
            body = max(-0.5 * wide, float((rel[np.abs(rel @ u - long + 0.03) < 0.015] @ n).min()))  # the body's edge
            if tip < body - 0.02:  # the sleeve would stay behind if the body were pulled: take the sleeve
                # close to its end: 3 cm in, the rest of the sleeve doubled back (0 of 7 on hal, 2026-12-30)
                g = slv + 0.012 * n
                past = HEM_FIRST_PAST
            else:  # half-way between sleeve and crease
                g = mid + 0.5 * (float((slv - mid) @ u) + long) * u + (body + 0.012) * n
            g[2] = TT
            d = g + (2 * float((mid - a * n - g) @ n) + past) * n
            first = "l" if g[1] > 0 else "r"
            for s, soft in ((first, True), ("r" if first == "l" else "l", False)):
                if self.carry({s: g}, {s: d}, {s: u}, soft=soft):
                    break
            self.park()

    def fold(self):
        k = self.plan_keys
        if self.kind == "top_short" and self.hem_first:
            self.fold_hem_first()
        elif self.kind == "top_short":
            # LeHome's rule wants the sleeve ends within t[1] of each other while the
            # shoulders and the hem corners stay t[3] and t[4] apart. The sleeves are 3 cm
            # stubs whose ends sit 1.5 cm outside the body, so pulling a sleeve end to the
            # middle drags the body with it (3090 runs: a crumpled bundle). What does
            # satisfy the rule is the usual T-shirt fold: each long side folded in, sleeve
            # included, about a line `a` from the centre line, then the hem end laid on
            # the shoulders. `a` is set half-way between "hem corners just far enough
            # apart" and "sleeve ends just close enough".
            p = k()
            t = [x / 100 for x in self.g.thresholds_cm]
            w_hem, w_slv = np.linalg.norm((p[4] - p[5])[:2]), np.linalg.norm((p[2] - p[3])[:2])
            a = (w_hem + t[4] + w_slv + t[1]) / 8
            self.fold_side(False, a)  # garment's left: the side nearer the robot
            self.park()
            self.fold_side(True, a)
            self.park()
            # hem end onto the shoulders
            p = k()
            # a hand at each hem corner, as for the long top, if the arms have room (the
            # folded shirt is only 8 to 11 cm wide; the pitch arms' hands don't fit)
            if self.hem_hands == 2 and self.pick_place({"l": p[4], "r": p[5]}, {"l": p[0], "r": p[1]},
                                                       short=TOP_HEM_SHORT, min_gap=0.005):
                self.park()
                return
            if self.hem_hands == 2:
                # One corner at a time, the far one first. (One hand in the middle, fingers
                # across the hem, bunched it and failed 4 of 4 on the 3090, 2026-12-29.)
                for hem, sho in sorted(((4, 0), (5, 1)), key=lambda c: -p[c[0]][0]):
                    self.pick_place({"r": k()[hem]}, {"r": k()[sho]}, short=TOP_HEM_SHORT)
                    self.park("r")
                self.park()
                return
            # One hand in the middle, fingers opening along the hem: gathers it, and the
            # corners trail (3090 runs, 2026-12-29)
            hem_mid, sho_mid = 0.5 * (p[4] + p[5]), 0.5 * (p[0] + p[1])
            u = np.r_[(sho_mid - hem_mid)[:2], 0.0]
            u /= np.linalg.norm(u)
            along = np.array([-u[1], u[0], 0.0])
            self.carry({"r": hem_mid + 0.02 * u}, {"r": sho_mid - 0.02 * u}, {"r": along}, grip_open=0.03)
        elif self.kind.startswith("top"):
            # 1. right sleeve in to just past the middle, 2. left sleeve onto it,
            # 3. both hem corners up onto the shoulders
            c = self.centre()
            p = k()
            across = (p[2] - p[3])[:2] / np.linalg.norm((p[2] - p[3])[:2])  # right -> left
            # grab 3 cm in from the sleeve end (the end itself is a small target and
            # slipped out); a fold mirrors the cloth, so that point lands 3 cm short
            r, l = ("l", "r") if self.edge_out else ("r", "l")  # the hand on the garment's right, left
            self.pick_place({r: p[3]}, {r: np.r_[c + 0.02 * across, TT]}, inset=0.03, short=0.03)
            self.park(r)
            p = k()
            self.pick_place({l: p[2]}, {l: np.r_[c - 0.02 * across, TT]}, inset=0.03, short=0.03)
            self.park(l)
            p = k()
            wide = np.linalg.norm((p[0] - p[1])[:2])
            f = min(1.0, HEM_STRETCH * np.linalg.norm((p[4] - p[5])[:2]) / wide) if self.hem_clamp else 1.0
            mid = 0.5 * (p[0] + p[1])
            self.pick_place({l: p[4], r: p[5]}, {l: mid + f * (p[0] - mid), r: mid + f * (p[1] - mid)},
                            short=TOP_HEM_SHORT)
        elif self.kind == "pant_long":
            # waist on the left, cuffs on the right: only the right arm reaches both ends,
            # so it carries one cuff at a time onto the waistband, far one first
            p = k()
            self.pick_place({"r": p[5]}, {"r": p[1]}, path=self.leg_path, short=self.leg_short)
            p = k()
            self.pick_place({"r": p[4]}, {"r": p[0]}, path=self.leg_path, short=self.leg_short)
        elif self.kind == "pant_short":
            # left side lies toward the robot: lay it onto the right side
            p = k()
            if self.edge_out:  # the other way, toward the robot
                self.pick_place({"l": p[1], "r": p[5]}, {"l": p[0], "r": p[4]})
            else:
                self.pick_place({"l": p[0], "r": p[4]}, {"l": p[1], "r": p[5]})
        self.park()

    def pull_out(self, out: float, press: float):
        """Pull the finished fold toward the robot until its near side sticks out `out` over the
        table's front edge: one hand, fingers 10 cm apart, pressed `press` below the top of
        the pile (the robot is kinematic here, so depth stands in for force)."""
        self.stage = "pull"
        c = self.cloth()
        near, y = c[:, 0].min(), 0.5 * (c[:, 1].min() + c[:, 1].max())
        far = near - (fn.TABLE["x"][0] - out)
        x = near + out + 0.02  # the fingers stop 2 cm before the table's edge
        z = max(self.top_at(np.array([x, y]), 0.06) - press, TT + 0.002) + fn.FINGER_REACH
        before = self.keys()
        plans = {}
        for s in "rl":
            way = [np.array(p) for p in ([x, y, z + 0.06], [x, y, z], [x - far, y, z], [x - far, y, z + 0.06])]
            plans[s] = (self._plan_hands({s: way}, {s: np.array([0.0, 1.0, 0.0])}), self.plan_problem, way)
        s = min("rl", key=lambda h: (bool(plans[h][1]), plans[h][0][2][h]))
        (odir, _, turned, q), why, way = plans[s]
        self.note("pull", keys=before, hand=s, pull_mm=round(far * 1000), turned_deg=turned[s],
                  fingertips_mm=round((z - fn.FINGER_REACH - TT) * 1000))
        if far > 0:
            if why:
                raise Refused(why)
            self.way_round = {s}
            self.move_joints(1.5, q, {s: 0.05})
            for p, t in zip(way[1:], (0.8, max(1.0, far / 0.05), 0.8)):
                self.move(t, {s: (p, odir[s])})
            self.way_round = set()
            self.park(s)
        came = (before - self.keys())[:, 0]
        self.note("pulled", keys=self.keys(), key_points_came_mm=np.round(came * 1000).tolist())

    def draw_out(self, out: float):
        """As pull_out(), but the hands take hold of the two ends of the near edge, lift it a
        little and draw the fold toward the robot. (Pressing doesn't move it: on hal,
        2026-12-30, the fingertips slid over the cloth.)"""
        c = self.cloth()
        near = c[:, 0].min()
        far = near - (fn.TABLE["x"][0] - out)
        rim = c[c[:, 0] < near + 0.03]
        lo, hi = rim[:, 1].min(), rim[:, 1].max()
        before = self.keys()
        x = near + 0.015
        if hi - lo > 0.12:
            grab = {"l": [x, hi - 0.025, TT], "r": [x, lo + 0.025, TT]}
        else:
            grab = {"l" if hi + lo > 0 else "r": [x, 0.5 * (lo + hi), TT]}
        self.note("pull", keys=before, hand="".join(grab), pull_mm=round(far * 1000), rim_mm=round((hi - lo) * 1000))
        if far > 0:
            grab = {s: np.array(g) for s, g in grab.items()}
            self.carry(grab, {s: g - [far, 0, 0] for s, g in grab.items()}, {s: np.array([0.0, 1.0, 0.0]) for s in grab},
                       lift=0.02, rise=0.0)
        came = (before - self.keys())[:, 0]
        self.note("pulled", keys=self.keys(), key_points_came_mm=np.round(came * 1000).tolist())

    def sticks_out(self):
        """How far the cloth reaches beyond the table's front and left edges, and how far below its top (m)."""
        c = self.cloth()
        return (max(0.0, fn.TABLE["x"][0] - float(c[:, 0].min())), max(0.0, float(c[:, 1].max()) - fn.TABLE["y"][1]),
                max(0.0, TT - float(c[:, 2].min())))


def _plain(v):
    """numpy values -> plain Python for json."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v).__name__)


def append_row(res: Path, row: dict):
    """Append a result row to the CSV. If the file was written by an older version with
    other columns, rewrite it first under one header holding both sets of columns, so old
    and new rows never sit under a header that doesn't describe them."""
    fields = list(row)
    old_rows = []
    if res.exists():
        with res.open(newline="") as f:
            lines = list(csv.reader(f))
        header = lines[0] if lines else []
        if header == fields:
            with res.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
            return
        for line in lines[1:]:
            # a row longer than its header was appended by a version with more columns
            names = header if len(line) == len(header) else fields if len(line) == len(fields) else None
            if names is None:
                names = header + [f"extra_{i}" for i in range(len(line) - len(header))]
            old_rows.append(dict(zip(names, line)))
        fields = fields + [c for r in old_rows for c in r if c not in fields]
        fields = list(dict.fromkeys(fields))
    with res.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        for r in old_rows:
            w.writerow(r)
        w.writerow(row)


def choose_layout(kind, seed, asset, robot):
    """(centre x, y, turn in degrees) for --layout auto, found without cloth (a few seconds each)."""
    import paper_fold

    first = (*CENTRE[kind], float(np.degrees(BASE_YAW[kind])))
    seen, fits = [], False
    for lay in [first, *LAYOUTS.get(kind, [])]:
        worst, gap, ok = paper_fold.try_layout(robot, kind, asset, seed, lay)
        seen.append(lay)
        fits = ok and worst <= 0.004 and gap >= LAYOUT_GAP
        if fits:
            break
    print(f"layout {lay if fits else first}, {len(seen)} tried" + ("" if fits else ", none fits: left as it was"))
    return lay if fits else first


def run(kind, seed, device, vertices, substeps, out: Path, settle=1.5, bend=BEND_KE, stop_after=None,
        only_folds=None, release=RELEASE_MODES[0], retries=0, grab_height=GRAB_HEIGHT, unhooks=UNHOOKS,
        drop_clear=DROP_CLEAR, resume=None, side_path=SIDE_PATHS[0], hem_hands=HEM_HANDS, asset=None, opening=0,
        leg_path=LEG_PATHS[0], leg_short=LEG_SHORT, hem_clamp=True, edge_out=0.0, pull=None, hem_first=False, square=SQUARES[0], episode=None,
        eyes=False):
    """One episode. `resume`: (recording .npz of an earlier run of the same garment and seed,
    seconds): replay that recording up to that time and simulate only from there on, to
    try a change to a later step without paying for the run up to it."""
    t0 = time.perf_counter()
    ep = (episode or Episode)(kind, seed, device, vertices, substeps, bend, asset, edge_out)
    stem = f"{kind}_{asset}_{seed}" if asset else f"{kind}_{seed}"
    ep.stop_after, ep.only_folds, ep.release_mode, ep.retries_left = stop_after, only_folds, release, retries
    ep.grab_height, ep.unhooks, ep.drop_clear, ep.side_path = grab_height, unhooks, drop_clear, side_path
    ep.hem_first = hem_first
    ep.square = square
    ep.hem_hands, ep.opening, ep.leg_path, ep.leg_short, ep.hem_clamp = hem_hands, opening, leg_path, leg_short, hem_clamp
    if resume:
        rec = np.load(resume[0], allow_pickle=False)
        n = int(round(resume[1] * ep.sim.fps))
        if str(rec["garment"]) != kind or rec["cloth"].shape[1] != len(ep.g.vertices):
            raise SystemExit(f"--resume: {resume[0]} is not a recording of this garment at this resolution")
        if list(rec["joint_names"]) != ep.mj_names or not 2 <= n <= len(rec["cloth"]):
            raise SystemExit(f"--resume: {resume[0]} has {len(rec['cloth']) / ep.sim.fps:.1f} s of this robot's "
                             f"motion; --at has to lie within it")
        ep.replay, ep.replay_until = (rec["cloth"][:n], rec["qpos"][:n]), n
    if eyes:
        import fold_eyes

        ep.eyes = fold_eyes.Eyes(ep, seed)
    ep.note("start", keys=ep.keys(), offset=np.asarray(ep.off), yaw_deg=round(float(np.degrees(ep.yaw)), 1))
    ep.wait(settle)
    tris = ep.sim.model.tri_indices.numpy()
    flat_area = fn.footprint_area(ep.cloth(), tris)
    level_start = fn.flat_share(ep.cloth(), tris)
    ep.note("settled", keys=ep.keys(), level_share=round(level_start, 3))
    refused, ok_before, fill_before = "", "", ""
    try:
        ep.fold()
        if pull:
            ep.wait(1.0)
            ok_before = ep.check()[0]
            fill_before = round(fn.rect_fill(ep.cloth(), tris), 2)
            if pull[1] > 0:
                ep.pull_out(*pull)
            else:
                ep.draw_out(pull[0])
        err = ""
    except Refused as e:
        refused, err = str(e), f"refused {ep.stage}: {e}"
    except Exception as e:  # keep the recording and score what happened
        err = f"{type(e).__name__}: {e}"
    ep.wait(1.0)
    ok, details = ep.check()
    end = ep.cloth()
    # not part of LeHome's rule: how much of the settled garment's table footprint is
    # left (a neat fold of a top covers roughly a third to a half; bunching covers less),
    # and how high it piles up
    area_ratio = fn.footprint_area(end, tris) / flat_area
    pile_cm = fn.layer_height(end) * 100
    # neatness, also not LeHome's: how well the result fills a rectangle (a crumpled
    # bundle or a bow-tie shape can still pass LeHome's key-point distances)
    neat = fn.rect_fill(end, tris)
    # wrinkles: the share of the cloth's area lying within 30 degrees of level, at the end
    # and (for comparison) before folding, when the garment lay flat
    level_end = fn.flat_share(end, tris)
    wall = time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=True)
    npz = out / f"{stem}.npz"
    np.savez_compressed(
        npz, joint_names=np.array(ep.mj_names), qpos=np.array(ep.qpos_frames, np.float32),
        cloth=np.array(ep.cloth_frames, np.float32), tris=ep.sim.model.tri_indices.numpy(), fps=ep.sim.fps,
        garment=kind, towel=np.zeros((2, 2)), table_top=TT, table_x=np.array(fn.TABLE["x"]),
        table_y=np.array(fn.TABLE["y"]), check_points=np.array(ep.g.check_points),
    )
    # A real robot's arms can't pass through each other. A run where they did doesn't count,
    # whatever the cloth ended up doing.
    gap_mm = round(ep.min_arm_gap * 1000)
    arms_clear = ep.min_arm_gap >= -ARM_OVERLAP_TOL
    if not arms_clear:
        t_, a_, b_ = ep.min_arm_gap_at
        err = (err + "; " if err else "") + f"arms overlap by {-gap_mm} mm ({a_} and {b_} at {t_} s)"
    # No two parts of the robot may touch at all.
    touched = ep.touched_itself
    if touched and arms_clear:
        err = (err + "; " if err else "") + f"{' and '.join(touched['between'])} touched at {touched['at_s']} s"
    # Nor can its fingers go into the table.
    table_mm = round(ep.min_table_gap * 1000, 1)
    fingers_clear = ep.min_table_gap >= -TABLE_TOL
    if not fingers_clear:
        t_, f_ = ep.min_table_gap_at
        err = (err + "; " if err else "") + f"fingertips {-table_mm} mm inside the table ({f_} at {t_} s)"
    # Cloth inside the table is stuck there, and what the run shows is not folding.
    if ep.most_sunk:
        err = (err + "; " if err else "") + f"{ep.most_sunk} cloth points inside the table (at {ep.most_sunk_at} s)"
    # Nor can an arm change posture between two frames.
    speed = round(ep.max_joint_speed, 1)
    hands_steady = ep.max_joint_speed <= JUMP_SPEED
    if not hands_steady:
        t_, s_ = ep.max_joint_speed_at
        err = (err + "; " if err else "") + f"{'right' if s_ == 'r' else 'left'} arm jumped ({speed} rad/s at {t_} s)"
    row = dict(garment=kind, asset=ep.g.name, seed=seed, vertices=len(ep.g.vertices), device=device or "default",
               success=bool(ok and arms_clear and not touched and fingers_clear and hands_steady and not ep.most_sunk and not refused), refused=refused, frames=len(ep.qpos_frames),
               sim_seconds=round(len(ep.qpos_frames) / ep.sim.fps, 1),
               wall_seconds=round(wall, 1), worst_ik_mm=round(ep.worst_ik * 1000, 1), grip="assumed" if ep.firm else "simulated",
               footprint_ratio=round(area_ratio, 2), pile_cm=round(pile_cm, 1),
               rect_fill=round(neat, 2), shake_offs=ep.shake_offs, neat=bool(neat >= NEAT_FILL and pile_cm <= NEAT_PILE_CM), error=err,
               details=json.dumps({n: d["cm"] for n, d in details.items()}),
               rule_pass=bool(ok), arm_gap_mm=gap_mm, release=release, level_share=round(level_end, 2),
               level_share_flat=round(level_start, 2), fold_misses=ep.fold_misses, retries=ep.retries,
               cloth_in_table=ep.most_sunk, table_saves=int(ep.sim.table_saves.numpy()[0]), table_gap_mm=table_mm, grab_height_mm=round(grab_height * 1000, 1), max_joint_speed=speed,
               unhooks_allowed=unhooks, drop_clear_mm=round(drop_clear * 1000, 1),
               resumed_at_s=round(ep.frames_replayed / ep.sim.fps, 2) if resume else "",
               side_path=side_path if kind == "top_short" else "",
               hem_hands=hem_hands if kind == "top_short" else "", opening_deg=opening, layout=[*np.round(CENTRE[kind], 3).tolist(), round(float(np.degrees(BASE_YAW[kind])))],
               leg_path=leg_path if kind == "pant_long" else "", leg_short_mm=round(leg_short * 1000) if kind == "pant_long" else "", hem_clamp=hem_clamp if kind == "top_long" else "",
               hem_first=hem_first if kind == "top_short" else "", square=square, edge_out_mm=round(edge_out * 1000), pull_mm=[round(x * 1000) for x in pull] if pull else "",
               stretch=fn.STRETCH, substeps=substeps, iterations=fn.ITERATIONS, press=fn.PRESS, ignore_near_cm=fn.IGNORE_NEAR, friction=list(fn.MU) if fn.MU else "", rule_before_pull=ok_before, fill_before_pull=fill_before,
               **dict(zip(("out_front_mm", "out_left_mm", "hangs_mm"), (round(x * 1000) for x in ep.sticks_out()))))
    append_row(out / "fold_results.csv", row)
    # a small trace of the run (key points and both hands 6 times a second, plus an event
    # at each step of each fold), enough to see what went wrong without the video
    ep.stage = "end"
    ep.note("end", keys=ep.keys(), passed=ok, details={n: d for n, d in details.items()})
    trace = dict(garment=kind, asset=ep.g.name, seed=seed, vertices=len(ep.g.vertices), fps=ep.sim.fps,
                 units="mm, table frame: x away from the robot, y to its left, z up; table top at z = %d" % round(TT * 1000),
                 table_top_mm=round(TT * 1000),
                 key_points=G.KEY_NAMES[kind], thresholds_cm=[round(t, 1) for t in ep.g.thresholds_cm],
                 result=row, events=ep.events, samples=ep.samples)
    (out / f"{stem}_trace.json").write_text(json.dumps(trace, separators=(",", ":"), default=_plain))
    print(f"== {kind} {asset or ''} seed {seed}: {'PASS' if row['success'] else 'fail'}  "
          + "  ".join(f"{n} {d['cm']} ({d['rule']}){'' if d['passed'] else ' x'}" for n, d in details.items())
          + f"  arms at closest {gap_mm} mm, fingertips at lowest {table_mm} mm above the table,"
          + f" fastest joint {speed} rad/s, reach within {row['worst_ik_mm']} mm"
          + f"  footprint {row['footprint_ratio']}, pile {row['pile_cm']} cm, fills {row['rect_fill']} of its rectangle"
          + f" ({'neat' if row['neat'] else 'not neat'})"
          + (f"  over the table's edge {max(row['out_front_mm'], row['out_left_mm'])} mm, hanging {row['hangs_mm']} mm"
             if edge_out or pull else "")
          + (f", before the pull {'ok' if ok_before else 'not ok'} and {fill_before} filled" if pull else "")
          + f"  [{row['sim_seconds']} s sim" + (f", the first {row['resumed_at_s']} s replayed" if resume else "")
          + f", {row['wall_seconds']} s wall]" + (f"  error: {err}" if err else ""))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--garment", choices=list(G.GARMENTS), default="top_short")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default=None, help="range like 0-9 (overrides --seed)")
    ap.add_argument("--device", default=None, help="cpu or cuda:0")
    ap.add_argument("--vertices", type=int, default=None,
                    help="simplify the garment to about this many vertices (default: LeHome's full mesh)")
    ap.add_argument("--substeps", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("fold_runs"))
    ap.add_argument("--bend", type=float, default=BEND_KE, help="cloth bending stiffness")
    ap.add_argument("--stop-after", type=int, default=None, help="debugging: stop after this many folds")
    ap.add_argument("--folds", default=None, help="debugging: do only these folds, e.g. 2 or 1,3")
    ap.add_argument("--release", choices=RELEASE_MODES, default=RELEASE_MODES[0],
                    help="how the hand lets go (see Episode.release)")
    ap.add_argument("--grab-height", type=float, default=GRAB_HEIGHT,
                    help="TCP height above the table when grabbing, m (default: fingertips 1 mm above the "
                         "table; 0.004 = as before 2026-12-29, fingertips 1.1 cm inside it)")
    ap.add_argument("--drop-clear", type=float, default=DROP_CLEAR,
                    help="how far above the cloth already lying at the drop point the fingertips stop to let "
                         "go, m (-0.003 = as before 2026-12-29, fingertips inside the top layer)")
    ap.add_argument("--unhooks", type=int, default=UNHOOKS,
                    help="how many times in one release a hand may go back down to free cloth that came up "
                         "with it (0 = never: it just leaves)")
    ap.add_argument("--retries", type=int, default=0,
                    help="how many times in a run a hand may go back for cloth that didn't stay where it was put")
    ap.add_argument("--side-path", choices=SIDE_PATHS, default=SIDE_PATHS[0],
                    help="short top: how the hands take a long side over the fold line (see SIDE_PATHS)")
    ap.add_argument("--hem-hands", type=int, choices=(1, 2), default=HEM_HANDS,
                    help="short top: carry the hem to the shoulders with one hand in the middle or, if the arms have "
                         "room, one at each corner")
    ap.add_argument("--opening", type=int, choices=OPENINGS, default=0,
                    help="degrees between the fingers' opening direction and the cloth's edge (see OPENINGS; the "
                         "short top's side folds ignore it)")
    ap.add_argument("--leg-path", choices=LEG_PATHS, default=LEG_PATHS[0],
                    help="long trousers: how a leg is carried over (see LEG_PATHS)")
    ap.add_argument("--leg-short", type=float, default=LEG_SHORT, help="long trousers: m short of the waistband that a cuff is let go")
    ap.add_argument("--no-hem-clamp", action="store_true",
                    help="long top: hem corners go right to the shoulders, however wide apart (see HEM_STRETCH)")
    ap.add_argument("--hem-first", action=argparse.BooleanOptionalAction, default=None,
                    help="short top: fold the hem up before the sides, collar away from the robot (see fold_hem_first). Default: on for "
                         "the pitch arms, off for the others and with --resume, --edge-out or --layout; --no-hem-first folds the sides first")
    ap.add_argument("--square", choices=SQUARES, default=SQUARES[0],
                    help="long tops and short trousers: folded edge parallel to the table's front, see SQUARES")
    ap.add_argument("--edge-out", type=float, default=0.0,
                    help="m of the finished fold's open edge to leave sticking out over the table's edge (0 = none)")
    ap.add_argument("--pull", type=float, nargs=2, default=None, metavar=("OUT", "PRESS"),
                    help="after folding, pull the fold out until it sticks out OUT m over the table's front edge, "
                         "fingertips pressed PRESS m into the pile; PRESS 0: by holding its near edge")
    ap.add_argument("--friction", type=float, nargs="+", default=None, metavar="MU",
                    help="friction of cloth on cloth, of cloth on the table and, if given, of cloth on the fingers "
                         "(default 0.25 0.61 0.61); a fourth: of the fingers' outsides, see fold_newton.MU")
    ap.add_argument("--assets", default=None,
                    help="other LeHome garments of this kind (garments.ASSETS), e.g. Seen_1,Unseen_0 or all; "
                         "default: the one everything was tuned on")
    ap.add_argument("--layout", choices=("fixed", "auto"), default=None,
                    help="short top: auto (its default, except with --resume, --edge-out and --hem-first) = choose where and how it lies by trying the arm motion without cloth "
                         "first (see LAYOUTS)")
    ap.add_argument("--resume", type=Path, default=None,
                    help="recording (.npz) of an earlier run of this garment and seed to start from: it is "
                         "replayed up to --at and only the rest is simulated (the run has to be the same as "
                         "the recorded one up to there)")
    ap.add_argument("--at", type=float, default=None, help="with --resume: the time to resume at, s")
    ap.add_argument("--eyes", action="store_true",
                    help="plan the folds from the head camera's pictures instead of the simulator's key points (fold_eyes.py)")
    ap.add_argument("--robot", default="stock", help="a robot from robot/aharobot/variants.py")
    a = ap.parse_args()
    au.use_robot(a.robot)
    if a.hem_first is None:
        a.hem_first = (a.garment == "top_short" and a.robot.startswith("pitch")
                       and not (a.resume or a.edge_out or a.layout))
    if a.layout is None:
        a.layout = "auto" if a.garment == "top_short" and not (a.resume or a.edge_out or a.hem_first) else "fixed"
    if (a.resume is None) != (a.at is None):
        ap.error("--resume and --at go together")
    if a.resume is not None and a.layout != "fixed":
        ap.error("--resume needs the layout of the recording (--layout fixed)")
    if a.resume is not None and (a.seeds or a.assets):
        ap.error("--resume is for one seed (--seed) of the default garment")
    if a.edge_out and (a.pull or a.layout != "fixed"):
        ap.error("--edge-out goes with neither --pull nor --layout auto")
    if a.friction and len(a.friction) not in (2, 3, 4):
        ap.error("--friction takes two to four numbers")
    fn.MU = tuple(a.friction) if a.friction else None
    seeds = [a.seed]
    if a.seeds:
        lo, hi = (int(x) for x in a.seeds.split("-"))
        seeds = list(range(lo, hi + 1))
    only = [int(x) for x in a.folds.split(",")] if a.folds else None
    assets = [None]
    if a.assets:
        assets = list(G.ASSETS[a.garment]) if a.assets == "all" else a.assets.split(",")
    if a.hem_first and a.garment == "top_short":
        if a.layout == "auto" or a.edge_out:
            ap.error("--hem-first goes with neither --layout auto nor --edge-out")
        CENTRE["top_short"], BASE_YAW["top_short"] = HEM_FIRST_LAYOUT[:2], np.radians(HEM_FIRST_LAYOUT[2])
    home = (CENTRE[a.garment], BASE_YAW[a.garment])

    def lay(asset, seed):  # where this garment lies; always true
        CENTRE[a.garment], BASE_YAW[a.garment] = home
        if a.layout == "auto":
            x, y, turn = choose_layout(a.garment, seed, asset, a.robot)
            CENTRE[a.garment], BASE_YAW[a.garment] = (x, y), np.radians(turn)
        return True

    rows = [run(a.garment, s, a.device, a.vertices, a.substeps, a.out, bend=a.bend, stop_after=a.stop_after,
                only_folds=only, release=a.release, retries=a.retries, grab_height=a.grab_height,
                unhooks=a.unhooks, drop_clear=a.drop_clear, side_path=a.side_path, hem_hands=a.hem_hands, opening=a.opening,
                leg_path=a.leg_path, leg_short=a.leg_short, hem_clamp=not a.no_hem_clamp,
                edge_out=a.edge_out, pull=a.pull, hem_first=a.hem_first, square=a.square, eyes=a.eyes,
                resume=(a.resume, a.at) if a.resume is not None else None, asset=x)
            for x in assets for s in seeds if lay(x, s)]
    n = len(rows)
    print(f"{sum(r['success'] for r in rows)}/{n} passed (LeHome's rule, arms clear of each other, fingers "
          f"out of the table, no jumps), {sum(r['rule_pass'] for r in rows)}/{n} passed LeHome's rule alone, "
          f"{sum(r['success'] and r['neat'] for r in rows)}/{n} passed and neat")


if __name__ == "__main__":
    main()
