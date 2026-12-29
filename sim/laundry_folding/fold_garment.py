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

CM = fn.CM
TT = fn.TABLE_TOP
# Where each garment is laid out (robot base at the origin). At table height AhaRobot's
# SCARA-style arms reach only to about x = 0.55-0.6 m, and less on the far side of the
# body (each arm's reach map is in the README), so every grab and drop point has to
# stay inside that.
CENTRE = {"top_long": (0.44, 0.0), "top_short": (0.44, 0.0), "pant_long": (0.36, 0.0), "pant_short": (0.48, 0.0)}
POS_JITTER = 0.03  # m, uniform in x and y
YAW_JITTER = np.radians(10)
# Garment frame -> world yaw. Tops: collar away from the robot, garment's left on the
# robot's left. Trousers lie sideways: long ones with the waist on the robot's left (their
# 38 cm length doesn't fit in reach front to back), short ones with their left side toward
# the robot, folded near half onto far half.
BASE_YAW = {"top_long": -np.pi / 2, "top_short": -np.pi / 2, "pant_long": 0.0, "pant_short": 0.0}

# Bending stiffness. 5.0 (as for the towel) is what the short top passed with at full
# resolution on Tom's 3090. 1.0 helped on the simplified ~1000-vertex meshes used for CPU
# tests, where folds sprang back open, but stiffness doesn't carry over between mesh
# resolutions, so tune with --bend on the full meshes.
BEND_KE = 5.0
# Our neatness bar (not LeHome's): the folded garment fills at least this much of its
# bounding rectangle and 95% of it lies within this height of the table.
NEAT_FILL = 0.8
NEAT_PILE_CM = 4.0
CAUGHT_MAX = 3  # more cloth vertices than this near a finger after letting go = still hanging on
GRIP_OPEN = 0.02  # per finger: a 4 cm gap; these garments are only 20-50 cm across
GRIP_CLOSED = fn.GRIP_CLOSED
GRIP_RELEASE = 0.035  # open wide before lifting straight up (towel lesson)
PARK = {"r": np.array([0.30, -0.32, TT + 0.15]), "l": np.array([0.30, 0.32, TT + 0.15])}


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Episode:
    def __init__(self, kind: str, seed: int, device: str | None, vertices: int | None, substeps: int,
                 bend: float = BEND_KE):
        self.kind = kind
        self.g = G.load(kind, target_vertices=vertices)
        rng = np.random.default_rng(seed)
        yaw = BASE_YAW[kind] + rng.uniform(-YAW_JITTER, YAW_JITTER)
        off = np.array(CENTRE[kind]) + rng.uniform(-POS_JITTER, POS_JITTER, 2)
        v = self.g.vertices @ rotz(yaw).T
        v[:, :2] += off - 0.5 * (v[:, :2].min(0) + v[:, :2].max(0))
        v[:, 2] += TT + 0.012 - v[:, 2].min()
        self.v0 = v
        self.seed, self.yaw, self.off = seed, yaw, off

        def add_cloth(builder, prm):
            prm = {**prm, "edge_ke": bend}
            builder.add_cloth_mesh(
                vertices=[wp.vec3(*(p * CM)) for p in v],
                indices=self.g.triangles.reshape(-1).tolist(),
                rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0),
                density=0.02, scale=1.0, **prm,
            )

        wp.init()
        self.sim = fn.FoldSim(kind, device, substeps=substeps, add_cloth=add_cloth)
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
        self.worst_ik = 0.0
        for s in "rl":
            self._ik(s, PARK[s], None)
        self.q = {s: self.d.qpos[self.ctrl.qadr[s]].copy() for s in "rl"}
        self.sim.set_robot_pose(self._pose())
        self.qpos_frames, self.cloth_frames = [], []
        self.worst_ik = 0.0  # parking poses don't count
        self.shake_offs = 0
        self.t0 = time.perf_counter()

    # --- robot -----------------------------------------------------------------------
    def _ik(self, side, pos, opening_dir, final=True):
        iters = 400 if final else 60
        if opening_dir is None:
            q = self.ctrl.ik(side, pos, down=True, iters=iters)
        else:
            # a parallel gripper is the same turned 180 degrees about its axis, and only one
            # of the two may be inside the wrist's ±90° range: try both, keep the better
            q0 = self.d.qpos[self.ctrl.qadr[side]].copy()
            best = None
            for sgn in (1.0, -1.0):
                self.d.qpos[self.ctrl.qadr[side]] = q0
                R = gr.tcp_frame([0, 0, -1.0], sgn * np.asarray(opening_dir, float))
                q, err = self.ctrl.ik_pose(side, pos, R, iters=iters)
                # mid-move, prefer staying close to the current pose (no wrist flips)
                cost = err + (0 if final else 0.01 * float(np.abs(q - q0).sum()))
                if best is None or cost < best[0]:
                    best = (cost, q)
            q = best[1]
        self.d.qpos[self.ctrl.qadr[side]] = q
        mujoco.mj_kinematics(self.m, self.d)
        if final:
            self.worst_ik = max(self.worst_ik, float(np.linalg.norm(self.d.site(f"{side}_tcp").xpos - pos)))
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
        self.sim.set_robot_target(p)
        self.sim.step()
        self.qpos_frames.append([p.get(n, 0.0) for n in self.mj_names])
        self.cloth_frames.append(self.sim.state_0.particle_q.numpy() / CM)
        n = len(self.qpos_frames)
        if n % 120 == 0:
            el = time.perf_counter() - self.t0
            print(f"  {n / self.sim.fps:.0f} s simulated, {el / n:.2f} s/frame", flush=True)

    def wait(self, seconds):
        for _ in range(int(seconds * self.sim.fps)):
            self.frame()

    def tcp(self, side):
        self.d.qpos[self.ctrl.qadr[side]] = self.q[side]
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site(f"{side}_tcp").xpos.copy()

    def move(self, seconds, targets: dict, grips: dict | None = None, step: int = 3):
        """Move the named arms' TCPs in straight lines to {side: (pos, opening_dir or None)}
        and the grippers to `grips`, with a smooth speed profile. IK on waypoints every
        `step` frames (warm-started), joint interpolation in between: plain joint
        interpolation swings these SCARA-style arms along arcs through the cloth."""
        p0 = {s: self.tcp(s) for s in targets}
        g0, g1 = dict(self.grip), {**self.grip, **(grips or {})}
        n = max(1, int(round(seconds * self.sim.fps)))
        knots = sorted(set(list(range(step, n, step)) + [n]))
        f_prev, q_prev = 0, dict(self.q)
        for k in knots:
            a = 0.5 - 0.5 * np.cos(np.pi * k / n)
            q_k = dict(q_prev)
            for s, (pos, odir) in targets.items():
                self.d.qpos[self.ctrl.qadr[s]] = q_prev[s]
                q_k[s] = self._ik(s, p0[s] + a * (np.asarray(pos, float) - p0[s]), odir, final=(k == n))
            for f in range(f_prev + 1, k + 1):
                b = (f - f_prev) / (k - f_prev)
                ag = 0.5 - 0.5 * np.cos(np.pi * f / n)
                for s in "rl":
                    self.q[s] = q_prev[s] + b * (q_k[s] - q_prev[s])
                    self.grip[s] = g0[s] + ag * (g1[s] - g0[s])
                self.frame()
            f_prev, q_prev = k, q_k

    # --- garment state ---------------------------------------------------------------
    def cloth(self):
        return self.sim.state_0.particle_q.numpy() / CM

    def keys(self):
        return self.cloth()[self.g.check_points]

    def top_at(self, xy, r=0.03):
        """Height of the highest cloth within r of xy (the table if none)."""
        c = self.cloth()
        near = np.linalg.norm(c[:, :2] - xy, axis=1) < r
        return float(c[near, 2].max()) if near.any() else TT

    def centre(self):
        return self.cloth()[:, :2].mean(0)

    # --- primitives ------------------------------------------------------------------
    def pick_place(self, picks: dict, places: dict, inset=0.012, lift=0.07, short=0.012):
        """Fold: pick the cloth at points {side: xyz} (moved `inset` toward the garment
        centre so the fingers close on cloth, not past the edge) and lay it down at
        {side: xyz}, `short` of the target, with whichever arms are named; the others stay
        put. A fold mirrors the flap, so short == inset puts the picked point on target."""
        c = self.centre()
        grab, drop, odir = {}, {}, {}
        for s, p in picks.items():
            inward = np.r_[c - p[:2], 0.0]
            inward /= np.linalg.norm(inward) + 1e-9
            gp = np.array(p, float) + inset * inward
            gp[2] = max(TT + 0.004, gp[2] - 0.004)
            grab[s] = gp
            # fingers open along the edge, not across it: across, the far finger shoves the
            # cloth on the way down and pushes into the fold on release (towel tests)
            odir[s] = np.array([-inward[1], inward[0], 0.0])
            tgt = np.array(places[s], float)
            back = np.r_[(gp - tgt)[:2], 0.0]
            back /= np.linalg.norm(back) + 1e-9
            drop[s] = tgt + short * back
            # Let go just above the cloth already lying there. Lower, the fingertips sink
            # into the stack of layers, cloth gets trapped around them, and lifting away
            # pulls the fold back open.
            drop[s][2] = self.top_at(tgt[:2]) + 0.012
        hover = {s: (grab[s] + [0, 0, 0.06], odir[s]) for s in picks}
        self.move(1.5, hover, {s: GRIP_OPEN for s in picks})
        self.move(1.0, {s: (grab[s], odir[s]) for s in picks})
        self.move(0.8, {}, {s: GRIP_CLOSED for s in picks})
        self.move(1.0, {s: (grab[s] + [0, 0, lift], odir[s]) for s in picks})
        mid = {s: (0.5 * (grab[s] + drop[s]) + [0, 0, lift + 0.03], odir[s]) for s in picks}
        self.move(1.5, mid)
        self.move(1.5, {s: (drop[s], odir[s]) for s in picks})
        self.release({s: (drop[s], odir[s]) for s in picks})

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

    def release(self, at: dict, lift=0.08, step=0.02):
        """Let go and leave without taking the cloth along. Open, then lift in steps; after
        each step, if cloth is still hanging on a finger, go back down, slide the hand a
        little each way along the finger-opening axis to shake it off, and try again.
        (In Tom's full-resolution long-top run the sleeves stayed draped over the open
        fingers and were carried off.)"""
        self.move(0.8, {}, {s: GRIP_RELEASE for s in at})
        z = 0.0
        tries = 0
        while z < lift - 1e-6:
            z_next = min(lift, z + step)
            self.move(0.4, {s: (p + [0, 0, z_next], o) for s, (p, o) in at.items()})
            hung = [s for s in at if self.caught(s) > CAUGHT_MAX and z_next <= 0.04]
            if hung and tries < 3:
                tries += 1
                self.shake_offs += 1
                for s_ in hung:
                    p, o = at[s_]
                    y = self.d.site(f"{s_}_tcp").xmat.reshape(3, 3)[:, 1]
                    self.move(0.4, {s_: (p + [0, 0, z], o)})
                    for dy in (0.015, -0.015, 0.0):
                        self.move(0.3, {s_: (p + [0, 0, z] + dy * y, o)})
                continue
            z = z_next

    def park(self, sides="rl"):
        self.move(1.2, {s: (PARK[s], None) for s in sides})

    # --- routines --------------------------------------------------------------------
    def fold(self):
        k = self.keys
        if self.kind.startswith("top"):
            # 1. right sleeve in to just past the middle, 2. left sleeve onto it,
            # 3. both hem corners up onto the shoulders
            c = self.centre()
            p = k()
            across = (p[2] - p[3])[:2] / np.linalg.norm((p[2] - p[3])[:2])  # right -> left
            # grab 3 cm in from the sleeve end (the end itself is a small target and
            # slipped out); a fold mirrors the cloth, so that point lands 3 cm short
            self.pick_place({"r": p[3]}, {"r": np.r_[c + 0.02 * across, TT]}, inset=0.03, short=0.03)
            self.park("r")
            p = k()
            self.pick_place({"l": p[2]}, {"l": np.r_[c - 0.02 * across, TT]}, inset=0.03, short=0.03)
            self.park("l")
            p = k()
            self.pick_place({"l": p[4], "r": p[5]}, {"l": p[0], "r": p[1]})
        elif self.kind == "pant_long":
            # waist on the left, cuffs on the right: only the right arm reaches both ends,
            # so it carries one cuff at a time onto the waistband, far one first
            p = k()
            self.pick_place({"r": p[5]}, {"r": p[1]})
            p = k()
            self.pick_place({"r": p[4]}, {"r": p[0]})
        elif self.kind == "pant_short":
            # left side lies toward the robot: lay it onto the right side
            p = k()
            self.pick_place({"l": p[0], "r": p[4]}, {"l": p[1], "r": p[5]})
        self.park()


def run(kind, seed, device, vertices, substeps, out: Path, settle=1.5, bend=BEND_KE):
    t0 = time.perf_counter()
    ep = Episode(kind, seed, device, vertices, substeps, bend)
    ep.wait(settle)
    tris = ep.sim.model.tri_indices.numpy()
    flat_area = fn.footprint_area(ep.cloth(), tris)
    try:
        ep.fold()
        err = ""
    except Exception as e:  # keep the recording and score what happened
        err = f"{type(e).__name__}: {e}"
    ep.wait(1.0)
    ok, details = G.check(kind, ep.keys(), ep.g.thresholds_cm)
    end = ep.cloth()
    # not part of LeHome's rule: how much of the settled garment's table footprint is
    # left (a neat fold of a top covers roughly a third to a half; bunching covers less),
    # and how high it piles up
    area_ratio = fn.footprint_area(end, tris) / flat_area
    pile_cm = fn.layer_height(end) * 100
    # neatness, also not LeHome's: how well the result fills a rectangle (a crumpled
    # bundle or a bow-tie shape can still pass LeHome's key-point distances)
    neat = fn.rect_fill(end, tris)
    wall = time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=True)
    npz = out / f"{kind}_{seed}.npz"
    np.savez_compressed(
        npz, joint_names=np.array(ep.mj_names), qpos=np.array(ep.qpos_frames, np.float32),
        cloth=np.array(ep.cloth_frames, np.float32), tris=ep.sim.model.tri_indices.numpy(), fps=ep.sim.fps,
        garment=kind, towel=np.zeros((2, 2)), table_top=TT, table_x=np.array(fn.TABLE["x"]),
        table_y=np.array(fn.TABLE["y"]), check_points=np.array(ep.g.check_points),
    )
    row = dict(garment=kind, asset=ep.g.name, seed=seed, vertices=len(ep.g.vertices), device=device or "default",
               success=ok, frames=len(ep.qpos_frames), sim_seconds=round(len(ep.qpos_frames) / ep.sim.fps, 1),
               wall_seconds=round(wall, 1), worst_ik_mm=round(ep.worst_ik * 1000, 1),
               footprint_ratio=round(area_ratio, 2), pile_cm=round(pile_cm, 1),
               rect_fill=round(neat, 2), shake_offs=ep.shake_offs, neat=bool(neat >= NEAT_FILL and pile_cm <= NEAT_PILE_CM), error=err,
               details=json.dumps({n: d["cm"] for n, d in details.items()}))
    res = out / "fold_results.csv"
    new = not res.exists()
    with res.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"== {kind} seed {seed}: {'PASS' if ok else 'fail'}  "
          + "  ".join(f"{n} {d['cm']} ({d['rule']}){'' if d['passed'] else ' x'}" for n, d in details.items())
          + f"  footprint {row['footprint_ratio']}, pile {row['pile_cm']} cm, fills {row['rect_fill']} of its rectangle"
          + f" ({'neat' if row['neat'] else 'not neat'})"
          + f"  [{row['sim_seconds']} s sim, {row['wall_seconds']} s wall]" + (f"  error: {err}" if err else ""))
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
    a = ap.parse_args()
    seeds = [a.seed]
    if a.seeds:
        lo, hi = (int(x) for x in a.seeds.split("-"))
        seeds = list(range(lo, hi + 1))
    rows = [run(a.garment, s, a.device, a.vertices, a.substeps, a.out, bend=a.bend) for s in seeds]
    print(f"{sum(r['success'] for r in rows)}/{len(rows)} passed LeHome's rule, "
          f"{sum(r['success'] and r['neat'] for r in rows)}/{len(rows)} passed and neat")


if __name__ == "__main__":
    main()
