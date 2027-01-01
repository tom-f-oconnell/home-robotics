"""The litter chore (sim/litter_box), started from where line-up (robot/mapping/arrive.py) says that the box stands.

    export MUJOCO_GL=egl HOMEBOT_HEAD=oakd HOMEBOT_EYES=1
    python sim/houses/start_chore.py tall_onepost 0 --out /tmp/litter          # robot, layout of the chore's room
    python sim/houses/start_chore.py tall_onepost 0 1 2 3 --only-line-up       # how good the start is, without doing the chore

The chore runs in its own room, not in a mapped house: the houses have no litter to sift. What is handed over is the same: the robot
stands before the box, knows its place to some cm from the map, takes two pictures from about 1 m, and fits the box's shape to them. If it isn't sure
it doesn't start. Where the scoop and the can are still comes from the chore's own guess (a few cm off).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["HOMEBOT_EYES"] = "1"
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (REPO, REPO / "robot", REPO / "robot/mapping", REPO / "sim/litter_box") if str(p) not in sys.path]
from homebot.scenes import SCENES  # noqa: E402
from floor_map import put_right, stereo_offset  # noqa: E402
from shape import Shape  # noqa: E402
from homebot.skills.manipulation import drive  # noqa: E402
from slam import compose, inverse, wrap  # noqa: E402


def hand_over(ctx, seed):
    """Looks, and tells the chore where the box is. Returns (sure, cm off, degrees off)."""
    import mujoco
    from vision.camera import OAKD, Camera

    w = ctx.world
    shape = Shape.of_bodies(w.m, ["litter_pan", "litter_lid"], front=(0, -1), opening=(0.10, 0.135, 0.30))
    p, R = ctx.truth.pose("litter_box")
    true = np.array([p[0], p[1], math.atan2(R[1, 0], R[0, 0])])
    rough = true[:2] + np.clip(np.random.default_rng(900 + seed).normal(0, 0.07, 2), -0.17, 0.17)  # what a map knows
    cam = Camera(w.b.bm, "head_cam", size=(720, 960), pair=OAKD, seed=seed)
    first = None
    for far, aside in ((1.10, 0.0), (1.15, -0.4), (1.15, 0.4)):  # the first place that makes it sure
        if first is None:
            first = math.atan2(*(rough - w.env.robot.base_pose()[:2])[::-1])
        h, t0 = first + aside, time.time()
        fail = drive(ctx, (rough[0] - far * math.cos(h), rough[1] - far * math.sin(h), h), "before the box")
        print(f"  drove {'there' if fail is None else 'not: ' + str(fail.failure)}, {time.time() - t0:.0f} s", flush=True)
        views, off = [], []
        for z in (0.2, -0.15):
            w.turn_to([[*rough, z]])
            fr = cam.see(w.b.bd)
            me = np.array(w.env.robot.base_pose(), float)
            c, q = math.cos(me[2]), math.sin(me[2])
            Z = np.array([[c, q, 0], [-q, c, 0], [0, 0, 1.0]])  # the camera as it sits on the robot
            at = (Z @ (np.asarray(fr.pos) - [*me[:2], 0]), Z @ np.asarray(fr.R))
            c = stereo_offset(fr.depth, fr.f, at)
            off += [c] if c is not None else []
            views.append((fr.depth, fr.f, at, me, fr.rgb))
        squint = float(np.median(off)) if off else 0.0
        fit = shape.fit([(put_right(d, squint), *v) for d, *v in views], rough)
        # scored as seen from the robot: how far its wheels are off in the room is another matter
        me, real = (np.array([float(d.qpos[w.m.joint(j).qposadr[0]]) for j in ("base_x", "base_y", "base_yaw")]) for d in (w.b.bd, w.b.d))
        seen, there = compose(inverse(me), fit.pose), compose(inverse(real), true)
        cm, deg = 100 * math.hypot(*(seen - there)[:2]), abs(math.degrees(wrap(seen[2] - there[2])))
        print(f"from {math.hypot(*there[:2]):.2f} m: {cm:.1f} cm, {deg:.1f} deg off, {'sure' if fit.sure else 'not sure'} (score {fit.score:.2f})", flush=True)
        if fit.sure:
            break
    cam.close()
    w.face_ahead()
    if fit.sure:
        c, s = math.cos(fit.pose[2]), math.sin(fit.pose[2])
        S = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        q, T = w.pose("litter_box")
        lid = T.T @ (w.pose("litter_lid")[0] - q)
        w.place("litter_box", [*fit.pose[:2], q[2]], S)
        w.place("litter_lid", np.array([*fit.pose[:2], q[2]]) + S @ lid, S)
    return fit.sure, cm, deg


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("robot")
    a.add_argument("seeds", type=int, nargs="+")
    a.add_argument("--out", type=Path, default=Path("outputs/litter_from_map"))
    a.add_argument("--only-line-up", action="store_true")
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    scene = SCENES["litter_box"]
    plain = scene.setup

    def setup(seed, run_dir=None, robot=None, **k):
        ctx, env, rec = plain(seed, run_dir, robot=robot, **k)
        if not hand_over(ctx, seed)[0]:
            raise SystemExit("not sure where the box is: the chore doesn't start")
        return ctx, env, rec

    for seed in a.seeds:
        print(a.robot, "layout", seed, end=": ", flush=True)
        if a.only_line_up:
            hand_over(plain(seed, a.out / f"{a.robot}_{seed}_files", robot=a.robot)[0], seed)
            continue
        import film

        object.__setattr__(scene, "setup", setup)
        film.run(a.robot, seed, a.out)


if __name__ == "__main__":
    main()
