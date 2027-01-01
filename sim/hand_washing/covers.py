"""Put finger covers on, drive off with them, squeeze and tug something, come back and take them off.

    python sim/hand_washing/covers.py 0 1 2 [--film out_dir] [--off 3]     # --off: the rack is really 3 mm from where the robot thinks (exact positions)
    HOMEBOT_EYES=1 python sim/hand_washing/covers.py 1"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seeds", nargs="+", type=int)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--hand", default="right")
    ap.add_argument("--off", type=float, default=0.0, help="mm")
    ap.add_argument("--film")
    a = ap.parse_args()
    os.environ["HOMEBOT_ROBOT"] = a.robot
    import numpy as np

    from homebot import skills
    from homebot.core import run_skill
    from homebot.skills.manipulation import carried_bodies
    from homebot.scenes import SCENES

    skills.load_candidates()
    for seed in a.seeds:
        t = time.time()
        ctx, env, _ = SCENES["hand_washing"].setup(seed, None)
        if a.off:
            pose, ang = ctx.world.pose, np.random.default_rng(seed).uniform(0, 2 * np.pi)
            shift = 1e-3 * a.off * np.array([np.cos(ang), np.sin(ang), 0])

            class Off(type(ctx.world)):
                def pose(self, item):
                    p, R = super().pose(item)
                    return (p + shift, R) if item == "cover_rack" else (p, R)

            ctx.world.__class__ = Off
            ctx.truth = type(ctx.world).__mro__[1](env, ctx.tools)
            del pose
        if a.film:
            import imageio.v2 as imageio
            import mujoco

            out = Path(a.film)
            out.mkdir(parents=True, exist_ok=True)
            ren, due = mujoco.Renderer(env.model, 480, 640), [0.0]
            vid = imageio.get_writer(out / f"covers_{a.robot}_{seed}.mp4", fps=25, quality=7, macro_block_size=8)

            def shoot(m, d):
                if d.time >= due[0]:
                    due[0] += 0.16
                    pair = []
                    for c in ("overview", "rack_cam"):
                        ren.update_scene(d, c)
                        pair.append(ren.render().copy())
                    vid.append_data(np.hstack(pair))

            env.hooks.append(shoot)
        r, log = env.robot, []
        for step in ("put_on_covers", "drive", "take_off_covers") * 2:
            s0 = env.data.time
            if step == "drive":
                x, y, yaw = r.base_pose()
                r.set_gripper(a.hand, 0.0)  # shut: the covers must not keep the fingers apart
                r.wait(0.3)
                gap = 1e3 * r.gripper_opening(a.hand)
                r.set_gripper(a.hand, 0.03)
                ok = r.drive_to(x - 0.6 * np.cos(yaw), y - 0.6 * np.sin(yaw), yaw, carried=carried_bodies(ctx))
                from homebot.skills.candidates.clean_hands import _seated

                log.append((step, ok, f"fingers shut to {gap:.1f} mm", _seated(ctx, "cover_rack", a.hand)))
            else:
                res = run_skill(ctx, step, dict(hand=a.hand))
                log.append((step, res.ok, res.failure, [(c.name, c.value) for c in res.checks], res.outputs.get("seconds"), res.outputs.get("traceback", "")))
                if not res.ok:
                    break
            print(seed, *log[-1], f"{env.data.time - s0:.0f} s", flush=True)
        else:
            s0 = None
        final = SCENES["hand_washing"].final_checks_run(ctx, ["no_self_contact", "no_stray_contact"])
        stray = [c for c in final if not c.passed]
        print(seed, "PASS" if s0 is None and not stray else "FAIL", log[-1] if s0 is not None else "", [str(c.value)[:600] for c in stray], f"{env.data.time:.0f} s of robot time, {time.time() - t:.0f} s to run", flush=True)
        for x in getattr(ctx.world, "log", []):
            print("   look", x.get("item"), x.get("found"), x.get("before_mm"), "->", x.get("after_mm"))
        if a.film:
            vid.close()


if __name__ == "__main__":
    main()
