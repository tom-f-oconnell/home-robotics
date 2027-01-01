"""Wash one or both hands, check how clean they got, and film it.

    python sim/hand_washing/wash.py 0 1 2                       # layouts; both hands, exact positions
    HOMEBOT_EYES=1 python sim/hand_washing/wash.py 1 --film out_dir
    python sim/hand_washing/wash.py 0 --hands right --sanitize"""

from __future__ import annotations

import argparse
import json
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
    ap.add_argument("--hands", nargs="+", default=["right", "left"])
    ap.add_argument("--sanitize", action="store_true")
    ap.add_argument("--strokes", type=int)
    ap.add_argument("--sink", action="store_true", help="at the kitchen sink instead of the counter station")
    ap.add_argument("--tap", default="lever", choices=("lever", "sensor", "none"), help="none: the two-tub insert, no tap")
    ap.add_argument("--film")
    a = ap.parse_args()
    os.environ["HOMEBOT_ROBOT"] = a.robot
    import numpy as np

    from homebot import skills
    from homebot.core import run_skill
    from homebot.scenes import SCENES

    skills.load_candidates()
    kw0 = {} if a.strokes is None else dict(strokes=a.strokes)
    for seed in a.seeds:
        t = time.time()
        ctx, env, _ = SCENES["sink_washing" if a.sink else "hand_washing"].setup(seed, None, **(dict(insert=True) if a.sink and a.tap == "none" else {}))
        name = f"{'sink' if a.sink else 'wash'}_{a.robot}_{seed}"
        if a.film:
            import imageio.v2 as imageio
            import mujoco

            out = Path(a.film)
            out.mkdir(parents=True, exist_ok=True)
            ren, due = mujoco.Renderer(env.model, 480, 640), [0.0]
            vid = imageio.get_writer(out / f"{name}.mp4", fps=25, quality=7, macro_block_size=8)

            def shoot(m, d):
                if d.time >= due[0]:
                    due[0] += 0.16
                    pair = []
                    for c in ("overview", "close"):
                        ren.update_scene(d, c)
                        pair.append(ren.render().copy())
                    vid.append_data(np.hstack(pair))

            env.hooks.append(shoot)
        if a.sink:
            env.props["wash"].sensor = a.tap == "sensor"
        t0, secs = env.data.time, {}
        for h in a.hands if not a.sink else ():
            s0 = env.data.time
            r = run_skill(ctx, "wash_hand", dict(hand=h, sanitize=a.sanitize, **kw0))
            secs[h] = round(env.data.time - s0, 1)
            print(seed, h, "ok" if r.ok else r.failure, r.outputs.get("traceback", ""), [(c.name, c.value) for c in r.checks], secs[h], "s with the drive,", r.outputs.get("seconds"), "s at the station", flush=True)
        if a.sink and a.tap == "none":
            for skill, kw in (("wash_hand", dict(station="sink_insert", **kw0)), ("wipe_on_towel", {})):
                for h in a.hands:
                    s0 = env.data.time
                    r = run_skill(ctx, skill, dict(hand=h, **kw))
                    print(seed, skill, h, "ok" if r.ok else r.failure, r.outputs.get("traceback", ""), [(c.name, c.value) for c in r.checks], round(env.data.time - s0, 1), "s", flush=True)
        elif a.sink:
            r = run_skill(ctx, "wash_at_sink", dict(hands="both" if len(a.hands) == 2 else a.hands[0], tap_kind=a.tap, **kw0))
            print(seed, "ok" if r.ok else r.failure, r.outputs.get("traceback", ""), [(c.name, c.value) for c in r.checks], r.outputs.get("seconds"), "s", r.outputs.get("steps_s"), flush=True)
        names = [f"{h}_washed" for h in a.hands] + ["motor_stays_dry", "no_self_contact", "no_stray_contact"] + ["tap_shut"] * a.sink
        final = SCENES["sink_washing" if a.sink else "hand_washing"].final_checks_run(ctx, names)
        for c in final:
            print("  ", c.name, c.passed, json.dumps(c.value, default=str)[:300])
        print(seed, "PASS" if all(c.passed for c in final) else "FAIL", f"{env.data.time - t0:.0f} s of robot time, {time.time() - t:.0f} s to run", flush=True)
        for x in getattr(ctx.world, "log", []):
            print("   look", x.get("item"), x.get("found"), x.get("before_mm"), "->", x.get("after_mm"))
        if a.film:
            vid.close()


if __name__ == "__main__":
    main()
