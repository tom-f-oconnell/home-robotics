"""Film the chore on one side of the sink, sped up, as an animated WebP. What has been wiped is tinted: blue by the soapy rag, green by
the one with plain water.

    python sim/counter_wiping/film.py --side right --seed 0 --out docs/clips/wipe_counters.webp
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HOMEBOT_ROBOT", "tall_onepost_tray")
os.environ.setdefault("MUJOCO_GL", "egl")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from homebot import skills  # noqa: E402
from homebot.scenes import SCENES  # noqa: E402
from household import sink  # noqa: E402

TINT = {"soap": (0.25, 0.55, 0.95, 0.75), "water": (0.2, 0.8, 0.5, 0.75)}


class Film:
    def __init__(self, env, every, size=(480, 360), block=6):
        m = env.model
        self.env, self.every, self.next, self.n, self.frames = env, every, 0.0, block, []
        self.r = mujoco.Renderer(m, size[1], size[0], max_geom=20000)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:], self.cam.distance, self.cam.azimuth, self.cam.elevation = (0.0, 0.0, 0.85), 3.1, 62, -32
        env.hooks.append(self)

    def __call__(self, m, d):
        if d.time < self.next:
            return
        self.next = d.time + self.every
        self.r.update_scene(d, self.cam)
        T, n, s = self.env.props["tally"], self.n, self.r.scene
        for i in range(0, len(T.x) - n + 1, n):
            for j in range(0, len(T.y) - n + 1, n):
                kind = next((k for k in ("water", "soap") if T.wiped[k][i:i + n, j:j + n].mean() > 0.5), None)
                if kind:
                    half = [n * 0.0025] * 2 + [0.0004]
                    mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_BOX, half, [T.x[i:i + n].mean(), T.y[j:j + n].mean(), sink.TOP + 0.0008], np.eye(3).ravel(), TINT[kind])
                    s.ngeom += 1
        self.frames.append(self.r.render().copy())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", default="right", choices=("left", "right"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=60.0)
    ap.add_argument("--out", default="wipe_counters.webp")
    ap.add_argument("--still", action="store_true", help="only the first picture")
    a = ap.parse_args()
    skills.load_candidates()
    from homebot.skills.candidates.rags import wipe_counters

    ctx, env, _ = SCENES["counter_wiping"].setup(a.seed, None)
    film = Film(env, a.speed / 12)
    if a.still:
        env.robot.wait(0.1)
    else:
        t = time.time()
        res = wipe_counters(ctx, [f"counter_{a.side}"], spare=f"counter_{'left' if a.side == 'right' else 'right'}")
        print("ok" if res.ok else res.failure, f"{env.data.time:.0f} s of robot time, {time.time() - t:.0f} s to run", res.outputs)
    ims = [Image.fromarray(f) for f in film.frames]
    ims[0].save(a.out, save_all=True, append_images=ims[1:], duration=round(1000 / 12), loop=0, quality=45, method=6)
    print(len(ims), "frames", Path(a.out).stat().st_size // 1000, "kB")


if __name__ == "__main__":
    main()
