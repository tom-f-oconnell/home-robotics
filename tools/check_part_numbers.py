"""Does this computer's graphics driver blend part numbers at edges when edge smoothing is on? Takes some seconds.

    MUJOCO_GL=egl python tools/check_part_numbers.py

Pictures of part numbers (segmentation) need smoothing off: vis.quality.offsamples = 0 while the Renderer is made.
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / p) for p in ("robot/aharobot", "robot", "sim/dish_unloading/dish_unloading", "sim/dishwasher_cycle")]
import run_cycle  # noqa: E402
from mujoco import mjtRndFlag as Flag  # noqa: E402


def numbers(m, d, samples, size=(540, 960)):
    """(numbers in the picture, those the scene has, samples the driver gave)."""
    m.vis.quality.offsamples = samples
    with mujoco.Renderer(m, *size) as r:
        r.update_scene(d, "head_cam")
        s = r.scene
        have = [0, *(g.segid + 1 for g in s.geoms[: s.ngeom] if g.segid != -1)]
        s.flags[Flag.mjRND_SEGMENT] = s.flags[Flag.mjRND_IDCOLOR] = True
        rgb = np.empty((*size, 3), np.uint8)
        mujoco.mjr_render(r._rect, s, r._mjr_context)
        mujoco.mjr_readPixels(rgb, None, r._rect, r._mjr_context)
        return rgb.astype(int) @ [1, 256, 65536], have, r._mjr_context.offSamples


if __name__ == "__main__":
    run_cycle.scene.use_dishwasher("real")
    m, d, _ = run_cycle.build("tall_onepost", 2)
    mujoco.mj_forward(m, d)
    sharp, have, _ = numbers(m, d, 0)
    for n in (4, 0):
        x, _, got = numbers(m, d, n)
        made_up = ~np.isin(x, have)
        print(f"smoothing {n} (driver gives {got}): {(x != sharp).sum()} of {x.size} pixels differ from no smoothing, "
              f"{made_up.sum()} have a number that no part has, {(x > max(have)).sum()} of them too high (these crash)")
