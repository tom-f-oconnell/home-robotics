#!/usr/bin/env python3
"""Short clips of failed runs, drawn afterwards from the motion that robot/aharobot/failures.py saved.

    python tools/failure_clips.py outputs/mugs/seed_7                 # the run's first failure, as outputs/mugs/seed_7/failure.mp4
    python tools/failure_clips.py outputs/mugs/seed_7 --nth 1         # its second one
    python tools/failure_clips.py outputs/mugs/seed_7 --at 30 --before 10 --after 5 --out x.mp4      # any other moment

The camera aims at the parts involved, from the side from which most of them shows at that moment. The reason and the time are written on the picture. When the
program knew the moment, the clip shows the 4 s before and 1 s after it, at half speed near it. When a whole step failed, it shows that step, faster if it was long, and
marks where it was given up. When only a check at the end failed, it shows the last 30 s at six times the speed. tools/batch.py calls this for one or two runs of each group.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robot/aharobot"))
import failures  # noqa: E402

W, H, FPS = 640, 480, 25


def plain(name):
    """A link's name as a person would say it."""
    side = {"link_l": "left ", "link_r": "right "}.get(name[:6])
    part = {"1": "lift carriage and post", "2": "shoulder", "3": "upper arm", "4": "forearm", "5": "wrist", "6": "gripper base", "7l": "finger", "7r": "finger"}.get(name[6:])
    return side + part if side and part else {"base_link": "base and column"}.get(name, name)


def bodies_of(m, parts):
    import mujoco

    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p) for p in parts]
    return [i for i in ids if i > 0]


def view(m, d, ids, pose, moments):
    """A camera on the parts: of 24 places round them, the one from which most of them shows, over a few moments of the clip. Returns it, and aim(), which
    gives where the parts are in the pose at hand."""
    import mujoco

    cam = mujoco.MjvCamera()
    at = ids or [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("link_r6", "link_l6")]

    def aim():
        return np.mean([d.xipos[i] for i in at], axis=0)

    pose(moments[-1])
    size = max(np.linalg.norm(d.xipos[i] - aim()) + (min(m.geom_rbound[m.geom_bodyid == i].max(initial=0.0), 0.3) if i < m.nbody else 0) for i in at)
    cam.distance = 0.7 + 2.0 * size if ids else 2.5
    scores = {}
    smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0  # some graphics drivers blend the numbers of parts that meet at an edge
    r = mujoco.Renderer(m, 120, 160)
    m.vis.quality.offsamples = smooth
    with r:
        r.enable_segmentation_rendering()
        for k, s in enumerate(moments):
            pose(s)
            cam.lookat[:] = aim()
            for el in (-20.0, -50.0, -75.0):
                for az in range(0, 360, 45):
                    cam.azimuth, cam.elevation = az, el
                    r.update_scene(d, cam)
                    seg = r.render()
                    geom = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
                    body = np.where(geom >= 0, m.geom_bodyid[geom], -1)
                    seen = [int((body == i).sum()) for i in at]
                    # all of the parts, not just one, and the last moment counts as much as the others together
                    scores[az, el] = scores.get((az, el), 0.0) + (min(seen) + 0.1 * sum(seen)) * (1.0 if k == len(moments) - 1 else 1.0 / max(len(moments) - 1, 1))
    cam.azimuth, cam.elevation = max(scores, key=scores.get)
    return cam, aim


def clip(run: Path, row: dict, out: Path, at=None, before=None, after=None):
    """Draw one failure of a run. Returns the file, or None where no motion was saved."""
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    if not row.get("motion") or not (run / f"motion_{row['motion']}.npz").exists():
        return None
    m, t, qpos, mocap = failures.load(run, row["motion"])
    d = mujoco.MjData(m)
    exact = at is not None or row.get("exact_time")
    when = at if at is not None else row["at_s"]
    step = not exact and row.get("from_s") is not None  # a whole step failed, and was given up at its end
    a, b = when - (before or (4.0 if exact else min(max(when - row["from_s"] + 1.0, 4.0), 60.0) if step else 30.0)), when + (1.0 if after is None else after)
    a, b = max(a, t[0]), min(b, t[-1])
    fast = 1.0 if exact else max(1.0, round((b - a) / 10.0)) if step else 6.0

    def pose(s):
        k = int(np.clip(np.searchsorted(t, s) - 1, 0, max(len(t) - 2, 0)))
        f = np.clip((s - t[k]) / max(t[min(k + 1, len(t) - 1)] - t[k], 1e-9), 0, 1)
        j = min(k + 1, len(t) - 1)
        d.qpos[:] = (1 - f) * qpos[k] + f * qpos[j]
        mujoco.mj_normalizeQuat(m, d.qpos)
        n = 3 * m.nmocap
        d.mocap_pos[:], d.mocap_quat[:] = mocap[j][:n].reshape(-1, 3), mocap[j][n:].reshape(-1, 4)
        mujoco.mj_forward(m, d)

    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    now = min(max(when, t[0]), t[-1])
    ids = bodies_of(m, row.get("bodies") or row.get("parts", []))
    cam, aim = view(m, d, ids, pose, [now] if exact else [a + (now - a) * k / 3 for k in range(4)])
    font, small = ImageFont.load_default(20), ImageFont.load_default(15)
    what = " + ".join(map(plain, row.get("parts", [])))
    times, s = [], a
    while s <= b:
        times.append(s)
        s += (0.5 if exact and abs(s - when) < 0.5 else fast) / FPS
    out.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(m, H, W) as r, imageio.get_writer(out, fps=FPS, codec="libx264", quality=6, macro_block_size=8) as video:
        for s in times + [b] * (FPS // 2):
            pose(s)
            cam.lookat[:] += (aim() - cam.lookat) * (1.0 if s == a else 0.1)  # follows the parts, smoothly
            r.update_scene(d, cam)
            img = Image.fromarray(r.render())
            g = ImageDraw.Draw(img, "RGBA")
            g.rectangle((0, 0, W, 54), fill=(0, 0, 0, 150))
            g.text((8, 4), ("Failed: " + ", ".join(x for x in (row["check"], what) if x))[:62], fill="white", font=font)
            left = s - when
            hit = abs(left) < 0.25 if exact else step and left >= 0
            speed = f"   {fast:g}x speed" if fast > 1 else ""
            g.text((8, 31), f"{row.get('step') or ''}   {s:.1f} s" + (f" ({left:+.1f} s)" if exact else f"{speed}   step given up at {when:.1f} s" if step else f"{speed}   the check failed at the end"),
                   fill=(255, 120, 110) if hit else "white", font=small)
            video.append_data(np.asarray(img))
    return out


def rows_of(run: Path):
    f = run / "failures.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--nth", type=int, default=0)
    ap.add_argument("--at", type=float, help="simulated seconds")
    ap.add_argument("--before", type=float)
    ap.add_argument("--after", type=float)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rows = rows_of(a.run)
    if len(rows) <= a.nth:
        sys.exit(f"{a.run} noted {len(rows)} failures")
    got = clip(a.run, rows[a.nth], a.out or a.run / ("failure.mp4" if not a.nth else f"failure_{a.nth}.mp4"), a.at, a.before, a.after)
    print(got or "no motion was saved for that failure")


if __name__ == "__main__":
    main()
