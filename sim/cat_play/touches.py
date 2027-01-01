"""How the robot touched the cat in a run saved with watch_kinds.py --trace.

    python sim/cat_play/touches.py FILE.pkl                       # every touch over 10 N
    python sim/cat_play/touches.py FILE.pkl --clip out.mp4 --at 69.9   # slowed-down clip of one

For each touch it prints how hard (the mean over 0.1 s, and the hardest single
step), for how long, which parts met, how fast each was going, and the
force from walls and furniture, which is above zero only if the cat was held against something.
"""
import argparse
import collections
import pickle

import mujoco
import numpy as np

LBF = 0.2248


def longest(force, limit, step):
    best = run = 0
    for f in force:
        run = run + 1 if f > limit else 0
        best = max(best, run)
    return best * step


def report(data, least):
    rows = data["rows"]
    step = np.median(np.diff(rows[:, 0]))
    for r in np.split(rows, np.flatnonzero(np.diff(rows[:, 0]) > 0.3) + 1):
        if r[:, 2].max() < least:
            continue
        parts = collections.Counter()
        for t, robot, cat, force in (x[:4] for x in data["touched"]):
            if r[0, 0] <= t <= r[-1, 0]:
                parts[robot, cat] = max(parts[robot, cat], force)
        first, top = r[0], r[r[:, 2].argmax()]
        speed = lambda w, a: np.linalg.norm(w[a:a + 2])
        print(f"{r[0, 0]:.2f} to {r[-1, 0]:.2f} s: {top[2]:.0f} N ({top[2] * LBF:.1f} lbf) over 0.1 s, hardest step "
              f"{r[:, 1].max():.0f} N ({r[:, 1].max() * LBF:.0f} lbf); above 20 N for {longest(r[:, 2], 20, step):.2f} s")
        for name, w in (("first touch", first), ("hardest", top)):
            print(f"  {name}: base {speed(w, 9):.2f} m/s, cat {speed(w, 13):.2f} m/s along the floor and {w[15]:+.2f} up, "
                  f"cat {w[21]:.2f} m off the floor")
        print(f"  walls and furniture on the cat: {np.linalg.norm(r[:, 6:9], axis=1).max():.0f} N")
        for (robot, cat), force in parts.most_common(5):
            print(f"  {robot} on {cat}: {force:.0f} N")


def clip(path, data, out, at, before, after, slow, view, fps=25):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    m = mujoco.MjModel.from_binary_path(path.replace(".pkl", ".mjb"))
    d = mujoco.MjData(m)
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
    times, q, rows = np.array(data["t"]), np.array(data["q"]), data["rows"]
    cam = mujoco.MjvCamera()
    i = np.argmin(abs(times - at))
    d.qpos[:] = q[i]
    mujoco.mj_forward(m, d)
    cat, base = d.body("cat").xpos, d.body("base_link").xpos
    cam.lookat[:] = [*((cat + base) / 2)[:2], view[3]]
    cam.distance, cam.azimuth, cam.elevation = view[:3]
    font = ImageFont.load_default(28)
    with mujoco.Renderer(m, 720, 1280) as ren, imageio.get_writer(out, fps=fps, quality=8, macro_block_size=8) as w:
        t, worst = at - before, 0
        while t < at + after:
            near = abs(t - at) < 0.5
            k = np.clip(np.searchsorted(times, t), 1, len(times) - 1)
            a = np.clip((t - times[k - 1]) / (times[k] - times[k - 1]), 0, 1)
            d.qpos[:] = (1 - a) * q[k - 1] + a * q[k]
            mujoco.mj_forward(m, d)
            ren.update_scene(d, cam)
            r = rows[(rows[:, 0] <= t) & (rows[:, 0] > t - 0.02)]
            now = r[-1, 2] if len(r) else 0
            worst = max(worst, now)
            im = Image.fromarray(ren.render())
            dr = ImageDraw.Draw(im)
            dr.rectangle((0, 0, 1280, 44), fill=(0, 0, 0))
            dr.text((12, 5), f"{t - at:+.2f} s   {'slowed ' + format(slow, 'g') + 'x' if near else 'real speed'}    robot on cat "
                    f"{now:.0f} N ({now * LBF:.1f} lbf), most so far {worst:.0f} N ({worst * LBF:.1f} lbf)", font=font, fill="white")
            w.append_data(np.asarray(im))
            t += 1 / fps / (slow if near else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--least", type=float, default=10, help="leave out touches softer than this, N")
    ap.add_argument("--clip", help="mp4 to write")
    ap.add_argument("--at", type=float, help="moment to slow down, s")
    ap.add_argument("--before", type=float, default=2)
    ap.add_argument("--after", type=float, default=1.5)
    ap.add_argument("--slow", type=float, default=8)
    ap.add_argument("--view", type=float, nargs=4, default=(3.2, 60, -18, 0.6), help="distance, azimuth, elevation, height looked at")
    a = ap.parse_args()
    data = pickle.load(open(a.trace, "rb"))
    report(data, a.least)
    if a.clip:
        clip(a.trace, data, a.clip, a.at, a.before, a.after, a.slow, a.view)
