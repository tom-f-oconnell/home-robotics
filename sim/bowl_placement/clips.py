"""Clips of bowl grips for README_grips.md: run robot_bowls.py and keep the whole movement, then draw any part of it.

    python sim/bowl_placement/clips.py record OUT.npz --hand stock --place edge --bowl simple --seed 1 --load
    python sim/bowl_placement/clips.py draw OUT.npz --list                       # what happened when
    python sim/bowl_placement/clips.py draw OUT.npz CLIP.webp --item bowl_1 --cut 40-52 70-84 --speed 4

HOMEBOT_GRIP_MU sets the friction of the fingers, as in robot_bowls.py; give the same one to draw.
"""

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
EVERY = 0.1  # s between kept poses


def record(a):
    import robot_bowls as rb

    t, q = [], []

    def keep(m, d):
        if not t or d.time - t[-1] >= EVERY:
            t.append(d.time)
            q.append(d.qpos.astype(np.float32))

    rows = rb.unload(a.robot, a.bowl, a.place, a.seed, a.hand, load=a.load, on_step=keep)
    np.savez_compressed(a.file, t=np.array(t), q=np.array(q), rows=json.dumps(rows, default=str), args=json.dumps(vars(a)))


def load(path):
    import robot_bowls as rb

    z = np.load(path, allow_pickle=False)
    a = json.loads(str(z["args"]))
    rb.P.STAND_AT = rb.STANDS if a["place"] == "stand" else ()
    env, _ = rb.build(a["robot"], a["bowl"], a["seed"], rb.starts(a["bowl"], a["place"], a["seed"]), a["hand"], False)
    return env.model, mujoco.MjData(env.model), z["t"], z["q"], json.loads(str(z["rows"])), a


def save(frames, path, fps):
    pics = [Image.fromarray(f) for f in frames]
    pics[0].save(path, save_all=True, append_images=pics[1:], duration=round(1000 / fps), loop=0, quality=72, method=4)
    print(path, len(pics), "frames", round(Path(path).stat().st_size / 1e6, 2), "MB")


def cuts(parts, step, azimuth):
    """(time, camera azimuth) of every frame, from parts such as 40-52 or, seen from elsewhere, 40-52@150."""
    for c in parts:
        span, _, az = c.partition("@")
        lo, hi = map(float, span.split("-"))
        for s in np.arange(lo, hi, step):
            yield s, float(az or azimuth)


def draw(a):
    m, d, t, q, rows, args = load(a.file)
    b = m.body(a.item).id
    if a.list:
        for r in rows:
            print(json.dumps({k: r.get(k) for k in ("item", "ok", "stage", "load", "load_tilt", "wash_tilt", "load_notes", "notes")}))
        g_ = [m.joint(f"joint_{s}7r").qposadr[0] for s in "rl"]
        last = None
        for i in range(len(t)):  # a line whenever a hand opens or closes, or a bowl tips, rises or falls
            d.qpos[:] = q[i]
            mujoco.mj_kinematics(m, d)
            bowls = [m.body(f"bowl_{k}").id for k in (0, 1)]
            tilt = [np.degrees(np.arccos(np.clip(d.xmat[j][8], -1, 1))) for j in bowls]
            now = np.r_[np.abs(q[i][g_]) * 50, np.array(tilt) / 40, d.xpos[bowls, 2] * 4]
            if last is None or abs(now - last).max() > 1:
                print(f"{t[i]:.1f} s: hands open {np.round(200 * np.abs(q[i][g_]), 1)} cm, tilts {np.round(tilt)}, heights {d.xpos[bowls, 2].round(2)}")
                last = now
        return
    w, h = a.size
    m.vis.global_.offwidth, m.vis.global_.offheight = 2 * w, 2 * h
    r, cam, at, frames = mujoco.Renderer(m, 2 * h, 2 * w), mujoco.MjvCamera(), None, []
    cam.distance, cam.azimuth, cam.elevation = a.distance, a.azimuth, a.elevation
    fps = 12.5
    for s, az in cuts(a.cut, a.speed / fps, a.azimuth):
        if az != cam.azimuth:
            cam.azimuth, at = az, None
        d.qpos[:] = q[min(np.searchsorted(t, s), len(t) - 1)]
        mujoco.mj_forward(m, d)
        want = d.xpos[b] if not a.at else np.array(a.at)
        at = want.copy() if at is None else at + 0.15 * (want - at)
        cam.lookat[:] = at
        r.update_scene(d, cam)
        frames.append(np.asarray(Image.fromarray(r.render()).resize((w, h), Image.LANCZOS)))
    if a.out.endswith(".png"):
        pick = [frames[i] for i in np.linspace(0, len(frames) - 1, 8).astype(int)]
        Image.fromarray(np.vstack([np.hstack(pick[:4]), np.hstack(pick[4:])])).save(a.out)
    else:
        save(frames + [frames[-1]] * 10, a.out, fps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    p = sub.add_parser("record")
    p.add_argument("file")
    p.add_argument("--robot", default="tall_onepost")
    p.add_argument("--hand", default="stock")
    p.add_argument("--place", default="edge")
    p.add_argument("--bowl", default="simple")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--load", action="store_true")
    p = sub.add_parser("draw")
    p.add_argument("file")
    p.add_argument("out", nargs="?")
    p.add_argument("--list", action="store_true")
    p.add_argument("--item", default="bowl_1")
    p.add_argument("--cut", nargs="+", default=["0-30"], metavar="FROM-TO[@AZIMUTH]", help="parts of the run to show, in seconds")
    p.add_argument("--speed", type=float, default=4)
    p.add_argument("--azimuth", type=float, default=60)
    p.add_argument("--elevation", type=float, default=-18)
    p.add_argument("--distance", type=float, default=0.9)
    p.add_argument("--at", type=float, nargs=3)
    p.add_argument("--size", type=int, nargs=2, default=(480, 360))
    a = ap.parse_args()
    record(a) if a.do == "record" else draw(a)


if __name__ == "__main__":
    main()
