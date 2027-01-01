"""Clips of worst.py: the calculated motion and force, played back on the robot and the stand-in cat.

    MUJOCO_GL=egl python sim/safety/worst_film.py OUT_DIR      # base.mp4, arm.mp4, and the same as gif
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "sim" / "household")]
import worst  # noqa: E402
import variants  # noqa: E402
from cat import Cat  # noqa: E402

W, H, FPS, K = 480, 400, 20, 2000
RADIUS = 0.075  # m, the cat's body
SHOWN = {
    "base": ("The base backs into a cat at a wall, 0.2 m/s", 0.2, [
        ("No protection", "no protection at all, as the robot comes"), ("Skirt and switches work", "everything works"),
        ("Motor board ignores the stop", "motor board ignores the stop")]),
    "arm": ("The arm comes down on a cat, 0.25 m/s", 0.25, [
        ("No protection", "no protection at all, as the robot comes"), ("Strip and switches work", "everything works"),
        ("ESP32 dies at that moment", "ESP32 dies as it touches")]),
}


def scene(what, cover):
    wall = '<geom type="box" size="0.02 0.45 0.25" pos="0 0 0.25" rgba="0.75 0.75 0.72 1"/>' if what == "base" else (
        '<geom type="box" size="0.30 0.16 0.0275" pos="0.05 -0.32 0.0275" rgba="0.45 0.55 0.7 1"/><body name="strip" gravcomp="1"><joint name="strip" type="slide" axis="0 0 1"/>'
        '<geom name="strip" type="box" size="0.10 0.03 0.012" pos="0.05 -0.30 0" mass="0.1" contype="0" conaffinity="0" rgba="0.15 0.15 0.15 1"/></body>')
    cat = Cat.mjcf(xy=(0, 0), yaw=0)
    xml = f"""<mujoco><visual><global offwidth="{W}" offheight="{H}"/><headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5"/></visual>
    <asset><texture name="f" type="2d" builtin="checker" rgb1="0.86 0.84 0.8" rgb2="0.8 0.78 0.74" width="200" height="200"/><material name="f" texture="f" texrepeat="8 8"/>
    <texture type="skybox" builtin="flat" rgb1="0.95 0.95 0.95" width="64" height="64"/></asset>
    <worldbody><light pos="1 -2 3" dir="-0.3 0.6 -1"/><geom type="plane" size="4 4 0.1" material="f"/>{wall}{cat}</worldbody></mujoco>"""
    m = variants.attach(xml, worst.pinch.ROBOT, cover=cover).compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, worst.pinch.ROBOT, lift=0.5 if what == "arm" else 0.9)
    return m, d


def label(img, title, name, t, f, peak):
    from PIL import Image, ImageDraw, ImageFont

    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    big, small = ImageFont.load_default(20), ImageFont.load_default(15)
    dr.rectangle((0, 0, W, 34), fill=(255, 255, 255))
    dr.text((10, 5), name, font=big, fill=(20, 20, 20))
    dr.rectangle((0, H - 62, W, H), fill=(255, 255, 255))
    col = (190, 30, 30) if f > 40 else (200, 120, 0) if f > 20 else (30, 120, 50)
    dr.text((10, H - 58), f"{f:.0f} N ({f * 0.2248:.0f} lbf) on the cat", font=big, fill=col)
    dr.text((W - 175, H - 54), f"most {peak:.0f} N,  {t:.1f} s", font=small, fill=(60, 60, 60))
    dr.rectangle((10, H - 24, 10 + (W - 20) * min(f / 330, 1), H - 12), fill=col)
    x = 10 + (W - 20) * 40 / 330
    dr.line((x, H - 28, x, H - 8), fill=(60, 60, 60), width=2)
    dr.text((W - 110, H - 27), "line: 40 N limit", font=small, fill=(60, 60, 60))
    return np.array(im)


def panel(what, v, name, fault, seconds):
    bare = fault == "no protection at all, as the robot comes"
    tr = worst.base(worst.BASE_FAULTS[fault], v, K) if what == "base" else worst.arm(worst.ARM_FAULTS[fault], v, K)
    m, d = scene(what, "axle" if what == "base" and not bare else False)
    adr = lambda j: m.joint(j).qposadr[0]  # noqa: E731
    torso = m.geom("cat_torso").id
    ren, cam = mujoco.Renderer(m, H, W), mujoco.MjvCamera()
    ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    if what == "base":
        back = variants.COVER_OUTLINE_AXLE[-1][0] if not bare else variants.CHASSIS[0][0]
        d.qpos[adr("cat_yaw")] = np.pi / 2  # sideways to the robot
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0.33, 0.0, 0.27), 1.75, 80, -10
    else:
        mujoco.mj_kinematics(m, d)
        d.qpos[adr("cat_x")], d.qpos[adr("cat_y")] = 0.05, -0.30
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0.05, -0.25, 0.30), 1.5, 125, -8
        free = worst.arm("bare", v, K)
        touch = free[np.argmax(free[:, 2] > 1.0), 1]  # the lift's height when the bare arm touches the back, 30 cm up
    out, peak = [], 0.0
    for i in range(int(seconds * FPS)):
        n = min(int(i / FPS * 1000), len(tr) - 1)
        t, x, f = tr[n]
        peak = max(peak, tr[:n + 1, 2].max())
        squeeze = min(f / K, 0.11)
        if what == "base":
            d.qpos[adr("base_x")] = 0.02 + 2 * RADIUS - x - back
            m.geom_size[torso, 0] = RADIUS - squeeze / 2
            d.qpos[adr("cat_x")] = 0.02 + RADIUS - squeeze / 2
        else:
            d.qpos[adr("joint_r1")] = x
            m.geom_size[torso, 0] = RADIUS - squeeze / 2
            d.qpos[adr("cat_z")] = 0.055 - squeeze / 2
            under = 0.30 + x - touch
            d.qpos[adr("strip")] = (under + max(under - 0.027, 0.30 - squeeze)) / 2 if not bare else -1.0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        ren.update_scene(d, cam)
        out.append(label(ren.render(), "", name, t, f, peak))
    ren.close()
    return out


def film(out_dir, seconds=5.0, only=None):
    import imageio

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for what, (title, v, rows) in SHOWN.items():
        if only and what != only:
            continue
        ps = [panel(what, v, name, fault, seconds) for name, fault in rows]
        frames = [np.hstack(x) for x in zip(*ps)]
        imageio.mimsave(out_dir / f"{what}.mp4", frames, fps=FPS, quality=7, macro_block_size=8)
        from PIL import Image

        small = [Image.fromarray(f).resize((780, 780 * H // (3 * W))) for f in frames[::3]]
        small[0].save(out_dir / f"{what}.gif", save_all=True, append_images=small[1:], duration=150, loop=0, optimize=True)
        Image.fromarray(np.vstack([frames[int(s * FPS)] for s in (0.6, 1.2, 4.8)])).save(out_dir / f"{what}_check.png")


if __name__ == "__main__":
    film(sys.argv[1], only=sys.argv[2] if len(sys.argv) > 2 else None)
