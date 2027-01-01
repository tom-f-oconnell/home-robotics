"""How dark may it get before the robot no longer finds things? One look at a time, no arm moves.

    MUJOCO_GL=egl HOMEBOT_HEAD=oakd python sim/lighting/light_levels.py --task dishes --lux 300 30 10 3 1 0.3 --seeds 0 1
    ... --exposure 0.2 --frames 4      # what standing still buys: longer exposure, several pictures averaged
    ... --lux 0 --lamp 300             # all lights off, the robot's own lamp on (lumens)
    ... --light sun tv spots           # kinds of light as they come, instead of one ceiling light turned up or down
    ... --lens all:fingerprint         # a dirty lens

Tasks: dishes (scattered on a counter), racks (in the dishwasher), place (where the robot itself stands in the kitchen), floor (loose things), cat,
garments (needs the garment models, see sim/laundry_folding). Each line is one scene at one level; they are added to outputs/lighting/<task>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
warnings.filterwarnings("ignore")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ROBOT = "tall_onepost"


def path(*folders):
    sys.path[:0] = [str(ROOT / f) for f in folders if str(ROOT / f) not in sys.path]


def dishes(seed):
    path("sim/dishwasher_loading/scripts", "sim/dishwasher_loading")
    import vision_check as vc

    def look():
        rows, info = vc.check(ROBOT, seed)
        hit = [r for r in rows if r["seen_as"]]
        return dict(found=len(hit), named=sum(r["seen_as"] == r["item"] for r in hit), of=len(rows), false=len(info["extra"]),
                    mm=[r["mm"] for r in hit], missed=[r["item"] for r in rows if not r["seen_as"]])

    return look


def racks(seed):
    path("sim/design_study", "robot")
    import see_racks
    import unload_onepost as uo

    uo.scene.use_dishwasher("simple")
    uo.scene.set_cupboard_height(1.40, 0.28)
    env = uo.build(ROBOT, seed, False, both=True, cutlery=True)
    m, d = env.model, env.data
    ctrl = uo.al.Controller(m, d)
    start = d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()

    def look():
        d.qpos[:], d.qvel[:], d.ctrl[:] = start
        mujoco.mj_forward(m, d)
        ctrl.belief = None
        eyes = see_racks.RackEyes(ctrl, seed)
        b = m.body("lower_rack").id
        found = eyes.look(False)
        eyes.close()
        true = [(k, d.xpos[k]) for k in range(m.nbody) if m.body(k).name.startswith(("dinner_plate", "side_plate")) and np.abs(d.xpos[k] - d.xpos[b])[:2].max() < 0.3]
        used, mm = set(), []
        for k, p in true:
            e = [(np.linalg.norm(f.pos - p), i) for i, f in enumerate(found) if i not in used]
            if e and min(e)[0] < 0.025:
                used.add(min(e)[1])
                mm.append(round(1000 * min(e)[0], 1))
        return dict(found=len(mm), of=len(true), false=len(found) - len(mm), mm=mm)

    return look


def place(seed):
    path("sim/design_study", "robot", "robot/aharobot")
    import unload_onepost as uo

    import belief
    from vision import landmarks

    uo.scene.use_dishwasher("simple")
    uo.scene.set_cupboard_height(1.40, 0.28)
    env = uo.build(ROBOT, seed, False, both=True, cutlery=True)

    def look():
        m, d = env.model, env.data
        out = dict(found=0, of=0, false=0, mm=[])
        b = belief.Belief(m, d, seed=seed)
        b.eyes = landmarks.Eyes(b, seed)
        rng = np.random.default_rng(seed)
        for _ in range(3):  # three wrong ideas of where it stands, 1 to 4 cm off
            off = rng.normal(0, [0.02, 0.02, 0.02])
            b.set_base(*(np.array(belief.compose(np.zeros(3), d.qpos[b.base])) + off), "test")
            b.since = 9.0
            b.unsure = np.array([0.03, 0.03, 0.03])
            sure = b.eyes(None)
            e = 1000 * float(np.hypot(*b.off()[:2]))
            out["of"] += 1
            out["found"] += bool(sure and e < 15)
            out["false"] += bool(sure and e >= 15)
            if sure:
                out["mm"].append(round(e, 1))
        b.eyes.close()
        return out

    return look


def floor(seed):
    path("robot", "robot/aharobot", "sim/rooms")
    import items as it
    from vision.camera import Camera, head_size
    from vision.floor import FloorFinder

    rng = np.random.default_rng(seed)
    kinds = [k for k in rng.permutation(list(it.ITEMS)) if max(it.ITEMS[k].size[:2]) < 0.45][:7]
    at = []
    while len(at) < len(kinds):
        p = np.array([rng.uniform(0.9, 2.6), rng.uniform(-1.0, 0.6)])
        if all(np.hypot(*(p - q)) > 0.42 for q in at):
            at.append(p)
    xml = f"""<mujoco><asset><texture name="t" type="2d" builtin="checker" rgb1="0.72 0.6 0.45" rgb2="0.68 0.57 0.43" width="300" height="300"/>
      <material name="wood" texture="t" texrepeat="6 6"/></asset><visual><headlight ambient="0.4 0.4 0.4" diffuse="0.4 0.4 0.4"/></visual>
      <worldbody><light pos="1 0 3" dir="0 0 -1"/><geom type="plane" size="4 4 0.1" material="wood"/>
      <body name="base_link"><geom type="box" size="0.2 0.2 0.1" pos="-0.5 0 0.1"/></body>
      <body name="table" pos="2.2 1.3 0.2"><geom type="box" size="0.3 0.3 0.2" rgba="0.4 0.25 0.15 1"/></body>
      <camera name="head_cam" pos="0 0 1.5" xyaxes="0 -1 0 0.72 0 0.69" fovy="55"/>
      {"".join(it.ITEMS[k].body(*p, rng.uniform(0, 6)) for k, p in zip(kinds, at))}</worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, 300)
    finder = FloorFinder(m, hide=kinds, size=head_size())

    def look():
        cam = Camera(m, "head_cam", seed=seed)
        fr = cam.see(d)
        cam.close()
        things = finder.look(d, fr, where=lambda q: (q[:, 0] > 0.6) & (q[:, 0] < 3.0) & (np.abs(q[:, 1]) < 1.3) & (q[:, 1] < 0.9))
        used, mm = set(), []
        for k in kinds:
            p = d.body(k).xipos[:2]
            e = [(np.hypot(*(t.center - p)), i) for i, t in enumerate(things) if i not in used]
            if e and min(e)[0] < 0.10:
                used.add(min(e)[1])
                mm.append(round(1000 * min(e)[0], 1))
        return dict(found=len(mm), of=len(kinds), false=len(things) - len(mm), mm=mm)

    return look


def cat(seed):
    path("", "sim/household", "robot", "tests")
    import test_cat_eyes as tc

    spots = np.random.default_rng(seed).uniform([1.0, -0.5], [3.2, 0.9], (3, 2))

    def look():
        """Three places for the cat, and once no cat."""
        out = dict(found=0, of=0, false=0, mm=[])
        for xy in spots:
            _, env, c, watch = tc.make(ROBOT, tuple(xy), seed=seed + 1)
            got = watch.eyes.look()
            e = [float(np.hypot(*(g[0] - c.pos[:2]))) for g in got]
            out["of"] += 1
            if e and min(e) < 0.3:
                out["found"] += 1
                out["mm"].append(round(1000 * min(e)))
            out["false"] += sum(x >= 0.3 for x in e)
            if xy is spots[-1]:
                env.data.qpos[env.model.joint("cat_z").qposadr[0]] = -4.0
                mujoco.mj_forward(env.model, env.data)
                out["false"] += len(watch.eyes.look())
            for r in (watch.eyes.cam, watch.eyes.r, watch.eyes.ids):  # each holds some 200 MB
                r.close()
        return out

    return look


def garments(seed):
    path("sim/laundry_folding")
    import seeing

    def look():
        out = dict(found=0, of=0, false=0, mm=[])
        for kind in ("top_short", "pant_long"):
            names = [n for n in seeing.G.ASSETS[kind] if n not in seeing.G.NOT_ADULT.get(kind, ())]
            row, _ = seeing.one((ROBOT, kind, names[seed % len(names)], "adult", seed, False))
            out["of"] += 1
            if row["found"]:
                out["found"] += row["worst_cm"] < 5
                out["false"] += row["worst_cm"] >= 5
                out["mm"].append(10 * row["worst_cm"])
        return out

    return look


TASKS = {f.__name__: f for f in (dishes, racks, place, floor, cat, garments)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--lux", type=float, nargs="*", default=[])
    ap.add_argument("--light", nargs="*", default=[], help="kinds of light as they come; 'simulator' for the plain simulator picture")
    ap.add_argument("--lamp", type=float, default=0.0)
    ap.add_argument("--exposure", type=float, default=0.033)
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--lens", default="")
    ap.add_argument("--out", type=Path, default=Path("outputs/lighting"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ |= {"HOMEBOT_LAMP": str(a.lamp), "HOMEBOT_EXPOSURE": str(a.exposure), "HOMEBOT_FRAMES": str(a.frames), "HOMEBOT_LENS": a.lens}
    ways = [("plain", x) for x in a.lux] + [(x, None) for x in a.light]
    total = {}
    for s in a.seeds:
        look = TASKS[a.task](s)
        for light, lux in ways:
            os.environ["HOMEBOT_LIGHT"] = {"simulator": ""}.get(light, light)
            os.environ.pop("HOMEBOT_LUX", None)
            if lux is not None:
                os.environ["HOMEBOT_LUX"] = str(lux)
            t = time.time()
            got = look()
            row = dict(task=a.task, seed=s, light=light, lux=lux, lamp=a.lamp, exposure=a.exposure, frames=a.frames, lens=a.lens,
                       head=os.environ.get("HOMEBOT_HEAD", "wide"), **got, s=round(time.time() - t))
            print(json.dumps(row), flush=True)
            with (a.out / f"{a.task}.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            k = total.setdefault((light, lux), [0, 0, 0, []])
            k[0] += got["found"]
            k[1] += got["of"]
            k[2] += got["false"]
            k[3] += got["mm"]
    for (light, lux), (n, of, false, mm) in total.items():
        print(f"{a.task} {light if lux is None else f'{lux:g} lux'}: {n} of {of}, {false} false, {np.median(mm) if mm else float('nan'):.0f} mm typical")


if __name__ == "__main__":
    main()
