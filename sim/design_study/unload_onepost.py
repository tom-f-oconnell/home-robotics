"""Unloading dishes with one arm on a post: the low right arm takes a dish out of the rack
and sets it on the counter, then the high left arm puts it on a shelf.

The dishwasher holds sim/dish_unloading's random full load; the shelves are empty and the
cutlery drawer is shut. Real finger contact, dish poses from the simulator. Cups come out
upside down and stay that way. Bases are planned together with the arm, as in first_shelf.py.

    MUJOCO_GL=egl python sim/design_study/unload_onepost.py --robot tall_onepost --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import first_shelf as fs  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

st, al, g, scene = fs.st, fs.al, fs.g, fs.scene
X, Y, Z = np.array([1.0, 0, 0]), fs.Y, fs.Z
TYPES = ["dinner_plate", "side_plate", "bowl", "mug", "glass"]
UPPER = ("bowl", "mug", "glass")
LIFT_OUT = {"plate": 0.32, "hollow": 0.22}  # how far straight up a dish goes to clear rack and neighbours


def use_arm(side):
    fs.S = st.SIDE = side


def build(robot, seed, upper, fill=1.0):
    lay = scene.sample_layout(seed, fill)
    lay.items = [i for i in lay.items if not i.where.startswith("shelf")]
    al.VARIANT, al.LIFT_EXTRA, al.RISER, al.RISER_ARMS = robot, None, None, None
    m = al.attach_robot(scene.build_mjcf(lay, gripper=False, removable_basket=True))
    d = mujoco.MjData(m)
    d.qpos[m.joint(("upper" if upper else "lower") + "_rack_slide").qposadr[0]] = scene.RACK_OUT_Q
    for i in lay.items:  # laid out for: lower rack out, upper rack in
        a = m.joint(f"{i.name}_free").qposadr[0]
        if i.where == "dishwasher_upper" and upper:
            d.qpos[a + 1] += scene.RACK_OUT_Q
        if i.where == "dishwasher_lower" and upper:
            d.qpos[a + 1] -= scene.RACK_OUT_Q
    for j, v in al.variants.home(robot).items():
        d.qpos[m.joint(j).qposadr[0]] = v
    for j, v in zip(("base_x", "base_y", "base_yaw"), al.START_BASE):
        d.qpos[m.joint(j).qposadr[0]] = v
    for a in range(m.nu):
        jn = m.joint(m.actuator_trnid[a, 0]).name
        if not jn.startswith("base"):
            d.ctrl[a] = d.qpos[m.joint(jn).qposadr[0]]
    mujoco.mj_forward(m, d)
    env = al.DishLoadingEnv()
    env.model, env.data, env.layout, env.grasped = m, d, lay, None
    env._item_names = [i.name for i in lay.items]
    env._item_type = {i.name: i.type for i in lay.items}
    return env


def rack_grasps(m, d, name, t):
    """[(TCP position, rotation)] and finger opening for a dish standing in its rack."""
    spec = scene.ITEM_TYPES[t]
    b = m.body(name).id
    p, R = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
    if spec.kind == "plate":  # top of the rim, from above
        return [(p + (spec.dims[0] - 0.04) * Z, g.tcp_frame(-Z, R[:, 2]))], 0.02
    rb, rt, h, _ = spec.dims
    if t == "bowl":  # too wide for the gripper: pinch round the foot, from above
        return [(p + 0.004 * R[:, 2] + 0.012 * Z, g.tcp_frame(-Z, a)) for a in (X, Y, X + Y, X - Y)], rb + 0.015
    out = []
    for a in np.arange(8) * np.pi / 4:  # level, round the body, from any side the handle isn't on
        ap = np.array([np.cos(a), np.sin(a), 0.0])
        if spec.handle and ap @ R[:, 0] < 0.6:
            continue
        out.append((p + 0.45 * h * R[:, 2], g.tcp_frame(ap, np.cross(ap, Z))))
    return out, min(0.06, rt + 0.015)


def from_rack(ctrl, env, name, t, notes):
    m, d = env.model, env.data
    S, b = fs.S, m.body(name).id
    grasps, opening = rack_grasps(m, d, name, t)
    up = LIFT_OUT[scene.ITEM_TYPES[t].kind]
    down = grasps[0][1][2, 2] < -0.9
    options = []
    for p, R in grasps:
        pre = p + 0.10 * Z if down else p - 0.10 * R[:, 2]
        options.append([(pre + 0.15 * Z, R), (pre, R), (p, R), (p + up * Z, R)])
    others = [i.name for i in env.layout.to_unload if i.name != name]
    for ignore in ([name], [name, *others]):  # second try: nudging neighbours is allowed
        pl = fs.plan(ctrl, options, 2, ignore, stats := {}, tries=1500, anywhere=True)
        if pl:
            break
    if pl is None:
        notes.append(f"{name}: no pose reaches the grasp {dict(sorted(stats.items(), key=lambda kv: -kv[1])[:5])}")
        return "plan pick"
    base, qs, _ = pl
    notes.append(f"{name}: base {np.round(base, 2).tolist()}" + ("" if len(ignore) == 1 else ", may nudge neighbours"))
    g.drive_base(ctrl, base[0], -1.35, base[2], clear_y=-1.35, keep_out=al.chassis_blocked)
    fs.raise_to(ctrl, qs[0], 3.0)
    g.set_gripper(ctrl, S, opening)
    g.drive_base(ctrl, *base, clear_y=-1.35, keep_out=al.chassis_blocked)
    fs.go(ctrl, qs[0], 0.5)
    fs.go(ctrl, qs[1], 1.0)
    fs.go(ctrl, qs[2], 1.2)
    g.close_gripper(ctrl, S)
    if not g.holding(m, d, S, name):
        fs.go(ctrl, qs[1], 1.0)
        fs.go(ctrl, qs[0], 1.0)
        notes.append("fingers not both on it")
        return "grasp"
    z0 = d.xpos[b][2]
    fs.go(ctrl, qs[3], 2.5)
    ctrl.run(0.3)
    if not g.holding(m, d, S, name) or d.xpos[b][2] < z0 + up - 0.08:
        notes.append("slipped while lifting")
        return "lift"
    return "held"


def to_counter(ctrl, env, name, t, notes):
    m, d = env.model, env.data
    S, b = fs.S, m.body(name).id
    spec = scene.ITEM_TYPES[t]
    rel = g.grasp_transform(m, d, S, name)
    _, Rh = g.tcp_pose(m, d, S)
    Rrel = Rh.T @ d.xmat[b].reshape(3, 3)
    options = []

    def level(R):
        f = np.diag([1.0, 1.0, 1.0] if R[2, 2] > 0 else [1.0, -1.0, -1.0])
        return st.upright(R @ f) @ f

    plate = spec.kind == "plate"
    for a in (0.0, 0.3, -0.3, 0.6, -0.6):
        if plate:  # flat, front rim over the counter's edge with the fingers outside, for the other hand
            Rs = [level(g.tcp_frame(g.rot_about(Z, a) @ Y, s * Z) @ Rrel) for s in (1, -1)]
            xy = al.STAGE[0], spec.dims[0] - al.PLATE_OVERHANG
        else:
            aim = Rh[:, 2] if abs(Rh[2, 2]) < 0.5 else Y
            Rs = [g.rot_about(Z, a + np.arctan2(aim[0], aim[1])) @ level(d.xmat[b].reshape(3, 3))]
            xy = al.STAGE[0], 0.17
        for iR in Rs:
            ip = np.array([*xy, scene.COUNTER_Z - st.item_low(m, d, b, iR) + 0.003])
            poses = [g.tcp_for_item(rel, q, iR) for q in (ip + 0.05 * Z - 0.10 * Y, ip + 0.05 * Z, ip)]
            P, R = poses[-1]
            back = -0.10 * Y if plate else -0.10 * R[:, 2]
            options.append([*poses, (P + back, R)])
    stats = {}
    pl = fs.plan(ctrl, options, 2, [name], stats, held=True, tries=2500)
    if pl is None:
        notes.append(f"no pose sets it down {dict(sorted(stats.items(), key=lambda kv: -kv[1])[:5])}")
        return "plan set-down"
    base, qs, _ = pl
    g.drive_base(ctrl, base[0], -1.35, base[2], speed=0.25, clear_y=-1.35, keep_out=al.chassis_blocked)
    if not g.holding(m, d, S, name):
        notes.append("dropped while driving")
        return "carry"
    fs.raise_to(ctrl, qs[0], 3.0)
    if not g.holding(m, d, S, name):
        notes.append("dropped while turning it to set it down")
        return "carry"
    g.drive_base(ctrl, *base, clear_y=None, speed=0.25)
    for q, s in zip(qs[:3], (0.5, 1.5, 1.2)):
        fs.go(ctrl, q, s)
    g.set_gripper(ctrl, S, 0.05, seconds=0.8)
    fs.go(ctrl, qs[3], 1.0)
    g.drive_base(ctrl, base[0], -1.1, base[2], clear_y=None)
    ctrl.run(0.5)
    p, zup = d.xpos[b], d.xmat[b][8]
    notes.append(f"on the counter at {p.round(3).tolist()}, z.up {zup:+.2f}")
    low = p[2] + st.item_low(m, d, b, d.xmat[b].reshape(3, 3))
    return "on counter" if abs(zup) > 0.95 and abs(low - scene.COUNTER_Z) < 0.015 else "set down"


def rest(ctrl, robot, side):
    """Fold an arm back to its ready pose, out of the other one's way."""
    h = al.variants.home(robot)
    ctrl.move_joints(side, np.array([h.get(f"joint_{side}{k}", 0.0) for k in range(1, 7)]), 3.0, transit=False)
    ctrl.run(0.5)


def run(robot, seed, t, shelf="shelf_0_0", on_step=None, counter_only=False):
    env = build(robot, seed, t in UPPER)
    ctrl = al.Controller(env.model, env.data, on_step=on_step)
    ctrl.run(1.0)
    notes, res = [], dict(counter=False, shelf=False)
    use_arm("r")
    for it in [i for i in env.layout.to_unload if i.type == t]:  # whichever of the kind comes out
        res["stage"] = from_rack(ctrl, env, it.name, t, notes)
        if res["stage"] not in ("plan pick", "grasp"):
            break
    if res["stage"] == "held":
        res["stage"] = to_counter(ctrl, env, it.name, t, notes)
    res["counter"] = res["stage"] == "on counter"
    if res["counter"] and not counter_only and t != "bowl":
        rest(ctrl, robot, "r")
        use_arm("l")
        tr = al.Trial(it.name, t)
        res["shelf"] = bool(fs.pick(ctrl, env, it, t, tr) and fs.put_on_shelf(ctrl, env, it, t, tr, shelf))
        res["stage"] = "shelf: " + tr.stage
        notes += tr.notes
    return res | dict(notes=notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--types", nargs="+", default=TYPES)
    ap.add_argument("--shelf", default="shelf_0_0")
    ap.add_argument("--cab-z0", type=float, default=1.55)
    ap.add_argument("--spacing", type=float, default=0.28)
    ap.add_argument("--counter-only", action="store_true")
    ap.add_argument("--gif", default=None, help="folder for GIFs")
    args = ap.parse_args()
    scene.set_cupboard_height(args.cab_z0, args.spacing)
    for seed in args.seeds:
        for t in args.types:
            frames, rend = [], [None, 0]

            def on_step(m, d):
                rend[1] += 1
                if rend[1] % 100 == 0:
                    rend[0] = rend[0] or mujoco.Renderer(m, 360, 480)
                    rend[0].update_scene(d, "overview")
                    frames.append(rend[0].render())

            t0 = time.time()
            r = run(args.robot, seed, t, args.shelf, on_step if args.gif else None, args.counter_only)
            print(json.dumps(dict(robot=args.robot, seed=seed, type=t) | r | dict(wall_s=round(time.time() - t0))),
                  flush=True)
            if frames:
                import imageio

                os.makedirs(args.gif, exist_ok=True)
                imageio.mimsave(f"{args.gif}/{args.robot}_{t}_{seed}.gif", frames, duration=0.05, loop=0)


if __name__ == "__main__":
    main()
