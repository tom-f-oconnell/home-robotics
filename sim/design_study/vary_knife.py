"""The chef knife step alone (unload_cutlery.py --knife), with the knife shifted and turned in the rack and the
block moved and turned on the counter: the layouts themselves always put both in the same place.

    MUJOCO_GL=egl python sim/design_study/vary_knife.py --robot tall_onepost --dishwasher real --cases 12
"""
import argparse
import json
import time

import mujoco
import numpy as np
import unload_cutlery as uc
import unload_onepost as uo
from scipy.spatial.transform import Rotation as Rot

scene, al = uo.scene, uo.al


def wxyz(rot):
    x, y, z, w = rot.as_quat()
    return [w, x, y, z]


def turn(d, a, about, deg, shift=(0.0, 0.0)):
    """Turn the free body whose qpos starts at a about a vertical line, then shift it."""
    Rz = Rot.from_euler("z", deg, degrees=True)
    w, x, y, z = d.qpos[a + 3:a + 7]
    d.qpos[a:a + 3] = about + Rz.apply(d.qpos[a:a + 3] - about) + [*shift, 0.0]
    d.qpos[a + 3:a + 7] = wxyz(Rz * Rot.from_quat([x, y, z, w]))


def case(robot, s, block0):
    r = np.random.default_rng(1000 + s)

    def u(a):
        return r.uniform(-a, a)

    bx, by, byaw = u(0.05), r.uniform(-0.06, 0.01), u(20)  # further back is out of reach
    kx, ky, kyaw = u(0.03), u(0.01), u(5)
    scene.BLOCK_POS = block0 + [bx, by, 0.0]
    env = uo.build(robot, s, True, cutlery=True)
    m, d = env.model, env.data
    b = m.body("knife_block").id
    m.body_quat[b] = wxyz(Rot.from_euler("z", byaw, degrees=True))
    name = None
    for i in env.layout.items:
        if i.type == "chef_knife":
            a = m.joint(f"{i.name}_free").qposadr[0]
            if i.where.startswith("block"):
                turn(d, a, m.body_pos[b], byaw)
            else:
                name = i.name
                turn(d, a, d.qpos[a:a + 3].copy(), kyaw, (kx, ky))
    mujoco.mj_forward(m, d)
    ctrl = al.Controller(m, d)
    ctrl.run(1.0)
    uc.slide_drawer(ctrl, False)
    stage, ok, note = uc.knife_to_block(uc.Scene(env, ctrl, robot), name)[-1]
    return dict(block_cm_deg=[round(100 * bx), round(100 * (block0[1] + by)), round(byaw)],
                knife_mm_deg=[round(1000 * kx), round(1000 * ky), round(kyaw)], ok=ok, stage=stage, note=note)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--dishwasher", default="simple", choices=["simple", "real"])
    ap.add_argument("--cases", type=int, default=12)
    args = ap.parse_args()
    scene.use_dishwasher(args.dishwasher)
    scene.set_cupboard_height(1.55, 0.28)
    block0, n = scene.BLOCK_POS.copy(), 0
    for s in range(args.cases):
        t0 = time.time()
        res = case(args.robot, s, block0)
        n += bool(res["ok"])
        print(json.dumps(dict(robot=args.robot, dishwasher=args.dishwasher, case=s) | res | dict(wall_s=round(time.time() - t0))), flush=True)
    print(f"{n} of {args.cases}")


if __name__ == "__main__":
    main()
