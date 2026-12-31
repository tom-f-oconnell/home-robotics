"""Does a lip on a finger (variants.HOOK) get in the way of other dishes? The same dishes are taken out of the
dishwasher and put on the 1.55 m shelf, or the cutlery in its drawer, with and without it. The lip is on the low right hand, which does the racks
and the cutlery; the high left hand, which does the shelf, stays as it is.

    MUJOCO_GL=egl python sim/bowl_placement/hook_elsewhere.py --hook side --types dinner_plate mug cutlery
"""

import argparse
import json
import sys

import placements as P

sys.path.insert(0, str(P.REPO / "sim" / "design_study"))
import unload_cutlery as uc  # noqa: E402
import unload_onepost as uo  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--hand", default="stock", choices=("stock", "wide_flat_pads"))
    ap.add_argument("--hook", default="none", choices=("none", "side", "back"))
    ap.add_argument("--types", nargs="+", default=["dinner_plate", "side_plate", "mug", "glass"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--dishwasher", default="real", choices=("simple", "real"))
    a = ap.parse_args()
    P.variants.HOOK = None if a.hook == "none" else a.hook
    uo.al.GRIPPER = None if a.hand == "stock" else a.hand
    uo.scene.use_dishwasher(a.dishwasher)
    uo.scene.set_cupboard_height(1.55, 0.28)
    for seed in a.seeds:
        for t in a.types:
            row = dict(robot=a.robot, hand=a.hand, hook=a.hook, type=t, seed=seed)
            if t == "cutlery":
                env = uo.build(a.robot, seed, False, cutlery=True)
                ctrl = uo.al.Controller(env.model, env.data)
                ctrl.run(1.0)
                row["score"] = uc.score(uc.unload_cutlery(env, ctrl, a.robot, log=lambda s: None, tries=2))
            else:
                r = uo.run(a.robot, seed, t)
                row |= dict(ok=r["shelf"], counter=r["counter"], stage=r["stage"], notes=r["notes"][-3:])
            print(json.dumps(row, default=str), flush=True)


if __name__ == "__main__":
    main()
