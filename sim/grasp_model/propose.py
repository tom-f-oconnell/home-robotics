"""Ask NVIDIA's GraspGen-X (https://github.com/NVlabs/GraspGenX) for grasps on our dishes.

Runs in GraspGen-X's own Python environment (see README.md), on a GPU if there is one and
on the CPU otherwise. Reads point clouds written by dishes.py, writes grasps for bench.py.
The two sides share only .npz files, because the model pins older package versions.

    python propose.py --graspgenx ~/src/GraspGenX --checkpoints ~/src/GraspGenXModel/release \
        --clouds outputs/clouds.npz --out outputs/grasps.npz

Input: one (N, 3) array per item, metres, in the item's own frame.
Output per item and gripper: `<item>|<gripper>|poses` (K, 4, 4), the TCP frame in the item's
frame (z = approach, y = finger opening, as in robot/aharobot/grasping.py), and
`<item>|<gripper>|scores` (K,), best first.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# The model knows a gripper only by the box its fingers sweep, fully open and half open.
# Its frame: z = approach, x = closing direction, origin at the gripper's base. BASE_TO_TCP
# puts that origin 16.5 cm behind our TCP, which is where the finger rail is. Measured on
# the collision meshes: the fingertips end 1.5 cm past the TCP, the fingers are 2 cm wide,
# and the pinching part is about the last 4 cm. (width m, finger width m, box length m)
BASE_TO_TCP = 0.165
TIP = 0.015
GRIPPERS = {
    "stock": (0.120, 0.020, 0.040),
    "wide_flat_pads": (0.180, 0.030, 0.050),
}


def sweep(name: str) -> dict:
    w, fw, length = GRIPPERS[name]
    z = BASE_TO_TCP + TIP - length / 2
    return dict(extents_open=[w, fw, length], offset_open=[0, 0, z],
                extents_mid=[w / 2, fw, length], offset_mid=[0, 0, z],
                gripper_type=0, fingertip_depth=BASE_TO_TCP)


def to_tcp(T: np.ndarray) -> np.ndarray:
    """(K, 4, 4) gripper-base poses in the model's frame -> TCP poses in ours."""
    out = T.copy()
    out[:, :3, 0] = -T[:, :3, 1]  # our x = z cross-wise: x_tcp = -y_model
    out[:, :3, 1] = T[:, :3, 0]  # finger opening
    out[:, :3, 3] = T[:, :3, 3] + BASE_TO_TCP * T[:, :3, 2]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graspgenx", required=True, help="checkout of github.com/NVlabs/GraspGenX")
    ap.add_argument("--checkpoints", required=True, help="folder holding gen/ and dis/")
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grippers", nargs="+", default=["stock"], choices=tuple(GRIPPERS))
    ap.add_argument("--num-grasps", type=int, default=200, help="diffusion samples per item")
    ap.add_argument("--planner", default="graspmoe", choices=("graspmoe", "diffusion"),
                    help="graspmoe also scores bounding-box grasps (the project's default)")
    ap.add_argument("--only", nargs="+", help="only these items")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.graspgenx).expanduser()))
    import torch

    if not torch.cuda.is_available():
        # the released code moves everything to the GPU with .cuda(); stay on the CPU instead
        torch.Tensor.cuda = lambda self, *a, **k: self
        torch.nn.Module.cuda = lambda self, *a, **k: self
    from graspgenx.grasp_server import GraspGenXSampler, load_grasp_gen_model
    from graspgenx.samplers.graspmoe import run_graspmoe
    from graspgenx.utils.checkpoint_io import load_model_cfg
    from graspgenx.x_grippers import make_sweep_volume_gripper_info

    ck = Path(args.checkpoints).expanduser()
    cfg = load_model_cfg(str(ck / "gen"), str(ck / "dis"))
    model = load_grasp_gen_model(cfg)
    clouds = np.load(args.clouds)
    out = {}
    for grip in args.grippers:
        sampler = GraspGenXSampler(cfg, gripper_info=make_sweep_volume_gripper_info(**sweep(grip)), model=model)
        for name in args.only or clouds.files:
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            pc = clouds[name].astype(np.float32)
            t0 = time.time()
            if args.planner == "graspmoe":
                r = run_graspmoe(pc, sampler, num_grasps=args.num_grasps, obb_density="dense-topandside",
                                 outlier_threshold=0.05)  # the default 0.014 m strips a third of a plate's points
                T = np.concatenate([np.asarray(r["grasps_diff"]).reshape(-1, 4, 4),
                                    np.asarray(r["grasps_obb"]).reshape(-1, 4, 4)])
                s = np.concatenate([np.asarray(r["scores_diff"]).ravel(), np.asarray(r["scores_obb"]).ravel()])
                src = np.r_[np.zeros(len(r["grasps_diff"])), np.ones(len(r["grasps_obb"]))]
            else:
                T, s = GraspGenXSampler.run_inference(torch.from_numpy(pc), sampler, num_grasps=args.num_grasps,
                                                      topk_num_grasps=args.num_grasps, remove_outliers=False)
                T, s = T.cpu().numpy(), s.cpu().numpy()
                src = np.zeros(len(s))
            order = np.argsort(-s)
            out[f"{name}|{grip}|poses"] = to_tcp(T[order].astype(np.float64)).astype(np.float32)
            out[f"{name}|{grip}|scores"] = s[order].astype(np.float32)
            out[f"{name}|{grip}|from_box"] = src[order].astype(np.int8)
            print(f"{name} {grip}: {len(s)} grasps, best score {s.max():.2f}, median {np.median(s):.2f}, "
                  f"{time.time() - t0:.1f} s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)


if __name__ == "__main__":
    main()
