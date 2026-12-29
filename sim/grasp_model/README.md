# Grasps from NVIDIA's GraspGen-X, against our hand-written rules

[GraspGen-X](https://github.com/NVlabs/GraspGenX) proposes one-handed grasps for a parallel
gripper it was never trained on. It needs points on the object's surface and the size of
the box the fingers sweep. This folder asks it for grasps on our dishes with AhaRobot's
gripper and tries them, first with the hand alone and then with the whole robot.

**Result (2026-12-29): keep the rules for dishes we know.** With the hand alone the two are
close. With the whole robot the rules load more, on both designs, because they pick each
dish the way the dishwasher needs it held. The model doesn't need to know what the dish is,
so it's worth having for items without a rule, once vision supplies points.

![Six GraspGen-X grasps that held](../../docs/img/graspgenx_grasps.png)

## Results

### Hand alone

`hand_bench.py`: no arm; approach, close on real contact, lift 15 cm, shake. 28 of these
41 cases are realistic dishes from `dish_unloading/scanned.py`. "Best" is the
model's highest-scored proposal that has room for the hand. Stock gripper, points from all round.

| Pose | Dishes | Rules | Model, best | Model, any of 5 |
| --- | --- | --- | --- | --- |
| Cups upright | 10 | 10 | 10 | 10 |
| Cups upside down | 10 | 10 | 10 | 10 |
| Cutlery lying flat | 8 | 8 | 8 | 8 |
| Bowls upright, pick up only | 4 | 4 | 4 | 4 |
| Plates over the counter's edge | 5 | 5 | 4 | 5 |
| Bowls upside down | 4 | 1 | 0 | 0 |
| **Total** | **41** | **38** | **36** | **37** |
| Plates flat on the counter | 5 | no rule | 0 | 0 |

- With points from a single camera view, the model's best holds 35 of 41.
- With the wide flat pads of `tall` (18 cm opening): rules 40, model 32 (34 from one view).
  The rules pick up all four upside-down bowls with that hand. That is the hand
  alone; `sim/dish_unloading` had 0 of 5 bowls with it on the robot.

### Whole robot, into the dishwasher

`robot_trials.py`: the trial of `sim/dishwasher_loading` with the motion planner on. The model's
proposals are tried in order until one can be reached and also put into the rack. Two layouts per
plate and piece of cutlery, one per cup and bowl. These ran with `--noslip 0`; the default is now 10, which
stops held dishes creeping out of the fingers.

| Loaded | `tall_stock_gripper`, rules | model | `pitch`, rules | model |
| --- | --- | --- | --- | --- |
| Plates (5 dishes) | 10 of 10 | 6 of 10 | 10 of 10 | 6 of 10 |
| Cutlery (8 pieces) | 16 of 16 | 10 of 16 | 7 of 16 | 0 of 16 |
| Cups (10, of which 8 realistic) | 6 of 10 | 0 of 2 | 8 of 10 | 0 of 1 |
| Bowls (4, of which 3 realistic) | 1 of 4 | 0 of 1 | 0 of 4 | 0 of 1 |

- **The motion planner matters more than the grasp source.** Without it the rules loaded 0 of 6 realistic
  plates with `tall_stock_gripper`, and the model looked better on plates (7 of 10 against 2 of 10).
  The arm was swinging the open hand through the plate on its way in. With the planner
  the rules load 10 of 10 on both robots. Use `--planner` for realistic dishes.
- The model's plate failures (4 of 10 on each robot) are its top proposal on two of the five plates:
  the plate is picked up, but isn't on edge in its row at the end.
- The model's cutlery failures are mostly in choosing: none of the first 12 proposals could be both reached and
  put in the basket. It doesn't know which end has to be up. On `pitch`, most of those searches
  also hit the 90 s planning limit, so more time might find a few.
- Cups have to be turned over, and big bowls need two hands. A one-handed grasp model solves neither, so
  the model was only tried on a few simple ones, to confirm that.
- **None of the three realistic bowls loaded here with the stock hand** (1 of 3 on `tall_onepost` later, at noslip 10). The two-hand method was tuned on the one
  simple bowl. A hand that opens 18 cm loads all four with one hand (`--bowl-mode roll_over --hand wide_flat_pads`):
  36 of 40 on `tall_onepost`, 36 of 40 on `pitch_onepost`. See "Bowls with one hand" in `sim/dishwasher_loading/README.md`.
- Realistic cups: 4 of 8 on `tall_stock_gripper` (three of the four misses are glasses it can't
  place with the grasp it has), 6 of 8 on `pitch`.

## What the model doesn't know

It sees only the object, so everything else is ours: the counter (`fit_grasp` backs the hand off
until it clears), whether something is between the fingers at all, what the arm can
reach, and how the dish has to be held to be put down.

## Running it

GraspGen-X runs in its own environment, because it pins older packages. The two sides share `.npz` files.
No GPU is needed: about 2 s per dish on 4 CPU cores.

```bash
git clone https://github.com/NVlabs/GraspGenX ~/src/GraspGenX      # tried at 16349a5
git clone https://huggingface.co/adithyamurali/GraspGenXModel ~/src/GraspGenXModel   # needs git-lfs
uv venv -p 3.12 ~/src/ggx && uv pip install -p ~/src/ggx/bin/python torch numpy==1.26.4 scipy \
    trimesh==4.5.3 "diffusers>=0.38" omegaconf addict tqdm pyyaml pillow

cd sim/grasp_model && export MUJOCO_GL=egl     # our own environment (needs ompl, see requirements.txt)
python dishes.py --out outputs/clouds.npz      # downloads the realistic dishes; --one-view for one camera
~/src/ggx/bin/python propose.py --graspgenx ~/src/GraspGenX --checkpoints ~/src/GraspGenXModel/release \
    --clouds outputs/clouds.npz --out outputs/grasps.npz --grippers stock wide_flat_pads
python hand_bench.py --out outputs/hand_full.json          # --gripper wide_flat_pads for the other hand
python show_grasps.py                                      # outputs/grasps.png
python robot_trials.py --types plate cutlery --seeds 0 1   # both robots; --resume to carry on
```

Another gripper is one line in `propose.py` (`GRIPPERS`: opening, finger width, length of the pinching part).

The code is Apache-2.0. The weights are under the NVIDIA Open Model License, and neither is
copied here. The realistic dishes are CC BY 4.0, credited in `sim/dish_unloading/README.md`.
