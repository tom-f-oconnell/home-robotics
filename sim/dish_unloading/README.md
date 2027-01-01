# dish_unloading

Unload a dishwasher and put every item where that kind of item already lives:
plates, bowls, mugs and glasses on the right cupboard shelf, cutlery in the right
slot of a drawer organiser, chef knives in the knife block. Cutlery should also
face the same way as what's already in its slot.

Plain MuJoCo, CPU only. By default everything is built from primitives, so there are no
assets to download. [Realistic dishes](#realistic-dishes) and a
[realistic dishwasher](#realistic-dishwasher---dishwasher-real) are optional. (RoboCasa's own
download site can't be reached from this project's cloud sandbox, and its dishwasher has no
unloading task anyway.)

```bash
pip install mujoco numpy gymnasium pillow imageio pytest
export MUJOCO_GL=egl                  # headless; use glfw for a window
pytest sim/dish_unloading/tests -q    # ~15 s; add --runslow for a full unload
python sim/dish_unloading/scripts/run_oracle.py --seeds 0 1 2 --gif
python sim/dish_unloading/scripts/aharobot_reach.py
```

## The task

Each episode (`scene.sample_layout(seed)`) shuffles:

- which of the 6 cupboard bays holds dinner plates, side plates, bowls, mugs and
  glasses (one bay stays empty),
- which of the 5 organiser slots holds forks, table knives, spoons and teaspoons,
- whether mugs, glasses and bowls are stored opening up or down,
- which way the cutlery in each slot points (mostly one way per drawer),
- what's in the dishwasher: 1 to 4 dinner and side plates in the lower rack's tines,
  cutlery leaning in the basket (head up or down at random), up to 3 each of bowls,
  mugs and glasses upside down in the upper rack, maybe a chef knife.

A few "exemplar" items already sit in each storage spot. The robot has to look at
them to know where things go. At the start the dishwasher door is open, the lower
rack is pulled out, the upper rack is pushed in, and the cutlery drawer is open.

## Files

| File | What |
| --- | --- |
| `dish_unloading/items.py` | Dishes and cutlery from primitives. Bowls, mugs and glasses are rings of thin boxes so they nest and stack. `item_xml(name, type, pos, quat)` |
| `dish_unloading/scanned.py` | Optional [realistic dishes](#realistic-dishes), downloaded on first use |
| `scripts/show_dishes.py` | Picture of all of them, as drawn and as collision pieces |
| `dish_unloading/scene.py` | Kitchen layout, random episode layout, MJCF. `dishwasher_xml(pos)` builds the dishwasher on its own |
| `dish_unloading/real_dishwasher.py` | The realistic dishwasher option: racks traced from a RoboCasa model, drawing downloaded on first use |
| `dish_unloading/working_dishwasher.py` | Optional (`scene.WORKING = True`): moving door with latch, detergent cup and lid, start button, bucket of pods. Used by [dishwasher_cycle](../dishwasher_cycle/README.md), which starts and reopens it |
| `dish_unloading/env.py` | `DishUnloadingEnv` (gymnasium): reset, step, cameras, `evaluate()` / `summary()` |
| `dish_unloading/perception.py` | Infers the storage map (which kind of item goes where, and which way it faces) |
| `dish_unloading/oracle.py` | Scripted expert, for smoke tests and rough demos |
| `dish_unloading/robot.py` | Puts `robot/aharobot/aharobot.xml` into the scene |
| `scripts/run_oracle.py` | Runs the expert over seeds, writes JSON and GIFs to `outputs/` |
| `scripts/fit_rack.py` | Traces the drawn rack into solid wires and tines (only needed to change the fit) |
| `scripts/aharobot_reach.py` | Which unloading spots AhaRobot can reach (IK + collision check) |

## Realistic dishwasher (`--dishwasher real`)

![The realistic dishwasher, lower and upper rack out](../../docs/img/real_dishwasher.jpg)

The default dishwasher is made of boxes and stays the default, so earlier results still
compare. `--dishwasher real` on the scripts here and in `sim/dishwasher_loading`, or
`scene.use_dishwasher("real")` before building a scene, swaps in Dishwasher067 from
RoboCasa's [Lightwheel fixtures](https://huggingface.co/datasets/IIFAN/robocasa365-lightwheel-fixtures)
(Apache-2.0).

- **Racks:** the model's own, full size, 53 x 48 cm with 13 cm walls. RoboCasa gives them a
  solid floor and flat walls, so a plate can't stand between the tines you see. Here every
  wire and tine is a solid capsule traced from the drawing (298 per rack, within 2 mm).
  Tines are 2.9 cm apart, against 4.5 cm in the simple rack, so there is about 1 cm to
  spare around a dinner plate.
- **Door:** 16 cm longer than the simple one when open, so the robot stands further back.
- **What I changed or made up:** the shell is squeezed from 97 to 86 cm high to fit under the
  counter; both racks come out until their back edge clears the counter front; the
  upper rack's tine rows are folded down to make room for bowls and cups, and the
  cup shelves are left out; the model has no cutlery basket, so a 1 x 4 one stands in the
  strip without tines. Wheels aren't modelled, and racks slide on a joint as before.
- **Offline:** the drawing falls back to boxes, and the physics is the same.

**Results (2026-12-29, code at 0af40ed).** One item at a time, 10 item types in layouts 0 to
2, so 30 tries per cell, with each robot's own fingers and MuJoCo's no-slip pass on (10).
Loading used `aharobot_trials.py --planner --item-jitter 0.06`, and `--bowl-mode
slide_two_hands` without the planner for bowls. Unloading used `gripper_bench.py --alone
--pick-only`, and counts items lifted 25 cm out of the rack, with only that rack's plates,
cutlery or upper-rack dishes present. Tries cut off after 7 minutes count as failures.

| Robot | Loading, simple | Loading, real | Lifted out, simple | Lifted out, real |
| --- | --- | --- | --- | --- |
| `tall_stock_gripper` | 30 of 30 | **26 of 30** | 28 of 30 | **22 of 30** |
| `pitch` | 23 of 30 | **25 of 30** | 25 of 30 (2 cut off) | **25 of 30** (1 cut off) |

An earlier version of this table had 21 and 11 of 30 for loading the real one, and 7 of 30
(tall) and 12 of 24 (pitch) for lifting out of it. Several things changed together, and
their shares weren't measured separately:

- **Where the robot stands:** `solve_base` in `robot/aharobot/grasping.py` solves base and arm
  together when the old rings of standing places around the target find nothing.
- **Grasps:** cups from above, plates pinched further round the rim, and leaning cutlery by its
  two edges.
- **Looking again:** loosely leaning cutlery slides a few cm while the robot drives up, so the
  grasp is worked out again on arrival. Loading lines cutlery up above the basket the same way.
- **Scoring:** cutlery now counts as loaded by where its lower end is. A fork's centre of mass can
  hang outside the narrow basket while it stands in it properly, and that used to fail.
- **Creep:** the earlier runs had the no-slip pass off.

What still fails with the real dishwasher:

- **Bowls, loading:** 0 of 3 on both. On the tall robot a finger hits the upper rack. The
  pitch robot fails on the counter, before the dishwasher, in both versions.
- **Not a verdict on the robots:** three tries per item type, one item at a time, and item positions
  come from the simulator.

**Since then:** cutlery into its drawer slots and the chef knife into its block, as part of a full unload, are in
[`sim/design_study`](../design_study/README.md) (`unload_full.py --door --cutlery`).

**Spoons, teaspoons and the chef knife, later the same day.** The table above is from before this.
Lifted out, 3 layouts per cell, same settings:

| Item | tall, simple | tall, real | pitch, simple | pitch, real |
| --- | --- | --- | --- | --- |
| Chef knife | 3 of 3 | **3 of 3** (was 0) | 3 of 3 | 3 of 3 |
| Spoon | 3 of 3 | **3 of 3** (was 1) | 2 of 3 (was 3) | **3 of 3** (was 1) |
| Teaspoon, other cutlery still there | 2 of 3 (was 1) | 0 of 3 (1 cut off) | 2 of 3 (was 0) | 0 of 3 (1 cut off) |
| Teaspoon, longer cutlery gone (`--gone fork spoon table_knife`) | 2 of 3 | **2 of 3** | 0 of 3 | **2 of 3** |

- **What was wrong:** the plan was checked with the fingers as open as they happened to be, not
  as open as the grasp needs, and it allowed the hand to rest on other dishes. So a finger
  landed on the basket's handle, or the wrist on a glass, and the hand stopped short.
- **Chef knife:** pinched by its handle, with the hand leaning along the knife if glasses are close.
  The thinner blade slipped out.
- **Spoons:** the hand also comes in along the handle, so the fingers stay clear of what's under it.
- **Teaspoons:** only about 2 cm sticks out of the 11 cm basket, and longer pieces lean over them, so
  take them out last. In layout 2 a finger still catches on the basket. `--gone` moves the
  other cutlery away in the simulator; the robot didn't lift it out itself.
- **Recheck in the real one:** forks and table knives 3 of 3 on both robots. One dinner plate, side
  plate, mug, glass and bowl each still came out on both (layout 0 only).

The floating gripper unloads everything in both dishwashers (layouts 0 to 2).

## Realistic dishes

![The 17 realistic dishes](../../docs/img/dishes.png)

`scanned.use("mug_white", "fork_red")` swaps those item types from simple shapes to
textured 3D models of real tableware, in any scene built afterwards; `scanned.reset()`
undoes it. The simple shapes stay the default. Type names don't change, and sizes are
the real ones in metres.

| Source | Dishes | License |
| --- | --- | --- |
| Google Scanned Objects ([MuJoCo version](https://github.com/kevinzakka/mujoco_scanned_objects)) | 1 dinner plate, 1 side plate, 3 bowls, 3 mugs | CC BY 4.0 |
| [YCB object set](https://www.ycbbenchmarks.com/) | fork, spoon, table knife, 1 mug, 1 dinner plate | CC BY 4.0 |
| [NVIDIA kitchen objects](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF) | 4 drinking glasses (modelled, not scanned) | CC BY 4.0 |

- `python -m dish_unloading.scanned` (from this folder) fetches all 17 into
  `~/.cache/home-robotics/dishes`. The first `use()` of a dish fetches just that one.
- Drawn meshes and collision pieces are separate geoms (groups 2 and 3). The pieces are
  made here, because the ones that come with these datasets make cup walls about twice
  as thick as they are, which matters when a finger goes inside.
- Missing: teaspoon, chef knife and wine glasses. Masses are this simulation's typical
  values per type, not measured.

## Success

`env.evaluate()` scores each item that started in the dishwasher. It counts as put
away when its centre of mass is inside the right spot, it has stopped moving, it
isn't held, and plates lie flat, hollow items face the same way as their shelf's
exemplars, and chef knives are in the block blade down. Cutlery facing the same way
as its slot is reported separately (`summary()["cutlery_aligned"]`) since it's a
nice-to-have.

## Inferring where things go

`infer_storage_map_vision` renders depth and instance masks from three cameras
(cupboard, drawer, knife block), back-projects pixels to 3D, and votes on which kind
of item fills each spot. It works out which way each slot's cutlery points from the
point cloud's shape (the head is wider than the handle). It got every spot and every
cutlery direction right on all layouts tried so far.

What it still borrows from the simulator: **item labels** come from the
segmentation (a real robot would need an object detector here), and **up/down for
cups and bowls** comes from their poses, because the shelves sit above the cameras.
`infer_storage_map_privileged` reads everything from the simulator, as a reference.

## Embodiment

For now a **floating gripper** on a mocap body with an **assisted grasp**: closing
the gripper welds the nearest item to it, and the gripper itself doesn't collide.
That checks the scene, the targets and the scoring, not whether a real gripper can
pick a plate out of the tines. AhaRobot drops in with `robot.scene_with_aharobot`.

## Results so far (run in the cloud sandbox, CPU only)

- Scripted expert, floating gripper, vision storage map: **every item put away on all
  10 layouts tried** (seeds 0 to 9, 16 to 25 items each), cutlery aligned in every
  case, storage map 9/9 spots and 7/7 conventions right every time. About 1.5 to 3
  minutes of wall time per episode on 4 cores.
- `pytest` fast tests pass (9 tests, ~15 s).

Since then the robot itself unloads whole dishwashers with real (physics) grasps, on both
one-post designs: dishes to their shelves, cutlery to its drawer slots and the chef knife to
its block. The scripts, scores and what still comes from the simulator are in
[sim/design_study](../design_study/README.md#from-a-shut-dishwasher-with-the-cutlery---door---cutlery).

## AhaRobot reach (kinematics only)

`scripts/aharobot_reach.py` with the shared model in `robot/aharobot/`. It searches
base positions in front of the counter (chassis may not overlap the counter, the open
dishwasher door or the open drawer), both arms, and three gripper orientations
(pointing down, pointing level toward the wall, anything), using damped
least-squares IK from 6 starting poses, and rejects any pose where the robot overlaps
a fixture by more than 3 mm.

| Spot | Height | Reachable |
| --- | --- | --- |
| Lower rack pulled out, front and middle | 0.26 m | yes, gripper down, base beside the open door (x = -0.7) |
| Lower rack, back row (10 cm from the tub) | 0.26 m | yes (an earlier run said no; it had the idle arm hitting the counter) |
| Upper rack pulled out | 0.62 m | yes |
| Drawer organiser, both end slots | 0.77 m | yes, gripper down |
| Knife block, 42 cm back on the counter | 1.23 m | yes, gripper level, base at x = 0.75 |
| Wall cupboard, bottom shelf (floor 1.40 m, 34 cm deep, starts 30 cm back from the counter front) | 1.46 m | **no** |
| Wall cupboard, middle and top shelves (floors 1.62 and 1.84 m) | | **no** |

Highest point the gripper reaches while pointing level into a cupboard, over a bare
counter: **1.31 m** 5 to 15 cm past the counter front, **1.34 m** 25 to 35 cm past it.

Why: each arm's shoulder and elbow swing in a horizontal plane that rides on the
lift. At full lift (1.2 m) that plane is at about 1.43 m and the wrist hangs about
9 cm below it, so a level gripper tops out around 1.34 m. Tilting the gripper up gets
the tip to about 1.5 m, but then the wrist and forearm are below the shelf and hit
the cupboard's bottom board. Arm reach (about 85 cm from the column) and base access
are fine; height is the only problem.

How short: about 10 cm for the bottom shelf of this cupboard (shelf floor 1.40 m,
plus a few cm to set a dish down), about 30 cm for the middle shelf and 55 cm for the
top. Typical wall cupboards start 1.37 to 1.45 m above the floor (54 in in the US).

Fixes, cheapest first: store everyday dishes in base cupboards, drawers or a low open
shelf (at most about 1.30 m); or a lift about 15 cm taller for the bottom shelf only
(the real lift is a belt on a stepper, so mostly a longer extrusion and belt); or
about 60 cm more lift for every shelf, which also raises the centre of mass.

## AhaRobot with real grasps (branch `aharobot-unloading`, work in progress)

`dish_unloading/aharobot_unload.py` drives AhaRobot (no welds, no floating gripper)
with the shared layer in `robot/aharobot/grasping.py`: plan a base pose, drive there
through a corridor in front of the kitchen, pinch the piece, lift, stow it close to
the body, drive to the drawer, and lay it down in its slot by tilting it 40 degrees
along the slot and letting go so it falls flat facing the slot's way.
`grasp_choices.py` has the unloading-specific grasp and place poses.

First results, cutlery only (basket to organiser), 4 layouts: **2 of 26 pieces put
away**, both in the right slot and facing the right way. The other 24 failed:
fingers not both on the piece (9), slipped while lifting (8), slipped while driving
(3), or no collision-free base and arm pose for the grasp (4+). Thin cutlery leaning
in a crowded basket is a hard pinch for a parallel gripper with curved fingers;
real robots often tip cutlery out onto a flat surface first, or use a different
tool. That is the next thing to try here.

Two things found on the way: the open drawer got shoved shut by the robot's arm and
chassis until base poses were checked against the drawer and door footprints plus a
margin, and the arm has to be fully raised (lift 1.18 m) before driving so a hanging
knife clears the drawer front.

Taller lift (`--lift-extra`, hypothetical, kinematics only, drawer and dishwasher shut):

| Extra lift | Bottom shelf front (1.46 m) | Middle front (1.68 m) | Top front (1.90 m) | Shelf backs (25 cm in) |
| --- | --- | --- | --- | --- |
| +0 | no | no | no | no |
| +15 cm | only with an awkward wrist | no | no | no |
| +35 cm | yes, gripper level | awkward wrist | no | no |
| +60 cm | yes, level | yes, level | awkward wrist | bottom only, awkward |

So even a much taller lift only reaches the front of each shelf: the arm can't
fold into a 38 cm wide, 21 cm tall bay. The knife block is reachable as built once
the arms are raised clear of the counter during the base check (base at x 0.75,
gripper level).

### Gripper bench (`scripts/gripper_bench.py`): is it the gripper or the script?

Real contact grasps, AhaRobot as built, dishwasher items carried to the bare left counter
(seeds 2 and 7, 2026-12-28):

| Item | Result | Limit is |
| --- | --- | --- |
| Cutlery lying flat on a clear counter | 8 of 9 picked (every type, chef knife too) | - (gripper is fine) |
| Table knives standing in the basket | 2 of 2 picked, tipped out onto the counter, re-picked flat | - |
| Spoons, forks, teaspoons standing in the basket | 0 of 6: fingers miss or the piece slips while lifting | script (grasp choice in a crowded basket); a tip-out or basket-dump strategy should avoid it |
| Dinner plates on edge in the tines | 2 of 2 picked by the top rim (0.55 kg / 1.2 lb), 1 set down | - ; set-down failure is script (placement search) |
| Side plates in the tines | 0 of 2: no collision-free base and arm pose | script / scene (they sit behind the dinner plates) |
| Mugs, upside down on the upper rack | 3 of 5 picked from the side, 2 set down | partly script (handle in the way on one layout) |
| Glasses, upside down | 1 of 2 picked and set down | script (approach search) |
| Bowls, 15 cm, upside down | 3 of 3 picked by the foot ring, all 3 slipped out while driving. **Outdated**: held things crept out of closed fingers in the simulator then (fixed 2026-12-29). Since then the foot grip carries this bowl 12 of 12 times; for realistic bowls see [bowl placement](../bowl_placement/README.md) | simulator fault, not the grip |

Other robot-design limits found so far: the wall cupboard is out of reach (lift height,
see above); a dish held by its rim with the gripper pointing down can't be set on the
counter top standing up, because that needs the TCP at ~1.19 m and gripper-down tops
out around 1.15 m (laying it flat first works); and the stock ±90° wrist joint can't
turn a cup over while holding it from the side (found by the loading work).

### Emptying the cutlery basket (`AhaRobotUnloader.dump_basket`, seed 2)

The basket is a free body with a handle tab (`removable_basket=True`). The right
arm lifts it out by the tab with a real pinch every time tried. Emptying it has
not worked yet:

- **Turning the wrist to pour:** AhaRobot's curved fingers touch the flat tab along
  a line, so the basket swings about that line and stays roughly level while the
  wrist turns (basket tilt stayed under 25 degrees with the wrist at 90). This is
  the finger shape, though MuJoCo's mesh contact may exaggerate it.
- **Tipping it over its far bottom edge on the counter** (pinch moved on a circle
  about the edge, rubber feet on the edge): the basket reaches about 45 degrees,
  then shoulder (r2) and elbow (r4) joints sit at their force limit and lag by
  0.5 rad, the grip slips and the basket slides. Basket 0.30 kg (0.66 lb) plus 0.47 kg (1 lb) of
  cutlery. Not yet separated: true payload limit vs. the arm fighting the closed
  chain because the path is not exactly consistent with the pivot.

**Correction (flat-pad test):** the first bullet was a misdiagnosis. Held in the
air and turned 58 degrees about the tipping axis, the basket slips only 8 degrees
in the stock grip (7 with flat pads). In the pour test the basket was resting on
the counter: it hangs about 23 cm below the gripper, and the gripper can't get
much above 1.15 m, so it can't hold the basket clear of a 90 cm counter to pour
over it. The limit is height, not the fingers.

### Hypothetical gripper options (`AhaRobotUnloadEnv(gripper=...)`, default "stock")

- `"flat_pads"`: 3 x 5 cm flat rubber pads on the fingers. Made no real
  difference to holding the basket (above). Tipping on the counter reached about
  100 degrees once, but the cutlery stayed wedged in the basket and a rerun
  stalled earlier, so it is not reliable.
- `"wide_flat_pads"`: pads plus 180 mm opening. `scripts/gripper_bench.py
  --gripper wide_flat_pads --upper --types bowl`, seeds 0, 1, 2, 3 and 4: 0 of 5 bowls
  picked (2 no reachable pose, 3 side grasps where only one finger touched).
  Not yet debugged, so this does not show that wider fingers can't work.
