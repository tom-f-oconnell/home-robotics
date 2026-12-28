# dishwasher_loading

Load a dishwasher from the counter: plates on edge in the lower rack's tines, cutlery in
the basket, bowls, mugs and glasses upside down in the upper rack, a chef knife flat on
the upper rack.

Built on the unloading task's kitchen (`sim/dish_unloading`): same dishwasher, racks,
items, floating "assisted grasp" gripper and gymnasium API, imported rather than copied.
Plain MuJoCo, CPU only, no downloads. (RoboCasa's LoadDishwasher would have been the
ready-made option, but its assets are on a host this project's cloud sandbox can't reach.)

```bash
pip install mujoco numpy gymnasium pillow imageio pytest
export MUJOCO_GL=egl
pytest sim/dishwasher_loading/tests -q --runslow       # ~30 s
python sim/dishwasher_loading/scripts/run_oracle.py --seeds 0 1 2 3 --gif
```

## Episodes

`loading_layout(seed)` takes the unloading task's random dishwasher load for that seed
(1 to 4 dinner and side plates, up to 12 pieces of cutlery, up to 3 each of bowls, mugs
and glasses, maybe a chef knife) and puts it on the counter: plates stacked and cutlery
lying flat left of the dishwasher, bowls nested and cups standing right of the drawer.
The lower rack starts pulled out, the upper rack pushed in.

## Success

`env.evaluate()` per item: in the right rack, stopped moving, not held, and
plates standing on edge in their row of tines (normal within ~30° of the rack's x),
cutlery in the basket within 60° of upright, hollow items opening down, chef knife flat.

## Scripted expert

`LoadingOracle` (subclass of the unloading expert) places each item at the stable rack
pose the unloading task starts from, loads the lower rack, pushes it in, pulls the upper
rack out and loads it. Seeds 0 to 3: **60 of 78 items loaded (77%)**, about 50 s each on
a 4-core CPU. Misses are expert problems, not task problems: plates dropped onto a
neighbour, cutlery toppling in a full compartment, the last mug in a row tipping.

Like the unloading expert, its grasps are welds and its gripper doesn't collide. It
proves the scene and the checks, not that AhaRobot's gripper can do it. The unloading
thread's reach check found AhaRobot reaches both racks from beside the open door, not
standing over it; doing these placements with AhaRobot's own fingers is the next step.

## AhaRobot with its own grippers (real finger contact)

`dishwasher_loading/aharobot_loading.py` loads one item at a time with the simulated AhaRobot
(right arm), with no welds or snapping: the fingers have to hold the item by friction while
the robot lifts it, turns it to its rack pose, drives to the open dishwasher and lets go.

```
MUJOCO_GL=egl python sim/dishwasher_loading/scripts/aharobot_trials.py --seed 2 --gif --out /tmp/ahal
python sim/dishwasher_loading/scripts/aharobot_trials.py --wide-wrist --types mug glass bowl
```

Each trial picks a base pose with `grasping.plan_base` (IK plus collision checks, keeping the
chassis off the counter and the open door), drives there along a path that keeps clear of both,
grasps, re-plans the base for the rack pose and places. `--wide-wrist` widens the last wrist
joint (r6) from the URDF's ±90° to ±180°, to test whether that limit is what blocks an item.

### Results (2026-12-28, layouts 0, 1 and 2, stock wrist)

| Items | Loaded | How it's held |
|---|---|---|
| Dinner plate, side plate | 6 of 6 | edge pinch from the front, plate hanging 8 cm into the hand, then turned upright |
| Fork, table knife, spoon, teaspoon | 10 of 12 | top-down pinch across the handle, dropped into the basket |
| Chef knife | 3 of 3 | same pinch, laid flat on the upper rack |
| Mug, glass | 0 of 6 | side grasp; held fine, but can't be placed upside down |
| Bowl | 0 of 3 | top-down rim pinch; held, but it swings in the grip |

### What the real fingers and arm can't do yet, and why

- **Turning a cup or glass upside down.** Held from the side, a cup has to be rolled 180°
  about the approach axis. With the URDF's ±90° limit on the last wrist joint, IK can't reach
  that pose. With the limit widened to ±180°, IK reaches it, but the arm then collides with the
  upper rack: AhaRobot's two horizontal arm joints sit at the same height as the hand, so a
  horizontal approach into a rack drags the upper arm through the rack wall. Turning the cup
  about the pinch axis instead (approach pointing down) lets it pivot between the fingertips and
  fall out, which is what happened in an earlier run. Likely fixes, not tried yet: put the cup
  down upside down on the counter and re-grasp it from above (a regrasp), or a two-arm handover.
  Worth checking on the real servos: STS3215s can turn a full circle, so the ±90° limit may come
  from cabling rather than the servo.
- **Bowls.** A rim pinch on one side holds the bowl, but the bowl hangs about 37° off level
  because the pinch can't resist the torque from its far side. It then can't be placed
  upside down for the same reasons as cups. Wider, padded fingertips or a two-handed grasp
  would help.
- **Some cutlery basket slots.** 2 of 12 cutlery placements found no base pose: those slots
  are out of reach from beside the open door. A real robot would park in front of the open
  door at an angle, or the planner could allow reaching over the door.
- **Point-contact fingers.** The curved fingertips touch thin and round items at points. That
  was enough for plates (with a deep pinch) and cutlery, but a tall glass pinched from the side
  creeps and pivots, and opening the fingers next to a glass knocks it over (the expert now
  opens the gripper above the item).

Fixed along the way, in the shared `robot/aharobot/grasping.py`: base driving now picks a
path that keeps the chassis clear of the open door (it used to clip the door, which knocked
held items loose), base speed changes are acceleration-limited, and `plan_base(stats=...)`
counts why candidate base poses were rejected.
