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
