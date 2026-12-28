# dish_unloading

Unload a dishwasher and put every item where that kind of item already lives:
plates, bowls, mugs and glasses on the right cupboard shelf, cutlery in the right
slot of a drawer organiser, chef knives in the knife block. Cutlery should also
face the same way as what's already in its slot.

Plain MuJoCo, CPU only. Everything is built from primitives, so there are no assets
to download (RoboCasa's kitchen assets are hosted on a site this project's cloud
sandbox can't reach, and its dishwasher has no unloading task anyway).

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
| `dish_unloading/scene.py` | Kitchen layout, random episode layout, MJCF. `dishwasher_xml(pos)` builds the dishwasher on its own |
| `dish_unloading/env.py` | `DishUnloadingEnv` (gymnasium): reset, step, cameras, `evaluate()` / `summary()` |
| `dish_unloading/perception.py` | Infers the storage map (which kind of item goes where, and which way it faces) |
| `dish_unloading/oracle.py` | Scripted expert, for smoke tests and rough demos |
| `dish_unloading/robot.py` | Puts `robot/aharobot/aharobot.xml` into the scene |
| `scripts/run_oracle.py` | Runs the expert over seeds, writes JSON and GIFs to `outputs/` |
| `scripts/aharobot_reach.py` | Which unloading spots AhaRobot can reach (IK + collision check) |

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

## AhaRobot reach (kinematics only)

`scripts/aharobot_reach.py` with the shared model in `robot/aharobot/`:

| Spot | Reachable |
| --- | --- |
| Lower and upper rack, pulled out | yes, standing beside the open door |
| Drawer organiser, both end slots | yes |
| Wall cupboard, all 3 shelves (bottom shelf at 1.40 m) | **no** |
| Knife block on the counter, 42 cm deep | no with the current IK; to check |

The arms work in a horizontal plane whose highest point is about 1.34 m (lift at
1.2 m), and the gripper can't tilt up into a cupboard from below it. Standard wall
cupboards start at about 1.37 to 1.45 m, so AhaRobot as built can put dishes in
base cupboards, drawers and open shelving, but not wall cupboards. A taller lift
(about 30 cm more) would fix that.
