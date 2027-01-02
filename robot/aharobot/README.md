# Simulated AhaRobot

MuJoCo (`aharobot.xml`) and URDF (`aharobot.urdf`) models of
[AhaRobot](https://aha-robot.github.io/) ([paper](https://arxiv.org/abs/2503.10070)),
built from the authors' SolidWorks-exported URDF in
[hilookas/Astra_Hardwares](https://github.com/hilookas/Astra_Hardwares).

```bash
pip install -r requirements.txt
python robot/aharobot/check_model.py          # smoke tests, ~1 min on CPU
python -m mujoco.viewer --mjcf robot/aharobot/scene.xml   # interactive viewer
```

Include it in a scene with `<include file=".../robot/aharobot/aharobot.xml"/>`, or attach
it with `mujoco.MjSpec`. `scene.xml` is a minimal example with a `home` keyframe.

## Choosing a robot

`variants.py` has the candidate robots by name, with the same joint, actuator, site and
camera names, so any task takes any of them:

| Name | Robot |
| --- | --- |
| `stock` | AhaRobot as published (the default everywhere) |
| `tall` | modification 1: lifts and column 35 cm taller, wide fingers with flat pads |
| `tall_stock_gripper` | the taller lifts with the stock gripper |
| `pitch` | modification 2: arms that swing up and down |
| `pitch_noyaw` | modification 2 without the shoulder yaw motors |
| `tall_onepost_tray`, `pitch_onepost_tray` | the one-post robots with a [carrying tray](../../sim/carrying_tray/README.md) on the base |

| Task | How |
| --- | --- |
| Dish unloading | `AhaRobotUnloadEnv(variant="tall")`, `aharobot_reach.py --robot tall` |
| Dishwasher loading | `aharobot_trials.py --robot tall` |
| Print bed | `python -m homebot.run clear_print_bed --robot tall` |
| Laundry | `fold_newton.py`, `fold_garment.py`, `render_npz.py`: `--robot tall` |
| Your own scene | `variants.attach(scene_xml, "tall")` (the scene needs `integrator="implicitfast"`); `write_scene` and `write_urdf` make files |

Every robot loads and holds its pose in each task. That doesn't mean the scripted skills
work with it: they were written for the stock arms. For example, the towel fold (score 0.62
with stock arms) loses its grip on the towel with `pitch` (score 0).

## What it is

| Part | Joints | Actuator (MJCF name) | Notes |
| --- | --- | --- | --- |
| Base | `base_x`, `base_y`, `base_yaw` | `base_x/y/yaw`, velocity | Real base is differential drive (2 front BLDC wheels on an ODrive 3.6 + 2 rear casters). Sim base is planar; drive it with `aharobot_utils.base_velocity_ctrl(forward, yaw_rate)` so policies don't learn sideways motion. |
| Lift (per arm) | `joint_{r,l}1`, 0 to 1.2 m | `r1`, `l1` | Belt slide on a stepper. Each arm has its own lift. |
| Shoulder, elbow | `joint_{r,l}2`, `3` | `r2`, `r3`, … | Rotate in the horizontal plane (SCARA-style), so gravity is carried by bearings, not servos. Two STS3215 servos per joint. |
| Wrist | `joint_{r,l}4..6` (roll, pitch, yaw) | `r4`..`r6`, … | One STS3215 each. |
| Gripper | `joint_{r,l}7r` / `7l` | `r_gripper`, `l_gripper` (0 = closed, 0.06 = open) | Parallel, rack and pinion; the two fingers are coupled by an equality constraint. 120 mm max opening. |
| Head | `joint_head_pan`, `joint_head_tilt` | `head_pan`, `head_tilt` | |

Cameras: `head_cam`, `r_wrist_cam`, `l_wrist_cam` (the real robot runs all three at
640x360, 30 Hz), and `base_cam`, which is assumed: on the front of the frame, for driving. Sites `r_tcp`, `l_tcp` sit between the fingertips, z pointing out of the
gripper. Actuator order is base (3), right arm (6 + gripper), left arm (6 + gripper), head (2):
19 controls.

**Left/right zero poses are not mirror images.** In the upstream URDF the left wrist is
turned 180° at zero, so a mirrored pose needs `l4 = r4 + π` roughly (see the `home` key).
I kept upstream joint conventions so recorded data from the real robot lines up.

## Grasping layer

`grasping.py` (shared by the dishwasher tasks): `Controller.ik_pose(side, pos, R)` for
full-orientation IK; `plan_base(...)` searches base x/y/yaw near a target for IK
feasibility with no robot-to-scene overlap; `drive_base(...)` drives the planar base
(through a waypoint in front of the kitchen by default); `close_gripper`, `holding`
(both fingers touching the body); `grasp_transform` and `carry_to` to move a held object
to a target pose. Grasps are physical, nothing is welded. TCP frames: z = approach,
y = finger opening direction (`tcp_frame(approach, opening)`).

## Motion planning (`planning.py`, optional)

```python
from planning import ArmPlanner
ctrl.planner = ArmPlanner(ctrl)   # needs `pip install ompl`; without this line nothing changes
```

From then on `Controller.move_joints` (and everything built on it) uses two kinds of motion:

* **Big moves** (the hand goes 35 cm or more, or turns more than 20 degrees) are planned around
  the scene, the robot itself and the other arm, with whatever the hand holds. It tries the
  direct move, then up, across and down with the lift, then a search (RRT-Connect, from OMPL).
  They keep 1 cm clear, 3 cm with something held where there's room, and stay inside speed and
  acceleration limits.
* **Short moves** (closing on a plate, pushing a cup) follow a straight line of the hand, with
  no collision checks because they are meant to touch things. The arm stays in the pose family
  it is in, so the elbow doesn't flip halfway.

If no path is found the move falls back to the old motion and says so in `ctrl.planner.log`.
`ctrl.planner.park(side)` raises an idle arm out of the way.

`python sim/design_study/planner_bench.py` compares both on random moves between the counter,
the open dishwasher and the first shelf (2026-12-29, simulated, base standing still):

| Robot | Moves | Clean with the usual motion | Clean with the planner | Planning time, median / longest |
| --- | --- | --- | --- | --- |
| `tall_stock_gripper` | 50 | 0 | 50 | 0.01 / 0.33 s |
| `pitch` | 40 | 4 | 40 | 0.01 / 0.57 s |

Clean means that nothing was touched and the hand arrived. These are single moves straight from
one place to the other. The task scripts add their own waypoints to avoid most of these bumps,
so see `sim/dishwasher_loading/README.md` and, for cupboards, `sim/design_study/README.md` for
what the planner changes in a whole task.

Why OMPL and not cuRobo: collision checks with MuJoCo take about 0.05 ms here, so planning is
already quick on one CPU core, on any robot in `variants.py` and any scene. cuRobo V2 is made for
NVIDIA GPUs newer than Turing with at least 4 GB (so a 3060 or 3090, but not a 2070). It becomes
interesting on the real robot, for replanning many times a second against a depth camera.

Not covered: planning for two hands on one object.

## Moving several things at once (`together.py`, `homebot/meanwhile.py`)

The base, the lift, an arm and the fingers work at the same time where there is room:

* **`together.py`** (loading and unloading dishes, rack moves): plans one drive plus the arm move that comes after it. The base follows a
  route that two driven wheels can really do, without sliding sideways. The arm starts as early as the whole robot, with what it holds,
  stays clear of everything for the whole way. `together.ON`, or `--one-at-a-time` in `full_load.py` and `unload_full.py` for the old way.
* **`homebot/meanwhile.py`** (tasks in `homebot/`): `drive_to(..., arms=...)` plays the next arm move during the drive. These drives still
  take the older routes, which may slide sideways. `HOMEBOT_TOGETHER=0` turns it off.
* **`activity.py SCRIPT`** counts how long each combination of base, lift and arms moved.

What can't overlap: the last few centimetres at a dish and letting go (the base's position error is larger than the room there), camera looks
for an exact position, and two hands on one thing, which move as one.

Motor speed limits are the same as before. Simulated on `tall_onepost`, minutes of robot time:

| Chore | One at a time | Together | Together, with the low-hand rule below |
| --- | --- | --- | --- |
| Load 16 dishes, exact positions, layout 0 | 40.7 (14 loaded) | 17.5 (14) | 18.8 (16) |
| Load 19, layout 1 | 44.2 (18) | 19.6 (18) | 19.8 (18) |
| Load 21, layout 2 | 46.7 (21) | 18.6 (21) | |
| Load 22, layout 3 | 51.3 (22) | 21.9 (22) | |
| Load 16 by camera, layout 0 | 53.3 (14) | 34.4 (16) | |
| Load 19 by camera, layout 1 | 58.7 (18) | 38.4 (19) | |
| Put 9 dishes on the shelves, layout 2 | 21.8 (9) | 17.4 (9) | 18.0 (9) |
| Mop a room, layout 0 | 42.3 | 39.7 | 39.2 |
| Clear the floor, layout 0 | 15.2 | | 11.0 |
| Empty the litter box, layout 1 | 11.8 | 10.9 | 13.1 |
| A pet's water and food, layout 7 | 4.5 | 3.8 | 4.1 |
| A pet's wet food, layout 0 | 6.3 | 5.6 | 5.6 |

These are with the arms where they were before the [touch sensors' mounts](../../docs/safety.md) moved them 15 to 20 mm outwards. In the new position, with the
low-hand rule, layout 0 takes 18.3 min with exact positions and 34.5 min by camera (15 of 16 both times: one bowl finds no way into the upper rack), the shelves 18.3 min (8 of 9) and a pet's water and food 4.1 min. The bowl missing from the shelf had been gripped at
too steep a tilt. Since that was fixed, 47 of 47 dishes in 4 layouts reach the shelf.

The bowl isn't the new arm position's doing: with the same code, old and new position each load 15 of 16 and 18 of 19 dishes in layouts 0 and 1, and both lose
bowls. Turned over into the upper rack with mugs right behind its place, a bowl often leaves the hand around it no way in. A
[printed stand in the lower rack](../../sim/bowl_placement/README.md) is meant to avoid that. Mugs also fell over now and then, as the wrist caught the rack's front wall
when the hand pulled back; it now leaves upwards, the way it came in. It does so from the cutlery
basket too, where pulling back with the fingers still inside bent the arm to within 2 mm of itself.

**Room between the robot's own parts.** `plan_base`, `solve_base`, the arm planner and the poses for carrying dishes look for poses with at least 10 mm between an arm and the rest of the robot (`SELF_ROOM` and `self_gap` in
`grasping.py`), and take less only if they find none. They also keep the gripper's base off the wrist's housing, which goes by the wrist's two angles (`wrist_gap`), as in `self_check.py`. With the arms' exact shapes the least was 10 mm in two
dish loads (layouts 0 and 1: 16 of 16 and 18 of 19 dishes) and 36 mm in one unload (layout 2), and no part touched another. 10 mm is more than the 5 to 7 mm a hand is expected to be off before calibration.

**Moves that aren't planned** (straight lines, pushes, short joint moves) stop 5 mm before the arm would reach the robot itself (`own_way`, `SELF_STOP`), and can still move away from there.
Things that stop a hand from outside can press the arm together all the same: a finger on the rim of the cutlery basket did, and the gripper's base behind a wire of the rack. So plans for
putting something down check the whole way down every centimetre, fingers included (`placing`, `way_down_clear`), and a dish that is over 15 cm from above its place isn't lowered or let go.

Part of the gain isn't overlap: the routes are shorter, and very small arm moves no longer take up to 20 s.

### Through doorways (`homebot/narrow.py`)

With both elbows out `tall_onepost` is 97 cm wide, its base 55 cm. In homebot tasks `drive_to` folds both arms in front of the robot when they are what is in the way, and opens them again after the
drive if there's room. The robot is then as wide as its base. What a hand holds stays as level as it is, but something held in both hands can't be folded in.

| Doorway | Empty hands | Cup in one hand |
| --- | --- | --- |
| 76 cm (30 in) | in and out | in and out |
| 76 cm (30 in), with the safety cover | | in and out |
| 71 cm (28 in) | a route found, not driven | |
| 71 cm (28 in), with the safety cover | no way | |

One simulated doorway, exact positions, 2 cm kept to the frame and 3 cm round the base. Folding and unfolding take about 7 s a drive. The walls in `sim/rooms` are 2.4 m high and the doorway 2.03 m, but are only drawn up to 1 m.
`HOMEBOT_DOOR_WIDTH=0.76` makes the doorway of a room that wide (default 1.0). Arms that are higher than 1.96 m are lowered as well. That's all it does to arms that bend upright (`pitch_onepost`): an elbow of those is at 2.0 m.

### Hands low in front while driving (`hands.py`)

A pet that meets an arm in front of the bumper isn't felt by the skirt ([why](../../docs/safety.md#pushing-sideways-with-an-arm)). So
while the base drives or turns, each hand and forearm and everything they hold stays behind the bumper or above 75 cm (30 in). Every base drive goes by it:

1. **Lift first** if that is quicker than creeping and there's room, and come down after the drive.
2. **Creep otherwise:** nothing low and out moves over the floor faster than 0.05 m/s, or 0.03 m/s if both hands hold it. Driving, turning and
   the arm's own movement count together, at the corner that moves fastest.

The speeds come from `homebot/limits.py`. What is held counts as part of the hand, including a dish lying in another or a load in both hands.
The servos' current is only watched with the whole safety plan on (`HOMEBOT_PLAN=1`). `HOMEBOT_LOW_HANDS=1` turns the rule off for comparison.

Where the robot still creeps, because the work itself is low and in front:

| Where | What is low in front | What it costs |
| --- | --- | --- |
| Emptying the litter box | scoop and lid | about 2 min, 22 s of it creeping |
| Carrying a laundry bag by both handles | the bag, at 0.03 m/s | 49 to 104 s in the [bag test](../../sim/clothes_storage/README.md) |
| Dishwasher racks, pushed and pulled, and its door | the hand on them | 80 to 110 s in a whole start and reopen |
| Backing out of the dishwasher's racks | the hand, or a dish just taken | 80 s in a load of 16, 7 s when unloading 9 |
| Clearing the floor | the hand that just put something down | 24 s in a room |
| A pet's water and food | the jug or cup | 21 s |
| Pulling drawers open | the hand on the handle | a few seconds each, not timed |

**A mop needs no creeping.** It hangs upright from the fingers and swings out of the way when it's pushed: under 17 N (3.8 lbf) at up to 0.35 m/s, from the front, at
one end of its head, on the handle and sideways (`sim/safety/mop_push.py`). After 12 to 22 cm it reaches the skirt, whose switches stop the base. With
the creep, mopping the room took 52 min. Simulated with a guessed grip and weight, so pull a real mop's head with a luggage scale to check.
Skills that carry such a thing add it to `hands.of(m).hangs`. It counts only while it leans less than 15 degrees.

**A load that hides the floor ahead** from the camera needs no rule of its own: with the safety plan on, the base only goes faster than the skirt alone
allows (about 0.18 m/s) while any pet is seen to be far away, and one hidden behind the load isn't seen.

**Tipping with a load held high:** with both arms stretched out at the top and 1.5 kg (3.3 lb) in each hand the robot tips at a slope of
[13 degrees](../../docs/base-layout.md#does-it-stand). These drives speed up and brake at 0.5 m/s², the same as a slope of 3 degrees. Heavier loads aren't checked.

### A parked base holds its place

After 0.3 s at a commanded speed of zero the base holds against pushes up to 150 N (34 lbf), as motors do that hold an angle. Before, the
simulated base crept away from any steady push, 10 cm in one drawer job. Racks, door and buttons of the dishwasher (2 layouts) and 3 garments put into
drawers were rerun with it, all done.

## What I changed from upstream, and what is estimated

- Visual meshes simplified part by part, to within about 0.5 mm (35 MB to 15 MB). Collisions simplified: boxes for the chassis and
  column, convex hulls for arm links, 8 convex slices along each curved finger.
- Effort limits: STS3215 stall torque 35 kg·cm ≈ 3.4 N·m (paper), doubled for the dual-servo
  shoulder/elbow. **Estimated:** lift force 150 N (34 lbf), gripper motor force 40 N (9 lbf), which the two fingers share, and all
  position gains, damping and armature. Upstream has zeros for all of these.
- Wheels are visual only. Base mass is the URDF's 17 kg (37 lb); the paper's 51 kg (112 lb) includes the
  battery, PC and power station, which don't matter for a kinematically driven base.
- Head and wrist cameras sit at the lenses drawn in the upstream meshes. The head tilt's
  zero is my choice: the camera looks 55 degrees down there, at a table or counter. To see a
  wall cupboard, tilt it up (`head_tilt` negative). Fields of view are estimates.

## Checks (all pass, run on CPU)

`check_model.py`: home pose holds under gravity (1.6 mm drift); every actuator moves its
joint; the gripper reaches the floor (lift 0, wrist down) and 1.5 m (full lift, wrist up);
1.5 kg (3.3 lb) hanging at the gripper with the arm stretched out sags 9 mm and needs 2.9 of the
3.4 N·m the wrist pitch servo has, so **the paper's 1.5 kg (3.3 lb) rating has little margin at
full reach**; a 300 g box is grasped from a 75 cm table and lifted 20 cm by the scripted
IK controller in `aharobot_utils.py`. The robot alone simulates at about 90x real time on
a 4-core cloud CPU.

## Hypothetical variant: pitch-shoulder arms (`aharobot_pitch.xml`)

**Not a published robot.** `build_pitch_arm.py` keeps AhaRobot's base, column, lifts,
gripper and cameras and swaps each SCARA arm for one that swings up and down: shoulder
yaw, shoulder / elbow / wrist pitch, wrist roll (30 cm upper arm, 28 cm forearm, 21 cm
from wrist pitch to TCP, shoulder axis up to about 1.45 m). Motors are Damiao DM-J4340
(shoulder through a 2:1 belt, elbow) and DM-J4310 (yaw, wrist pitch); masses, gains and
the DM-J4310 torques are estimates (see the script's docstring). Joint and actuator names
match the stock model, so the controller, `grasping.py` and the task scripts take it with
a `variant="pitch"` / `--variant pitch` switch.

```bash
python robot/aharobot/build_pitch_arm.py      # writes aharobot_pitch.xml from aharobot.xml
```

Pitch-only changes in the shared code (the stock path is unchanged): closed-form IK seeds,
large joint moves go up, fold, turn and unfold instead of sweeping through the scene, short
moves follow a straight line, and `plan_base` falls back to base poses that put the arm's
vertical plane through the target's approach axis. A five-joint arm can only match a
tilted gripper pose exactly from such a base pose. In a bench test (4 tilted poses, no
obstacles) the ring search alone took about 40 s per pose and the aligned poses well under
a second, both ending exact. Aligned poses are tried after the rings, because trying them
first made the plate pinches slip.

Results are in `sim/design_study/README.md`.

## Rebuilding

```bash
git clone --depth 1 https://github.com/hilookas/Astra_Hardwares /tmp/Astra_Hardwares
python robot/aharobot/build_model.py /tmp/Astra_Hardwares
```

Edit `build_model.py`, not the generated `aharobot.xml` / `aharobot.urdf` / `scene.xml`.

## License

**Not for commercial use:** `meshes/visual/`, `meshes/collision/`, the robot's `.xml` files and `aharobot.urdf`. They are derived from AhaRobot's hardware files, which are GPL-3.0
([`LICENSE.upstream`](LICENSE.upstream)) with added restrictions in [the README there](https://github.com/hilookas/astra_hardwares#license): no commercial use, and changed versions must forbid it too. The same goes for
any model the scripts make from them.

The Python files and `meshes/pitch/` are this project's own, under the [AGPL](../../README.md#license), with an extra permission to combine them with AhaRobot's files.
[NOTICES.md](../../NOTICES.md) has the whole list.
