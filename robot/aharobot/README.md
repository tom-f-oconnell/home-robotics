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

Not covered: the base and both arms moving together, and planning for two hands on one object.
The base still drives with `drive_base`, which checks the chassis but not the arms.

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

The upstream hardware design is GPL-3.0 with an added **non-commercial** restriction (see
`LICENSE.upstream` and the upstream README). Everything in this folder is derived from it
and carries the same terms. That's fine for personal research; it would matter if this ever
became a product.
