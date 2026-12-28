# home-robotics

Planning and simulation for a low-cost home robot that folds laundry and loads and
unloads a dishwasher. Nothing here targets real hardware yet.

## Layout

| Path | What |
| --- | --- |
| `robot/aharobot/` | Simulated AhaRobot (URDF + MuJoCo MJCF), shared by every task |
| `sim/laundry_folding/` | Cloth folding with AhaRobot in LeHome (Isaac Lab, needs an RTX GPU) |
| `sim/dishwasher_loading/` | Dishwasher loading with AhaRobot in RoboCasa (MuJoCo, CPU is fine) |
| `sim/dish_unloading/` | Dishwasher unloading into learned cupboard/drawer spots |
| `docs/` | Setup notes and design decisions |

## Robot

[AhaRobot](https://aha-robot.github.io/) ([paper](https://arxiv.org/abs/2503.10070)):
wheeled base, two arms each on its own vertical lift, parallel grippers, pan/tilt head.
Its hardware files are GPL-3.0 with a non-commercial restriction, see `robot/aharobot/LICENSE_NOTICE.md`.
