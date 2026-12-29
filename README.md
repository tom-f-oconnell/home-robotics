# home-robotics

Planning and simulation for a low-cost home robot that folds laundry and loads and
unloads a dishwasher, and that can be taught further tasks (first one: clearing a 3D
printer's bed). Nothing here targets real hardware yet.

## Layout

| Path | What |
| --- | --- |
| `robot/aharobot/` | Simulated AhaRobot (URDF + MuJoCo MJCF), shared by every task |
| `sim/laundry_folding/` | Cloth folding with AhaRobot in LeHome (Isaac Lab, needs an RTX GPU) |
| `sim/dishwasher_loading/` | Dishwasher loading with AhaRobot in RoboCasa (MuJoCo, CPU is fine) |
| `sim/dish_unloading/` | Dishwasher unloading into learned cupboard/drawer spots |
| `sim/print_bed/` | A Prusa MK3S with its magnetic sheet, a stuck print, a bin and a wiping pad (MuJoCo, CPU is fine) |
| `homebot/` | Learning new tasks: skill library, house tool list, run recorder and reports, MCP server for an LLM |
| `tests/` | Fast tests for `homebot/` (`python -m pytest tests -q`) |
| `docs/` | Setup notes and design decisions ([how the robot learns a new task](docs/task-learning.md)) |

## Robot

[AhaRobot](https://aha-robot.github.io/) ([paper](https://arxiv.org/abs/2503.10070)):
wheeled base, two arms each on its own vertical lift, parallel grippers, pan/tilt head.
Its hardware files are GPL-3.0 with a non-commercial restriction, see `robot/aharobot/LICENSE_NOTICE.md`.
