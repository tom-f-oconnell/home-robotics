# docs

- [How the robot learns a new task](task-learning.md)
- [Keeping pets and people safe](safety.md): hazards of every chore, switches, battery margin, aborts, parts
- [How long new tasks take to develop](new_tasks/new_task_dev-time_benchmarking.md): logging time, compute and model use, and an idea for a benchmark
- [Developing a new task](new_tasks/developing_a_new_task.md): instructions, with [what can be reused](new_tasks/reusable_parts.md)
- Newer chores, each with a clip: [cat play](new_tasks/cat_play.md), [litter box](new_tasks/litter_box.md), [water and dry food](new_tasks/water_and_dry_food.md), [wet food](new_tasks/wet_food.md),
  [clearing the floor](new_tasks/clear_floor.md), [mopping](new_tasks/wetjet_mopping.md), [dusting](new_tasks/dusting.md), [wiping counters](new_tasks/wipe_counters.md),
  [clearing a 3D printer's bed](new_tasks/clear_print_bed.md)
- [Mapping a home and finding things in it](new_tasks/home_mapping.md): final checks, unseen homes, shortcuts
- Phone app: [the app](../app/README.md), and [the hub](../homebot/app/README.md) on the robot that it talks to
- [Our own robot](../robot/own/README.md): the sizes that its base, arms, hands and simulation model share, while they are being redrawn to need nothing of AhaRobot's
  - [Base, lifts and head](../robot/cad/mast/README.md): drawings, parts and steps
  - [Arms](../robot/cad/arm/README.md): print files, parts, steps, and how strong and stiff they should be
- [Buying guide](../BUYING_GUIDE.md): what to order, one step at a time
- [Starter setups for collecting real grasps](starter-grasping-setups.md): a handheld gripper or one arm on a table, with prices
- [License](../README.md#license), and [what is borrowed from others](../NOTICES.md)

**Units:** masses in kg also get lb, and forces in N also get lbf. `python tools/us_units.py` lists the figures without them, and `--fix` adds them.
