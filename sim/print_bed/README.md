# Print bed scene

A Prusa MK3S-like printer on a table with its removable magnetic steel sheet, a finished
print stuck to the sheet, a waste bin, a loose stand to bend the sheet over, and a wiping pad on a stand.
Plain MuJoCo from primitives, CPU only. It exists to try the task-learning code in
`homebot/` on a first new task ("clear the print bed, wipe it, start the next print");
see [docs/task-learning.md](../../docs/task-learning.md). Results:
[docs/new_tasks/clear_print_bed.md](../../docs/new_tasks/clear_print_bed.md).

```
python -m homebot.run clear_print_bed --robot tall_onepost --candidates --seeds 0 1 2     # from the repository root
```

| File | What |
| --- | --- |
| `print_bed/scene.py` | The MJCF, the per-seed layout, and the list of things the simulation fakes |
| `print_bed/env.py` | Scene + AhaRobot, the print's adhesion and the dirt spots |
| `print_bed/world.py` | "Where is X" answers for the skills, by tool-database id (simulator truth) |

## What varies with the seed

Every seed is a different room: where the printer stands on the table (about +-12 cm)
and how it is turned (+-10 deg), where the bin is (35 x 25 cm area) and how it is turned
(+-20 deg), where the pad's stand and the press stand are, where the robot starts (70 x 35 cm area, +-23 deg),
the print's size (25-60 mm wide, 10-40 mm tall), mass and spot on the sheet, and the dirt
spots. `scene.layout(None)` gives the nominal room for debugging.

## What is physical and what is faked

Physical: the sheet's mass and friction, the heatbed's magnet (an adhesion actuator,
30 N / 6.7 lbf with the sheet flat, weaker as the gap grows), the two rear locating pins and the sheet's notches, the loose print, the gantry as
an obstacle, the bin, the press stand (1 kg / 2.2 lb, held only by its weight), the pad.

Faked (the same list is printed into every run report):

- The sheet bends only at its centre line: two rigid halves on a sprung hinge
  (2.5 N*m/rad, about what a 0.5 mm spring-steel sheet takes to bow 10 deg).
- The print's adhesion is a weld that breaks once the sheet is bent past 6 deg. Real
  PEI lets go by an amount that depends on the plastic and the bed temperature.
- Dirt is 36 virtual spots, cleaned when the pad presses on them with more than 2 N (0.45 lbf).
  There is no liquid.
- The printer's axes do not move. The gantry height comes from the mock OctoPrint's Z.
- The sheet is modelled 254 mm wide, 241 mm deep and 1.1 mm thick, with two 30 x 25 mm
  tabs at its front corners for the grippers. A Prusa forum moderator gives the real
  sheet as 242 mm wide and 252 mm deep, so the model has width and depth swapped (about
  1 cm each), and the real sheet has no such tabs: its front edge overhangs the bed.
  Measure the real sheet before trusting the grasp points.
- The magnet's pull falls to about a third for every 3 mm of gap. The 3 mm is a guess.
- The press stand (to bow the sheet over) and the pad's stand do not exist in
  a real house. They are what the simulation says the robot would want.
- The base can move sideways, and each drive is a turn on the spot or a straight move.
  AhaRobot's real base is differential drive, so real routes need turn, drive, turn.
- Routes are checked against the room's exact shapes (the robot's collision shapes and
  whatever it carries must stay 2 cm from everything). A real robot would need a map.
- The base does not hold its place while it is not driving. It is held by a speed
  controller only, so a steady push moves it, about 1 mm/s for every 3 N (0.67 lbf). A real base
  with braked or position-held wheels would not give way like that.
