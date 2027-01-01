# Mapping a home and finding things in it

The robot is put down in a home it has never seen. With the head camera (colour and stereo depth) and its wheels it drives round,
draws a map, keeps track of where it is on it, and then looks for the things its chores need. Tested in whole simulated houses:
[sim/houses](../../sim/houses/README.md) has the commands, scores and limits.

| File | What |
| --- | --- |
| `slam.py`, `slam/` | Where am I: [RTAB-Map](https://github.com/introlab/rtabmap) (BSD licence) behind a small server of ours. `slam/build.sh` installs it in a folder of its own, 6 GB |
| `floor_map.py` | The floor map: 5 cm squares that are bare, taken or not yet seen |
| `route.py` | Ways for the base on that map. It drives ahead and turns on the spot |
| `explore.py` | Where to go next: to the nearest wide place where the known floor ends |
| `things.py` | Names for what stands in the home, from OWLv2, asked for by name and not trained on these things |

None of it reads anything from the simulator. A real robot needs the five calls listed at the top of `explore.py`.

## What made the difference

- **The stereo camera's distances are put right from the floor.** The two cameras shift against each other a little after
  calibration, which in our model of an OAK-D makes everything look 5 cm too near at 2 m. The floor's distance is known from the camera's
  height, so the robot measures this error in its first three pictures (`stereo_offset`).
- **Recognised places are checked against the wheels.** Floor boards look alike, and RTAB-Map once matched a picture exactly one
  board off, which moved the robot by 58 cm. A match that moves it further than its wheels can have slipped is now refused unless a
  second one, from elsewhere, agrees (`Slam._judge`).
- **Forks and socks are seen by colour.** At 2 m the depth is rougher than a sock is high. A small patch that differs from the floor
  round it counts as a thing; shadows, rugs and the joints between floor boards don't (`odd_coloured`). What has the floor's own colour and
  is lower than about 4 cm is missed.
- **The map is turned so that the walls run along its axes.** The planner knows 16 headings, and the base fits through a narrow
  doorway only if one of them goes straight through.
- **The head also looks up** once from each place. At its usual tilt it sees the floor, and cuts off dishwashers and counters.
