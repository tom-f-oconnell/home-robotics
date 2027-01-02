# Mapping a home and finding things in it

Simulation only. The robot drives through a furnished home it has never seen, draws a map from its depth camera, sets aside loose things that bar the way, and finds the dishwasher, litter
box, dresser and the rest by name. Method: [robot/mapping](../../robot/mapping/README.md). Every house and number: [sim/houses](../../sim/houses/README.md).

Joined the [instructions](developing_a_new_task.md) (version 1.1) partway, on 2 January 2027, at stage 4, `camera`: everything is found by the robot's own camera, and no three unseen homes in a row have passed yet.

## Final checks

Computed from the simulator's state by [`score_home.py`](../../sim/houses/score_home.py), for one home from start to end. All must hold:

| Check | Limit |
| --- | --- |
| `no_self_contact` | No two parts of the robot touch while it picks something up. While driving, the arms are folded and don't move |
| `no_bump` | It touches no wall, furniture or loose thing while driving, neither when mapping nor on the second look |
| `ran_over_nothing` | It drives over nothing, a sock included |
| `floor_seen` | 95% of the floor it could stand on if nothing lay about |
| `knows_its_place` | Its own place while mapping is 5 cm off or less typically and 15 cm at worst |
| `finds_itself_again` | Switched on somewhere in the mapped home, it knows where it is |
| `items_found` | 9 of the 10 things the chores need: its first answer for the name is the real one |

Each home has 12 loose things on the floor and 3 more in doorways. These limits were written down after houses 67, 77, 85 and 86 had been mapped: by them, 67 and 85 pass, 77 and 86 don't. Those runs were from before the check for self-contact
in picking up, so none of them counts as a full pass.

## Unseen homes

Houses 89, 91 and 100, first used for this, are being run.

## Shortcuts

What the simulator does or knows for the robot, the most doubtful first:

| Shortcut | Why it stays |
| --- | --- |
| The base moves along its path without the physics of driving, with guessed errors of the wheels | A house with physics is too slow. Wheels three times worse gave a place 14 cm off typically and 65 cm at worst (house 43, earlier version) |
| The pictures are rendered, with an OAK-D's faults at guessed sizes: no sunlight, reflections or moving people | To be tested on real pictures first, see below |
| Picking up is simulated in a copy of the floor round the thing. There the robot knows the furniture exactly, garments are stiff and weights are guessed | Soft cloth on a floor needs the cloth simulator |
| The head has another camera pair for picking up than for mapping | The code that finds things on the floor was made for it |
| All doors inside stand open | Opening doors is a task of its own |
| Where its own arms and camera are, apart from the camera's mounting error | Shared with all chores |

## One cheap real test

Carry an OAK-D through a home at the height of the robot's head, on a cart or by hand, along a loop of 20 m or more, and let RTAB-Map draw the map from the recording. Measure two walls with a tape. If the map is off by less than
15 cm and doorways come out open, the largest guesses here, the pictures and the depth, are good enough.
