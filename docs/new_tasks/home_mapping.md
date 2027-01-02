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

Houses 89, 91 and 100, first used for this on 2 January 2027. **None of the three passed.** Each showed a new fault, which was then fixed, so the second runs are no fresh test.

| House | Run | Floor seen | Bumps / ran over | Own place, typical / worst | Items found, second look included | Failed |
| --- | --- | --- | --- | --- | --- | --- |
| 89 | first | 27% of 84.4 m² | 0 / 0 | 0.8 / 3.3 cm | 3 of 10, no second look | `floor_seen`, `items_found` |
| 91 | first | 99.9% of 57.8 m² | 1, in the second look / towel | 0.5 / 3.1 cm | 9 of 10 | `ran_over_nothing`, `no_bump` |
| 100 | first | 79% of 84.2 m² | 0 / 0 | 1.2 / 4.3 cm | 6 of 9 (no room for a knife block) | `floor_seen`, `items_found` |
| 89 | with the first fix | 99.7% of 84.4 m² | 0 / slipper, and jeans in the second look | 2.6 / 7.5 cm | 7 of 10 | `ran_over_nothing`, `items_found` |
| 100 | with all fixes | 100% of 84.2 m² | 0 / 0 | 1.1 / 3.7 cm | 7 of 9 | `items_found` |

What was wrong, and is changed:

- **89:** a fork lay before the doorway out of the kitchen. One stray reading of depth among hundreds of pictures made it 1.4 m high on the map, so it counted as furniture and was never moved. Now most readings decide.
- **91, and 89's second run:** it ran over the towel, and the slipper, that it had just laid aside, as it had put them right beside its own base. Now they are laid a hand's width clear of the way it will take.
- **100:** the open doorway of the bathroom was only seen from 3.6 m or more, where depth is so rough that it was filled in like a wall. Now it goes nearer to such a stretch of wall if there are specks of floor behind it.
- **89's second run** spent 100 pictures going to and fro on one spot. Now it gives up such a trip.

Parts of these runs were started again as the computer had run out of memory or a file was being changed: house 100's first run, which then already had the fix for the fork, the searches of 91 and the second look in 89.
No batch may run from a folder that is being worked in.

### Four more: 101, 102, 107 and 110

Run later the same day, after the fixes above and with the litter box, laundry basket and folding table told by their height as well.

| House | Run | Floor seen | Bumps / ran over | Own place, typical / worst | Items found, second look included | Failed |
| --- | --- | --- | --- | --- | --- | --- |
| 102 | first | 31% of 60.5 m² | 0 / 0 | 2.4 / 4.2 cm | 3 of 10; in the second look it didn't know where it was | `floor_seen`, `items_found` |
| 107 | first | 100% of 80.1 m² | 1 / sock | 1.7 / 7.2 cm | 9 of 10 | `no_bump`, `ran_over_nothing` |
| 101 | first | 99.8% of 90.5 m² | 0 / jeans | 1.4 / 5.4 cm | 9 of 10 | `ran_over_nothing` |
| 110 | first, with all fixes | 100% of 65.6 m² | 0 / 0 | 1.0 / 6.5 cm | 10 of 10 | none, it passed every check |
| 107 | with the fixes for the sock, no fresh test | 100% of 80.1 m² | 1 / 0 | 1.4 / 5.8 cm | 7 of 10 | `no_bump` |
| 102 | with the fix for the teddy bear, no fresh test | 98% of 60.5 m² | 0 / 0 | 1.0 / 5.6 cm | 9 of 10 | none, it passed every check |

- **102:** a teddy bear sat in the doorway of the bathroom it started in. On the map it counted as hiding all that lies behind it, so that there was nothing to look at and no reason to
  move it. The camera is 1.8 m up and sees over it. Now only tall things hide what is behind them.
- **107:** on its way back to the start, after about 55 m of driving, the map was bent: what it had seen at the start was marked 23 cm beside where it now was. So it drove over a
  sock that it had on its map, and that its last ten pictures showed in the right place, as the many older ones outvoted them. Now small low things within 1.8 m go where the last ten
  pictures show them as well. On the stored pictures that puts the sock right, and it adds a thing that isn't there at 12 of 70 places in four homes, which costs a detour. On the same
  trip it clipped the side of a doorway; it noticed and drove on. Run again it kept off the sock, but
  clipped the dishwasher, again on turning. Now it keeps 10 cm clear of everything where there is room, and 5 cm when it turns. Only house 110 was run with that.
- 101 was cut off twice as the computer ran out of memory, once after 34 m and once after 45 m. The third start, in the table, already had both fixes, which came from the other two houses.
  While turning in the living room it stood with up to 10 cm of its base on the edge of a pair of jeans, which it picked up and moved a minute later. Why isn't known: what the map
  said of the jeans at the time is wiped when they are moved.

- **110** is the first home to pass every check without anything having been changed for it. One home is no proof that the next ones pass. An earlier start of it was cut off for lack of
  memory after 52 m, without a bump until then; nothing was changed in between.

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
