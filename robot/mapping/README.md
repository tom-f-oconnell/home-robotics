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
| `clear_way.py` | Which loose thing shuts it out of a part of the home, and where there is room to put it instead |
| `tighten.py` | Straightens the map if its parts don't agree, which happens in large homes: before giving up on openings, and after the drive |
| `places.py` | Finding itself after being switched on in a home it has mapped, and keeping its place there |
| `things.py` | Names for what stands in the home, from OWLv2, asked for by name and not trained on these things |
| `closer.py` | A second look, from a good distance, at what it isn't sure of |
| `shape.py`, `arrive.py` | On arrival: exactly where a thing of known shape stands and which way it faces, for a chore to start from |

None of it reads anything from the simulator. A real robot needs the calls listed at the top of `explore.py`.

## What made the difference

- **The stereo camera's distances are put right from the floor.** The two cameras shift against each other a little after
  calibration, which in our model of an OAK-D makes everything look 5 cm too near at 2 m. The floor's distance is known from the camera's
  height, so the robot measures this error in its first three pictures (`stereo_offset`).
- **Recognised places are checked against the wheels.** Floor boards look alike, and RTAB-Map once matched a picture exactly one
  board off, which moved the robot by 58 cm. A match that moves it further than its wheels can have slipped, or that
  puts the walls in view somewhere other than on the map's walls, is now refused (`Slam._judge`, `Explorer._fit`).
- **A large map is straightened at the end.** In a 108 m² house turning errors of a tenth of a degree added up to a map bent by 18 and 35 cm,
  with no single wrong match. Comparing pictures of the same corner taken at different times brings that down to 5 and 12 cm. Maps of smaller homes
  were fine and got slightly blurred by it, so it only acts when a tenth of those comparisons are off by more than 3.5 cm (`tighten`).
- **Forks and socks are seen by colour.** At 2 m the depth is rougher than a sock is high. A small patch that differs from the floor
  round it counts as a thing; shadows, rugs and the joints between floor boards don't (`odd_coloured`). What has the floor's own colour and
  is lower than about 4 cm is missed.
- **The map is turned so that the walls run along its axes.** The planner knows 16 headings, and the base fits through a narrow
  doorway only if one of them goes straight through.
- **The head also looks up**, and once the floor is known the robot goes round to see all furniture from within 2.4 m
  (`Explorer.inspect`). At its usual tilt the head sees the floor, and cuts off dishwashers and counters.
- **After being switched on, only what stands on the floor counts** for finding itself (`places.py`). RTAB-Map's own recognition
  works from spots where the robot has been; from four others it never became sure, or matched floor boards. Counters and wallpaper repeat too, so an
  answer is refused when the walls seen all round fit clearly better elsewhere on the map. Where pictures say nothing, the walls decide alone.
- **It remembers the small moves it has tried near a place.** Planner and freeing moves used to undo each other until time was up.
- **A bump marks only the side that touched.** It used to mark the robot's whole front, which closed gaps that it had only clipped one side of.
- **Something loose in the way is carried off** (`clear_way.py`). When no end of the floor is left that it can get to, the robot asks whether
  there would be a way if the low, small things on the map were gone, and which of them really has to go. It looks at that one from close by, picks it up and lays
  it on bare floor that the way doesn't need, at the nearest spot where it shuts nothing off: every place that the robot could get to with the thing gone must
  stay open, also behind it. The same for something that it has bumped into twice and can't see.
- **Cords and socks are gone round.** When no way on is left, the robot takes some low marks on the map for floor: those that most near pictures don't show,
  and the strip under a door from post to post. It used to take every thin thing for that, and drove over cords it had seen well. It also
  plans with 5 cm more room round all that is loose, where there is such a way.
- **Close by, the last ten pictures count too** (`clear_way.just_seen`): after a long drive the map may be bent, and a sock on it 23 cm beside its place.
- **It sees over low things**: a teddy bear in a doorway doesn't hide the floor behind it (`Explorer.next_goal`). It once thought so, and saw only one room.
- **It clears only what is worth it**: 1 m² of floor that it could then stand on, or 0.8 m of unseen floor edge.
- **When unsure of an item it goes and looks again** (`closer.py`): up to three likely places for a name that has no answer or a weak one. It looks from about 1.5 m
  off, 0.8 m for small things, with nothing tall in between. From a hand's width off, a dishwasher is a grey slab seen from above. Its first answer stands unless another
  place turns out to be the thing.
- **Most readings decide how high a thing is** (`FloorMap.is_low`). One stray reading once made a fork 1.4 m high, and so furniture.
- **A wall only seen from 3 m or more is looked at again from nearer** if there are specks of floor behind it (`Explorer.far_walls`): an open doorway was once taken for wall.
- **Rugs** (`rugs.py`): each room's floor is split into hard and soft by the mopping chore's detector, and `remember.py --floor` lists the rugs as things on the map.
- **A thing's size helps to name it**: a dishwasher under a worktop is 0.86 m high and 0.6 m wide, a covered litter box 0.42 m
  high, twice as high as a low laundry basket. By its looks the detector would call it a box, and the basket the litter box. An open litter box needs its own
  height in `things.TOP`. Each picture counts as
  one look: a handle or a corner in the same picture once pulled the clear look at the whole box down.
- **After carrying something it finds itself again by the walls** (`Explorer.find_again`). Counting on the wheels alone once left it 2.7 degrees out,
  which put the rest of that map off by up to 28 cm.

## The things in the home, by name

`remember.py MAPPED_FOLDER HOME_FOLDER` puts everything that the camera named in a searched home into a register
([homebot/home_objects.py](../../homebot/home_objects.py)): about 40 things a house, each with an id that never changes, such as
`toaster-1`, its place, size and a picture, and what it stands on where that is clear. Searching the same map again finds the same ids.

- A chore looks a thing up (`home.find`, `home.on`, `home.near`), asks if it may be moved (`home.may_move`), and flags what it had to
  work around with the reason and the surface (`home.flag`). `home.summary(chore)` is one message for the end of the chore.
- `python -m homebot.home_objects serve HOME_FOLDER` shows the map in a browser on the same computer, flagged things first, with buttons:
  always work around it, may be moved, ask me each time, yes this time. Things can be renamed there. `page` writes it to one file to look at.

Limits: names are the detector's, and some are wrong (a salt mill called a plunger). A wrong name doesn't stop a person or a chore from
pointing at the thing. A chair seen from two sides may be in twice. A thing that was moved while the robot wasn't looking gets a new id,
and the old one stays until someone removes it. A new map has its own origin, so the register belongs to one map.
