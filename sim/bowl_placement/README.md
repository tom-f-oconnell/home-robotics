# How to put bowls in the dishwasher so that the robot can take them out again

The questions (2026-12-31): which way should a bowl lie so that it gets clean, drains, and above all can be picked up again?
Can one hand tip it up for the other? Would a hook on a finger help?

**Short answer: use the wide fingers (`wide_flat_pads`, 18 cm opening) and lay bowls upside down.** The hand then takes a bowl
across its whole width, and hardly any placement is a problem. With the stock hand (12 cm) no placement is reliable: standing on edge leaves the
rim free to pinch, but the robot can't put a bowl down that precisely. A hook does tip bowls up, but a finger rarely fits between
the wires next to a second bowl, so it isn't worth fitting.

![A bowl on edge with the stock hand at its rim; the wide hand across an upside-down bowl; the lip on a finger under the rim, and lifting](../../docs/img/bowl_placement.jpg)

Except under "By camera", everything here uses the simulator's exact positions of bowls, racks and robot. Finger friction is 1.5 throughout. Bowls: the simple 15 cm one and three
scans (`bowl_white`, `bowl_patterned`, `bowl_turquoise`). Rack: the lower one of the realistic dishwasher unless it says otherwise.
Two bowls at a time, not a full load.

## Whole robot

**Out of the lower rack and onto a 1.55 m shelf** (`robot_bowls.py`, 2 bowls x 4 kinds x 2 layouts x 2 robots = 32 per cell):

| Bowls set down | Stock hand | Wide fingers |
| --- | --- | --- |
| Upside down | 13 of 32 | **31 of 32** |
| Carelessly: any way that has the opening below level, anywhere they fit | 14 of 32 | **31 of 32** |
| On edge between the tines, at the best spot for that bowl, up to 1 cm and 6 degrees off | 18 of 32 | 26 of 32 |

Both robots are alike (wide fingers: `tall_onepost` 43 of 48, `pitch_onepost` 45 of 48). By how a bowl lay in the end, the stock hand put away 9 of 11 that had rolled open side up,
15 of 22 on edge (85 to 135 degrees), 4 of 25 between that and flat, and 17 of 38 upside down, where
only the foot is left to hold. `bowl_white`, the roundest, is its worst: 2 of 24.

**In and out again**: from standing on the counter, into the rack, and onto the shelf (`--load`):

| | Ends in the rack | Ends on the shelf |
| --- | --- | --- |
| Wide fingers, upside down (`roll_over` from `../dishwasher_loading`) | 30 of 32 | **30 of 32**, every bowl that went in |
| Stock hand, on edge | 12 of 16 | 7 of 16 |
| Wide fingers, on edge | 10 of 16 | 7 of 16 |

On edge fails while letting go: the bowl turns 10 to 20 degrees in the pinch when it touches the rack, then often rolls open side up, where it
would fill with water. Upside-down bowls stayed 160 to 180 degrees over.

## By camera

Added 2027-01-01: finding the bowls by camera. With `--vision` the robot finds the bowls and its own place with its head camera
(`bowl_eyes.py`; the finder is in `../../robot/vision/bowls.py`), and plans on its own map. Wide fingers, both robots, four kinds of bowl, on layouts
that weren't used for fixing the robot's moves (the finder alone had been tried beside plates):

| | On the 1.55 m shelf, by camera | With exact positions |
| --- | --- | --- |
| Counter, rack (upside down), shelf: 2 bowls, layouts 3 and 4 | 29 of 32 | 30 of 32 (other layouts) |
| Rack, shelf: 2 bowls lying carelessly, layout 3 | 16 of 16 | 31 of 32 (other layouts) |
| Rack, shelf: one bowl beside a row of plates, layouts 1 and 2 | 15 of 16 | 15 of 15 |

`tall_onepost` put away 31 of 32, `pitch_onepost` 29 of 32. The misses: one bowl stayed in the hand for want of a planned way into the rack; three slipped out of the
grip or off a finger on the way out of it. Two of these 32 runs first stopped on a crash, because the bowl in the hand was outside the picture; they were
run again once that was fixed. In the rack, bowls were typically seen 3 to 5 mm and 2 to 5 degrees off, 11 mm at the 90% mark or better. Once
a bowl was seen 36 mm and 55 degrees off. On the counter 1 to 11 mm.

Earlier runs, used for the fixing: upside down from the rack 16 of 16, round trip 24 of 28 before the last of the changes below.

What had to change on the way, for both robots:

- **How the camera sits** is worked out from the robot's own arms before the first look. Left to the first look on the way it sometimes
  wasn't sure, and then saw a bowl on the counter 21 mm off.
- **What the fingers feel at the rim goes on the robot's map.** Before, the planner had the bowl 13 mm off and knocked it off the counter's edge.
- **Grips with room to close.** Seen only a few mm off, a finger could still meet a wire while closing, and the bowl slipped. The robot now prefers
  grips that work 4 mm too deep or not deep enough, and after a miss takes another one, not nearly the same again.

Still from the simulator: whether the fingers hold the bowl, how far the rack is out, and the shape and number of bowls.

## Hand alone: which placements are any good

`placements.py` lets a bowl settle at each angle and place in five racks, then scores it: share of the inside that the spray reaches in a
straight line, water left standing, whether it stays when the rack is jerked at 0.2 g, and grips that really hold.
Angle: 180 = upside down, 90 = on edge, 0 = the right way up.

| Angle | Spray reaches | Water left | Rim free for the stock hand |
| --- | --- | --- | --- |
| 150 to 180 | 83 to 100% | 3 to 16 mL in the hollow foot, up to 23 mL if exactly level | never |
| 125 to 150 | in between | in between | rarely |
| 100 to 125 | 70 to 85% | none | 65 to 80% of places |
| 75 to 100 | 40 to 60% | none | nearly always |
| under 75 | - | fills up | yes |

So **the rim of an upside-down bowl is not exposed anywhere**: it sits down between the tines, and both the finger that has to go under it and the hand
behind it hit wires. A lean of 10 degrees or so is enough to empty the foot.
The upper rack with its tines folded down holds no bowl on edge.

Three upside-down bowls in a row, 15 to 18 cm apart, taken out one by one by the wide hand alone: 59 of 72.

The spray score is only lines of sight from under the rack, at the best 0.85 for on edge. It knows nothing about pressure, soil or the upper spray arm.

## Tipping a bowl up (`hook.py`)

One hand lifts the rim of an upside-down bowl; then the other hand pinches the rim, or the same hand does once the bowl leans against the tines.
Hand alone, one bowl in the rack, 24 bowls each, every way round tried:

| Lifting with | Other hand takes the rim | Same hand takes it afterwards |
| --- | --- | --- |
| Bare fingertip | 1 of 24 | 1 of 24 |
| 14 mm lip on the side of a finger | 18 | 18 |
| 14 mm lip on the back of a finger | 18 | 19 |
| The same lip on a thin 12 cm tool held in the fingers | 23 | 23 |

The closed fingertips are 36 mm wide and the tines 29 mm apart. That is why the tool does best. For the last column it would have to be put down first,
which isn't simulated.

**With the whole robot** (stock hand, two bowls upside down at random places, onto the counter only), the lip on the side made things worse: 5 of 32 against
14 of 32 without it, by the foot. Mostly there was no way in beside the second bowl. The robot tries each way in a small simulation first, and only
goes ahead with one that works there. The two-handed version isn't possible in the lower rack on `tall_onepost`: its high left hand
gets no lower than 40 cm.

**Does the lip get in the way elsewhere?** (`hook_elsewhere.py`, stock hand.) Not in these runs, one try each:

| Out of the racks to the shelf: dinner plate, side plate, mug, glass, 2 layouts | No lip | Side | Back |
| --- | --- | --- | --- |
| `tall_onepost` | 8 of 8 | 8 of 8 | 8 of 8 |
| `pitch_onepost` | 6 of 8 | 6 of 8 | 6 of 8 |

| Cutlery from the basket into its drawer, one layout of 8 pieces | No lip | Side | Back |
| --- | --- | --- | --- |
| `tall_onepost` | 8 of 8 | 8 of 8 | 8 of 8 |
| `pitch_onepost` | 7 of 8 | 6 of 8 | 8 of 8 |

(Both dishes missed on `pitch_onepost` are glasses out of reach, with and without a lip. A piece of cutlery more or less is chance.)
The wide fingers with the lip on the side put away 7 of 8 (four kinds of dish, one layout, both robots), against 7 of 8 without. The racks were partly full, so a tight full load could still show a problem.

## Run it

```
export MUJOCO_GL=egl
python sim/bowl_placement/robot_bowls.py --robot tall_onepost --bowl bowl_white --hand wide_flat_pads --place down --load --seeds 0
python sim/bowl_placement/robot_bowls.py --place careless            # or edge, down, flat; --hook side
python sim/bowl_placement/robot_bowls.py --robot pitch_onepost --bowl simple --hand wide_flat_pads --place down --load --vision  # by camera
python sim/bowl_placement/robot_bowls.py --hand wide_flat_pads --place plates --vision  # one bowl beside a row of plates
python sim/bowl_placement/placements.py --rack real_lower --bowl bowl_white
python sim/bowl_placement/hook.py --with side --then lean --n 6
python sim/bowl_placement/hook_elsewhere.py --hook side
```

## Not done

A full load with several bowls among plates, unloading the upper rack with the whole robot and the across grip (the hand
alone manages it), and a real test of the friction.
