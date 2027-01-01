# How to put bowls in the dishwasher so that the robot can take them out again

The questions (2026-12-31): which way should a bowl lie so that it gets clean, drains, and above all can be picked up again?
Can one hand tip it up for the other? Would a hook on a finger help?

**Short answer: use the wider hand (18 cm opening, on 25 cm rails: `wide_250`) and lay bowls upside down.** The hand then takes a bowl
across its whole width, and hardly any placement is a problem. With the stock hand (12 cm) no placement is reliable: standing on edge leaves the
rim free to pinch, but the robot can't put a bowl down that precisely. A hook does tip bowls up, but a finger rarely fits between
the wires next to a second bowl, so it isn't worth fitting.

![A bowl on edge with the stock hand at its rim; the wide hand across an upside-down bowl; the lip on a finger under the rim, and lifting](../../docs/img/bowl_placement.jpg)

Except under "By camera", everything here uses the simulator's exact positions of bowls, racks and robot. Finger friction is 1.5 unless it says otherwise (`HOMEBOT_GRIP_MU`). Bowls: the simple 15 cm one and three
scans (`bowl_white`, `bowl_patterned`, `bowl_turquoise`). Rack: the lower one of the realistic dishwasher unless it says otherwise.
Two bowls at a time, not a full load.

Results here with `wide_flat_pads` are of the same hand with its housing still as narrow as the stock one. `wide_250` has the
housing's real width, and did as well.

## Which hand: stock, stock with an add-on, or wider?

Added 2027-01-01. Clips of each way and how it fails: **[README_grips.md](README_grips.md)**.

**Two stock hands, with flat 3 x 5 cm pads and a printed stand in the rack.** They did as well as two wider hands, and better with slippery bowls. Counter, lower rack, 1.55 m shelf on `tall_onepost`,
4 kinds of bowl, layouts 8 to 12, 2 bowls each, so 40 per cell (`hand_batch.sh`, run at 8cf8b8a):

| On the shelf at the end | Friction 1.5 | 0.8 | 0.5 | All, of 120 |
| --- | --- | --- | --- | --- |
| Two stock hands, flat pads, bowls on edge in a printed stand | 35 | 33 | **31** | **99** |
| Wider hands, 18 cm on 25 cm rails, bowls upside down | **40** | **35** | 17 | 92 |
| Wider hand on the low arm, stock hand on the high arm, upside down | **40** | 33 | 17 | 90 |
| Two stock hands, plain fingers, bowls on edge in the stand | 32 | 27 | 29 | 88 |
| Two stock hands, flat pads, bowls on edge between the tines | 17 | 23 | 21 | 61 |
| Two stock hands, plain fingers, bowls on edge between the tines | 24 | 17 | 15 | 56 |

All but one of these bowls lay with the opening far enough down to be washed, except in the last two rows, where 12 and 22 did.

Earlier runs, where the fingers pressed too weakly on thin rims (layouts 1 to 5 unless noted). They are too low for every grip by the rim:

| On the shelf at the end | Friction 1.5 | 0.8 | 0.5 |
| --- | --- | --- | --- |
| Wider hand, 18 cm on 25 cm rails, bowls upside down | 37 | 35 | 16 |
| Fingers bent 3 cm outwards on the stock rails (`far_tips`, 6 to 18 cm), upside down | 34 | 20 | 15 |
| Wider hand on the low arm, stock hand on the high arm, upside down (layouts 3 to 7) | 29 | 28 | 6 |
| Stock hand with flat 3 x 5 cm pads, bowls on edge in a printed stand | 30 | 30 | 15 |
| Stock hand, bowls on edge in a printed stand | 21 | 14 | 4 |
| Stock hand with flat 3 x 5 cm pads, bowls on edge by the rim | 15 | 20 | 13 |
| Stock hand, bowls on edge by the rim | 13 | 17 | 7 |

- On edge, many bowls roll open side up when let go. With the opening still below level, so that they get washed, only 7 of 40 made the trip at friction 1.5,
  with or without the larger pads. With the wider hand all 37 did.
- **Friction** decides the rest for the wider hand. At 0.5 the wider hand loses bowls upwards along their sloping wall while lifting them out of the rack.
  Real pads on wet or greasy glaze haven't been measured.
- The bent fingers can't close on anything thinner than 6 cm, so not on plates or cutlery either. Nearly all their misses are the first step, pulling the bowl to the
  counter's edge by its rim.
- **Both arms squeezing a bowl from outside** (`both_arms.py`): two pads on their own hold, shake (0.2 g) and turn over all four bowls
  with 10 N (2.2 lbf) a side at friction 0.8, and need about 20 N (4.5 lbf) at 0.4. But the arms reach such a grip only at the counter and the shelf: in the upper rack for 2 of
  5,816 random poses, in the lower rack for none of 6,347 (`pitch_onepost`: 3 and 0). The high arm doesn't get down there.
- **A printed stand** that holds a bowl on edge above the tines (`--place stand`): bowls stay in it with the rim free even if set down 1 cm and 6 degrees off.
  Its shape is `stand_rods` in `placements.py`. Nothing has been printed or tried on a real rack.
- **Other chores with the wider hand**: one full mixed load in, 19 of 19, and out, 8 of 8 dishes and 11 of 11 cutlery (layout 21; the stock hand 18 of 18 without
  the bowl, 8 of 8 and 10 of 11). Arm moves for folding without cloth (`adult_fold.py --paper`): T-shirts 3 of 4 and long trousers 7 of 11, against 4 of 4 and 5 of 6 with the stock hands. In three of the five misses the two bulkier hands would overlap by 3 to 11 mm; the other two folds are just short of filled enough, one of them with the stock hands too.

## Whole robot

**Out of the lower rack and onto a 1.55 m shelf** (`robot_bowls.py`, 2 bowls x 4 kinds x 2 layouts x 2 robots = 32 per cell):

| Bowls set down | Stock hand | Wider hand |
| --- | --- | --- |
| Upside down | 13 of 32 | **31 of 32** |
| Carelessly: any way that has the opening below level, anywhere they fit | 14 of 32 | **31 of 32** |
| On edge between the tines, at the best spot for that bowl, up to 1 cm and 6 degrees off | 18 of 32 | 26 of 32 |

Both robots are alike (wider hand: `tall_onepost` 43 of 48, `pitch_onepost` 45 of 48). By how a bowl lay in the end, the stock hand put away 9 of 11 that had rolled open side up,
15 of 22 on edge (85 to 135 degrees), 4 of 25 between that and flat, and 17 of 38 upside down, where
only the foot is left to hold. `bowl_white`, the roundest, is its worst: 2 of 24.

**In and out again**: from standing on the counter, into the rack, and onto the shelf (`--load`):

| | Ends in the rack | Ends on the shelf |
| --- | --- | --- |
| Wider hand, upside down (`roll_over` from `../dishwasher_loading`) | 30 of 32 | **30 of 32**, every bowl that went in |
| Stock hand, on edge | 12 of 16 | 7 of 16 |
| Wider hand, on edge | 10 of 16 | 7 of 16 |

On edge fails while letting go: the bowl turns 10 to 20 degrees in the pinch when it touches the rack, then often rolls open side up, where it
would fill with water. Upside-down bowls stayed 160 to 180 degrees over.

## By camera

Added 2027-01-01: finding the bowls by camera. With `--vision` the robot finds the bowls and its own place with its head camera
(`bowl_eyes.py`; the finder is in `../../robot/vision/bowls.py`), and plans on its own map. Wider hand, both robots, four kinds of bowl, on layouts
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
The wider hand with the lip on the side put away 7 of 8 (four kinds of dish, one layout, both robots), against 7 of 8 without. The racks were partly full, so a tight full load could still show a problem.

## Run it

```
export MUJOCO_GL=egl
python sim/bowl_placement/robot_bowls.py --robot tall_onepost --bowl bowl_white --hand wide_250 --place down --load --seeds 0
python sim/bowl_placement/robot_bowls.py --place careless            # or edge, down, flat; --hook side
python sim/bowl_placement/robot_bowls.py --robot pitch_onepost --bowl simple --hand wide_250 --place down --load --vision  # by camera
python sim/bowl_placement/robot_bowls.py --hand wide_250 --place plates --vision  # one bowl beside a row of plates
python sim/bowl_placement/placements.py --rack real_lower --bowl bowl_white
python sim/bowl_placement/hook.py --with side --then lean --n 6
python sim/bowl_placement/hook_elsewhere.py --hook side
sim/bowl_placement/hand_batch.sh /tmp/hands 4     # which hand, all frictions: 240 runs
sim/bowl_placement/hand_others.sh /tmp/loads 4    # whole loads with plates, cups and cutlery
python sim/bowl_placement/both_arms.py
```

## Not done

A full load with several bowls among plates, unloading the upper rack with the whole robot and the across grip (the hand
alone manages it), and a real test of the friction.
