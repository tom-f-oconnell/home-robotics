# home-robotics

Planning and simulation for a low-cost home robot that folds laundry and loads and
unloads a dishwasher, and that can be taught further tasks, such as clearing a 3D printer's
bed, mopping, or feeding a cat. Nothing here targets real hardware yet.

**Thinking of buying parts?** Start with the [buying guide](BUYING_GUIDE.md): what to order, one step at a time, from a
handheld gripper to the full robot.

## Demos

All in simulation, with the stock AhaRobot unless noted, and with exact positions from the simulator
([what that means](#what-the-results-show-and-what-they-dont)). Moments where nothing moves are cut, and the
speed-up is relative to simulated time.

<table>
<tr>
<td width="50%" valign="top"><img src="docs/clips/load_plate.webp" width="100%" alt="Dinner plate into the lower rack"><br><b>Dinner plate into the lower rack</b> (3x speed)<br>plates: 6 of 6</td>
<td width="50%" valign="top"><img src="docs/clips/load_spoon.webp" width="100%" alt="Spoon into the cutlery basket"><br><b>Spoon into the cutlery basket</b> (4x speed)<br>forks, table knives and spoons: 10 of 12</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/clips/load_knife.webp" width="100%" alt="Chef knife onto the upper rack"><br><b>Chef knife onto the upper rack</b> (4x speed)<br>3 of 3</td>
<td width="50%" valign="top"><img src="docs/clips/load_mug.webp" width="100%" alt="Mug: pushed over, picked up by its base, placed upside down"><br><b>Mug: pushed over, picked up by its base, placed upside down</b> (4x speed)<br>3 of 3</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/clips/load_glass.webp" width="100%" alt="Glass, the same way"><br><b>Glass, the same way</b> (4x speed)<br>2 of 3; the miss toppled in the rack</td>
<td width="50%" valign="top"><img src="docs/clips/load_bowl_upright.webp" width="100%" alt="Upright bowl: turned over at the counter's edge, then carried with both hands"><br><b>Upright bowl: turned over at the counter's edge, then carried with both hands</b> (8x speed)<br>2 of 3; the earlier 16 of 16 relied on a simulator fault, since fixed</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/clips/load_bowl_upside_down.webp" width="100%" alt="Upside-down bowl: slid to the counter's edge, then carried with both hands"><br><b>Upside-down bowl: slid to the counter's edge, then carried with both hands</b> (8x speed)<br>2 of 3; the earlier 16 of 16 relied on a simulator fault, since fixed</td>
<td width="50%" valign="top"><img src="docs/clips/clear_print_bed.webp" width="100%" alt="Clear a 3D printer's bed: sheet off, print into the bin, sheet back, wipe"><br><b>Clear a 3D printer's bed: sheet off, print into the bin, sheet back, wipe</b> (15x speed)<br>5 of 6 room layouts pass every check; this is layout 3</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/clips/fold_towel.webp" width="100%" alt="Fold a towel in half"><br><b>Fold a towel in half</b> (1x speed)<br>one simulated run; the fold comes out creased</td>
<td width="50%" valign="top"><img src="docs/clips/fold_shorts.webp" width="100%" alt="Fold short trousers in half"><br><b>Fold short trousers in half</b> (1x speed)<br>passed in all 14 runs of 5 garments with the current code; this is garment Seen_3 on the taller-lift robot</td>
</tr>
</table>

The motions are scripted, not learned. In the two folding clips the arms follow their
planned path exactly and the simulator doesn't check motor strength or grip force. The shorts are doll-sized (LeHome's garment).

## What the results show, and what they don't

Two separate questions decide how much a result here says about a real robot:

- **Does the robot do the grasping?** Yes, in every result below. It drives up, closes its fingers and holds
  the thing by friction. Nothing is attached to the hand. (An early floating gripper that did attach things is only used to test
  the scenes.) Finger friction is assumed: mostly 1.5, as for rubbery pads, and 0.61 for folding.
- **Does it find things by itself?** Mostly not yet. With **exact positions** the simulator tells the robot where things
  are. **Found by camera** means it works that out from its own simulated cameras, with their errors.

So a result with exact positions shows that the arms, hands and motions can do the job, not that the robot could do it unaided.
Loading dishes, unloading them and putting cutlery away have been tried both ways. Counts are for both one-post robots together
(`tall_onepost` and `pitch_onepost`, [below](#candidate-modifications-and-their-parts-bom)) unless noted:

| Task | Exact positions | Found by camera |
| --- | --- | --- |
| [Load a full counter of dishes](sim/dishwasher_loading/README.md#from-a-full-counter-with-the-robot-sliding-the-racks-itself) into the realistic dishwasher | 152 of 170 dishes (older code) | **151 of 164**, and 38 of 40 on a layout not used for fixes |
| [Unload dishes](sim/design_study/README.md#from-a-shut-dishwasher-with-the-cutlery---door---cutlery) from a shut dishwasher onto high shelves | 96 of 96 | **155 of 164** on four unused layouts; 4 of the misses had no room left on the shelf, 3 came from a fault fixed since |
| [Bowls, counter to lower rack and out to a high shelf](sim/bowl_placement/README.md#by-camera), two at a time, wide fingers | 30 of 32 | **29 of 32** on other layouts; 16 of 16 taken out when they lay carelessly |
| [Put cutlery away](sim/design_study/README.md#the-robot-opens-the-drawer-and-finds-the-cutlery-itself---vision) in the right drawer slots | 56 of 60 | **88 of 116** on four unused layouts, mostly missing teaspoons. With a [slotted, sorted basket](sim/design_study/README.md#a-slotted-basket-for-teaspoons---insert-3---sorted---wells-2026-12-31) **94 of 104** on three others, against 78 without, and the robots can [load it that way](sim/design_study/README.md#without-slots-in-the-basket-and-loading-the-slotted-one-2027-01-01): 116 of 120 |
| [Put one cup of detergent in the washer](sim/detergent/README.md#found-by-camera---eyes-2027-01-01), from a jug with a push-button tap | 13 of 14 runs (older code) | **12 of 12** on new layouts |
| [Start and reopen the dishwasher](sim/dishwasher_cycle/README.md#by-camera) | 16 of 16 runs | **5 of 5** on unused layouts, where the robot also works out its own position; 8 of 10 before the last fixes |
| [Fold doll-sized garments](sim/laundry_folding/README.md) | 58 of 66: all shorts and long trousers, 19 of 22 long tops, 5 of 10 short tops. **Unconfirmed:** a simulator fault, see below | not tried |
| [Fold clothes in Tom's sizes](robot/vision/README_garments.md), checked without cloth (the arms' moves, not how cloth behaves). No valid run on simulated cloth yet | 42 of 42: shorts, long trousers, T-shirts (trousers and shorts mostly on older code) | **41 of 42** |
| [Put folded clothes in drawers](sim/clothes_storage/README.md) | 53 of 60 by pulling the fold to the table's edge, with 12 cm wide jaws; 6 of 10 with a tray (new dressers) | partly: it looks for the right drawer and a free spot, but the simulator names the clothes and says where the garment is |
| [Clear a 3D printer's bed](docs/task-learning.md) (stock robot) | 5 of 6 layouts | not tried |
| [Mop a room](docs/new_tasks/wetjet_mopping.md) | 8 of 8 runs, covering 52 to 69% of the open floor | not tried |
| [Refill the cat's water and dry food](docs/new_tasks/water_and_dry_food.md) | 12 of 12 runs | not tried |
| [Serve wet cat food](docs/new_tasks/wet_food.md) | 10 of 11 runs; the miss passed after a fix | not tried |
| [Clean the litter box](docs/new_tasks/litter_box.md) | 6 of 8 runs | not tried |
| [Clear the floor for a vacuum](docs/new_tasks/clear_floor.md) | 7 of 12 runs pass every check; 68 of 72 things with a home got there (new rooms) | **3 of 8** pass every check in four unused rooms, all three in the last two rooms after more fixes; floor clear in 7 of 8 |
| [Play with the cat](docs/new_tasks/cat_play.md) | 6 of 12 runs | not tried; the cat's position is made noisy and late |

- **The two columns aren't a clean comparison.** For loading, the exact runs came before some cup and bowl fixes, and used partly
  other layouts. For cutlery, the camera runs also moved the arm differently.
- **The simulator still helps the camera runs.** Loading: it gives the positions of the robot, counter and racks, the obstacles to plan
  around, and drops false sightings. Cutlery: whether a piece is held and how it sits in the hand. The dishes and
  the chef knife in those cutlery runs had exact positions. Unloading: the positions of the robot and racks, where a dish is once
  it's out of the rack, and whether it is held. With `--localize` the robot works out its own position and that of the
  dishwasher, counter, shelves, knife block and cutlery organiser by itself ([results](robot/vision/README.md#finding-itself-the-dishwasher-and-the-knife-block---localize)): it puts away 63 of 64 dishes and loads 96 of 103 pieces, against 60 of 64 and 92 of 103 when told (one run each). With later fixes to bowls and plates it loads 99 of 103. It is off by default. In all of them, the robot knows the shapes of the things beforehand, and for loading what is in the load.
- **Folding scores are unconfirmed.** On 2026-12-31 I found that the simulated layers of cloth passed through each other, loaded cloth stretched too far, and
  the fingers held a stack far too weakly. It is fixed, but every garment has to be folded again. How much cloth sticks to cloth is still a guess.
- **Putting clothes away:** those garments can't unfold or crumple. On simulated cloth, pulling a finished fold along the table didn't work, which is
  why there is a tray.
- **Water, litter, wet food and the cat are simplified.** Each write-up lists what is faked.
- Most counts are one run per layout, and some layouts were also used while fixing the code.

How the camera part works: [robot/vision](robot/vision/README.md).

## Layout

| Path | What |
| --- | --- |
| `robot/aharobot/` | Simulated AhaRobot (URDF + MuJoCo MJCF), shared by every task, with an optional [motion planner](robot/aharobot/README.md#motion-planning-planningpy-optional) |
| `robot/vision/` | [Finding dishes with the robot's head camera](robot/vision/README.md), with simulated camera faults |
| `robot/mapping/` | [Mapping a home](robot/mapping/README.md) the robot has never seen, finding itself in it, and finding what the chores need, for both robots |
| `robot/cad/` | CAD of the new arms and the [handheld gripper's handle](robot/cad/handheld/README.md), and the robot pictures below |
| `sim/laundry_folding/` | Cloth folding with AhaRobot in Newton (NVIDIA GPU, or CPU for small tests). A second route with LeHome (Isaac Sim, RTX GPU) is set up but not run |
| `sim/dishwasher_loading/` | Dishwasher loading, single dishes and whole loads, with exact positions or cameras (MuJoCo, CPU is fine) |
| `sim/dish_unloading/` | The kitchen, dishes and dishwashers the dish tasks share, and learning which cupboard or drawer spot is for what |
| `sim/design_study/` | Comparing robot designs, and unloading the dishwasher with the robot: dishes to high shelves, cutlery to its drawer (MuJoCo, CPU is fine) |
| `sim/dishwasher_cycle/` | Starting the dishwasher (racks in, detergent pod, door, start button) and opening it again |
| `sim/bowl_placement/` | How to put bowls in the racks so that the robot can take them out again, and a hook to tip them up, for both robots (MuJoCo, CPU is fine) |
| `sim/grasp_model/` | NVIDIA's GraspGen-X grasps on our dishes, compared with the hand-written ones (CPU is fine) |
| `sim/clothes_storage/` | Pairing socks from a picture, learning what is kept in which drawer, and putting folded clothes there (MuJoCo, CPU is fine) |
| `sim/houses/` | [Whole furnished houses](sim/houses/README.md) with junk on the floor, for testing the mapping (MuJoCo, CPU is fine) |
| `sim/clear_floor/` | Picking loose things up off the floor for a robot vacuum, putting them away, and putting the rest back, for both robots (MuJoCo, CPU is fine) |
| `sim/print_bed/` | A Prusa MK3S with its magnetic sheet, a stuck print, a bin and a wiping pad (MuJoCo, CPU is fine) |
| `sim/cat_play/` | A living room with a wand toy and a made-up cat, for [playing with the cat](docs/new_tasks/cat_play.md); the cat and the rules that keep the robot safe around it (`homebot/animals.py`) can be added to any scene |
| `sim/litter_box/` | A litter corner with a covered box, scoop and small trash can with a drawstring bag, for [cleaning the litter box](docs/new_tasks/litter_box.md) |
| `sim/cat_feeding/` | A sink, tap, pitcher, dry food dispenser and bowls on the floor, for [refilling the cat's water and dry food](docs/new_tasks/water_and_dry_food.md) on both robots (MuJoCo, CPU is fine) |
| `sim/cat_wet_food/` | Opening a can and [serving wet food](docs/new_tasks/wet_food.md), on both robots (MuJoCo, CPU is fine) |
| `sim/mopping/` | [Mopping a room with a Swiffer WetJet](docs/new_tasks/wetjet_mopping.md), on both robots (MuJoCo, CPU is fine) |
| `sim/power/` | Battery energy and peak power of the dishwasher chores, for both robots, with a suggested battery and charging dock |
| `sim/base_rolling/` | What the wheels can cross: thresholds, rugs and uneven floor, for both robots (MuJoCo, CPU is fine) |
| `sim/carrying_tray/` | A carrying tray on the base, lifting a detergent jug onto it, and the storage heights that work, for both robots (MuJoCo, CPU is fine) |
| `sim/detergent/` | One dose of detergent: press the jug's tap, carry the cup, pour it into the washer, for both robots (MuJoCo, CPU is fine) |
| `homebot/` | Learning new tasks: skill library, house tool list, run recorder and reports, MCP server for an LLM |
| `homebot/practice/` | Grasp practice for the robot with laundry and dishes: self-resetting sessions, recording, learning from the recordings, 3D scans of dishes |
| `tests/` | Fast tests for `homebot/` and the robot models (`python -m pytest tests -q`) |
| [`BUYING_GUIDE.md`](BUYING_GUIDE.md) | What to order, one step at a time, with links, sizes and totals |
| `docs/` | Setup notes and design decisions ([how the robot learns a new task](docs/task-learning.md)) |

## Robot

[AhaRobot](https://aha-robot.github.io/) ([paper](https://arxiv.org/abs/2503.10070)):
wheeled base, two arms each on its own vertical lift, parallel grippers, pan/tilt head.
Its hardware files are GPL-3.0 with a non-commercial restriction, see [the note there](robot/aharobot/README.md#license).

### What the two candidate robots look like

Neither is chosen yet. Orange parts are new or changed; the rest is AhaRobot as published.
Prices and parts are in the next section.

![Both candidate robots, with sizes](docs/img/robot_candidates.png)

| | Modification 1 (`tall`) | Modification 2 (`pitch`) |
| --- | --- | --- |
| **Weight, battery and computer included (est.)** | **about 55 kg (121 lb)** | **about 53 kg (117 lb)** |
| Base on the floor | 65 x 55 cm | 65 x 55 cm |
| Turning on the spot, base alone | 1.23 m circle | 1.23 m circle |
| Width in the ready pose | 91 cm, elbows out | 55 cm, arms folded over the base |
| Height | 1.88 m | 1.53 m, arms can go higher |
| Deepest the empty hand gets past the front of a 1.55 m shelf (simulated) | 27 cm | 30 cm |
| Same for a 1.83 m shelf | can't reach it: the hand stops at 1.73 m | 17 cm |
| Same with one arm on a 45 cm post (`tall_onepost`, `pitch_onepost`), 1.55 m / 1.83 m | 29 / 29 cm | 33 / 33 cm |

For reference, **stock AhaRobot weighs 51 kg (112 lb)**, by its paper, with its battery, computer
and power station. The two estimates start from that, and could be off by about 3 kg (7 lb):
modification 1 adds longer lifts (+2 kg) and column braces (+2 kg), and modification 2's arms
are 1.6 kg heavier as a pair. A 45 cm post under an arm adds about 1 kg (2 lb).

The base is the published one: two driven wheels in front (139 mm hub motors), two casters
behind, a 3030 aluminium frame and a box for electronics. The computer and the battery or
power station aren't drawn, and would sit on the frame.

![From above, with the circle needed to turn](docs/img/robot_footprint.png)

**Reaching into the same high cupboard.** Shelves at 1.55 and 1.83 m, 35 cm deep, in a
cupboard set back 30 cm from the edge of a 0.90 m counter. Each hand is as deep as a search
could get it (blue) without touching anything, by driving straight in.

![Front and side views of both robots reaching into a cupboard](docs/img/robot_deepest.png)

The new arms bend up from a low shoulder, so they get onto the second shelf with a column 35 cm
shorter. The stock arms stay level and can only work below the top of their lift. On a shelf
both can reach, the depth is nearly the same. A 45 cm post between one lift and its arm
gets both robots onto the second shelf:

![The same, with one arm on a 45 cm post](docs/img/robot_deepest_posts.png)

The arm on the post can't go as low any more, so the other arm stays without one, for the
dishwasher. Here one hand is on the 1.83 m shelf and the other in a pulled-out lower rack
(blue-grey: the open door and the rack):

![One hand on the high shelf, the other in the dishwasher rack](docs/img/robot_both_hands.png)

These are limits for an empty hand, tilted up to 30 degrees. With a dish in the hand it is
less: see the dish trials in the next section.

![Raising a hand and driving in to the 1.55 m shelf](docs/img/robot_reach.gif)

**Cameras.** The head and both wrist cameras are where AhaRobot has them. The one low on the
front of the base is my assumption, for driving. How wide each one sees is an estimate. `HOMEBOT_HEAD=oakd` puts Tom's OAK-D on the head instead:
[how it compares](robot/vision/README.md#with-the-oak-d).

![Where the cameras are and what they see](docs/img/robot_cameras.png)

**Optional carrying tray, for either robot.** A deck behind the lifts with a wing on each side of them, no wider than the robot; about $75 and 3 kg (est.),
not in the parts lists. Shown with two measuring cups of detergent, which the robot fills at a jug with a push-button tap: [sim/detergent](sim/detergent/README.md).
Drawing, cut list, and what else it carries: [sim/carrying_tray](sim/carrying_tray/README.md).

![Both robots with the tray](docs/img/robot_tray.png)

Any simulated task can use either robot: see
[choosing a robot](robot/aharobot/README.md#choosing-a-robot). The pictures are drawn from
the same models with [cad-render](https://github.com/tom-f-oconnell/cad-render) and
[cad-build](https://github.com/tom-f-oconnell/cad-build): see [robot/cad](robot/cad/README.md).
The new arms are a concept, with estimated brackets.

## Candidate modifications and their parts (BOM)

Nothing here is decided, and both modifications stay in development. The robot has to suit
an unknown future kitchen, so the target is a range: a first shelf from 1.40 m (the usual US
[54 in cabinet bottom](https://bobvila.com/articles/upper-cabinet-height)) to 1.55 m (6 in
higher), and a second shelf up to 1.83 m. Details: [sim/design_study/README.md](sim/design_study/README.md).

| Option | Parts | Landed in the US (est.) | Column height | Dishes onto shelves at 1.40 / 1.55 / 1.68 / 1.83 m | Into the simple dishwasher, one at a time | Dishwasher to a 1.55 m shelf |
| --- | --- | --- | --- | --- | --- | --- |
| Stock AhaRobot | $990 | $1.5k to $1.7k | 1.53 m | none at 1.40 m | 29 of 30 | can't reach the shelf |
| 1. Lift 35 cm taller | about $1.12k | $1.7k to $1.9k | 1.88 m | 5 / 2 / 0 / 0 of 5 | not rerun | not run |
| **1 + a 45 cm post under one arm** (`tall_onepost`) | **about $1.14k** | **$1.8k to $2.0k** | 1.88 m | **15 / 15 / 15 / 15 of 15** | **29 of 30** | **25 of 25** |
| 2. New arms | $2.1k to $2.6k | $3.0k to $3.3k | 1.53 m | 5 / 4 / 3 / 0 of 5 | 19 of 30 | not run |
| 2 + a 45 cm post under one arm (`pitch_onepost`) | $2.1k to $2.6k | $3.0k to $3.3k | 1.53 m | 14 / 14 / 14 / 14 of 15 | 19 of 30 | 25 of 25 |

All simulated: dinner plate, side plate, bowl, mug and glass, one at a time from the counter
onto an empty shelf, and 10 item types in 3 layouts into the dishwasher. The robot grasps everything
itself, but everything in this table used exact positions from the simulator, not a camera. The last column is the same five dishes in 5 layouts:
the low arm takes one out of the rack and sets it on the counter, and the high arm puts it on
the shelf (cups and bowls stay upside down). In the
[realistic dishwasher](sim/dish_unloading/README.md) that worked 14 of 15 times on `tall_onepost` and 13 of 15 on `pitch_onepost`.

**Unloading a whole load**, starting from a shut dishwasher (exact positions, two layouts not used while fixing the code, simple and realistic dishwasher):
the robot opens the door, moves the racks, and puts the cutlery and chef knife away in the same run. In 8 runs, 4 per robot, it put away
all 96 dishes, 56 of 60 pieces of cutlery and 8 of 8 chef knives, in 39 to 61 simulated minutes a run. The simulator opened the cutlery drawer there.
In 8 more runs the robot opened and shut that drawer itself and found the cutlery with its wrist camera, with 50 of 60 pieces put away).
When it also finds the dishes in the racks with its head camera, it shelves 155 of 164 dishes in 16 more loads on four unused layouts and puts 88 of 116 pieces of cutlery
in their slots. The chef knife reached its block 5 of 8 times, and 7 of 8 after the search was improved. Naming each piece again in the hand didn't help the
cutlery ([details](sim/design_study/README.md#telling-similar-cutlery-apart-2026-12-31)). A slotted basket, loaded one kind per compartment and with a 3 cm insert under
the teaspoons, did: 94 of 104 pieces against 78, and 28 of 32 teaspoons against 18, cutlery only ([details](sim/design_study/README.md#a-slotted-basket-for-teaspoons---insert-3---sorted---wells-2026-12-31)).

**Loading a whole load** from a full counter into the realistic dishwasher, finding the dishes with its two cameras: 75 of 82 dishes with `tall_onepost`
and 76 of 82 with `pitch_onepost`, so the new arms' 19 of 30 above, from older code, no longer sets them apart. Three of the four loads used 18 cm fingers.
Most misses are plates with no free place left ([details](sim/dishwasher_loading/README.md#full-mixed-loads-in-one-run)).

- **The post** is a piece of aluminium profile between one lift carriage and its arm. That arm
  works 45 cm higher and does the shelves. The other arm stays low for the dishwasher. With
  posts on both arms, neither gets low enough, and dishwasher loading fell to 8 of 30 with the
  stock arms. The shoulder has to sit 3 cm further out to pass the head's mount. That arm can't
  reach the floor, and nobody has designed the bracket yet.
- **Doors:** US interior doors are usually [80 in (2.03 m) high](https://www.bobvila.com/articles/standard-size-for-doors),
  so a rigid column can grow only about 10 cm past 1.88 m. The same reach without a post needs
  a 2.33 m column. With the lifts down, the post adds no height.
- **A two-stage lift** would also fit through doors. A standing-desk frame with 65 cm of travel
  is [$359](https://desktronic.com/products/homepro-standing-desk-frame), so it costs far more
  than a post (about $20, est.) and adds weight.
- **Tipping** (`sim/design_study/tip_over.py`): with 30 kg of battery and computer low in the
  base, no option tips standing still with both arms stretched out, holding 1.5 kg each. With
  the arms up like that, braking harder than about 2.3 m/s² would tip it, so it should drive
  slowly or lower its arms first. Without that weight in the base, it's at the point of tipping.
- **What the new arms do better:** they put cups 16 to 28 cm deep on a shelf, against 9 to 16 cm.

Stock AhaRobot costs about $990 without the computer, by its own
[parts list](https://aharobot.readthedocs.io/en/latest/get_parts.html) (7,132.57 RMB).
The tables below list only what changes. Prices were checked on 2026-12-29. RMB prices
are converted at 7.2 RMB per USD, the rate that parts list uses. "Est." means I could
not confirm a price for that exact part. No table includes shipping, sales tax or import
duties, and the Taobao parts need a forwarding agent outside China.

**The landed costs above** leave out a computer and sales tax. They assume 40% duty on
Chinese parts (my reading of the [current layers](https://chinalandedcost.com/import-duty-from-china-to-us/);
the exact rate depends on each part's customs code) and $200 to $400 of freight (a guess).
Both modifications include the [base drive parts](#base-drive-for-either-robot-about-66) below, in parts and landed costs.
The [suggested bigger battery, charger and dock](sim/power/README.md) are not included and add about $405. Reusing the 6374 motor saves almost nothing,
because each lift already comes with a stepper.

**Existing open-source arms instead of our own:**

- [reBot B601-DM](https://github.com/Seeed-Projects/reBot-DevArm): 1.5 kg, 77 cm reach, with
  published CAD. Its [structure kit](https://www.seeedstudio.com/reBot-Arm-B601-DM-Body-Structure-Kit-p-6753.html)
  is $202.80, and 3 DM-J4340P and 4 DM-J4310 motors add about $1,025 at the seller used below,
  so about $1.2k per arm. That is well over our own design's cost.
- [AM-ARM200](https://github.com/liyiteng/AM-ARM): about $243 in parts per arm, 1 kg and 52 cm
  claimed, on Feetech servos. Cheap, but it's young, and the payload leaves little margin.
  Not simulated here.

<a id="base-drive-for-either-robot-about-80"></a><a id="base-drive-for-either-robot-about-66"></a>

### Base drive, for either robot (about +$65)

One ODrive board drives both front wheels: it has two motor channels, one per hub motor. The rear casters turn
freely. AhaRobot's list has the two HB-139 hub motors, their forks, an ODrive 3.6 (voltage version not stated), jumper wires for the
hall sensors, power wire, XT30 plugs and an emergency stop. These parts are added or swapped, and are in the totals above.
Prices were checked on 2026-12-30.

| Part | Qty | Unit | Subtotal | Price status |
| --- | --- | --- | --- | --- |
| [Makerbase XDrive 3.6, 56 V](https://www.newegg.com/p/2TP-005J-00J22), a copy of the ODrive 3.6 | 1 | $65.73 | $66 | Listed, from a saved copy of the page; ships from China |
| [CANable USB to CAN adapter](https://www.walmart.com/ip/CANable-USB-to-CAN-Module-CAN-Debug-Adapter-CAN-Bus-Analyzer-Debugging-Assistant-Non-Isolated-Version/10381457312) | 1 | $12.49 | $12 | Listed; the page doesn't say it supports SocketCAN, which the software needs, so check first |
| [Fuse holder](https://powerwerx.com/maxi-inline-fuse-holder-8-gauge-red) and [40 A fuse](https://powerwerx.com/40-amp-maxi-fuse), at the battery | 1 | $14.48 | $14 | Listed |
| [22 nF, 50 V ceramic capacitors, Vishay K223K15X7RF5TH5](https://www.digikey.com/en/products/detail/vishay-beyschlag-draloric-bc-components/K223K15X7RF5TH5/286719), one from each hall wire to ground (6 used) | 10 | $0.17 | $2 | Listed |
| USB cable from the computer to the CAN adapter, 1 m. The page doesn't say which plug it has, so buy this after it arrives | 1 | $4 | $4 | Est. |
| Ferrules for 14 AWG wire (6, one per motor wire) and 1/4 in heat shrink. Any hardware store | 1 set | $5 | $5 | Est. |
| **Added** | | | **$103** | |
| Optional: [ST-Link V2 programmer](https://www.adafruit.com/products/2548), to put firmware 0.5.6 on the board | 1 | $14.95 | not added | Listed. Not needed with a J-Link, which Tom has |

| Stock part no longer needed | Qty | Unit | Subtotal |
| --- | --- | --- | --- |
| ODrive 3.6 (275.99 RMB) | 1 | $38.33 | $38 |

**Net: about +$65.**

- **Why 56 V:** a 24 V board [shuts off above 25.7 V](https://github.com/odriverobotics/ODrive/blob/fw-v0.5.6/Firmware/MotorControl/odrive_main.h),
  and 24 V lithium batteries are mostly above that. Tom's own ODrive is the 24 V version, so it can't run from the robot's battery.
- **CAN adapter:** AhaRobot's [driver for the base](https://github.com/hilookas/astra_controller/blob/main/astra_controller/base_controller.py)
  talks to the ODrive over CAN (`can0`), and its device rules name a CANable, but the parts list has no adapter. USB is only used for setup.
- **Capacitors:** ODrive's [hub motor guide](https://docs.odriverobotics.com/v/0.5.5/hoverboard.html) recommends them; AhaRobot doesn't mention them.
- **Brake resistor:** not a separate line. The copy's [manual](https://manuals.plus/ae/1005007495795042) shows a resistor and a USB cable in the kit, though the seller's page doesn't list the contents.
  AhaRobot doesn't switch one on: it lets up to 5 A flow back into the battery when braking. The battery must accept that, also when full.
- **Firmware: put the open-source ODrive 0.5.6 on the copy**, which ships with 0.5.1. Not tested by us.
  - *Has it been done?* Yes, on this Makerbase 56 V model, [with an ST-Link](https://github.com/odriverobotics/ODrive/issues/758). Updating over USB
    with a recent `odrivetool` [stops with "Could not determine hardware version"](https://discourse.odriverobotics.com/t/unable-to-upgrade-odrive-3-6-56v-from-0-5-1-to-0-5-6-with-odrivetool/13756).
  - *How:* [step by step, with a J-Link or an ST-Link](docs/odrive-firmware.md), including wiring, a backup of the original firmware, a check
    that shows beforehand if the official file will start, and how to go back.
  - *What AhaRobot uses from it:* setting the wheel position to zero and the control gains over CAN, and wheel positions sent without asking. It can work on 0.5.1
    (`use_legacy_v0_5_1`), but then the position isn't zeroed when the software starts, while its first target is zero.
    From reading the code, restarting only the software could make the base drive back towards where the board was switched on. So 0.5.6 is worth having.
  - *Buy the two-motor "XDrive 3.6", not the "S" or "Mini"*, which drive one motor. Flipsky and Sequre sell an "ODESC 3.6" for $60, but one
    [stopped responding after an ODrive update](https://discourse.odriverobotics.com/t/flipsky-odesc-3-6-firmware-lost/7560), and I found no report of 0.5.6 on it.
  - *Building our own* isn't worth it: ODrive's [open board files](https://github.com/odriverobotics/ODriveHardware) go up to v3.5, with about 180 parts, 28 of them power
    transistors on 4 layers. A few assembled boards would cost an estimated $150 to $300, plus testing.
- **Emergency stop:** the stock switch's current rating isn't given. If it's below about 20 A it should switch a relay (about $15, est., not included) instead of the motor current.

### Modification 1: lift 35 cm taller, and wider fingers with flat pads (about +$95, robot about $1.15k)

Keeps the stock arms. The gripper reaches the front of a shelf at 1.40 m instead of
none, and about 1.50 m pointing down (est.) instead of 1.15 m. The fingers are optional:
the stock gripper did every shelf test above, and wider ones mostly help with loading realistic bowls
(below). With the lift alone the change is about +$65, and the one-arm post adds about
$20 (est.: 45 cm of 4040 profile and brackets).

| Part | Qty | Unit | Subtotal | Price status |
| --- | --- | --- | --- | --- |
| [GT45 belt slide module, 1,550 mm travel, with 57115 stepper and photoelectric switch](https://item.taobao.com/item.htm?id=802774996256) (same listing as stock, longer) | 2 | $106 | $212 | Est.: the 1,200 mm one is 615 RMB; I scaled the slide's 510 RMB by length |
| Brace for the taller columns: [3030 profile](https://www.jlcfa.com/serial/1874267829433.html), about 1.2 m, with brackets | 2 | $12 | $24 | Est.; may not be needed |
| [MGN7C rail, 250 mm, 2 carriages](https://detail.tmall.com/item.htm?id=692620394964) (stock listing, longer rail), for at least 17 cm of opening | 4 | $6.30 | $25 | Est.: the 200 mm one is 37.8 RMB |
| [Silicone sheet, 40A, 1/8 in, adhesive back, 6 x 6 in](https://www.zoro.com/zoro-select-silicone-rubber-sheet-w-adhesive-40a-18t-x-6w-x-6l-bulk-rs-s40-227/i/G2416208/), for finger pads | 1 | $19.99 | $20 | Listed price, from a copy of the page saved in October |
| Printed fingers and a longer gear rack: part of a [PETG-CF spool](https://item.taobao.com/item.htm?id=711223264671) | 1 | $5 | $5 | Est. |
| **Added** | | | **$286** | |

| Stock part no longer needed | Qty | Unit | Subtotal |
| --- | --- | --- | --- |
| GT45-1200 slide module with stepper and switch (615 RMB) | 2 | $85.42 | $171 |
| MGN7C2R200 rail slider (37.8 RMB) | 4 | $5.25 | $21 |
| **Removed** | | | **$192** |

**Net: about +$95.** Of that, about $65 is the lift and $30 the fingers.

#### What the wider fingers take on the real hand

Checked against AhaRobot's published hand parts (`Effector`, `Finger`, `Rack`, `Gear` and the MGN7C rail in
Astra_Hardwares); not drawn or built. To go from 12 to 18 cm, each finger travels 9 cm instead of 6:

- **Rails:** both fingers' carriages (23 mm long) share a 200 mm rail. 18 cm of opening needs about 23 cm, so a 250 mm
  rail, and a longer mount for it on the printed hand.
- **Gear racks:** 94 mm long now, about 125 mm for the extra travel. Printed, like the mount and the pads' backing.
- **Servo:** the printed gear is 30 mm across, so 9 cm is about one full turn (est. 370 degrees). The servo's normal position mode
  stops at 360, so it needs its [multi-turn mode](https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation)
  or a gear about 2 mm larger, which costs about 7% of the grip force.
- **Cost:** about $30 a robot (rails $4 more than stock, pads $20, printing $5), included above.
- **Weight at the wrist:** about 40 g more per hand (est.: rails 20 g, pads and backing 15 g, racks 5 g).
- **Drawback:** opened wide, the hand is at least 5 cm wider, which matters between dishes in a rack.

In simulation it lets one hand load the realistic bowls (36 of 40 on each design); the stock hand managed 1 of 3 on
`tall_onepost` and none on `pitch_onepost`. Plates come out the same. Cups load with either hand when they're gripped
from the side and the wrist rolls them over, so bowls are the reason to change the fingers. Clothes give no clear reason either way: on hal the wide pads carried
7 of 12 folded towels and the stock fingers 5 of 12 ([run](docs/runs/release_1229/README.md)), and in the simpler drawer simulation the stock
fingers put away 45 of 60 garments and the pads 39 of 60; both gaps could be chance. With at least the extra 40 g and
at most 37 N per finger instead of 40 N, bowls and cups still load (4 bowls and 2 to 4 cups per design, one try each; see "Bowls with one
hand" in [the loading README](sim/dishwasher_loading/README.md)).

### Modification 2: arms that swing up and down (about +$1.0k to $1.5k, robot about $2.1k to $2.6k)

Keeps the stock base, both lifts and the stock grippers, and replaces each arm's
sideways-swinging shoulder and elbow. This is the arm in `robot/aharobot/aharobot_pitch.xml`.
In simulation it reaches 10 of 12 cupboard spots (stock: 0) and holds 1 kg at full reach.

| Part | Qty | Unit | Subtotal | Price status |
| --- | --- | --- | --- | --- |
| [Damiao DM-J4340-2EC, V4, 24 V](https://aifitlab.com/collections/damiao/products/damiao-dm-j4340-2ec-servo-motor): shoulder, elbow and wrist pitch on each arm | 6 | $155 | $930 | Listed "from" price; the page doesn't show whether V4 costs more |
| [Damiao DM-J4310-2EC, 24 V](https://aifitlab.com/collections/damiao/products/damiao-dm-j4310-2ec-v1-1-servo-motor): shoulder yaw | 2 | $125 | $250 | Listed "from" price |
| [Damiao USB to CAN module](https://aifitlab.com/collections/damiao/products/damiao-usb-to-can-canfd-module) | 1 | $15 | $15 | Listed |
| [Damiao power adapter board](https://aifitlab.com/collections/damiao/products/damiao-power-adapter-board) | 2 | $5 | $10 | Listed |
| [Damiao motor connection cable](https://aifitlab.com/collections/damiao/products/damiao-motor-connection-cable) | 8 | $1.50 | $12 | Listed |
| [HTD 5M pulleys, 20 and 40 teeth](https://www.ebay.com/itm/166856313778), for the 2:1 belt at each shoulder | 4 | $8.36 | $33 | Listed, from a copy of the page saved in November |
| [HTD 5M closed belt, 15 mm wide](https://www.mcmaster.com/product/7939K15/) | 2 | $10 | $20 | Est.; length depends on the bracket design |
| [2040 profile, 280 mm](https://www.jlcfa.com/serial/2021388190883.htm), forearm | 2 | $0.90 | $2 | Est.: the 300 mm one is 6.87 RMB |
| Shoulder shafts, bearings and screws | 1 set | $30 | $30 | Est.; not designed or sourced yet |
| [PETG-CF spool](https://item.taobao.com/item.htm?id=711223264671) for the new brackets | 1 | $9.44 | $9 | Stock list price, 68 RMB |
| **Added** | | | **$1,312** | |

| Stock part no longer needed | Qty | Unit | Subtotal |
| --- | --- | --- | --- |
| Feetech STS3215 servo (110 RMB). Stock uses 26; this arm keeps 6: roll and gripper on each arm, and 2 in the head | 20 | $15.28 | $306 |
| 2040 profile, 200 mm, stock forearm (4.62 RMB) | 2 | $0.64 | $1 |
| AXK2035 thrust bearing (1.6 RMB), probably; they sit in the sideways-swinging joints | 8 | $0.22 | $2 |
| Printed shoulder and elbow motor mounts and wrist yaw part | | | not priced |
| **Removed** | | | **$309** |

**Net: about +$1,000**, which with the base drive parts puts the robot at about $2.1k.

- From a US storefront that says duties are included, the same motors cost more:
  [DM-J4340](https://openelab.com/products/damiao-brushless-servo-dm-j4340) $209.99 to $222.99,
  [DM-J4310](https://openelab.com/products/damiao-brushless-servo-dm-j4310) $162.99 to $174.99
  and the [USB to CAN FD module](https://openelab.com/products/damiao-brushless-servo-usb-fdcan) $31.99.
  That makes the net about +$1,430 to $1,530, so the robot is about $2.5k to $2.6k.
- Sellers disagree on the V4 DM-J4340's rated torque: 12 N·m or 14 N·m. The simulation
  assumes 12.
- The shoulder yaw motors ($250) can't simply be dropped: without them no dish got onto the
  shelf in simulation. Still open: whether both arms should share one lift. The wider fingers from modification 1 can be added
  to this one for about $30.

### For folding clothes, on either robot: silicone on the fingers' inner faces (about +$16)

Not in the totals above. The same part fits both designs, because both can keep the stock fingers.

**Don't buy it yet.** The reason for it is that stickier cloth slipped out of plain fingers in the simulation, and faults found on
2026-12-31 put that in doubt (`sim/laundry_folding/README.md`). It waits for new runs, and for a measurement of how much real cloth sticks to cloth.

| Part | Qty | Unit | Subtotal | Price status |
| --- | --- | --- | --- | --- |
| [Silicone sheet, 40A, 1/16 in, adhesive back, 6 x 6 in](https://www.zoro.com/zoro-select-silicone-rubber-sheet-w-adhesive-40a-116t-x-6w-x-6l-bulk-rs-s40-226/i/G2416183/), enough for all four fingers with spares | 1 | $15.69 | $16 | Listed price, from a copy of the page saved in October |

- **Not needed with the wider fingers of modification 1:** the sheet listed there leaves enough over.
- **Why:** how much cloth sticks to cloth is a guess in the simulation. If it sticks more than assumed, plain fingers lose long tops and long
  trousers as they lift them; grippier ones hold on.
- **Only on the inner faces.** With grippy fingers all over, the opening hand dragged cloth away in 25 of 42 folding runs; with only the inside grippy, in none.
- Two layers of 1/16 in take about 3 mm off the 12 cm opening. Details: [sim/laundry_folding](sim/laundry_folding/README.md).

### Optional, for either robot: bigger casters and a pivoting rear axle

Not in the totals above. **The axle adds about $140 in parts. I'd skip the 6 in casters.** In simulation
neither helps the robot over taller thresholds, because the driven front wheels are the limit and the published
casters are already 5 in. The axle does keep more grip on uneven floor. Details: [sim/base_rolling](sim/base_rolling/README.md).

![The pivoting rear axle](docs/img/rear_axle.png)

The axle's brackets are [designed](robot/cad/rear_axle/README.md), with a cutting drawing, screw list and assembly
steps, but not built or load-tested.

| Part | Qty | Unit | Subtotal | Casters only | Axle only | Both | Price status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [6 in swivel caster, rubber, plate mount, 260 lb](https://www.zoro.com/zoro-select-swivel-plate-caster-tpr-6-in-260-lb-p14s-rp060k-12/i/G1647651/) | 2 | $25.49 | $51 | yes | | yes | Listed |
| Spacers raising the front wheels 39 mm, for the 6 in casters | 1 set | $10 | $10 | yes | | yes | Guess; not designed |
| Five bracket plates: [1/4 x 4 x 36 in 6061 bar](https://www.ebay.com/itm/336290511933), cut and drilled yourself | 1 | $50.99 | $51 | | yes | yes | Listed, but that one is sold |
| Rear beam: 3060 profile, 524 mm | 1 | $4 | $4 | | yes | yes | Est. from a shorter piece's list price |
| KP004 pillow block bearings, 20 mm, pair | 1 | $16 | $16 | | yes | yes | Est.; a [brand-name one](https://www.zoro.com/ami-bearings-single-row-ball-bearing-20mm-extra-narrow-set-screw-pillow-block-kp004/i/G711541158) is $47.59 each |
| [20 mm steel shaft, 200 mm](https://www.zoro.com/thomson-linear-shaft-20-mm-d-steel-20mm-soft-ctl-x-200mm/i/G1358122) | 1 | $35.49 | $35 | | yes | yes | Listed |
| [SHF20 shaft clamps, pair](https://www.zyltech.com/shf20-flange-mount-shaft-supports-pair/) | 1 | $14.45 | $14 | | yes | yes | Listed |
| Screws, 22 T-nuts, two printed stop sleeves | 1 set | $20 | $20 | | yes | yes | Est. |
| **Added** | | | | **$61** | **$141** | **$202** | |

| Stock part | What happens to it | Casters only | Axle only | Both |
| --- | --- | --- | --- | --- |
| [5 in (125 mm) swivel casters](https://detail.tmall.com/item.htm?id=770033791115), 2 used, sold as 4 for 45.9 RMB | Replaced by the 6 in ones, or moved onto the beam | -$6 | kept | -$6 |
| Casters' mounting straight to the frame | Replaced by the beam, 10 cm further back | kept | replaced | replaced |
| Box for electronics at the back of the frame | Kept, but has to move to the side to clear the bearings | | | |

**Net: about +$55 (casters), +$140 (axle) or +$195 (both), before shipping, tax and tools.** With the axle the
robot's tail gets about 10 cm longer, and it needs about 1.4 m to turn on the spot instead of 1.23 m.

Cheaper or more useful for tall thresholds: a [3/4 in rubber ramp](https://www.walmart.com/ip/3-4-Rubber-Solid-Threshold-Ramp/17460758650)
($41.49 per side), or 6.5 in (170 mm) hub motors in front, which climbed 27 mm square edges in simulation
instead of 17 to 20 mm at 0.3 m/s. Those motors aren't priced here.

