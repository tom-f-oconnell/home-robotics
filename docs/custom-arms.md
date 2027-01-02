# The design with custom arms, next to the cheaper one

The project works on the cheaper robot, in the [main README](../README.md): a taller lift with the stock arms (`tall_onepost`).
This page covers the other candidate, `pitch_onepost`: the stock lift, **new arms that swing up and down**, and the same post, for about $1.2k more delivered. Since 2027-01-01
it is only worked on for tasks where the new arms might matter, and so far no task needs them.

**In short:** at the dishwasher and in the chores for pets they do about equally well. The new arms make the robot narrower and reach deeper into high shelves. The stock arms cost much less, did better at the litter box,
and can tilt a hand under cloth, which folding needs.

## Task by task

Simulated. "By camera" means the robot finds things itself; "exact" means the simulator tells it where they are. Most are one run per layout, so a
difference of one or two means little.

| Task | Taller lift, stock arms | New arms | Positions |
| --- | --- | --- | --- |
| Load the dishwasher, layouts 12 to 14 | 57 of 60 | 59 of 60 | by camera |
| Unload dishes, layouts 18 to 20 | 32 of 32 | 31 of 32 | by camera |
| Layout 18 again, for the clips below | 10 of 11 | 9 of 11 | by camera |
| Cutlery into its drawer, same layouts | 17 of 25 | 15 of 25 | by camera |
| The same from a slotted, sorted basket, other layouts | 45 of 52 | 49 of 52 | by camera |
| Bowls, with the 18 cm wider hand | 31 of 32 | 29 of 32 | by camera |
| Start and reopen the dishwasher | 2 of 2 | 3 of 3 | by camera |
| A pet's water and dry food, new layouts | 3 of 3 | 2 of 3; the third passed after a fix | by camera |
| Wet pet food, first try on new layouts | 4 of 4 | 2 of 4; both passed when run again | by camera |
| Litter box, latest run of each layout | 3 of 4 | 0 of 4; all clumps out on three | by camera |
| Clear the floor, new rooms, every check | 2 of 4 | 1 of 4 | by camera |
| Mop a room, chair moved first: share of open floor | 62 and 55% | 66 and 69% | exact |
| Play with a cat, rubber cord, same version | 12 of 18 | 14 of 18 | exact |
| Put clothes away with the tray | 29 of 120 | 30 of 120 | exact |
| Fold adult clothes | no pass yet, in progress | stopped, see below | |

- **Loading bowls:** with a bowl in its hand, the new-arm robot sometimes stops 24 to 130 cm short of the rack and then goes the rest in a straight line with nothing
  checked. It shows in 5 of its loads and in none of the other robot's. The cause isn't known ([details](../sim/dishwasher_loading/README.md)).
- **Folding:** the new arms can't tilt a hand to get a finger under the cloth, and their two hands have less room beside each other at the end of a folded strip: 28 mm
  between the arms, against 110 mm.
- **Seeing:** the new-arm robot's camera is lower, so a 120 cm shelf is nearly edge-on to it, and a sweater on the tray hides the tray's markers.
- **Cat play:** an earlier gap in favour of the new arms was chance. The remaining misses are the same on both: a bold simulated cat that gets onto or against the robot.

## Clips side by side

<table>
<tr><th width="50%">Taller lift, stock arms</th><th width="50%">New arms</th></tr>
<tr><td colspan="2"><b>Load a full counter, by camera, same dishes</b></td></tr>
<tr>
<td valign="top"><img src="clips/load_dishwasher.webp" width="100%" alt="Load a full counter: taller lift"><br>17 of 17 pieces in 60 simulated minutes (about 54x speed, still moments cut)</td>
<td valign="top"><img src="clips/custom_arms/load_dishwasher.webp" width="100%" alt="Load a full counter: new arms"><br>17 of 17 pieces in 53 simulated minutes</td>
</tr>
<tr><td colspan="2"><b>Unload onto high shelves, by camera, same dishes</b></td></tr>
<tr>
<td valign="top"><img src="clips/unload_dishwasher.webp" width="100%" alt="Unload onto high shelves: taller lift"><br>10 of 11 dishes in 45 simulated minutes (about 48x speed, still moments cut)</td>
<td valign="top"><img src="clips/custom_arms/unload_dishwasher.webp" width="100%" alt="Unload onto high shelves: new arms"><br>9 of 11 dishes in 39 simulated minutes. Both misses are glasses</td>
</tr>
<tr><td colspan="2"><b>Start the dishwasher and open it again, exact positions</b></td></tr>
<tr>
<td valign="top"><img src="clips/start_dishwasher.webp" width="100%" alt="Start the dishwasher and open it again, exact positions: taller lift"><br>19x speed</td>
<td valign="top"><img src="clips/custom_arms/start_dishwasher.webp" width="100%" alt="Start the dishwasher and open it again, exact positions: new arms"><br>21x speed</td>
</tr>
<tr><td colspan="2"><b>Refill a pet's water and dry food, by camera</b></td></tr>
<tr>
<td valign="top"><img src="clips/cat_water_food.webp" width="100%" alt="Refill a pet's water and dry food, by camera: taller lift"><br>21x speed</td>
<td valign="top"><img src="clips/custom_arms/cat_water_food.webp" width="100%" alt="Refill a pet's water and dry food, by camera: new arms"><br>19x speed</td>
</tr>
<tr><td colspan="2"><b>Serve wet pet food, exact positions</b></td></tr>
<tr>
<td valign="top"><img src="clips/custom_arms/wet_food_tall_exact.webp" width="100%" alt="Serve wet pet food, exact positions: taller lift"><br>17x speed</td>
<td valign="top"><img src="clips/custom_arms/wet_food.webp" width="100%" alt="Serve wet pet food, exact positions: new arms"><br>17x speed</td>
</tr>
<tr><td colspan="2"><b>Clean the litter box, by camera</b></td></tr>
<tr>
<td valign="top"><img src="clips/litter_box.webp" width="100%" alt="Clean the litter box, by camera: taller lift"><br>passed every check</td>
<td valign="top"><img src="clips/custom_arms/litter_box.webp" width="100%" alt="Clean the litter box, by camera: new arms"><br>got every clump out, but an elbow brushed the box</td>
</tr>
<tr><td colspan="2"><b>Play with a cat, exact positions</b></td></tr>
<tr>
<td valign="top"><img src="clips/custom_arms/cat_play_tall_exact.webp" width="100%" alt="Play with a cat, exact positions: taller lift"><br>older version, plain string</td>
<td valign="top"><img src="clips/custom_arms/cat_play.webp" width="100%" alt="Play with a cat, exact positions: new arms"><br>older version, plain string</td>
</tr>
<tr><td colspan="2"><b>Clear the floor, exact positions, same room</b></td></tr>
<tr>
<td valign="top"><img src="clips/clear_floor.webp" width="100%" alt="Clear the floor, exact positions, same room: taller lift"><br>passed every check</td>
<td valign="top"><img src="clips/custom_arms/clear_floor.webp" width="100%" alt="Clear the floor, exact positions, same room: new arms"><br>passed every check</td>
</tr>
<tr><td colspan="2"><b>Mop a room, exact positions, same room</b></td></tr>
<tr>
<td valign="top"><img src="clips/mop.webp" width="100%" alt="Mop a room, exact positions, same room: taller lift"><br>about 155x speed</td>
<td valign="top"><img src="clips/custom_arms/mop.webp" width="100%" alt="Mop a room, exact positions, same room: new arms"><br>about 170x speed</td>
</tr>
<tr><td colspan="2"><b>Dose detergent, exact positions</b></td></tr>
<tr>
<td valign="top"><img src="clips/detergent.webp" width="100%" alt="Dose detergent, exact positions: taller lift"></td>
<td valign="top"><img src="clips/custom_arms/detergent.webp" width="100%" alt="Dose detergent, exact positions: new arms"></td>
</tr>
<tr><td colspan="2"><b>Folded T-shirt into a drawer, exact positions, different dressers</b></td></tr>
<tr>
<td valign="top"><img src="clips/tshirt_to_drawer.webp" width="100%" alt="Folded T-shirt into a drawer, exact positions, different dressers: taller lift"></td>
<td valign="top"><img src="clips/custom_arms/tshirt_to_drawer.webp" width="100%" alt="Folded T-shirt into a drawer, exact positions, different dressers: new arms"></td>
</tr>
</table>

"x speed" is relative to simulated time. The two robots don't always take equally long, so their speeds differ.

## What the two robots look like

Orange parts are new or changed; the rest is AhaRobot as published.
Modification 1 is the robot in the [main README](../README.md).

![Both candidate robots, with sizes](img/robot_candidates.png)

| | Modification 1 (`tall`) | Modification 2 (`pitch`) |
| --- | --- | --- |
| **Weight, battery and computer included (est.)** | **about 55 kg (121 lb)** | **about 53 kg (117 lb)** |
| Base on the floor | 65 x 55 cm | 65 x 55 cm |
| Turning on the spot, base alone | 1.23 m circle | 1.23 m circle |
| Width in the ready pose | 91 cm, elbows out | 55 cm, arms folded over the base |
| Height | 1.88 m | 1.53 m, arms can go higher |
| Deepest the empty hand gets past the front of a 1.55 m shelf (simulated) | 27 cm | 30 cm |
| Same for a 1.83 m shelf | can't reach it: the hand stops at 1.73 m | 17 cm |
| Same with one arm on a 45 cm post (`tall_onepost`, `pitch_onepost`), 1.55 m / 1.83 m | 30 / 30 cm | 33 / 33 cm |

For reference, **stock AhaRobot weighs 51 kg (112 lb)**, by its paper, with its battery, computer
and power station. The two estimates start from that, and could be off by about 3 kg (7 lb):
modification 1 adds longer lifts (+2 kg / 4.4 lb) and column braces (+2 kg / 4.4 lb), and modification 2's arms
are 1.6 kg (3.5 lb) heavier as a pair. A 45 cm post under an arm adds about 1 kg (2 lb).

The base is the published one: two driven wheels in front (139 mm hub motors), two casters
behind, a 3030 aluminium frame and a box for electronics. The computer and the battery or
power station aren't drawn, and would sit on the frame.

![From above, with the circle needed to turn](img/robot_footprint.png)

**Reaching into the same high cupboard.** Shelves at 1.55 and 1.83 m, 35 cm deep, in a
cupboard set back 30 cm from the edge of a 0.90 m counter. Each hand is as deep as a search
could get it (blue) without touching anything, by driving straight in.

![Front and side views of both robots reaching into a cupboard](img/robot_deepest.png)

The new arms bend up from a low shoulder, so they get onto the second shelf with a column 35 cm
shorter. The stock arms stay level and can only work below the top of their lift. On a shelf
both can reach, the depth is nearly the same. A 45 cm post between one lift and its arm
gets both robots onto the second shelf:

![The same, with one arm on a 45 cm post](img/robot_deepest_posts.png)

The arm on the post can't go as low any more, so the other arm stays without one, for the
dishwasher. Here one hand is on the 1.83 m shelf and the other in a pulled-out lower rack
(blue-grey: the open door and the rack):

![One hand on the high shelf, the other in the dishwasher rack](img/robot_both_hands.png)

These are limits for an empty hand, tilted up to 30 degrees. With a dish in the hand it is
less: see the dish trials in the [table below](#the-options-compared).

![Raising a hand and driving in to the 1.55 m shelf](img/robot_reach.gif)

**Cameras.** The head and both wrist cameras are where AhaRobot has them. The one low on the
front of the base is my assumption, for driving. How wide each one sees is an estimate. `HOMEBOT_HEAD=oakd` puts a Luxonis OAK-D on the head instead:
[how it compares](../robot/vision/README.md#with-the-oak-d).

![Where the cameras are and what they see](img/robot_cameras.png)

**Optional carrying tray, for either robot.** A deck behind the lifts with a wing on each side of them, no wider than the robot; about $75 and 3 kg (6.6 lb, est.),
not in the parts lists. Shown with two measuring cups of detergent, which the robot fills at a jug with a push-button tap: [sim/detergent](../sim/detergent/README.md).
Drawing, cut list, and what else it carries: [sim/carrying_tray](../sim/carrying_tray/README.md).

![Both robots with the tray](img/robot_tray.png)

Any simulated task can use either robot: see
[choosing a robot](../robot/aharobot/README.md#choosing-a-robot). The pictures are drawn from
the same models with [cad-render](https://github.com/tom-f-oconnell/cad-render) and
[cad-build](https://github.com/tom-f-oconnell/cad-build): see [robot/cad](../robot/cad/README.md).
The new arms are a concept, with estimated brackets.

## The options compared

The robot has to suit
an unknown future kitchen, so the target is a range: a first shelf from 1.40 m (the usual US
[54 in cabinet bottom](https://bobvila.com/articles/upper-cabinet-height)) to 1.55 m (6 in
higher), and a second shelf up to 1.83 m. Details: [sim/design_study/README.md](../sim/design_study/README.md).

**The prices in this table are the low end,** good for comparing the options but not for planning a purchase: AhaRobot's Chinese prices, its small battery and none of the recommended extras.
Starting from nothing and buying mostly from US shops, `tall_onepost` comes to **$4,025 to $4,155 delivered** ([buying guide](../BUYING_GUIDE.md)), before sales tax and the computer.
Nobody has priced `pitch_onepost` that way. Adding the $1.2k difference gives very roughly $5.2k to $5.4k.

| Option | Parts, low end | Landed in the US, low end (est.) | Column height | Dishes onto shelves at 1.40 / 1.55 / 1.68 / 1.83 m | Into the simple dishwasher, one at a time | Dishwasher to a 1.55 m shelf |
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
[realistic dishwasher](../sim/dish_unloading/README.md) that worked 14 of 15 times on `tall_onepost` and 13 of 15 on `pitch_onepost`.

Newer results with whole loads, by camera, are [at the top](#task-by-task).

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
- **Tipping** (`sim/design_study/tip_over.py`): with 30 kg (66 lb) of battery and computer low in the
  base, no option tips standing still with both arms stretched out, holding 1.5 kg (3.3 lb) each. With
  the arms up like that, braking harder than about 2.3 m/s² would tip it, so it should drive
  slowly or lower its arms first. Without that weight in the base, it's at the point of tipping.
- **What the new arms do better:** they put cups 16 to 28 cm deep on a shelf, against 9 to 16 cm.

**The landed costs above** leave out a computer and sales tax. They assume 40% duty on
Chinese parts (my reading of the [current layers](https://chinalandedcost.com/import-duty-from-china-to-us/);
the exact rate depends on each part's customs code) and $200 to $400 of freight (a guess).
Both modifications include the [base drive parts](../README.md#base-drive-for-either-robot-about-66), in parts and landed costs.
The [suggested bigger battery, charger and dock](../sim/power/README.md) are not included and add about $405.

## Existing open-source arms instead of our own

- [reBot B601-DM](https://github.com/Seeed-Projects/reBot-DevArm): 1.5 kg (3.3 lb), 77 cm reach, with
  published CAD. Its [structure kit](https://www.seeedstudio.com/reBot-Arm-B601-DM-Body-Structure-Kit-p-6753.html)
  is $202.80, and 3 DM-J4340P and 4 DM-J4310 motors add about $1,025 at the seller used below,
  so about $1.2k per arm. That is well over our own design's cost.
- [AM-ARM200](https://github.com/liyiteng/AM-ARM): about $243 in parts per arm, 1 kg (2.2 lb) and 52 cm
  claimed, on Feetech servos. Cheap, but it's young, and the payload leaves little margin.
  Not simulated here.

## Parts for the new arms (about +$1.0k to $1.5k, robot about $2.1k to $2.6k)

The tables list only what changes from the stock robot, in the same way as the [main parts list](../README.md#parts-and-prices), which explains the
prices. The [base drive parts](../README.md#base-drive-for-either-robot-about-66) are the same for both.

Keeps the stock base, both lifts and the stock grippers, and replaces each arm's
sideways-swinging shoulder and elbow. This is the arm in `robot/aharobot/aharobot_pitch.xml`.
In simulation it reaches 10 of 12 cupboard spots (stock: 0) and holds 1 kg (2.2 lb) at full reach.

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
  shelf in simulation. Still open: whether both arms should share one lift. The [wider hand](../README.md#the-wider-hand) can be added
  to this one for about $30.
