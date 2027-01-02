# home-robotics

Planning and simulation for a low-cost home robot that folds laundry and loads and
unloads a dishwasher, and that can be taught further tasks, such as clearing a 3D printer's
bed, mopping, or feeding a pet. Nothing here targets real hardware yet.

> **Safety: experimental, build and use at your own risk.** Everything here has run only in simulation. Nobody has built this version, tested it under load or checked it for safety.
> A robot like this is heavy and strong enough to crush, hit or fall on people and animals, and can damage property or start a fire. Keep people and animals away from
> anything you build from it, and an emergency stop within reach. It comes [without any warranty, and its authors accept no liability](#license), as far as the law allows.

The work is on **one robot**: an [AhaRobot](https://aha-robot.github.io/) with a 35 cm taller lift, its stock arms, and one arm on a 45 cm post,
about $4.0k to $4.2k delivered if you start from nothing, before sales tax and the computer ([looks and parts](#robot)). In the code it is `tall_onepost`. All results on this page are for it unless noted.

- **Thinking of buying parts?** Start with the [buying guide](BUYING_GUIDE.md): what to order, one step at a time, from a
  handheld gripper to the full robot.
- **The other design**, with new arms and about $1.2k more expensive, is compared with this one, clips side by side, in
  [docs/custom-arms.md](docs/custom-arms.md).

## Where each task stands

As of 2027-01-01, all in simulation. **By camera** means the robot finds things with its own simulated cameras, with their
errors. **Exact** means the simulator tells it where things are, so the result only shows that the arms and motions can do the job. In every task the robot
closes its own fingers and holds things by friction.

| Task | State | Latest result | Positions |
| --- | --- | --- | --- |
| [Load the dishwasher](sim/dishwasher_loading/README.md) from a full counter | **works** | 57 of 60 pieces, three layouts | by camera |
| [Unload dishes](sim/design_study/README.md) onto high shelves | **works** | 32 of 32 dishes, three layouts. Filmed again on one of them, 10 of 11 | by camera |
| [Put cutlery away](sim/design_study/README.md#a-slotted-basket-for-teaspoons---insert-3---sorted---wells-2026-12-31) in its drawer | partly | 17 of 25 pieces from a plain basket; 45 of 52 from a slotted, sorted one (40 of 52 plain on the same layouts) | by camera |
| [Bowls](sim/bowl_placement/README.md), rack and high shelf | **works** with [larger pads and a stand in the rack](sim/bowl_placement/README_grips.md#a-printed-stand-in-the-rack) | 70 of 72, friction 0.35 to 0.8 | exact |
| [Start and reopen the dishwasher](sim/dishwasher_cycle/README.md#by-camera) | **works** | 2 of 2 runs on new layouts | by camera |
| [Dose laundry detergent](sim/detergent/README.md) from a jug with a tap | **works** | 6 of 6 runs on new layouts | by camera |
| [Wash its own fingers](sim/hand_washing/README.md), or slip covers on and off | **works** | Wash in two small tubs in the sink 6 of 6 layouts, on the counter 3 of 3, covers 9 of 9, most used while building. Germs aren't simulated | by camera |
| [Refill a pet's water and dry food](docs/new_tasks/water_and_dry_food.md) | **works** | 7 of 7 layouts, three of them new; 6 to 8 minutes each | by camera |
| [Serve wet pet food](docs/new_tasks/wet_food.md) | **works** | 12 of 12 layouts, three of them new; about 7.5 minutes each | by camera |
| [Clean the litter box](docs/new_tasks/litter_box.md) | mostly | 3 of 4 layouts, all used while building it. The miss: one clump left and the lid not seated | by camera |
| [Clear the floor for a vacuum](docs/new_tasks/clear_floor.md) | partly | floor clear in 3 of 4 new rooms; every check passed in 2 | by camera |
| [Mop a room](docs/new_tasks/wetjet_mopping.md) round rugs | partly | By camera 2 of 3 new rooms passed every check; in the third a rug got wet and the arms touched. Only 21 to 25% of the open hard floor got mopped in the two that passed, as it stays off all floor it isn't sure of. Told where things are: 68 to 72% without rugs, 41 to 57% with | by camera |
| [Dust shelves and furniture](docs/new_tasks/dusting.md) | partly | dresser by camera: 2 of 3 new layouts (1 of the 6 before them). Dresser with a damp rag: 3 of 3 new layouts. The whole room falls short: shelves between boards come out 42 to 93% dusted, for a goal of 90% | duster on a dresser: by camera; whole room and damp rag: exact |
| [Wipe the kitchen counters](docs/new_tasks/wipe_counters.md) with soapy, then plain damp rags | **works** | 7 of 7 layouts, three of them new; about 41 minutes each. Wipes 75 to 78% of the free counter; the rest is mostly out of reach at the wall | exact |
| [Clear a 3D printer's bed](docs/task-learning.md) | mostly | 5 of 6 layouts, with the stock robot | exact |
| [Find its way in a home](robot/mapping/README.md) it has never seen | mostly | seven simulated houses: maps at least 99% of the floor it can reach in six; in the seventh a baseball bat in a doorway kept it out of over a third. Finds 49 of 69 things its chores need. Switched off and on, it knew its place within 12 cm in 47 of 48 tries (both designs) | by camera |
| [Put folded clothes in drawers](sim/clothes_storage/README.md) | partly | 36 of 40 garments, if the drawers are [arranged for the robot](sim/clothes_storage/README.md#arranging-the-drawers-for-the-robot---arranged); 29 of 120 in ordinary ones | exact |
| [Play with a cat](docs/new_tasks/cat_play.md) | mostly | 17 of 18 layouts, with a rubber cord in place of the string. By camera, 4 of 4 layouts used for fixing and 1 of 3 new ones | exact, and by camera |
| [Fold clothes](sim/laundry_folding/README.md) in adult sizes | **not yet** | no garment has passed on simulated cloth | exact |

### Dishes

<table>
<tr>
<td width="50%" valign="top"><img src="docs/clips/load_dishwasher.webp" width="100%" alt="The robot loads a counter full of dishes into the dishwasher"><br><b>Load a full counter</b>, by camera (about 54x speed, still moments cut)<br>17 of 17 pieces, in 60 simulated minutes. Newer runs take 34 to 38, with [base, lift and arm moving together](robot/aharobot/README.md#moving-several-things-at-once-togetherpy-homebotmeanwhilepy)</td>
<td width="50%" valign="top"><img src="docs/clips/unload_dishwasher.webp" width="100%" alt="The robot takes dishes out of the racks and puts them in a wall cupboard"><br><b>Unload onto high shelves</b>, by camera (about 48x speed, still moments cut)<br>10 of 11 dishes, in 45 simulated minutes. One glass didn't end up where it should</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/clips/start_dishwasher.webp" width="100%" alt="The robot pushes the racks in, adds a pod, shuts the door, starts the machine and opens it again"><br><b>Start it, then open it again</b> (19x speed)<br>Racks in, detergent pod, door, button. This clip used exact positions; it also works by camera</td>
<td width="50%" valign="top"><img src="docs/clips/detergent.webp" width="100%" alt="The robot fills a cup at a jug with a tap and carries it to the washer"><br><b>Dose laundry detergent</b><br>One cup from the jug to the washer, with the optional carrying tray. Exact positions in this clip; it also works by camera</td>
</tr>
</table>

### Pets

<table>
<tr>
<td width="50%" valign="top"><img src="docs/clips/cat_water_food.webp" width="100%" alt="The robot refills a pet's water and dry food"><br><b>Refill water and dry food</b>, by camera (21x speed)<br>Left: the whole kitchen. Right: close up</td>
<td width="50%" valign="top"><img src="docs/clips/litter_box.webp" width="100%" alt="The robot scoops the litter box"><br><b>Clean the litter box</b>, by camera (33x speed)<br>It can't see buried clumps, so it combs the whole bed. This run passed every check</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/clips/wet_food.webp" width="100%" alt="The robot opens a can and serves wet food"><br><b>Serve wet food</b>, by camera (20x speed)<br>Opens the can with a hook, turns the food out, throws the can away. This run passed every check</td>
<td width="50%" valign="top"><img src="docs/clips/cat_play.webp" width="100%" alt="The robot waves a wand toy for a simulated cat"><br><b>Play with a wand toy</b>, by camera (5x speed while playing, 12x before and after)<br>This run passed every check. The blue part is the optional cover over the base</td>
</tr>
</table>

### Floors and other chores

<table>
<tr>
<td width="50%" valign="top"><img src="docs/clips/clear_floor.webp" width="100%" alt="The robot picks things up off the living room floor"><br><b>Clear the floor for a vacuum</b>, exact positions (sped up)<br>By camera, 2 of 4 new rooms passed every check</td>
<td width="50%" valign="top"><img src="docs/clips/mop_rugs.webp" width="100%" alt="The robot mops round three rugs, with the wet floor in blue"><br><b>Mop a room</b>, by camera (about 60x speed)<br>Blue is wet floor. It keeps the mop off the rugs, and off any floor it isn't sure of</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/clips/dust.webp" width="100%" alt="The robot dusts a dresser with a duster"><br><b>Dust a dresser</b>, positions by camera (24x speed)<br>92% of the top dusted. The other hand moves small things aside and puts them back</td>
<td width="50%" valign="top"><img src="docs/clips/wipe_counters.webp" width="100%" alt="The robot wipes a kitchen counter with two damp rags"><br><b>Wipe a kitchen counter</b>, exact positions (60x speed)<br>A soapy rag, then a plain damp one. Small things are moved aside and put back</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/clips/clear_print_bed.webp" width="100%" alt="Clear a 3D printer's bed: sheet off, print into the bin, sheet back, wipe"><br><b>Clear a 3D printer's bed</b>, exact positions (13x speed)<br>44 of 55 new room layouts passed every check. The most common miss was an arm touching the table (5 of 11). [More](docs/new_tasks/clear_print_bed.md)</td>
<td width="50%" valign="top"><img src="docs/clips/tshirt_to_drawer.webp" width="100%" alt="The robot carries a folded T-shirt on a tray to a drawer"><br><b>Put a folded T-shirt in its drawer</b>, exact positions (sped up)<br>36 of 40 garments in drawers arranged for it, 29 of 120 in ordinary ones. This is one that worked; the garment here can't unfold</td>
</tr>
</table>

## What doesn't work yet

- **Folding.** No adult garment has passed the final check on simulated cloth. On cloth, folding in a T-shirt's sides and halving it work. The trousers went
  through every fold once, but the pile came out at 41 x 55 cm and the limit is 32 x 36. A new way of folding the ends works
  only without cloth so far, and long sleeves have no routine. Older scores, doll-sized garments included, are
  [unconfirmed](sim/laundry_folding/README.md), because of simulator faults found on 2026-12-31. That's why there is no folding clip here.
- **Putting clothes away in ordinary drawers.** The tray can only lay things flat, and the bottom drawer is out of reach. It works when everything lies
  flat in the upper three drawers. Trousers still slip most often, and by camera those arranged drawers haven't been tried.
- **Playing with a cat by camera** has only been done twice with the current version. The misses with exact positions are mostly a bold simulated cat that lands on the robot or wedges
  itself beside it. It also needs a camera at the back of the base, which isn't in the parts list.
- **Mopping by camera** only does a fifth to a quarter of the hard floor in a room with rugs: much of a tiled, stone or wooden floor looks doubtful to it, and then it stays dry.
  A carpet sensor under the base, as mopping robots on sale have, may be the easier way. Doorways of 76 cm (30 in) are too narrow for it with the mop in hand.
- **Teaspoons** are the cutlery it misses most. The slotted basket helps.
- **Clearing the floor by camera:** it overlooked a bottle in one room, and the base sometimes brushes things.

## How far to trust this

- **Small samples.** Mostly one run per layout. Some layouts were also used while fixing the code; "new" ones weren't.
- **Friction is assumed:** mostly 1.5 for the fingers, as for rubbery pads. [A stress test](sim/stress/README.md) shows which guesses break the chores first: the arm's accuracy, finger friction and finger force.
- **Even by camera, some things are given:** the shapes of furniture, dishes and tools, the arms' exact joint angles, and for loading what is in the
  load. The camera's errors are guesses, and the scenes are evenly lit and tidy. What dim light, a glaring TV and dirty lenses do to it is [measured separately](sim/lighting/README.md), one look at a time, not over whole chores. The dishwasher, counter and the robot's own place are found by camera in the results above, but that is an option (`--localize`).
- **Water, litter, food and the simulated cat are simplified.** Folded clothes in the drawer task can't unfold. Each write-up lists what is faked.
- The motions are scripted, not learned. In clips, "x speed" is relative to simulated time.

How the camera part works: [robot/vision](robot/vision/README.md).

## Layout

| Path | What |
| --- | --- |
| `robot/aharobot/` | Simulated AhaRobot (URDF + MuJoCo MJCF), shared by every task, with an optional [motion planner](robot/aharobot/README.md#motion-planning-planningpy-optional) |
| `robot/vision/` | [Finding dishes with the robot's head camera](robot/vision/README.md), with simulated camera faults |
| `robot/compute/` | [Where the robot's thinking runs](robot/compute/README.md): on a Raspberry Pi with a desktop's help, or all on a Jetson |
| `robot/mapping/` | [Mapping a home](robot/mapping/README.md) the robot has never seen, finding itself in it, and finding what the chores need |
| `robot/cad/` | CAD of the new arms and the [handheld gripper's handle](robot/cad/handheld/README.md), and the robot pictures below |
| `sim/laundry_folding/` | Cloth folding with AhaRobot in Newton (NVIDIA GPU, or CPU for small tests). A second route with LeHome (Isaac Sim, RTX GPU) is set up but not run |
| `sim/dishwasher_loading/` | Dishwasher loading, single dishes and whole loads, with exact positions or cameras (MuJoCo, CPU is fine) |
| `sim/dish_unloading/` | The kitchen, dishes and dishwashers the dish tasks share, and learning which cupboard or drawer spot is for what |
| `sim/design_study/` | Comparing robot designs, and unloading the dishwasher with the robot: dishes to high shelves, cutlery to its drawer (MuJoCo, CPU is fine) |
| `sim/dishwasher_cycle/` | Starting the dishwasher (racks in, detergent pod, door, start button) and opening it again |
| `sim/bowl_placement/` | How to put bowls in the racks so that the robot can take them out again, and a hook to tip them up (MuJoCo, CPU is fine) |
| `sim/grasp_model/` | NVIDIA's GraspGen-X grasps on our dishes, compared with the hand-written ones (CPU is fine) |
| `sim/clothes_storage/` | Pairing socks from a picture, learning what is kept in which drawer, and putting folded clothes there (MuJoCo, CPU is fine) |
| `sim/houses/` | [Whole furnished houses](sim/houses/README.md) with junk on the floor, for testing the mapping (MuJoCo, CPU is fine) |
| `sim/stress/` | [Stress test](sim/stress/README.md): the chores with friction, force, weights, camera and arm errors made worse |
| `sim/lighting/` | Optional [real light, camera noise and dirty lenses](sim/lighting/README.md), how dark it may be for each task, and turning on the light |
| `sim/clear_floor/` | Picking loose things up off the floor for a robot vacuum, putting them away, and putting the rest back (MuJoCo, CPU is fine) |
| `sim/print_bed/` | A Prusa MK3S with its magnetic sheet, a stuck print, a bin and a wiping pad (MuJoCo, CPU is fine) |
| `sim/cat_play/` | A living room with a wand toy and a made-up cat, for [playing with a cat](docs/new_tasks/cat_play.md); that cat and the rules that keep the robot safe around it (`homebot/animals.py`) can be added to any scene |
| `sim/litter_box/` | A litter corner with a covered box, scoop and small trash can with a drawstring bag, for [cleaning the litter box](docs/new_tasks/litter_box.md) |
| `sim/cat_feeding/` | A sink, tap, pitcher, dry food dispenser and bowls on the floor, for [refilling a pet's water and dry food](docs/new_tasks/water_and_dry_food.md) (MuJoCo, CPU is fine) |
| `sim/cat_wet_food/` | Opening a can and [serving wet food](docs/new_tasks/wet_food.md), (MuJoCo, CPU is fine) |
| `docs/new_tasks/` | One page for each of the newer chores, with a clip, results and what is faked: [cat play](docs/new_tasks/cat_play.md), [litter box](docs/new_tasks/litter_box.md), [water and dry food](docs/new_tasks/water_and_dry_food.md), [wet food](docs/new_tasks/wet_food.md), [clearing the floor](docs/new_tasks/clear_floor.md), [mopping](docs/new_tasks/wetjet_mopping.md), [dusting](docs/new_tasks/dusting.md), [wiping counters](docs/new_tasks/wipe_counters.md) |
| `sim/mopping/` | [Mopping a room with a Swiffer WetJet](docs/new_tasks/wetjet_mopping.md), (MuJoCo, CPU is fine) |
| `sim/compute/` | How long chores spend thinking, and what they'd take on other computers and over bad Wi-Fi; a [speed test](sim/compute/speed_test.py) for a real Raspberry Pi |
| `sim/power/` | Battery energy and peak power of the dishwasher chores, with a suggested battery and charging dock |
| `sim/base_rolling/` | What the wheels can cross: thresholds, rugs and uneven floor (MuJoCo, CPU is fine) |
| `sim/safety/` | Checks behind the [safety plan](docs/safety.md): stopping, pinching, and the lift when power is lost |
| `sim/lift_drive/` | [Motors and drivers for the lifts](sim/lift_drive/README.md) compared: steppers, smarter stepper drivers, brushless |
| `sim/carrying_tray/` | A carrying tray on the base, lifting a detergent jug onto it, and the storage heights that work (MuJoCo, CPU is fine) |
| `sim/detergent/` | One dose of detergent: press the jug's tap, carry the cup, pour it into the washer (MuJoCo, CPU is fine) |
| `sim/hand_washing/` | Wash station and slip-on covers for the fingers, and [when to use them](sim/hand_washing/README.md) |
| `homebot/` | Learning new tasks: skill library, house tool list, run recorder and reports, MCP server for an LLM |
| `homebot/practice/` | Grasp practice for the robot with laundry and dishes: self-resetting sessions, recording, learning from the recordings, 3D scans of dishes |
| `tools/us_units.py` | Adds lb after kg and lbf after N in the docs (`--fix`), or lists where they are missing |
| `tests/` | Fast tests for `homebot/` and the robot models (`python -m pytest tests -q`) |
| [`BUYING_GUIDE.md`](BUYING_GUIDE.md) | What to order, one step at a time, with links, sizes and totals |
| [`docs/custom-arms.md`](docs/custom-arms.md) | The other robot design, with new arms, side by side with this one |
| `docs/` | Setup notes and design decisions ([how the robot learns a new task](docs/task-learning.md)) |

## Robot

[AhaRobot](https://aha-robot.github.io/) ([paper](https://arxiv.org/abs/2503.10070)):
wheeled base, two arms each on its own vertical lift, parallel grippers, pan/tilt head.
Its files [may not be used commercially](#license).

Ours keeps its base and arms. Three things change: a 35 cm taller lift, a 45 cm post under the left arm, and an optional wider hand. The high arm
does the shelves and the low one the dishwasher.

![The whole robot, its cover drawn see-through](docs/img/robot_full.png)

Everything proposed so far, with the [battery and electronics](docs/base-layout.md), the [pivoting rear axle](robot/cad/rear_axle/README.md) and the
[cover, switches and light](docs/safety.md). None of it is built, and the cover is a concept.

![The base close up](docs/img/robot_base_covered.png)

<table>
<tr>
<td width="40%" valign="top"><img src="docs/img/robot_tall.png" width="100%" alt="The robot with its sizes"><br>Sizes. Orange parts are the wider hand's fingers; the post isn't drawn here</td>
<td width="60%" valign="top"><img src="docs/img/robot_tall_both_hands.png" width="100%" alt="One hand on the high shelf, the other in the dishwasher rack"><br>With the post (orange): one hand on a 1.83 m shelf, the other in the lower rack</td>
</tr>
</table>

| | |
| --- | --- |
| Weight, battery and computer included | about 56 kg (123 lb), or 63 kg (139 lb) with the cover, rear axle, bigger battery and weight plates, est.; stock is [51 kg (112 lb)](https://arxiv.org/abs/2503.10070) |
| Base on the floor | 65 x 55 cm, turning on the spot in a 1.23 m circle; with the rear axle and cover 78 x 60 cm and 1.44 m |
| Width in the ready pose | 91 cm, elbows out |
| Height | 1.88 m |
| Shelves it reaches | up to 1.83 m: the empty hand gets 30 cm past the front |
| **What it costs, starting from nothing** | **$4,025 to $4,155 delivered**, est., for all four steps of the [buying guide](BUYING_GUIDE.md): $3,569 in parts from shops that sell to the US, with [our own base and lifts](robot/cad/mast/README.md), not built yet, a bigger battery, a depth camera and the parts for bench tests |
| Not in that price | Sales tax, [the computer](#the-robots-computer-two-options) ($150 or $450), and the [cover, switches and light](docs/safety.md#parts) (about $170) |
| Low end | about $1.14k in parts at AhaRobot's Chinese prices, or $1.8k to $2.0k delivered, est., with its small battery and none of those extras |

**Will it suit another kitchen?** It is meant for a first shelf from 1.40 m (the usual US
[54 in cabinet bottom](https://bobvila.com/articles/upper-cabinet-height)) to 1.55 m, and a second up to 1.83 m. One dish at a time, with exact positions, it put
15 of 15 on an empty shelf at each of 1.40, 1.55, 1.68 and 1.83 m ([design study](sim/design_study/README.md)). US interior doors are usually [80 in (2.03 m) high](https://www.bobvila.com/articles/standard-size-for-doors), so it fits through.

**The post** is two 1 in square aluminium tubes, part of the [force sensors' mount](robot/cad/README.md#the-arms-touch-sensors), between the lift carriage and the arm. Only one arm has it, because with two neither hand gets low enough for the
dishwasher. That arm can't reach the floor. Nobody has designed the bracket yet.

**Tipping:** with the battery, 9 kg (20 lb) of weight plates and the pivoting rear axle, it stands on a 13 degree slope in the worst case: both arms up and stretched out to
one side, holding 1.5 kg (3.3 lb) each. Braking harder than about 2.2 m/s² would tip it like that, so it should drive slowly or lower its arms first (calculated, not tried).
Where everything sits, and the battery's mount: [the base's layout](docs/base-layout.md).

**Cameras.** The head and both wrist cameras are where AhaRobot has them. The two low on the base are my assumption: the front one for driving, the rear one for reversing and for spotting pets.
How wide each one sees is an estimate. `HOMEBOT_HEAD=oakd` puts a Luxonis OAK-D on the head instead: [how it compares](robot/vision/README.md#with-the-oak-d).

**Optional carrying tray.** A deck behind the lifts with a wing on each side, no wider than the robot; about $75 and 3 kg (6.6 lb, est.), not in the parts lists. Shown with two
measuring cups of detergent. Drawing, cut list, and what else it carries: [sim/carrying_tray](sim/carrying_tray/README.md).

<table>
<tr>
<td width="55%" valign="top"><img src="docs/img/robot_full_cameras.png" width="100%" alt="Where the cameras are and what they see"></td>
<td width="45%" valign="top"><img src="docs/img/robot_tall_tray.png" width="100%" alt="The robot with the tray"></td>
</tr>
</table>

The pictures are drawn from the simulated model with [cad-render](https://github.com/tom-f-oconnell/cad-render) and
[cad-build](https://github.com/tom-f-oconnell/cad-build): see [robot/cad](robot/cad/README.md).

<a id="candidate-modifications-and-their-parts-bom"></a>

## Parts and prices

**This section is the low end:** AhaRobot's own Chinese prices and its small battery. Expect to pay more than twice as much, [$4,025 to $4,155 delivered](BUYING_GUIDE.md), when buying mostly
from US shops with the recommended extras.

Stock AhaRobot costs about $990 without the computer, by its own
[parts list](https://aharobot.readthedocs.io/en/latest/get_parts.html) (7,132.57 RMB). The changes add about $150:

| Change | Net cost |
| --- | --- |
| [Base drive parts](#base-drive-for-either-robot-about-66) | about $65 |
| [Lift 35 cm taller](#lift-35-cm-taller-and-an-optional-wider-hand-about-95) | about $65 |
| 45 cm post for one arm | about $20, est. |
| **Robot with these** | **about $1.14k** |
| Optional: [wider hand](#the-wider-hand), only if the [bowl test](robot/cad/handheld/bowl_test.md) shows that pads and a stand aren't enough | about $30 |
| Recommended: [bigger battery, charger and dock](sim/power/README.md) | about $405 |
| Recommended: [force sensors on both arms](BUYING_GUIDE.md#force-sensors-and-the-left-arms-post), with their own post instead of the one above | about $95 |

The tables below list only what changes. Prices were checked on 2026-12-29. RMB prices
are converted at 7.2 RMB per USD, the rate that parts list uses. "Est." means I could
not confirm a price for that exact part. No table includes shipping, sales tax or import
duties, and the Taobao parts need a forwarding agent outside China.

**The low-end delivered price** ($1.8k to $2.0k) leaves out the optional and recommended extras, the computer and sales tax. It assumes 40% duty on
Chinese parts (my reading of the [current layers](https://chinalandedcost.com/import-duty-from-china-to-us/);
the exact rate depends on each part's customs code) and $200 to $400 of freight (a guess).

### The robot's computer: two options

| | Raspberry Pi 4 and a desktop on the home network | Jetson Orin Nano Super, 8 GB |
| --- | --- | --- |
| Cost, with converter, card and case | about $150, of which the Pi is $100 | about $450 |
| Needs | A desktop with a 6 GB graphics card, on while the robot works | Nothing else |
| Loading ten dishes by camera, est. from simulation | 37 min, of which 3 min standing still to think | 37 min, 2.5 min of it thinking |
| Desktop off, or no Wi-Fi | Carries on alone, in about an hour | No change |
| [Watching for pets](robot/compute/README.md#watching-for-the-cat) | By the OAK-D's own chip. Without an OAK-D: 2 looks a second, so slower driving and no cat play | 5 looks a second, with any camera |

Both run the same code. The emergency stop, the motors, putting things down and watching for pets never depend on the network. Neither board has been tried yet.
How it works and was measured: [robot/compute](robot/compute/README.md). Parts: [buying guide](BUYING_GUIDE.md#the-robots-computer).

<a id="base-drive-for-either-robot-about-80"></a><a id="base-drive-for-either-robot-about-66"></a>

### Base drive (about +$65)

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
| Optional: [ST-Link V2 programmer](https://www.adafruit.com/products/2548), to put firmware 0.5.6 on the board | 1 | $14.95 | not added | Listed. Not needed with a J-Link |

| Stock part no longer needed | Qty | Unit | Subtotal |
| --- | --- | --- | --- |
| ODrive 3.6 (275.99 RMB) | 1 | $38.33 | $38 |

**Net: about +$65.**

- **Why 56 V:** a 24 V board [shuts off above 25.7 V](https://github.com/odriverobotics/ODrive/blob/fw-v0.5.6/Firmware/MotorControl/odrive_main.h),
  and 24 V lithium batteries are mostly above that. So a 24 V ODrive can't run from the robot's battery.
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

<a id="lift-35-cm-taller-and-wider-fingers-with-flat-pads-about-95"></a>

### Lift 35 cm taller, and an optional wider hand (about +$95)

The gripper reaches the front of a shelf at 1.40 m instead of none, and about 1.50 m pointing down (est.) instead of 1.15 m. The post adds the
rest. The wider hand isn't needed: the stock one did every shelf test in the design study, and manages bowls with larger pads and a stand in the rack.

| Part | Qty | Unit | Subtotal | Price status |
| --- | --- | --- | --- | --- |
| [GT45 belt slide module, 1,550 mm travel, with 57115 stepper and photoelectric switch](https://item.taobao.com/item.htm?id=802774996256) (same listing as stock, longer) | 2 | $106 | $212 | Est.: the 1,200 mm one is 615 RMB; I scaled the slide's 510 RMB by length |
| Brace for the taller columns: [3030 profile](https://www.jlcfa.com/serial/1874267829433.html), about 1.2 m, with brackets | 2 | $12 | $24 | Est.; may not be needed |
| [MGN7C rail, 250 mm, 2 carriages](https://detail.tmall.com/item.htm?id=692620394964) (stock listing, longer rail), for the wider hand's 18 cm opening | 4 | $6.30 | $25 | Est.: the 200 mm one is 37.8 RMB |
| [Silicone sheet, 40A, 1/8 in, adhesive back, 6 x 6 in](https://www.zoro.com/zoro-select-silicone-rubber-sheet-w-adhesive-40a-18t-x-6w-x-6l-bulk-rs-s40-227/i/G2416208/), for finger pads | 1 | $19.99 | $20 | Listed price, from a copy of the page saved in October |
| Printed fingers, longer gear racks and a larger gear: part of a [PETG-CF spool](https://item.taobao.com/item.htm?id=711223264671) | 1 | $5 | $5 | Est. |
| **Added** | | | **$286** | |

| Stock part no longer needed | Qty | Unit | Subtotal |
| --- | --- | --- | --- |
| GT45-1200 slide module with stepper and switch (615 RMB) | 2 | $85.42 | $171 |
| MGN7C2R200 rail slider (37.8 RMB) | 4 | $5.25 | $21 |
| **Removed** | | | **$192** |

**Net: about +$95.** Of that, about $65 is the lift and $30 the wider hand.

#### The wider hand

It opens to 18 cm instead of 12, with flat 3 x 5 cm pads. That takes more than new fingers: each finger travels 9 cm instead of 6, so the hand needs
**longer rails**. Checked against AhaRobot's published hand parts, but not drawn or built.

- **What changes:** 250 mm rails for the 200 mm ones, longer racks (about 125 mm for 94), and a gear with 20 teeth for 18. With the stock gear
  the travel is 382 degrees, more than the servo counts in its normal mode; with 20 teeth it's 344, for about 10% less grip.
- **What stays:** the printed body, servo, carriages and screws. The details are in the [bowl test](robot/cad/handheld/bowl_test.md#what-carries-over-to-the-robot).
- **Cost:** about $30 a robot (rails $4 more than stock, pads $20, printing $5), included above.
- **Weight at the wrist:** about 40 g more per hand (est.).
- **Drawback:** opened wide, the hand is at least 5 cm wider, which matters between dishes in a rack.

**Is it needed?** Not in simulation. From the counter to the rack and on to a high shelf, over three levels of slipperiness, two stock hands with larger printed pads and a printed stand in the rack
got 99 of 120 bowls there, two wider hands 92, and one of each 90. Since improved, the two stock hands got 70 of 72 on new layouts, at friction 0.35 to 0.8. [Clips of each way and how it fails](sim/bowl_placement/README_grips.md). The [bowl test](robot/cad/handheld/bowl_test.md) will check the grip with real bowls.
Plates come out the same and cups load with either hand. Clothes give no clear reason either way: the wider hand carried
7 of 12 folded towels and the stock one 5 of 12 ([run](docs/runs/release_1229/README.md)), which could be chance. With at least the extra 40 g and
at most 37 N (8.3 lbf) instead of 40 N (9 lbf), shared by the two fingers, bowls and cups still load (4 bowls and 2 to 4 cups, one try each; see "Bowls with one
hand" in [the loading README](sim/dishwasher_loading/README.md)). A 10% loss would leave about 36 N (8.1 lbf), which wasn't tried.

### For folding clothes: silicone on the fingers' inner faces (about +$16)

Not in the totals above.

**Don't buy it yet.** The reason for it is that stickier cloth slipped out of plain fingers in the simulation, and faults found on
2026-12-31 put that in doubt (`sim/laundry_folding/README.md`). It waits for new runs, and for a measurement of how much real cloth sticks to cloth.

| Part | Qty | Unit | Subtotal | Price status |
| --- | --- | --- | --- | --- |
| [Silicone sheet, 40A, 1/16 in, adhesive back, 6 x 6 in](https://www.zoro.com/zoro-select-silicone-rubber-sheet-w-adhesive-40a-116t-x-6w-x-6l-bulk-rs-s40-226/i/G2416183/), enough for all four fingers with spares | 1 | $15.69 | $16 | Listed price, from a copy of the page saved in October |

- **Not needed with the wider hand:** the sheet listed there leaves enough over.
- **Why:** how much cloth sticks to cloth is a guess in the simulation. If it sticks more than assumed, plain fingers lose long tops and long
  trousers as they lift them; grippier ones hold on.
- **Only on the inner faces.** With grippy fingers all over, the opening hand dragged cloth away in 25 of 42 folding runs; with only the inside grippy, in none.
- Two layers of 1/16 in take about 3 mm off the 12 cm opening. Details: [sim/laundry_folding](sim/laundry_folding/README.md).

<a id="optional-for-either-robot-bigger-casters-and-a-pivoting-rear-axle"></a>

### Optional: bigger casters and a pivoting rear axle

Not in the totals above. **I'd include the axle (about $140 in parts) and skip the 6 in casters.** In simulation
neither helps the robot over taller thresholds, because the driven front wheels are the limit and the published
casters are already 5 in. The axle does keep more grip on uneven floor, and its casters further back make tipping forwards harder. Details: [sim/base_rolling](sim/base_rolling/README.md).

![The pivoting rear axle](docs/img/rear_axle.png)

The axle's brackets are [designed](robot/cad/rear_axle/README.md), with a cutting drawing, screw list and assembly
steps, but not built or load-tested.

| Part | Qty | Unit | Subtotal | Casters only | Axle only | Both | Price status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [6 in swivel caster, rubber, plate mount, 260 lb](https://www.zoro.com/zoro-select-swivel-plate-caster-tpr-6-in-260-lb-p14s-rp060k-12/i/G1647651/) | 2 | $25.49 | $51 | yes | | yes | Listed |
| Spacers raising the front wheels 39 mm, for the 6 in casters | 1 set | $10 | $10 | yes | | yes | Guess; not designed |
| Five bracket plates: [1/4 x 4 x 36 in 6061 bar](https://www.ebay.com/itm/336290511933), cut and drilled yourself | 1 | $50.99 | $51 | | yes | yes | Listed, but that one is sold |
| Rear beam: 3060 profile, 456 mm | 1 | $4 | $4 | | yes | yes | Est. from a shorter piece's list price |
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

## License

The project's own code, documents and design files are under the [GNU Affero General Public License, version 3](LICENSE) only. Whoever passes on a changed copy, or runs one
as a service for others, has to offer those people its source.

**Others' parts stay under their own terms**, listed in [NOTICES.md](NOTICES.md). The important one: the robot's model, its meshes and the pictures of it come from
[AhaRobot](https://github.com/hilookas/astra_hardwares), whose authors add to the GPL 3.0 that **nobody may use them commercially**. So nobody can sell
a robot based on AhaRobot's files without its authors' permission, whatever license they have from this project.

**Commercial licenses.** To use the project's own parts in a product or service without the AGPL's terms (keeping your changes private, for one), ask about a commercial
license through a GitHub issue. It can't include anything that belongs to others. So that this stays possible, contributions are accepted only with permission to license them the same way.

**Additional permission under GNU AGPL version 3 section 7.** If you modify this Program, or any covered work, by linking or combining it with the design files, robot description,
firmware or control software of [AhaRobot](https://github.com/hilookas/astra_hardwares) (or a modified version of any of them, including those in this repository), containing parts
covered by the terms of their own licenses, the licensors of this Program grant you additional permission to convey the resulting work. Corresponding Source for a non-source form of
such a combination shall include the source for the parts of AhaRobot used as well as that of the covered work. This permission covers only the project's own parts:
AhaRobot's own terms still apply to AhaRobot's, its ban on commercial use included.

**No warranty, no liability.** Everything here, designs, instructions and prices included, is provided as it is, under [sections 15 to 17](LICENSE) of the AGPL.
Whoever builds or runs something from it is responsible for checking that it is safe.
