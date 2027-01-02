# Robot design study: how high a cupboard can each design use?

`reach_2d.py` is a quick side-view check, not a full simulation. Each design is a
planar arm facing the wall, its links are capsules and the fixtures are rectangles.
The kitchen is the `dish_unloading` scene: counter 0.90 m, cupboard front 30 cm behind
the counter front and 35 cm deep, bays 20.8 cm clear. The gripper must be level within
15 degrees, and the bumper stays 2 cm from the counter. Link lengths and shoulder heights
for products are estimates from their published reach and lift range. The DIY rows are
hypothetical designs.

```
python sim/design_study/reach_2d.py
```

Result (2026-12-28): the highest bottom-shelf floor whose front (8 cm in) / back (25 cm in)
the gripper reaches, by how far the shoulder sits behind the bumper.

| Design | Setback 5 cm | Setback 12 cm | Setback 20 cm | Gripper-down top, 40 cm out |
| --- | --- | --- | --- | --- |
| Nori A3 (est. shoulder 0.59-1.35 m, 55 cm arm) | 1.58 / none | 1.46 / none | none / none | 1.35 |
| Piper arms on YOR lift (shoulder 0.60-1.24 m) | 1.64 / 1.38 | 1.58 / none | 1.48 / none | 1.44 |
| Piper arms, shoulder to 1.60 m | 2.00 / 1.74 | 1.94 / none | 1.84 / none | 1.80 |
| DIY pitch arm 30+28 cm, shoulder to 1.45 m | 1.92 / 1.66 | 1.86 / 1.56 | 1.78 / none | 1.71 |
| DIY pitch arm 30+28 cm, shoulder to 1.60 m | 2.00 / 1.82 | 2.00 / 1.72 | 1.92 / none | 1.86 |
| DIY pitch arm 33+30 cm, shoulder to 1.45 m | 1.96 / 1.74 | 1.92 / 1.66 | 1.86 / 1.42 | 1.78 |
| Telescoping arm, 0.20-1.60 m | 1.58 / 1.54 | 1.58 / 1.54 | 1.58 / 1.54 | 1.45 |

For comparison, the full MuJoCo model of the stock AhaRobot (SCARA arms) reaches no shelf
with a 1.40 m floor, and its gripper-down top is about 1.15 m. With 60 cm more lift it
reaches only the shelf fronts (`sim/dish_unloading/README.md`).

Main lessons: an arm whose shoulder and elbow pitch in the vertical plane can reach into
a shallow bay that a horizontal (SCARA) arm can't fold into. The shoulder's setback behind
the bumper matters about as much as lift height. The scan reports only the highest floor
reached, and doesn't check every lower floor.

## Pitch-arm AhaRobot in the full MuJoCo sim (2026-12-28)

`robot/aharobot/aharobot_pitch.xml` is the hypothetical "DIY pitch arm 30+28 cm,
shoulder to 1.45 m" row above built into the full model (see `robot/aharobot/README.md`).
All results are simulated, in the stock kitchen (counter 0.90 m, shelf floors 1.40 /
1.62 / 1.84 m). Masses, gains and the DM-J4310 torques are estimates.

| Check | Pitch arm | Stock AhaRobot |
| --- | --- | --- |
| Cupboard spots reached, gripper level, no collisions (`aharobot_reach.py --variant pitch`) | 10 of 12 (misses only the top shelf's backs) | 0 of 12 |
| Static torque, arm straight out, 1 kg (2.2 lb) in the gripper (shoulder / elbow / wrist, N·m) | 14.1 / 7.1 / 2.3 against 24 / 12 / 3 rated: 1.3x margin at the wrist | wrist 2.9 of 3.4 at 1.5 kg (3.3 lb) |
| Dishwasher loading, 3 layouts x 10 items (`aharobot_trials.py --variant pitch`) | 8 of 30 | 24 of 30 (rerun after the planner fix below) |
| Counter to cupboard, seed 2 (`shelf_trials.py`) | 0 of 4 | not reachable |

The loading and shelf scores measure the scripted experts more than the hardware. They
were written for the SCARA arm: the cup-tipping push doesn't tip cups with the new arm
(0 of 6), the plate pinch slips (dinner plates 0 of 3), cutlery fails on the basket's
pre-place pose or the final check, and bowls still exceed the 12 cm gripper. In the shelf
trial the mug was picked upright (with a higher pinch) but no collision-free pose fit it
on the 1.84 m top shelf. Use the reach and torque rows for the hardware choice.

For your own measurements:

```
python sim/dish_unloading/scripts/aharobot_reach.py --variant pitch --cab-z0 <floor> --counter-z <counter>
python sim/design_study/shelf_trials.py --variant pitch --cab-z0 <floor> --counter-z <counter>
```

### Follow-up checks (2026-12-28, simulated)

- **Cupboard, bottom and middle shelves** (`shelf_trials.py --shelf shelf_0_0` / `shelf_1_0`, layout 0):
  the mug went onto the 1.40 m shelf upright. On the 1.62 m shelf it was placed but slid off.
  Dinner and side plates: no base pose found (best IK error 3 cm); the dinner plate also
  tilts 34 deg in the fingers when lifted.
- **Basket** (`basket_pour_test.py`, a simple time-limited motion instead of the expert's
  planner): the pitch arm holds the basket 8 to 32 cm above the counter; the stock robot
  finds no pose for that. Tilting with the wrist stops at about 30 deg (wrist limit with
  the gripper pointing down). Tilting with the elbow: stock fingers got 1 to 2 of 4 pieces
  out before the basket slipped; hypothetical flat pads, roll 90 deg, got 4 of 4 out at
  105 deg, then the basket slipped out.
- **Dinner plates in loading** drop during the carry even when the planned move is under
  2 deg (the script's original carry move flipped the elbow 220 deg; avoiding that didn't
  help, nor did moving 4x slower). Cause unknown. Side plates load 3 of 3.
- **Without the shoulder yaw motor** (`--variant pitch_noyaw`): the reach check found no
  target reachable at all, including the dishwasher racks, which points to a problem with
  the test rather than an answer.

### Plate slip and gripper (2026-12-28, simulated)

A change of mine to `grasping.plan_base` had altered when the stock robot's base search
stops, which broke its plate grasps; fixed in 5958c9c (stock loading back to 24 of 30,
the pitch arm 8 of 30 after the fix).

`plate_pinch_steps.py` follows one dinner plate pinch step by step. Same fingers, same
grip force (about 17 N / 3.8 lbf at the actuator once closed) on both arms. The difference: the
pitch arm's large reconfiguring move to the pre-grasp pose (shoulder 150 deg, elbow
-283 deg) pushes the plate 69 mm along the counter, so the fingers close 138 mm from the
plate's centre (on the rim) instead of 60 mm (stock), and the plate tips 34 deg and slips.
Reconfiguring 25 cm above the pre-grasp pose and coming straight down cut the push to
21 to 42 mm; the plate then stayed held 2 s (flat pads: tilt 6 deg; stock fingers:
22 deg). So the slip comes from the script's arm motion, not the fingers or the arm.
The modelled flat pads, on the stock arm, caught the plate edge on the approach and
flipped it: pads for rim pinches must be thin and chamfered at the tip.

### After the come-from-above fix (5db8f07)

Pitch-arm big moves now unfold 30 cm above the goal, and its IK keeps the elbow bent the
same way as the stow pose (the branch flip was what swung the arm down through the
counter). Dishwasher loading, same 3 layouts, by item (pitch / stock):

| Item | Pitch arm | Stock |
| --- | --- | --- |
| Fork | 2 | 2 |
| Table knife | 1 | 3 |
| Spoon | 1 | 2 |
| Teaspoon | 1 | 3 |
| Chef knife | 3 | 3 |
| Dinner plate | 3 | 3 |
| Side plate | 2 | 3 |
| Bowl | 0 | 0 |
| Mug | 0 | 3 |
| Glass | 0 | 2 |
| **Total** | **13 of 30** | **24 of 30** |

Cutlery mostly fails at "no base pose" for the basket's pre-place pose (best IK error
4 to 5 cm). Cups fail at the turn-over step: the push that tips a cup onto its side
doesn't tip it with this arm, and the lying glass can't be re-picked. Plates onto the
1.40 m shelf: still no base pose (best IK error 3 to 3.5 cm) on 2 layouts.

## First shelf: taller lift or new arms? (2026-12-29, `first_shelf.py`)

Counter to the 1.40 m shelf, 5 dish types, dish moved up to 12 cm along the counter
(`--jitter 0.12`), 4 seeds. `tall` here is the stock arms and **stock gripper** on lifts
35 cm longer.

| Shelf floor | tall | pitch |
| --- | --- | --- |
| 1.40 m | 20 of 20 | 20 of 20 |
| 1.45 m (1 seed) | 4 of 5 (bowl) | not run |
| 1.50 m (1 seed) | 4 of 5 (bowl) | 3 of 5 (bowl, glass) |
| 1.60 m (1 seed) | 2 of 5 (bowl, mug, glass) | 3 of 5 (bowl, mug) |

Missed types in brackets. At 1.40 m, stock AhaRobot and `pitch_noyaw` got 0 of 5.

What changed since the "no base pose" results above:

- Plates were blocked by the gripper, not by reach: the lower finger and the hand hit the
  shelf when a plate is slid in level. Now the plate is set down with its rim over the shelf
  edge, let go, and pushed in with closed fingertips. Bowls too, held by the front wall.
- The base position and heading are solved together with the arm, instead of tried on rings.

Limits: one dish at a time, an empty shelf, no stacking, plates staged with their rim over
the counter's edge, the simulator's own object poses instead of cameras, and a base that
can slide in any direction. When the base isn't facing the cupboard (within 20 degrees) the
arm alone has to reach in, but how a two-wheeled base gets to such a spot isn't simulated.

## Shelves in an unknown kitchen: more lift, or a post under an arm (2026-12-29)

First shelf at 1.40 and 1.55 m (bays 0.22 m apart), second shelf at 1.68 and 1.83 m (0.28 m
apart, with the cupboard's lower shelf in place). `python sim/design_study/first_shelf.py --robot NAME
--shelf shelf_0_0 --cab-z0 1.55`, or `--shelf shelf_1_0 --cab-z0 1.55 --spacing 0.28` for the
second shelf. Dishes placed, of 5 types x seeds (seeds 1 and 2 with `--jitter 0.12`):

| Robot | 1.40 m | 1.55 m | 1.68 m | 1.83 m |
| --- | --- | --- | --- | --- |
| `tall` (+35 cm lift, stock gripper) | 5 of 5 | 2 of 5 | 0 of 5 | 0 of 5 |
| stock arms, +50 cm (`--lift-extra 0.5`) | | 5 of 5 | 2 of 5 | 0 of 5 |
| stock arms, +65 cm | | 5 of 5 | 5 of 5 | 2 of 5 |
| stock arms, +80 cm | | 5 of 5 | 5 of 5 | 5 of 5 |
| +35 cm lift, 45 cm posts on both arms | 15 of 15 | 15 of 15 | 15 of 15 | 15 of 15 |
| `tall_onepost`, working with its left arm | 15 of 15 | 15 of 15 | 15 of 15 | 15 of 15 |
| `pitch` | 5 of 5 | 4 of 5 | 3 of 5 | 0 of 5 |
| pitch, 45 cm posts on both arms | 15 of 15 | 15 of 15 | 15 of 15 | 15 of 15 |
| `pitch_onepost`, left arm | 14 of 15 | 14 of 15 | 14 of 15 | 14 of 15 |

**Script or reach?** The new arms' earlier misses at 1.50 m and above were both:

- Script, fixed: the hand flipped over next to the dish because the grasp was solved again
  instead of using the planned pose; the robot drove in before its lift had arrived, which
  put a glass on the shelf below; an arm folding while it rose caught under the head's mount; and
  600 tries were too few to find some base poses (now 2,500 for placing).
- Reach: `pitch` without a post finds no pose for the bowl at 1.55 m, for the bowl and mug at
  1.68 m, or for any dish at 1.83 m in 2,500 tries. That is strong evidence, not a proof.
- `pitch_onepost` loses the bowl from one start position, before the shelf matters. The motion
  planner fixes it, see below.

**With the motion planner** (`--planner`, `robot/aharobot/planning.py`; needs `pip install ompl`).
It plans the big arm moves in front of the counter and the cupboard. A base position also only
counts if the planner finds a clear way for the arm to get into its starting pose there. The
moves into the cupboard and back stay straight lines. Same 15 dishes at 1.40, 1.55 and 1.83 m:

| Robot | On the shelf, without | On the shelf, with | Arm hit something harder than 20 N (4.5 lbf), without | with |
| --- | --- | --- | --- | --- |
| `tall_onepost` | 45 of 45 | 45 of 45 | 15 | 10 |
| `pitch_onepost` | 42 of 45 | 45 of 45 | 3 | 0 |

- The three misses are one start position of the bowl, at each height. The arm was sent to a pose it
  can't unfold into, and jammed against its own base. With the planner that pose is rejected, and
  the bowl is taken by another part of its rim.
- All hits on `tall_onepost` are its hand grazing its own forearm (up to 51 N / 11 lbf) with bowls and
  side plates. The one I traced is in the push at the end, a straight line, which isn't planned.
- On an empty shelf the planner changes little: 222 of 234 planned moves were clear in a straight
  joint-space line anyway. The next section has shelves with dishes on them.
- For both ways of moving: when the base faces the cupboard, it may now back the hand out if the
  arm has no room to fold. That matters most with posts on both arms, where the new arms
  went from 8 of 15 to 15 of 15 at 1.40 and at 1.55 m, on code from just before the fixes above.

### Shelves that already hold dishes (`--full`)

`python sim/design_study/first_shelf.py --robot tall_onepost --cab-z0 1.55 --full --planner
--scanned dinner_plate_ruby_ring mug_white` fills the shelf with the same kind of dish, differently
for each seed: a stack of 1 to 4 plates (the new one goes on top), 1 to 3 nested bowls to one side, or
cups three across and two deep with one gap. `--scanned` uses the
[realistic dishes](../dish_unloading/README.md#realistic-dishes).

First shelf at 1.55 m, `--jitter 0.12`, seeds 10 to 14, which weren't used while writing the script
(one bug showed up in seed 14; it was fixed and everything run again):

| Robot | Simple dishes, without / with the planner | Scanned dishes, without / with the planner |
| --- | --- | --- |
| `tall_onepost` | 25 / 25 of 25 | 23 / 23 of 25 |
| `pitch_onepost` | 25 / 25 of 25 | 24 / 24 of 25 |

- No dish was dropped or knocked over, and none that was there moved more than 0.5 cm.
- The misses are the robot finding no way to fit: twice a mug whose handle needs the room the
  hand needs, once a dinner plate onto a stack of four. It then keeps the dish in its hand.
- **The planner made no difference here.** Every planned move was clear in a straight joint-space
  line. Shelves are entered from the front, and the gaps are too narrow for a detour. What matters
  is choosing the spot, the base position and the arm pose together, and checking hand and dish
  against everything on the way in and out. Both columns do that.
- What it took: cups that don't fit with the hand around them are set down at the front edge and
  pushed in, low enough not to tip over. Real plates lean on the stack below, so the push aims at the
  raised rim and is repeated if the fingers slip off (up to 4 times). `st.item_low` was up to 4 cm
  off for scanned dishes, which dropped them from that height.

Limits: exact positions from the simulator, one kind of dish per shelf, one scan per kind, and nothing
stacked in front of the free spot.

**Dishwasher loading**, 10 types x 3 layouts (2 to 4), bowls with `--bowl-mode slide_two_hands --wire-rack`.
"Creep fixed" is `--noslip 10`: at MuJoCo's setting of 0, everything held creeps out of closed fingers.

| Robot | As first published | Creep fixed | Creep fixed and `--planner` |
| --- | --- | --- | --- |
| stock | 27 of 30 | 28 | 29 |
| `tall_onepost` | 27 | 26 | 29 |
| `pitch` | 19 | not run | 19 |
| `pitch_onepost` | 15 | 14 | 19 |

- The three side plates `tall_onepost` missed were a script fault: the hand hit its own forearm on
  the way. With the planner all three load.
- The new arms' remaining misses are forks, spoons and teaspoons (no base position found that
  reaches the basket, or crooked) and bowls (no base position for both hands). Not known whether that's the arm.
- Bowls depend on the layout: with the creep fixed, layouts 0 to 2 gave `tall_onepost` only 1 of 3
  ([loading README](../dishwasher_loading/README.md)), against 3 of 3 here.
- With posts on both arms, on older code, 8 of 30 (stock arms) and 6 of 28 (new arms).

## Unloading with one arm on a post (2026-12-29)

`unload_onepost.py`: the low right arm takes a dish out of a full rack and sets it on the
counter, then the high left arm puts it on a 1.55 m shelf. Real finger contact, creep fixed.

    MUJOCO_GL=egl python sim/design_study/unload_onepost.py --robot tall_onepost --seeds 2 3 4 5 6
    MUJOCO_GL=egl python sim/design_study/unload_onepost.py --robot pitch_onepost --dishwasher real --seeds 2 3 4

| Robot | Simple dishwasher, 5 dishes x 5 layouts | Realistic dishwasher, x 3 layouts |
| --- | --- | --- |
| `tall_onepost` | 25 of 25 | 15 of 15 |
| `pitch_onepost` | 24 of 25 | 15 of 15 |

- **The one miss** is a mug the high arm found no way to grip on the counter. The low arm reached the
  counter, but only with the handle in the way, so it's how the two halves are planned (separately), not height.
- **"The gripper is the limit for bowls" was wrong**, at least here. Bowls held by their foot fell while
  driving only because of the creep. The high arm then grips the foot at a slope, sets the bowl
  down at the shelf's edge and pushes it in. This leans on the assumed finger friction (1.5, rubbery pads).
- Other script faults fixed on the way: the base was picked from a few fixed spots instead of
  solved with the arm (side plates had none), and hands came in level and hit the rack's wall.
- **Easier than real life:** one dish per run, taken in the easiest order; the rest of its rack is full,
  but the other rack and the cutlery are left out; the shelf is empty; neighbours may be nudged;
  rack and door are already open; positions come from the simulator. Cups and bowls end upside down on the shelf.
- The planner wasn't used. The layouts were also the ones used while fixing the script.
- **Rerun on 2026-12-30 with nothing frozen.** MuJoCo's sleep can freeze a dish that has only just begun to tip. The scripts
  now wake everything after each placement and for 2 s before scoring: 77 of 80 against the 79 above (`tall_onepost` 25 of 25 and
  14 of 15, `pitch_onepost` 25 of 25 and 13 of 15). The three misses are glasses a finger landed on. The one on `tall_onepost`
  fails the same way without the waking, so freezing wasn't hiding it.

### A whole load in one go (`unload_full.py`)

Every plate, bowl, mug and glass of a full dishwasher, one after the other in one scene: dinner and side
plates stacked at 1.55 m, cups on one 38 cm wide shelf at 1.83 m and bowls on the one beside it.

    MUJOCO_GL=egl python sim/design_study/unload_full.py --robot tall_onepost --dishwasher real --seeds 2 3 4 5 6

| Dishes on their shelf | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| Simple dishwasher, layouts 2 to 6 | 55 of 56 | 56 of 56 |
| Realistic dishwasher, layouts 2 to 6 | 54 of 56 | 56 of 56 |
| Two layouts not used while fixing the script (7 simple, 8 realistic) | 21 of 24 | 24 of 24 |

- **Rerun on 2026-12-30** with today's code and nothing frozen before scoring: layouts 2 to 6 gave 112 of 112 on each robot (56 per dishwasher).
  The bullets below are about the older runs in the table.
- **What `tall_onepost` misses is cups.** Five of its six misses found no way onto the cup shelf among the 3 or 4 cups
  already there: the stock arm comes in level and needs room beside the cup. The order matters (glasses first left out all 3 mugs of
  layout 3). A second cup shelf fixed it, see below. The sixth was a mug lost while picking it up.
- **Time:** about 2.5 simulated minutes a dish, 22 to 38 a load, at the slow speeds of these scripts and one arm at a time.
- **Faults fixed on the way:** fingers opened too far between plates pushed the next one over; glasses at the rack's edge are now gripped
  from above; a hand that lands on something backs out and tries again later.
- **Speed of the simulation:** MuJoCo's sleep. In the realistic racks plates tremble and never sleep at the default
  tolerance, so it is 5e-3 there.
- **Still easier than real life:** in this table the simulator slides the racks, and it gives the positions; the chef knife and cutlery are left
  out or left behind; dishes that find no place are dropped on purpose; finger friction is assumed (1.5).

### From a shut dishwasher, with the cutlery (`--door --cutlery`)

The dishwasher starts shut. The robot opens the door, pulls the lower rack out, swaps the racks for the cups and the
chef knife, and swaps them back for the cutlery basket (`unload_cycle.py`, built on `sim/dishwasher_cycle`).
Side plates now go on top of the dinner plates, and glasses on the shelf that frees at 1.55 m.

    MUJOCO_GL=egl python sim/design_study/unload_full.py --robot tall_onepost --dishwasher real --seeds 3 6 --door --cutlery

| Layouts 3 and 6 | Dishes | Door and rack steps | Cutlery in its slot | Chef knife in its block |
| --- | --- | --- | --- | --- |
| `tall_onepost`, simple | 28 of 28 | 12 of 12 | 12 of 13 | 1 of 2 |
| `tall_onepost`, realistic | 28 of 28 | 12 of 12 | 11 of 13 | 2 of 2 |
| `pitch_onepost`, simple | 28 of 28 | 12 of 12 | 10 of 13 | 2 of 2 |
| `pitch_onepost`, realistic | 28 of 28 | 12 of 12 | 12 of 13 | 2 of 2 |

- **What still fails is cutlery:** pieces that slip from the fingers over the drawer or find no way into their slot, and
  pieces that end up where no grasp is found afterwards. One chef knife found no way into the block.
- **Time:** 45 to 57 simulated minutes a run.
- **Plates in the simple dishwasher** rolled up to 15 cm along their flat rack when it moved. The simple racks now have
  rolling friction (1 cm) with `--door`; the realistic racks' wires hold plates without it.
- **Fingertips between rack wires** couldn't close on a mug; they are lifted 2 cm and tried again.
- **Planning limits are in wall-clock time.** On a busy computer they ran out and the robot took an unplanned way
  into the door. `unload_cycle.py` sets them longer; 10 of 10 repeats with 10 at once on 4 cores then worked.
- **Still easier than real life:** the simulator opens and shuts the cutlery drawer and gives the positions. Finger
  friction is assumed (1.5). Both layouts were also used while fixing the dish steps.

**Two layouts not used while fixing anything (7 and 8), after more cutlery and knife fixes (2026-12-30).** Same command.

| Layouts 7 and 8 | Dishes | Door and rack steps | Cutlery in its slot | of which facing the slot's way | Chef knife |
| --- | --- | --- | --- | --- | --- |
| `tall_onepost`, simple | 24 of 24 | 12 of 12 | 15 of 15 | 15 | 2 of 2 |
| `tall_onepost`, realistic | 24 of 24 | 12 of 12 | 14 of 15 | 14 | 2 of 2 |
| `pitch_onepost`, simple | 24 of 24 | 12 of 12 | 14 of 15 | 12 | 2 of 2 |
| `pitch_onepost`, realistic | 24 of 24 | 12 of 12 | 13 of 15 | 11 | 1 of 2 |

**Rerun on 2026-12-30** with today's code and nothing frozen before scoring: again all 96 dishes and 56 of 60 pieces of cutlery (28 on
each robot), now with 55 facing the slot's way, and 8 of 8 chef knives. No dish or piece moved while settling. 39 to 61 simulated minutes.

Before those knife fixes, and with the simulator moving the racks, 16 runs (layouts 2 to 5) gave 170 of 172 dishes,
117 of 132 pieces of cutlery (teaspoons 17 of 24, the rest 100 of 108) and 11 of 16 chef knives.

How the cutlery and knife steps work (`unload_cutlery.py`), and what they needed:

- **Order:** table knives, forks, spoons, teaspoons. The longer pieces lean over the teaspoons.
- **Slots** come from cameras above the drawer, with item labels from the simulator.
- **Against a basket wall or handle** a finger has no room, and closing on the wall lost the piece. Such grips are now
  ruled out beforehand, and the hand may turn about the shaft instead.
- **A piece hanging low pushed the open drawer shut** while the robot drove. It is lifted clear first.
- **The chef knife takes both arms.** The low arm lays it on the counter with its handle over the edge, and the high arm
  takes the end of the handle, hangs it blade down and lowers it into the block. It sagged askew in the fingers, so the
  grip is eased until it hangs straight, then closed. That relies on simulated friction, and would need trying on a real gripper.
- **Where the knife is laid matters (fixed 2027-01-01).** On layout 20 `pitch_onepost` laid it 30 degrees askew with its handle towards the open door. Its high arm
  then couldn't take it level and straight on, the only grip that suits the block. Now the low arm only picks places where the high arm can, and lays the
  knife within 15 degrees of straight if it can.
- **How often the knife step works:** 22 of 24 on `tall_onepost` (`vary_knife.py`, exact positions, both dishwashers, arms on their force sensors' mounts;
  21 of 24 with `HOMEBOT_ARM_SENSORS=0`), with the knife shifted up to 3 cm and turned up to 5 degrees in the rack, and the block moved and turned up to 20 degrees
  within the robot's reach. Both misses are in the simple dishwasher with the knife nearly 3 cm to the right: no way to stand reaches a grip there.
  An earlier version of this page said 25 of 25 over layouts 20 to 32. That was mostly one case repeated, because every layout puts the knife and the block
  in the same place. `pitch_onepost` hasn't been tried with them varied.
- **The knife block must stand near the front:** its middle at most about 43 cm from the counter's front edge (usually 42 here). Both robots run out of reach past
  43 to 45 cm, depending on how the block is turned. With `--localize` the block is moved by up to 5 cm, and on layout 20 it stands at 47 cm, so the knife can't go in there.
- **Still fails:** pieces dropped above the drawer or put in the wrong slot, then not gripped again; teaspoons against a
  wall; one knife the high arm of `pitch_onepost` found no way to reach.

### The robot opens the drawer and finds the cutlery itself (`--vision`)

With `--vision` the low arm pulls the cutlery drawer open by its handle and shuts it at the end. The camera on its wrist
reads which cutlery lies in each slot and which way it faces, then looks for the pieces in the basket, again after each
one it takes (`see_cutlery.py`; how the finding works is in `robot/vision/README.md`).

    MUJOCO_GL=egl python sim/design_study/unload_full.py --robot tall_onepost --dishwasher real --seeds 7 8 --door --cutlery --vision

| Layouts 7 and 8 | Dishes | Door and rack steps | Cutlery in its slot | of which facing the slot's way | Same, exact positions (above) | Chef knife |
| --- | --- | --- | --- | --- | --- | --- |
| `tall_onepost`, simple | 24 of 24 | 12 of 12 | 11 of 15 | 10 | 15 of 15 | 2 of 2 |
| `tall_onepost`, realistic | 24 of 24 | 12 of 12 | 11 of 15 | 11 | 14 of 15 | 2 of 2 |
| `pitch_onepost`, simple | 24 of 24 | 12 of 12 | 12 of 15 | 12 | 14 of 15 | 2 of 2 |
| `pitch_onepost`, realistic | 24 of 24 | 12 of 12 | 10 of 15 | 10 | 13 of 15 | 1 of 2 |

One run each, from commit cbd41ef, on layouts not used while building this. The exact-position runs are older and
moved the arm without the motion planner, so the difference is not only the camera's.

- **By kind:** spoons 18 of 20, table knives 13 of 16, forks 7 of 12, teaspoons 6 of 12.
- **The drawer** opened and shut in all 8 runs. Every slot was read as the right kind, and one slot of 32 as facing the wrong way.
- **The 16 misses:** 7 were never gripped firmly, 5 were taken for another kind and put in its slot, 3 were dropped on the way,
  and 1 was never tried. In 74 of 91 tries the kind was right.
- **Time:** 54 to 78 simulated minutes a run, against 38 to 60. Each look takes about 25 s (`tall_onepost`) or 75 s (`pitch_onepost`).
- **Known beforehand:** the shapes of the cutlery, where the basket stands in the rack, and where the slots are in the drawer.
- **Still from the simulator:** how a piece sits in the hand once gripped, whether it is held, the drawer handle's place,
  how high a slot is filled, obstacles for the planner, and everything about the dishes and the chef knife.

#### A second look before each grip (2026-12-30)

The hand now stops 10 cm short of the piece, looks again and corrects its aim, also after every miss. On the way a planning
mistake turned up: the left finger had been checked on the wrong side of the hand, so fingers landed on the basket's
wall unnoticed. That is fixed, the fingers' path while closing is checked too, and there are more ways to grip teaspoons.

The old and new versions on layouts 9 and 10, not used while building this. Cutlery only, with the dishes already put away.
One run each; pieces in their own slot after 2 s with nothing frozen (four old and two new runs were scored just before that):

| Layouts 9 and 10 | Without (669d4b8) | With the second look and the fixes |
| --- | --- | --- |
| `tall_onepost`, simple | 11 of 17 | 12 of 17 |
| `tall_onepost`, realistic | 11 of 17 | 13 of 17 |
| `pitch_onepost`, simple | 12 of 17 | 11 of 17 |
| `pitch_onepost`, realistic | 11 of 17 | 15 of 17 |
| **All** | **45 of 68** | **51 of 68** |

- **By kind:** teaspoons 6 to 15 of 20, spoons 20 to 17 of 20, forks 10 to 9 of 16, table knives 9 to 10 of 12. The
  gain is all in teaspoons. With one run each, the small drops may be chance.

Whole loads from a shut dishwasher (`--door --cutlery --vision`) on layouts 7 and 8 again, with nothing frozen before scoring. These are the
layouts of the table above, whose misses led to these fixes:

| Layouts 7 and 8 | Dishes | Cutlery in its slot | of which facing the slot's way | Before | Chef knife |
| --- | --- | --- | --- | --- | --- |
| `tall_onepost`, simple | 24 of 24 | 13 of 15 | 12 | 11 | 2 of 2 |
| `tall_onepost`, realistic | 24 of 24 | 12 of 15 | 12 | 11 | 2 of 2 |
| `pitch_onepost`, simple | 24 of 24 | 13 of 15 | 13 | 12 | 2 of 2 |
| `pitch_onepost`, realistic | 24 of 24 | 12 of 15 | 10 | 10 | 2 of 2 |

That is 50 of 60 against 44: teaspoons 8 of 12, forks 8 of 12, spoons 19 of 20, table knives 15 of 16. No dish or piece moved while
settling. A run takes 47 to 72 simulated minutes.

- **How much is the second look and how much the other fixes** was not measured separately.
- **What still fails** is mostly the name: a piece taken for another kind goes in the wrong slot. The second look rarely corrects that.
  When it finds nothing like the piece, the name was wrong in 8 of 8 cases, so a second opinion on the name is the next thing to try.
- Five runs were repeated from the start: one crashed (a piece outside the picture, fixed since) and four hit a time limit.
- **Slower to compute:** 31 to 53 minutes a run with four at once, against 14 to 33.

#### Dishes and chef knife by camera too (2026-12-31)

With `--vision` the dishes in the racks and the chef knife are now found by the head camera as well (`see_racks.py`; the method is in
`robot/vision/README.md`, "Dishes in a dishwasher rack"). The robot looks at the whole rack from three places, takes the surest dish,
checks on the others, and looks at everything again when one has moved. The fingers go down a little wider than with
exact positions, stop when they touch something, and feel up to 2 cm to either side.

    MUJOCO_GL=egl python sim/design_study/unload_full.py --robot tall_onepost --dishwasher real --seeds 12 13 --door --cutlery --vision

Whole loads from a shut dishwasher on layouts 12 and 13, one run each. Layout 11 was tried first and led to fixes:

| Layouts 12 and 13 | Dishes on their shelf | Same, exact positions | Cutlery in its slot | of which facing the slot's way | Chef knife |
| --- | --- | --- | --- | --- | --- |
| `tall_onepost`, simple | 21 of 22 | 10 of 11* | 11 of 14 | 10 | 2 of 2 |
| `tall_onepost`, realistic | 21 of 22 | 10 of 11* | 10 of 14 | 9 | 1 of 2 |
| `pitch_onepost`, simple | 21 of 22 | 10 of 11* | 12 of 14 | 11 | 2 of 2 |
| `pitch_onepost`, realistic | 21 of 22 | 10 of 11* | 10 of 14 | 10 | 0 of 2 |

\* Layout 12 only. Its third bowl finds no room on the shelf with exact positions either; that is all four misses. Every one of the 88 dishes
was found and taken out of its rack.

- **First tries:** 80 of 88 dishes were put away on the first try. 4 of 96 tries went to dishes that weren't there, wires that looked like one.
- **Time:** 56 to 82 simulated minutes a run with the cutlery. Dishes alone on layout 12 took about 30 with exact positions.
- **Chef knife:** all three misses are in the realistic rack, where it lies along the wires and wasn't seen. The search was improved after layout 13 and
  again after layout 12, so these loads don't show the final version. That version found the knife in 8 of 8 other layouts and saw none in the empty rack.
  Run alone, the knife step then ended in the block 5 of 6 times (layouts 18 to 20); once the pitch robot laid it where its high arm couldn't go on.
- **Cutlery** is the weak part, 43 of 56, for the same reasons as above.
- **Still from the simulator:** where the racks and the robot are (with 3 mm of driving error added; `--localize` lets the robot find them itself), where a dish is once it is out of the
  rack, whether the hand holds something, and the obstacles the planner avoids. The dishes' shapes are known beforehand.
- **Assumed:** plates face sideways and cups stand upside down, as in every layout here.

#### Telling similar cutlery apart (2026-12-31)

A fork standing head down shows a handle just like a spoon's. So once a piece is out of the basket, the robot holds it in front of its wrist
camera and takes three more pictures (`see_cutlery.py`, `held`; the method is in `robot/vision/README.md`, "In the hand"). It also looks at the
drawer a second time when two kinds in it are a close call. Two mishaps found on the way are fixed: a grip that catches the basket's wall and lifts it
(noticed after 4 cm, basket put back), and the pitch arm sweeping the basket to the floor when it moved aside for the closer look.

**It didn't raise the score.** Cutlery only, layouts 14 and 15, not used while building it, one run each:

| Layouts 14 and 15 | Without (3d6ab37) | With |
| --- | --- | --- |
| `tall_onepost` | 28 of 36 | 28 of 36 |
| `pitch_onepost` | 29 of 36 | 27 of 36 |
| **All** (facing the slot's way) | **57 of 72** (51) | **55 of 72** (54) |

It corrected some names and spoiled others: 5 pieces were gripped under a wrong name, against 2 without. So it now renames a piece only when it was
clearly made out in the hand. On the logs of those runs that would have avoided 3 of the 5.

Whole loads by camera with that last rule (5131a06), `--door --cutlery --vision`, on two more unused layouts, one run each:

| Layouts 16 and 17 | Dishes on their shelf | Cutlery in its slot | of which facing the slot's way | Chef knife |
| --- | --- | --- | --- | --- |
| `tall_onepost`, simple | 15 of 19 | 12 of 15 | 10 | 2 of 2 |
| `tall_onepost`, realistic | 19 of 19 | 10 of 15 | 10 | 1 of 2 |
| `pitch_onepost`, simple | 19 of 19 | 13 of 15 | 13 | 2 of 2 |
| `pitch_onepost`, realistic | 18 of 19 | 10 of 15 | 10 | 2 of 2 |
| **All** | **71 of 76** | **45 of 60** | **43** | **7 of 8** |

- **Cutlery** is no better than the 43 of 56 on layouts 12 and 13. By kind: spoons 19 of 20, forks 13 of 16, table knives 6 of 8, teaspoons 7 of 16.
  Every slot's kind was read right. Three of the 15 misses had a wrong name, all forks. **Teaspoons are 9 of them**, mostly because no way
  to stand reaches a free grip. That is the next thing to work on, not names.
- **Chef knife:** seen every time with the improved search. In the one miss no grip held in three tries.
- **Dishes:** three of the five misses, two bowls and a mug, are from one rack. One of the three pictures had been lined up about 6 mm off, so nothing matched in it.
  That is fixed since (`line_up` in `racks.py`, see below). Another plate wasn't seen again after the first look, and one slipped its grip three times.
- **A dish seen in the wrong place** was tried 11 times in one load, as each look put it a few mm elsewhere. It's now left after three tries at about the same spot.
- **Time:** 45 to 82 simulated minutes a run.
- **Still from the simulator:** as above, and that the basket has moved.

With both dish fixes, dishes only, on the two racks that had shown the faults: layout 17 (simple) 8 of 8 on each robot, and layout 16 (realistic) 11 of 11
on each (layout 16 ran before the `line_up` fix). The first look on layout 17 still missed two dishes with `tall_onepost`; later looks found them. These layouts
led to the fixes, so they show that the faults are gone, not how often a new layout goes well. On the 80 saved picture sets the finds stay as good.

#### A slotted basket for teaspoons (`--insert 3 --sorted --wells`, 2026-12-31)

Teaspoons were missed because they are hardly longer than the basket is high (14 cm against 11 cm). Many lean with 11 to 17 mm showing above a
divider and their tip on it, so a finger hits the divider in every grip. A shallower grip would hold the last 4 to 6 mm of the handle, and the camera
is up to 8 mm off. So this changes the basket instead, as an option; the plain basket stays the default:

- `--insert 3`: a 3 cm block raises the floor. In both dishwashers, with only teaspoons in the basket and exact positions, fingers then have room on 35 of 36
  teaspoons (8 layouts), against 20 of 36 without.
- `--sorted`: one kind per compartment, and the robot knows which. The insert is then only under the teaspoons.
- `--wells`: each compartment is split into 2 x 2 wells with one piece in each, as in slotted baskets. Pieces stand almost upright.

<img src="../../docs/img/cutlery_wells.jpg" width="60%" alt="Slotted cutlery basket in the realistic dishwasher, plates hidden">

In wells, handles are seen almost end-on, so the finder tries every way the known kind can stand in each well
(`LeaningFinder.standing` in `robot/vision/leaning.py`).

All three options together against the plain basket, cutlery only, by camera (code 0718c5a). Layouts 32, 35 and 36 weren't used while building this. They were
picked because they have 2 or 3 teaspoons each. One run per layout, robot, dishwasher and basket, 24 in all:

| In the right slot (facing the slot's way) | Plain basket | Slotted basket |
| --- | --- | --- |
| `tall_onepost`, simple | 20 of 26 (15) | 25 of 26 (21) |
| `tall_onepost`, realistic | 20 of 26 (20) | 20 of 26 (20) |
| `pitch_onepost`, simple | 20 of 26 (20) | 25 of 26 (25) |
| `pitch_onepost`, realistic | 18 of 26 (17) | 24 of 26 (24) |
| **All** | **78 of 104** (72) | **94 of 104** (90) |
| Teaspoons only | 18 of 32 | 28 of 32 |
| Forks only | 13 of 20 | 19 of 20 |

- **Most of the gain is on the fullest layout** (36, 12 pieces): 44 of 48 against 30. On layout 32 it was 24 of 28 with either basket.
- **"No base pose reaches a grasp"** came up once instead of 26 times.
- **What still goes wrong:** the fingers miss or lose the piece, 3 pieces were dropped while driving, and in the realistic dishwasher some upright pieces weren't
  seen surely enough. Once a fork's head leaned over the next well, and the fingers took it instead of the knife there.
- **`tall_onepost` in the realistic dishwasher didn't gain**, apart from one more teaspoon (6 of 8 against 5).
- **An empty well can look full**, which costs wasted tries: runs took 19 to 49 simulated minutes, against 17 to 42.
- **Not tested:** whole loads with this basket. In these runs the simulator puts the pieces in their wells; for a robot loading them see below.
- One run was repeated, because another program used up the memory and it was stopped.

##### Without slots in the basket, and loading the slotted one (2027-01-01)

What was simulated is an ordinary basket with thin dividers and a 3 cm block added, so both could be one piece that drops into the basket a dishwasher comes with.

<img src="../../docs/img/cutlery_baskets.jpg" width="80%" alt="The plain and the slotted basket with the same cutlery, walls see-through">

**Cheaper changes to an ordinary basket**, on layouts 35 and 36, by camera, one run per layout, robot and dishwasher (8 per basket, same code as above):

| Basket | In the right slot | Teaspoons |
| --- | --- | --- |
| Plain, kinds mixed | 54 of 76 | 9 of 20 |
| One kind per compartment (`--sorted`) | 62 of 76 | 10 of 20 |
| The same and a 3 cm block under the teaspoons (`--insert 3 --sorted`) | 61 of 76 | 12 of 20 |
| The same and a slot for each piece (`--insert 3 --sorted --wells`) | 70 of 76 | 17 of 20 |

- **Sorting alone helps, for free:** the robot can't take one kind for another. Teaspoons still lean out of reach.
- **The block adds nothing clear without the slots.** One run each, so differences of a few pieces may be chance.

**Loading the slotted basket** (`full_load.py --only fork table_knife spoon teaspoon --insert 3 --sorted --wells --hand stock --vision`, code 603ac27), from rows on the
counter, found by camera, on layouts 36, 42 and 44, which weren't used while building it. One run each, 12 in all:

| Alone in a slot for its kind | Simple | Realistic |
| --- | --- | --- |
| `tall_onepost` | 29 of 30 | 30 of 30 |
| `pitch_onepost` | 27 of 30 | 30 of 30 |

- No piece ended up in a wrong slot. Of the 4 misses, 2 were never seen on the counter, 1 was still in the hand because the robot got stuck on its way to a better place to stand, and
  1 fork was flung away as the hand let go.
- With the wider hand it was only run with exact positions, on the layouts used while building it: 68 of 68.
- The cutlery starts in tidy rows on the counter, not in a heap.

**Both in turn:** `full_load.py --save FILE` writes down where the robot left the cutlery, and `unload_cutlery.py --loaded FILE` unloads it from there. By camera, layouts 42 and 44, both
robots and dishwashers: 63 of the 70 pieces the robot had loaded reached the right drawer slot, including all 20 teaspoons (8 runs, one each).

Not tested: laundry with a post.
