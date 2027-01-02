# dishwasher_loading

Load a dishwasher from the counter: plates on edge in the lower rack's tines, cutlery in
the basket, bowls, mugs and glasses upside down in the upper rack, a chef knife flat on
the upper rack.

Built on the unloading task's kitchen (`sim/dish_unloading`): same dishwasher, racks,
items, floating "assisted grasp" gripper and gymnasium API, imported rather than copied.
Plain MuJoCo, CPU only, no downloads. (RoboCasa's LoadDishwasher would have been the
ready-made option, but its assets are on a host this project's cloud sandbox can't reach.)

```bash
pip install mujoco numpy gymnasium pillow imageio pytest
export MUJOCO_GL=egl
pytest sim/dishwasher_loading/tests -q --runslow       # ~30 s
python sim/dishwasher_loading/scripts/run_oracle.py --seeds 0 1 2 3 --gif
```

Add `--dishwasher real` to either script for a [realistic dishwasher](../dish_unloading/README.md#realistic-dishwasher---dishwasher-real)
with narrower tine slots, higher rack walls and a longer door (it downloads about 4 MB once).

## Episodes

`loading_layout(seed)` takes the unloading task's random dishwasher load for that seed
(1 to 4 dinner and side plates, up to 12 pieces of cutlery, up to 3 each of bowls, mugs
and glasses, maybe a chef knife) and puts it on the counter: plates stacked and cutlery
lying flat left of the dishwasher, bowls nested and cups standing right of the drawer.
The lower rack starts pulled out, the upper rack pushed in.

## Success

`env.evaluate()` per item: in the right rack, stopped moving, not held, and
plates standing on edge in their row of tines (normal within ~30° of the rack's x),
cutlery in the basket within 60° of upright, hollow items opening down, chef knife flat.

## Scripted expert

`LoadingOracle` (subclass of the unloading expert) places each item at the stable rack
pose the unloading task starts from, loads the lower rack, pushes it in, pulls the upper
rack out and loads it. Seeds 0 to 3: **60 of 78 items loaded (77%)**, about 50 s each on
a 4-core CPU. Misses are expert problems, not task problems: plates dropped onto a
neighbour, cutlery toppling in a full compartment, the last mug in a row tipping.

Like the unloading expert, its grasps are welds and its gripper doesn't collide. It
proves the scene and the checks, not that AhaRobot's gripper can do it. The unloading
thread's reach check found AhaRobot reaches both racks from beside the open door, not
standing over it; doing these placements with AhaRobot's own fingers is the next step.

## AhaRobot with its own grippers (real finger contact)

`dishwasher_loading/aharobot_loading.py` loads one item at a time with the simulated AhaRobot
(right arm), with no welds or snapping: the fingers have to hold the item by friction while
the robot lifts it, turns it to its rack pose, drives to the open dishwasher and lets go.

```
MUJOCO_GL=egl python sim/dishwasher_loading/scripts/aharobot_trials.py --seed 2 --gif --out /tmp/ahal
python sim/dishwasher_loading/scripts/aharobot_trials.py --wide-wrist --types mug glass bowl
```

Each trial picks a base pose with `grasping.plan_base` (IK plus collision checks, keeping the
chassis off the counter and the open door), drives there along a path that keeps clear of both,
grasps, re-plans the base for the rack pose and places. `--wide-wrist` widens the last wrist
joint (r6) from the URDF's ±90° to ±180°, to test whether that limit is what blocks an item.

### Turning cups over with the stock wrist

Cups, mugs and glasses go in the rack upside down, which a side grasp can't do with the
URDF's ±90° wrist roll. The expert now turns them over without a wider wrist:

1. **Tip it over from inside** (`tip_over_inside`): the closed fingers go 3 cm into the cup and
   push its far wall. The stock arms tip it along the counter, away from a mug's handle. The
   pitch arms can only reach away from their shoulder, so they tip it towards the wall.
   Pushing the near wall from outside (`tip_over`, `CUP_FROM_INSIDE = False`) slides a mug along
   at any height. It passed the trials below only because the arm had bumped the mug 1.5 cm to the
   side on its way there. With the start moved by up to 6 cm it loaded 1 of 6 mugs and 1 of 6
   glasses on the stock robot; from inside, 5 of 6 and 4 of 6.
2. **Re-pick it lying down** (`regrasp_lying`): approach along the cup's axis from its
   base end and pinch 4 cm in (7 cm for a glass, which crept out of the fingers at 4 cm). Tipping the hand to point down then leaves the cup hanging
   opening-down, with its centre of mass under the fingers.
3. **Place from above** like a plate or a knife, so the arm stays above the rack.

Laying the cup on its side with a 90° wrist roll was tried first and dropped. The rolled
wrist housing hits the counter unless the cup is let go from 8 cm, and from that height a
glass lands on its heavy base.

`--start-lying` stages a cup on its side to test steps 2 and 3 alone. `--no-regrasp` uses
the old side-grasp-only plan.

### With and without the motion planner (2026-12-29)

`--planner` (on by default since 2027-01-02; `--no-planner` for the old way) plans the big arm moves (`robot/aharobot/planning.py`), rejects arm poses that press
on the robot itself, and parks the idle arm at the top of its lift. Every kind of dish except
bowls, starts moved by up to 6 cm (`--item-jitter 0.06`):

| Robot | Loaded, usual motion | Loaded, planner | Trials where the arm pressed on something, usual / planner |
| --- | --- | --- | --- |
| `tall_stock_gripper` | 42 of 54 | **52 of 54** | 17 / 3 |
| `pitch` | 11 of 27 | **20 of 27** | 19 / 5 |

The pitch arms load all plates, cups and chef knives with the planner. Their 7 misses are all
cutlery: 5 have no base pose for the basket slot, 2 fell wrong. The tall robot misses 2 pieces of
cutlery, for the same two reasons.

Both columns use the new cup handling above, and hold cutlery by the end that will point up
in the basket. Some pieces go in handle down; held by the handle, no base pose reached their slot.
That was the cause of the cutlery misses in the older results below. The stock robot without the
planner loads 24 of 27 at the usual start spots, as before (now all the cutlery, but no glass),
and 43 of 54 with moved starts.

### Held items creep, and the bowls relied on it (2026-12-29)

With MuJoCo's `noslip_iterations` at 0, as in every result before this section, a held item
slowly creeps out of closed fingers. At 10, now the default, it doesn't (`--noslip 0` brings
the creeping back). Both current designs, layouts 0 to 2, wire rack,
planner on for everything but bowls (`slide_two_hands`):

| Robot | Items | Creeping (0) | Fixed (10) |
| --- | --- | --- | --- |
| `tall_onepost` | all but bowls | 27 of 27 | 27 of 27 |
| `tall_onepost` | bowls | 3 of 3 | **1 of 3** |
| `pitch_onepost` | all but bowls | 20 of 27 | 20 of 27 |
| `pitch_onepost` | bowls | 0 of 3 | 0 of 3 |
| stock | bowls, `slide_two_hands` | see below | 2 of 3 |
| stock | bowls, `held_two_hands` | see below | 2 of 3 |

So **the bowl results below hold only for the creeping simulator**. With it fixed the bowl
is tilted further once the right hand has left the rack, and in both `tall_onepost` failures
the left hand still touches it at the end. The two-handed bowl
modes have not been changed; `roll_over`, with an 18 cm opening, loads bowls at 10 (see below).

The pitch arms' mugs turned out to depend on it too: repeated, 18 of 18 loaded with creeping
and 0 of 18 without, so their 3 of 3 in the table was luck. The wire rack's bowl tines end
3 mm from a mug standing in its spot. A firmly held mug came down on a tine and was levered
onto its side. Loading now aims 1.5 cm further back (`MUG_BACK`): 9 of 9 on each design, 3 of
them with starts moved by up to 6 cm.

### Results (2026-12-28, layouts 0, 1 and 2, stock ±90° wrist)

| Items | Loaded | How it's held |
|---|---|---|
| Dinner plate, side plate | 6 of 6 | edge pinch from the front, plate hanging 8 cm into the hand, then turned upright |
| Fork, table knife, spoon, teaspoon | 10 of 12 | top-down pinch across the handle, dropped into the basket |
| Chef knife | 3 of 3 | same pinch, laid flat on the upper rack |
| Mug | 3 of 3 | pushed over, re-picked by the base end, placed opening-down from above |
| Glass | 2 of 3 | same; the miss landed in the rack but toppled when let go |
| Bowl | 0 of 3 one-handed | with both hands, see "Bowls" below |

In total 24 of 30 with one hand per item. Rerun 2026-12-29 with the code as it is now: the
27 items other than bowls load 24 of 27 on the solid rack and 24 of 27 on the wire rack
(the same three misses on both: two cutlery slots with no base pose, one glass that topples).

### Bowls (stock 12 cm gripper, both hands)

The 15 cm bowl is wider than the gripper's 12 cm opening, so it can't be clamped around
the outside, and every one-handed way of getting it into the rack upside down failed (list
at the end of this section; a hand that opens wider is the next section). What works is to use the counter's front edge for a gap under
the rim, and both hands for the carry:

1. **Get the bowl upside down with its rim over the counter edge.** A bowl already lying
   upside down is slid there (`slide_to_gap`): the closed hand, fingers down, presses on its
   far side just above the rim and pulls it toward the edge in 3 cm steps, measuring and
   pushing again, until 5.5 cm of rim overhangs. For a bowl further back than about 23 cm
   the hand leans 30 to 50 degrees over the bowl to reach its far side. An upright bowl is
   pinched by the rim, turned over in the hand and set down at the edge, where the left
   hand holds its foot while the right hand lets go (`flop_bowl_edge_held`, below).
2. **Two-hand pick** (`two_hand_pick`). The right hand comes in level from the robot's side
   with its lower finger under the overhanging rim. The left hand clamps the foot from
   above, 3 cm below its top, fingers closing about front to back, so the bowl can't swing
   in the rim pinch. Both lift together.
3. **Carry and place** (`two_hand_place`). The base drives slowly (0.2 m/s^2). Both hands
   then follow one path of bowl poses to the rack slot and set the bowl down tilted 25
   degrees, front rim up. The right hand opens and slides straight back out under the raised
   rim; the left lowers the bowl flat as far as its wrist allows, opens fully and backs
   away.

A trial passes only if the bowl ends upside down inside the rack, resting on it, settled,
with no finger touching it.

| Start (2026-12-29) | Rack | Bowls in the rack |
| --- | --- | --- |
| Upside down, flat on the counter, start moved by up to 12 cm in x and y (`slide_two_hands`) | wire | **32 of 32** |
| same | solid | **16 of 16** |
| same, start moved by up to 25 cm | wire | 15 of 16; the miss is a bowl 42 cm back, out of reach for the slide |
| Upright, start moved by up to 12 cm, turned over at the edge with the left hand holding the foot (`held_two_hands`) | wire | **32 of 32** |
| same | solid | **16 of 16** |
| same, start moved by up to 25 cm | wire | **16 of 16** |
| same, fixed start spot | wire | 4 of 4 |
| Upright, fixed start spot, turned over at the edge with one hand (`two_hands`) | wire, solid | 4 of 4, 4 of 4 |
| Upright, start moved by up to 12 cm, one-handed turn-over | wire | 2 of 8; the other 6 go wrong at the turn-over |

```
MUJOCO_GL=egl python sim/dishwasher_loading/scripts/aharobot_trials.py --types bowl \
    --bowl-mode slide_two_hands --bowl-jitter 0.12 --seeds 0 1 2 3 4 5 6 7 [--wire-rack]
MUJOCO_GL=egl python sim/dishwasher_loading/scripts/aharobot_trials.py --types bowl \
    --bowl-mode held_two_hands --bowl-jitter 0.12 --seeds 0 1 2 3 4 5 6 7 [--wire-rack]
```

The solid rack works as well as the wire one: at a 25 degree tilt the finger under the rim is
4.5 cm above the rack floor, so it never needs a gap to drop into.

**What made the placement work.** An earlier version passed 3 of 3 from one start spot and
then 0 of 4 from varied ones (one of those was first counted as a pass by mistake: the bowl
was still in the left hand). The causes, and what the code does now:

- *Wrist branch.* The left hand points straight down at the foot, which is its wrist's
  pitch limit, so from there it can only tilt one way. Which way depends on which of two
  wrist solutions it happens to be in. The pick now solves the left hand's pose for the
  tilted bowl first and comes back to level from there, so the wrist can tilt the bowl's
  front rim up at the rack without flipping over mid-move.
- *One path for both arms.* Each arm used to interpolate its own joints between poses, so
  the two hands drifted apart by centimetres mid-move and twisted the bowl out of the
  fingers. Now the bowl's path is cut into steps of 1.5 cm and 2.5 degrees, both arms are
  solved for every step from the previous solution (`item_chain`), and the joint paths are
  played together (`follow`).
- *Creep in the hands.* During the carry the bowl sinks about 2 cm through the left
  fingers and tilts 11 to 16 degrees front rim up. The placement measures how the bowl is
  held after the drive and aims for 25 degrees in all.
- *Letting go.* The right gripper opens to 6 cm before sliding out (at 4 cm the finger
  under the rim stayed in contact and dragged the bowl out of the rack). The left gripper
  opens fully, 12 cm: the bowl is 10.7 cm wide where it is held, so at 10 cm it stayed in
  the fingers and was lifted back out.

**What this doesn't show.** The foot grip relies on friction on a surface that narrows
upward: it needs a finger friction coefficient above about 0.6, and the simulation uses
1.5, so a wet bowl may slip where this one doesn't. The bowl's position comes from the
simulator, not from a camera. One bowl shape was tested.

**Turning an upright bowl over at the counter edge.** The bowl is pinched by the rim,
turned over in the hand and set down upside down with the pinched part of its rim past the
edge, so the finger inside the bowl can leave downward past the counter.

With one hand (`flop_bowl_edge`) this works 4 of 4 from the fixed start spot and fails from
varied starts: 6 of 8 with the base left where the pick put it, 13 of 16 with the base
re-planned for the set-down (`FLOP_FROM_HERE = False`). The bowl is pulled off the edge as
the inside finger leaves.

With the left hand on the foot (`flop_bowl_edge_held`) it works. What it took, in the
order the problems showed up (16 varied starts each, turn-over only, `held_flip`):

| Version | Upside down on the counter |
| --- | --- |
| one hand | 3 of 16 |
| set-down finished from where the bowl actually hangs, still one hand (`HELD_FLIP_CLAMP = False`) | 6 of 16 |
| same, plus the left hand on the foot | 16 of 16 |

- *A full half turn is out of reach.* The right wrist housing hits its own forearm at 180
  degrees, so the hand turns 165.
- *The bowl turns in the pinch.* While the hand turns over, the bowl swings 15 to 45
  degrees in the rim pinch and ends up hanging lower and further out than planned. Set
  down along the planned path it hit the counter early and pushed the arm 2 cm off. Now
  the bowl is measured once the hand has turned over, and the set-down brings its lowest
  rim point to the counter.
- *The left hand points straight down.* Lining it up with the tilted bowl's axis is
  outside the left wrist's range. It closes on the foot front to back.
- *Lay it flat before letting go* (`_lay_flat`). Still hanging at 40 degrees, the pinched
  side of the rim is 5 cm above the counter. When the right hand opened and dropped, the
  bowl fell after it, the inside fingertip didn't clear the rim, and backing away dragged
  the bowl off the edge even with the left hand on it (1 of 32 whole-route runs). Now the
  right hand, still holding, moves along the arc about the bowl's lowest rim point until
  the bowl is within 10 degrees of flat (it hangs 14 to 45 degrees off before; one pass in
  64 of the 68 runs below, two in the other 4), then slides it the last 1 to 3 cm to its
  place.
- *Hold the foot high up.* The left hand holds 1.8 cm down the foot here, not 3 cm as for
  carrying. At 3 cm its fingertips are where a flat bowl is 12.5 cm wide, so the fully
  open 12 cm hand sat wedged on the cone and lifted the bowl back up when it left.

Whole route for an upright bowl (rim pick, held turn-over, two-hand pick, carry, place):
32 of 32 on the wire rack and 16 of 16 on the solid rack from starts moved by up to 12 cm,
16 of 16 from starts moved by up to 25 cm, 4 of 4 from the fixed start (68 runs).

What this doesn't show: the bowl's pose in the hand is read from the simulator. A real
robot would need to see how the bowl hangs after turning it over (a wrist or head camera),
or feel the rim touch down.

**Other things tried, with one hand** (kept for the record, `run_trial(seed, "bowl", regrasp=...)`):

- Turn it over in the air and let go above the counter (`True`): the inside finger can't
  leave without lifting the bowl, which ends up leaning on it.
- Re-pick an upside-down bowl from above by its foot (`regrasp_foot`): slips 4 of 4, because
  the outside narrows upward and a squeeze from above has nothing to wedge against.
- Turn it over straight into the rack over its front lip (`"rack_edge"`) or onto an open
  wire rack (`"wire"`): the bowl tips off or rolls back upright, and at rack height (0.5 m)
  no arm pose turns it over at all.
- Pick it under the overhanging rim with one hand and carry it (`"under_rim"`): the pick
  works, but the bowl pivots in the pinch during the carry until it hangs on its side.
- Slide an upside-down bowl in a sink until its rim hangs over the drain and pick it there
  (`"sink"`): the slide works, the pick doesn't (see "Bowls in a sink" below).

`slide_to_gap` takes a list of gaps (`GAPS`): a straight edge, or a target point for a small
opening such as the drain. The open wire rack is optional (`--wire-rack`, `WIRE_RACK`): 2.5 mm
wires every 2.6 cm front to back, cross wires every 6 cm, and a row of tines for bowls. A
wider gripper (17-18 cm) that clamps the outside hasn't been shown to work either: the
unloading task's 18 cm version picked 0 of 5 bowls and wasn't debugged.

> These results are from before `--noslip`: with held items no longer creeping, the two-hand modes load fewer
> (1 to 2 of 3 on the wire rack). They need rework at `--noslip 10`.

### Bowls with one hand that opens 18 cm (`roll_over`)

The two-hand method above was tuned on one straight-sided bowl. Three scanned bowls (`bowl_white`,
`bowl_patterned` and `bowl_turquoise` in `dish_unloading/scanned.py`) are near vertical at the rim and flare
out at the foot. The stock fingers barely hold two of them by the foot: with
the stock hand 1 of the 3 loaded on `tall_onepost` and none on `pitch_onepost` (one layout each).

With the `wide_flat_pads` hand (18 cm opening, flat 3 x 5 cm pads) one hand is enough, and the bowl is never let go of on the way:

1. Pinch the near rim from above and slide the bowl to 4 cm from the counter's front edge.
2. Come in level from the front, 16 to 24 degrees from below, and grip the bowl across its width.
   The hand arrives closed and opens there: open, it clipped the bowl on its way past.
3. Lift, roll the wrist over, and lower it into the rack.

![The six steps, with bowl_white on tall_onepost](../../docs/img/bowl_roll_over.jpg)

| Robot, with that hand | Loaded, ten starts for each of four bowls, moved by up to 25 cm |
| --- | --- |
| `tall_onepost` | 36 of 40 |
| `pitch_onepost` | 36 of 40 |

All the misses are the same start, 42 cm from the counter's front edge: the arm can't reach the near rim there.

**The same hand on the other dishes** (simple and realistic ones, one layout each, planner on, noslip 10):

| Loaded | `tall_onepost`, stock hand | wide hand | `pitch_onepost`, stock hand | wide hand |
| --- | --- | --- | --- | --- |
| Plates | 5 of 5 | 5 of 5 | 5 of 5 | 5 of 5 |
| Cutlery | 8 of 8 | 8 of 8 | 3 of 8 | 4 of 8 |
| Cups | 7 of 10 | **4 of 10** | 7 of 10 | 7 of 10 |

The cups here were pushed over first (next section). Rolled over in the hand, they load with either hand.

What it depends on:

- **Fingers that open 18 cm.** The stock hand says the bowl is too wide and stops.
- **On `tall_onepost`, the ±157.5° wrist roll** AhaRobot's own controller allows. The URDF's ±90° isn't enough. The bowl
  goes in tilted by the 20 degrees or so that's missing, and drops flat when released.
- **The motion planner.** Without a planned way through, the forearm swung into the wider hand's fingers.
- **`aharobot_loading.NOSLIP = 10`.** At 0, a held bowl creeps out of the still fingers at about 2 mm/s. That is the simulator's
  soft contact and not real slipping. It cost the simple bowl 2 of 8 starts on `tall_onepost`.
- Bowl positions still come from the simulator, and finger friction is assumed to be 1.5. For the
  realistic dishwasher see [below](#behind-the-realistic-racks-high-walls).

```
cd sim/grasp_model && MUJOCO_GL=egl python robot_trials.py --robots tall_onepost pitch_onepost --how rule \
    --dishes simple:bowl bowl_white bowl_patterned bowl_turquoise --seeds 0 1 2 3 4 5 6 7 8 9 \
    --bowl-mode roll_over --hand wide_flat_pads --bowl-jitter 0.25
```

### Cups rolled over in the hand (`roll_over`)

The bowl route above also takes cups, with either hand: pull the cup to the edge, grip it across its width, roll the
wrist half a turn, lower it. There's no pushing over and no re-picking. The hand leans at the pick by the 22.5 degrees
the ±157.5° wrist is short of a half turn, as far as the cup's height allows, so most cups go in level. It comes in from the
side away from a mug's handle.

Ten cups (`simple:mug`, `simple:glass` and the eight realistic ones), planner on, noslip 10:

| Simple dishwasher, starts moved by up to 6 cm | Hand | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- | --- |
| Rolled over, seeds 1 and 2 | wide | **20 of 20** | **20 of 20** |
| Rolled over, seed 1 | stock | **10 of 10** | 9 of 10 |
| Pushed over and re-picked, seed 1 (older code) | stock | 6 of 10 | 9 of 10 |

The miss (`glass_tall` with the stock hand) loaded 12 of 12 times when the same start was repeated, so it's occasional:
the arm planner doesn't return the same path each run. Bowls on the same code: 8 of 8 on each design (seeds 1 and 2, up to 25 cm).

- The wide pads are bad at pushing cups over: 3 cm wide, they wedge against both walls at about 57 degrees, and
  pulling the hand out sets the cup upright again.
- These mugs start with the handle to the robot's right. With `--turn-mugs` it may point anywhere, and a handle that is
  in the way is turned aside first (`turn_handle_away`). From the camera that loaded 12 of 12 mugs on each design, see
  [robot/vision](../../robot/vision/README.md).

```
cd sim/grasp_model && MUJOCO_GL=egl python robot_trials.py --robots tall_onepost pitch_onepost --how rule --types hollow \
    --cup-mode roll_over --hand stock --item-jitter 0.06 --seeds 1 [--dishwasher real]
```

### Behind the realistic rack's high walls

`--dishwasher real` has rack walls 13 cm high. A cup or bowl rolled over in the hand arrives with the hand only 20 degrees
from level, so the arm's links hit the wall (bowls on `tall_onepost`: 0 of 4). What fixed it, in `roll_over`:

- **Leaning entry:** the item goes in 12 degrees off level (more only if nothing else is reachable), near edge up, and
  settles flat when let go. The hand comes in steeper and the arm stays above the wall. Base and arm are solved together.
- **The item is checked too:** ways in where the cup itself would hit the rack, such as a mug's handle on the wall, are dropped.
- **Carrying:** the arm is folded so that it's clear both where it picks up and where it stops at the rack.
- **Glasses:** the far left spot of their row is too tight for the hand, so loading uses one at the right end (`GLASS_X`).
  Cups may stand up to 2 cm to either side of their spot. Nearer the front, a glass's rim is over a gap and it falls.
- **Bowls:** if one leans on an open finger, the hand steps sideways before leaving, or it would lift the bowl out again.
  The simulator says when they touch; a real hand would have to feel it.

Starts moved by up to 6 cm (cups, seeds 1 and 2) or 25 cm (bowls, seeds 0 to 3), positions from the simulator:

| `--dishwasher real` | Hand | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- | --- |
| Cups (10 kinds) | stock | **20 of 20** | **20 of 20** |
| Cups (10 kinds) | wide | **20 of 20** | 19 of 20 |
| Bowls (4 kinds) | wide | **15 of 16** | **15 of 16** |

The cup miss is `glass_tapered`, put in leaning 25 degrees because nothing flatter was found. Both bowl misses are seed 3: `bowl_turquoise` stayed caught on a finger (`tall_onepost`), and no way in was found for
`bowl_white` (`pitch_onepost`). These load one item at a time into an empty rack; for racks that fill up, see [Full mixed loads](#full-mixed-loads-in-one-run).

```
cd sim/grasp_model && MUJOCO_GL=egl python robot_trials.py --robots tall_onepost pitch_onepost --how rule --types hollow \
    --bowl-mode roll_over --cup-mode roll_over --hand wide_flat_pads --item-jitter 0.06 --seeds 1 2 --dishwasher real
```

### Full mixed loads in one run

`scripts/full_load.py` loads 14 to 22 dishes one after another into one realistic dishwasher, among the ones already there.
Order: cutlery, plates, then in the upper rack the chef knife, glasses, mugs and bowls.

| Dishes in place at the end | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| Layouts 0 to 2, wider hand, everything (16, 19 and 21 dishes) | 56 of 56 | 56 of 56 |
| Layouts 0 to 2, stock fingers, everything but bowls (14, 17 and 20) | 51 of 51 | 51 of 51 |
| New layout 4, wide (19) | 18 of 19 | 19 of 19 |
| New layout 4, stock (18) | 18 of 18 | 18 of 18 |
| New layout 3, eight plates, wide (22) | 20 of 22 | 18 of 22 |
| New layout 3, eight plates, stock (20) | 18 of 20 | 18 of 20 |

The code was fixed while looking at layouts 0 to 2, so **the new layouts are the fairer test**. (Layout 3 also led to two small
fixes, for a chef knife held off level and for putting a dish back; `tall_onepost` with the wider hand got 19 of 22 there before
them.) The lower rack slid back in every time. These are the simple dish shapes, always started from the same spot.

- **Eight plates don't all fit:** on layout 3 both robots leave out two side plates with either fingers. The two rows of plates
  interlock with about 1 cm between them, and plates that lean a few degrees close the gaps. Letting a plate push its
  leaning neighbours aside got more in, but once left the rack unable to close, so that isn't done.
- `tall_onepost` with the wider hand laid one table knife too flat in the basket on layout 4.
- `pitch_onepost` with the wider hand on layout 3 also found no way in for one bowl, and a fork that went in fine was lying too flat in the basket at the end.
- After the last fixes only layout 3 was run in full again. Layouts 0 and 1 were run once more per robot after merging other work, all complete.

What a filling rack needed, on top of loading single dishes:

- **Cutlery** aims its lower end at the middle of a basket compartment, turned any way, and avoids the pieces already there. In the real dishwasher's open basket it is
  let go so that it falls towards the rack's middle: falling outwards, a table knife ended up past the rack's side and caught on the dishwasher's edge
  (`leans_out`; the slotted basket doesn't need it).
- **A plate rubbing on a tine** just above its slot is let go if it's within 3 cm (1.2 in) of its place. Before, the robot took it out again, and folded its arm into
  itself while putting it back on the counter; now the whole robot backs away if the arm lacks the room. Layouts 2 to 4 (stock hand, no bowls, `--handed`, one run each):
  56 of 58 in place, no robot part touching another (54 of 58 before, one self-contact in each load). The two misses are side plates with no free slot left. If
  the hand can't get low enough it lets go up to 5 cm higher.
- **Free places:** a plate or a piece of cutlery whose place can't be used takes a free slot or compartment; a cup may stand up
  to 10 cm further along its row. Plates stay out of a slot that cutlery leans into; one that landed on a spoon kept the rack from closing.
  Where every free slot has a neighbour leaning into it, the plate slides in at the same slant, along its own plane (2027-01-01; one trial per robot with
  such a slot as the only one left, both in, racks closed after). A plate 3 cm or more from its place is carried back and tried again, not let go.
- **Plates are lined up above their slot** before going down. Without that, a dinner plate on `pitch_onepost` with stock fingers landed beside its slot.
- **Chef knife before the glasses**, which would be in the hand's way.
- **Letting go for good:** after backing off, the hand checks that closing it wouldn't touch the dish. Once it was still
  around a plate and carried it off again.
- **Carrying** also keeps a long held piece, such as a spoon, off the robot's own arm.
- A dish still on the counter after a miss is tried once more. A held dish with no way in is put back on the counter.

The results above had more help from the simulator: it set each dish down at the same spot on the counter when it was its
turn, and slid the racks with a force on the rack (`--handed --slide-racks`). A full load took 28 to 51 minutes of robot time. With base, lift and arm moving together it's 18 to 22
([table](../../robot/aharobot/README.md#moving-several-things-at-once-togetherpy-homebotmeanwhilepy)).

#### From a full counter, with the robot sliding the racks itself

Now the default of `full_load.py`. The whole load stands on the counter from the start, as someone might leave it: cutlery in rows left
of the dishwasher; right of it a pile of each kind of plate, cups in front and bowls behind, with mug handles pointing anywhere.
The robot pushes the full lower rack in, pulls the upper one out, and pushes that in too, with the code in `sim/dishwasher_cycle`.

| Dishes in place at the end, exact positions | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| Layout 6, seven plates, wider hand (21 dishes) | 20 | 20 |
| Layout 7, eight plates, wide (23) | 20 | 20 |
| Layout 6, stock fingers, no bowls (20) | 18 | 19 |
| Layout 7, stock (21) | 19 | 16 |
| **All** | **77 of 85** | **75 of 85** |

(Measured before the cup and bowl fixes below, with the simulator freezing dishes that were nearly still, and not repeated since.)

One run each. The planner makes random choices, so the same load comes out a dish or three different each time (an earlier version got 80 and 75).
Of the 18 misses, **11 are plates with no free place left**, 6 are glasses (4 on `pitch_onepost`) that found no way in or
ended up leaning over, and one is a table knife. The code was last changed after looking at these layouts.

- **Racks:** in these eight loads and the eight found by camera below, one table knife was shifted, and every rack went all the way in. Another 20 swaps
  shifted nothing (both designs, both kinds of fingers, layouts 0 to 4, racks filled by the simulator).
  The wider hand holds the rack's handle as well as the stock ones.
- **Plates in a pile** have no rim to get a finger under. The robot presses its closed fingertips on the top plate with about 12 N (2.7 lbf) and
  slides it 7 to 8 cm over the counter's edge, where it can pinch the rim. The plates under it stay where they are.
  It feels the press as extra load on the lift's motor, which assumes that load can be measured; the real lift may need a sensor.
- **This depends on plates sliding on each other.** I assume a friction of 0.4 between glazed plates, and between plates and the counter (`GLAZE`,
  a guess). At the 0.9 used for dishes elsewhere, the stock arms of `tall_onepost` can't pull hard enough.
- **Plates are carried clear of the counter** before being turned on edge, or they hit the next pile.
- **Cups in front go first.** Pulling a glass from the back row knocked over the one in front of it.
- A plate that has turned in the hand and can't be lowered from where the robot stands: it goes back and picks another spot.
- **The hand gets ready 30 cm away from the pile, fingers open.** Closer by, a finger swinging down could lift the plate's rim.
- **Plates go in by their lowest point, not their middle.** There is 3 mm of room on each side between the tines, and a plate held 2
  degrees off upright has its lowest point 5 mm to one side, where it can land on a tine's tip.

- **A plate that doesn't fit goes back on the counter.** The hand has to back out level: going straight up, its lower finger flipped the plate
  onto the floor, which is what happened to every such plate at first. The arm is also only placed where the fingers have room to open.
- **The arm can reach a joint limit on the way down** into the rack. The robot then goes back up and follows the planned way. A cup or bowl
  that is still 4 cm or more from its place isn't let go.

What the simulator still does here: it says where the dishes and racks are, and takes away a dish that was given up on.

**With `--vision` the robot finds the dishes with its two cameras.** It drives along the counter and looks from three spots, then looks
again closer by before picking each dish. Every dish was found and rightly named, apart from one bowl and one chef knife that took another look.

| Dishes in place at the end, found by camera | `tall_onepost`: before | now | `pitch_onepost`: before | now |
| --- | --- | --- | --- | --- |
| Layout 6, seven plates, wide (21) | 18 | 20 | 18 | 20 |
| Layout 7, eight plates, wide (23) | 20 | 20 | 16 | 20 |
| Layout 6, stock fingers, no bowls (20) | 19 | 19 | 18 | 19 |
| Layout 8, three plates, wide (18) | 17 | 16 | 15 | 17 |
| **These four** | **74 of 82** | **75 of 82** | **67 of 82** | **76 of 82** |
| of which mugs and glasses | 17 of 19 | 19 of 19 | 13 of 19 | 19 of 19 |
| of which bowls | 5 of 5 | 5 of 5 | 3 of 5 | 3 of 5 |
| Layout 11, five plates, wide (20), not used for any fix | | 20 | | 18 |

One run each, so a difference of a dish or two means little. "Now" is after the fixes below, which were made while looking at layouts 6 to 9.
Of the 13 misses in the first four loads, 9 are plates with no free place left, 2 are bowls on `pitch_onepost`, and 2 are a teaspoon and a chef knife
on `tall_onepost`. On layout 11 `pitch_onepost` missed a bowl, and knocked over a glass while setting down a mug beside it.

What was wrong with cups and bowls:

- **The simulator froze falling glasses.** MuJoCo's sleep stops anything that is nearly still, and a tilted glass just starting to fall is. One stood at
  23 degrees with nothing touching it. The dish being handled is now kept awake, and everything is woken before scoring (`keep_awake`).
  Results from before this could be off either way.
- **Some set-downs could never stand.** A cup is now only let go where it stays up in a quick simulated drop, at the planned spot and 7 mm to either side
  (`stands`). A real robot would need the same check with its own model of the rack and dishes.
- **A dish pulled by its rim trails behind the fingers**: a cup by about 8 mm, a bowl by about 15. The robot allows for that (`DRAG_LAG`), and pinches a bowl's rim
  again at the front and one side to feel where it is.
- **A half-hidden glass was seen up to 4 cm off**, or taken for lying down. The robot assumes cups stand as they were left, and looks from a second or third spot when the
  outline fits badly.
- **A finger landing on a rim three times** no longer carries on and knocks the cup over; the robot looks again.
- **The last cup's place can't always be reached** past the others. It then goes to another place in the rack, preferably not one that a dish still to come needs, where
  the opening fingers clear the neighbours.

Still open: the last bowl on `pitch_onepost`. It needs 15 cm of room, goes in last because it stands at the back of the counter, and by then the arm can't get in past the cups.
Also open, `pitch_onepost` only: with a bowl in its hand it sometimes ends its way to the rack 24 to 130 cm short (7 notes "item … cm off above its place" over
8 cm in five of its loads, never with `tall_onepost`, at most 1.7 cm) and then goes the rest in a straight line with nothing checked. Not looked into yet:
`drive_base` gives up after 15 s a leg without saying so, and `_patient_move` doesn't check where the arm came to.

- **A plate's height is felt, not seen.** The camera is up to 9 mm off in height for a plate in a pile, so the robot presses down until it touches, then corrects
  where the plate is along the line of sight. Without that, side plates slid off the counter.
- **After sliding a plate, the hand's travel counts more than the camera**, which can take the plate below for the one that was slid. The robot
  then kept pushing the top plate until it fell.
- The robot is told what is in the load, so it knows that a pile holds more plates than the one on top.
- Still from the simulator: where the robot, counter and racks are (unless `--localize` is on), what the planner avoids, and whether something seen is really a dish. Shapes
  that match weakly (under 0.72) are ignored; the simulator's truth is used to drop any others with no dish within 5 cm.

```
MUJOCO_GL=egl python sim/dishwasher_loading/scripts/full_load.py --robot pitch_onepost --hand stock --seeds 0 1 2 [--vision]
```

#### A slotted cutlery basket (`--insert 3 --sorted --wells`)

With these options each piece goes alone into an empty slot of the compartment for its kind. By camera on unused layouts, both robots got 116 of 120 pieces there
([details](../design_study/README.md#without-slots-in-the-basket-and-loading-the-slotted-one-2027-01-01)). `--only` loads just some kinds and `--save FILE` keeps where the cutlery stands.

### Plates with slippery fingers

Plates are slid to the counter's edge by pressing on them with the closed fingertips, with 12 N (2.7 lbf). With slippery fingers (friction 0.5 or less) the
fingertips skid, whatever the kind, and nearly every plate of a load failed. The robot then pulls the plate by its far edge (`_pull_by_far_edge`).
Plates alone, layouts 22 to 28, friction 0.35 and 0.5: 26 of 26 in the rack with the larger pads, 18 of 24 with the stock fingers, in which heavy plates droop.
The simulated plates are flat discs; a real one's raised rim should be easier to get behind. Not yet done when the plates are found by camera.

### Bowls in a sink, and why a low object under the rim doesn't help

The optional sink (`SINK`, `scene.SINK`) is a 45 x 40 cm basin left of the counter, 20 cm
deep, with an 8.4 cm drain opening in a 4 cm recess. `scripts/sink_checks.py` runs the
three checks below.

**An upright bowl on the sink floor goes into the rack.** The right hand pinches the rim
from straight above and lifts until it is 15 cm above the counter top. From there it is the
route above: turn-over at the counter edge (at the normal staging spot, because in front of
the sink the counter is only a 10 cm strip), left hand on the foot, two-hand carry. One run
per spot, wire rack (`sink_checks.py bowl --at X Y --depth D`):

| Sink depth | Bowl centre | Result |
| --- | --- | --- |
| 20 cm | sink centre, and five spots 10 to 17 cm from it toward the back, left and right (four of them with the rim 1.5 cm from a wall) | in the rack, 6 of 6 |
| 20 cm | bowl centre 9 cm and 14 cm from the front wall | no base pose reaches the pick |
| 15 cm | sink centre | in the rack |
| 22 cm, 25 cm | sink centre | no base pose reaches the pick |

The depth limit is the arm: its horizontal links have to stay above the counter top, and
with the hand pointing straight down the fingertips are 21 cm below them. At 20 cm the
forearm already rests on the counter top during the pick, so 20 cm is the edge of what
works, and many kitchen sinks are that deep or deeper. The front wall limit is the gripper: the pick
takes the rim point nearest the robot with the fingers opening front to back, and the 20 cm
wide rail that carries the fingers, which is below the counter top by then, hits the front
wall unless that rim point is more than 10 cm behind it. So a bowl whose centre is closer
than about 18 cm to the front wall isn't picked (planning fails at 9, 14 and 16 cm; 20 cm
works). Pinching the rim on its far side, or at the left or right, wasn't tried.

**An upside-down bowl on the sink floor can't be picked.** The only one-finger-under grasp
that works on this bowl is from the side under its rim, with the fingers opening up and
down. The bowl's wall rises at 58 degrees, so the hand has to come in within about 32
degrees of level, or the upper finger would have to pass through the wall (that part is
geometry, not a simulation result). The check asks for the deepest sink in which the
fingertips get to 1.5 cm above the floor at the sink's centre without the robot touching
anything (`sink_checks.py reach`):

| Hand tilt below level | From the front | From the left or the right |
| --- | --- | --- |
| 0, 15, 30 degrees | not even a 6 cm sink | not even a 6 cm sink |
| 45 degrees | 15 cm | 12 cm |
| 60 degrees | 18 cm | 15 cm |
| 75 degrees | 18 cm | 18 cm |
| 90 degrees (straight down) | 20 cm | 20 cm |

So the tilts that would hook the rim don't reach the floor of any sink, and the tilts that
reach don't hook the rim (an earlier test at 15 cm deep with a 70 degree hand: it reaches
and closes on nothing). A shallower sink doesn't change that, and neither does another
approach side. What is in the way is the gripper itself: the rail that carries the fingers
is 20 cm wide along the opening direction and sits 7 to 17 cm behind the fingertips, so
with the fingers opening up and down it hangs 10 cm below the hand and meets the sink
floor, or the counter in front of the sink.

**The same rail rules out resting the rim on a low object.** On the flat counter, 25 cm
behind its edge, the lowest point the grasp can be at, fingers opening up and down
(`sink_checks.py low`):

| Hand tilt below level | Lowest grasp point above the counter |
| --- | --- |
| 0 degrees | 10 cm |
| 15 degrees | 8 cm |
| 30 degrees | 5 cm |
| 45 degrees | 3 cm (and at 45 degrees the hand no longer hooks the rim) |

The numbers are the same from the front, from the left and from the right. A rim slid up
onto a plate (2 cm), a utensil (under 1 cm) or the drain's 4 cm recess is therefore still far
too low for the hand. Raising it further doesn't converge either: lifting one side of the
15 cm rim by 4 cm tips the bowl 15 degrees, which makes the wall on that side 15 degrees
steeper, so the hand then has to be within about 17 degrees of level, where it needs 8 cm.
(That last step is my own geometry, not simulated.) What does work is an edge with a drop
of about 10 cm below the rim, which is what the counter's front edge is. Sliding a rim
onto an object was not built, because the pick that would follow can't happen.

**What this means for hardware.** A different arm alone would not fix the upside-down
bowl in a sink; the hand is the problem. Fingers about 10 cm longer, a gripper whose body
stays within about 4 cm of the hand's axis, or a tool held in the gripper (a hook or a
suction cup) would be the things to try. None of these were simulated. Other ideas not
tried: tipping the bowl up against the sink wall so that a hand from above can take the
rim, and bowls with a foot ring, which a hand from above might hold by the ring (the
simulated bowl is a plain cone).

### What the real fingers and arm can't do yet, and why

- **Upright bowls with one hand.** Turning a rim-pinched bowl over at the counter edge
  needs the left hand to hold it while the right lets go (see "Bowls" above), so loading a
  bowl takes both arms and the counter's front edge.
- **Bowls more than about 36 cm back from the counter's front edge** can't be slid forward:
  the hand can't get behind them.
- **Upside-down bowls on a sink floor, and anything on the floor of a sink deeper than
  20 cm** (see "Bowls in a sink").
- **Wrist roll limit.** The URDF limits the last wrist joint (joint 6) to ±90°.
  AhaRobot's own arm controller (`astra_controller/arm_controller.py`, `JOINT_MIN/MAX`)
  allows ±0.875π (±157.5°) for that joint, and the servo is driven in single-turn position
  mode (4096 counts per turn, centred at 2048). So the published limit is a software
  setting, kept short of a full turn, and the URDF value looks like a CAD-export
  placeholder. Nothing published says whether cabling would allow more. `--controller-wrist`
  runs the trials with ±157.5°. Rolling over a cup held with a level hand puts the horizontal arm
  links through the upper rack; `roll_over` avoids that by gripping it 14 to 24° from below.
- **Some cutlery basket slots.** 2 of 12 cutlery placements found no base pose: those slots
  are out of reach from beside the open door. A real robot could park in front of the open
  door at an angle, or the planner could allow reaching over the door.
- **Point-contact fingers.** The curved fingertips touch thin and round items at points.
  That was enough for plates (with a deep pinch), cutlery and re-picked cups. A glass
  pinched from the side creeps and pivots, though, and opening the fingers next to a glass
  knocks it over, so the expert opens the gripper above the item.

Fixed along the way, in the shared `robot/aharobot/grasping.py`: base driving now picks a
path that keeps the chassis clear of the open door (it used to clip the door, which knocked
held items loose), and base speed changes are acceleration-limited. `plan_base(stats=...)`
counts why candidate base poses were rejected, and `self_collide=True` also rejects arm
poses where the robot's own links overlap (a rolled wrist hitting the forearm, say).
