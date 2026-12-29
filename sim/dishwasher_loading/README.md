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

1. **Push it over** (`tip_over`): the closed hand, pointing down, pushes the cup's side at
   45% of its height toward -x (away from a mug's handle, so the handle ends up on top).
   Pushing near the rim pressed the mug down as well, and it slid instead of tipping.
2. **Re-pick it lying down** (`regrasp_lying`): approach along the cup's axis from its
   base end and pinch 4 cm in. Tipping the hand to point down then leaves the cup hanging
   opening-down, with its centre of mass under the fingers.
3. **Place from above** like a plate or a knife, so the arm stays above the rack.

Laying the cup on its side with a 90° wrist roll was tried first and dropped. The rolled
wrist housing hits the counter unless the cup is let go from 8 cm, and from that height a
glass lands on its heavy base.

`--start-lying` stages a cup on its side to test steps 2 and 3 alone. `--no-regrasp` uses
the old side-grasp-only plan.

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
at the end of this section). What works is to use the counter's front edge for a gap under
the rim, and both hands for the carry:

1. **Get the bowl upside down with its rim over the counter edge.** A bowl already lying
   upside down is slid there (`slide_to_gap`): the closed hand, fingers down, presses on its
   far side just above the rim and pulls it toward the edge in 3 cm steps, measuring and
   pushing again, until 5.5 cm of rim overhangs. For a bowl further back than about 23 cm
   the hand leans 30 to 50 degrees over the bowl to reach its far side. An upright bowl is
   pinched by the rim, turned over in the hand and set down at the edge (`flop_bowl_edge`);
   that step is not reliable yet (below).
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
| Upright, fixed start spot, turned over at the edge with one hand first (`two_hands`) | wire, solid | 4 of 4, 4 of 4 |
| Upright, start moved by up to 12 cm | wire | 2 of 8; the other 6 go wrong at the one-handed turn-over |

```
MUJOCO_GL=egl python sim/dishwasher_loading/scripts/aharobot_trials.py --types bowl \
    --bowl-mode slide_two_hands --bowl-jitter 0.12 --seeds 0 1 2 3 4 5 6 7 [--wire-rack]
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

**The one-handed turn-over at the counter edge** (`flop_bowl_edge`) is the weak step for
upright bowls. The bowl is set down upside down with the pinched part of its rim 4 cm past
the edge, so the finger inside the bowl can leave downward past the counter. From the
fixed start spot it works 4 of 4. From varied starts it fails 6 of 8 with the base left
where the pick put it, and 13 of 16 with the base re-planned for the set-down
(`FLOP_FROM_HERE = False`): the bowl is pulled off the edge as the inside finger leaves.
In those 16 runs the planner found no base pose for a full 180 degree turn (the bowl hangs
37 degrees off level in the rim pinch), so the bowl went down 15 degrees short of upside
down; in the 3 runs where it stayed on the counter its centre was within 1 cm of the edge.
Next to try: the left hand holds the foot while the right hand lets go.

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
- Sink (`SINK`, `scene.SINK`: 45 x 40 cm basin, 20 cm deep, 8.4 cm drain opening with a 4 cm
  recess), `"sink"`: sliding an upside-down bowl until its rim hangs over the drain works.
  Picking it there doesn't: the arm's horizontal links have to stay above the counter top
  and the wrist-to-fingertip length is 21 cm, so no hand tilt flatter than about 70 degrees
  reaches the rim. That is the arm's shape, not the gripper's width. A hand within about
  7 cm of a sink wall also fouls it with its 12 cm wide wrist housing.

`slide_to_gap` takes a list of gaps (`GAPS`): a straight edge, or a target point for a small
opening such as the drain. Sliding the rim up onto a low object is untested. The open wire
rack is optional (`--wire-rack`, `WIRE_RACK`): 2.5 mm wires every 2.6 cm front to back, cross
wires every 6 cm, and a row of tines for bowls. A wider gripper (17-18 cm) that clamps the
outside hasn't been shown to work either: the unloading task's 18 cm version picked 0 of 5
bowls and wasn't debugged.

### What the real fingers and arm can't do yet, and why

- **Upright bowls from anywhere on the counter.** Turning a rim-pinched bowl over at the
  counter edge with one hand is the weak step (see "Bowls" above): it works from one fixed
  start spot and fails from varied ones.
- **Bowls more than about 36 cm back from the counter's front edge** can't be slid forward:
  the hand can't get behind them.
- **Wrist roll limit.** The URDF limits the last wrist joint (joint 6) to ±90°.
  AhaRobot's own arm controller (`astra_controller/arm_controller.py`, `JOINT_MIN/MAX`)
  allows ±0.875π (±157.5°) for that joint, and the servo is driven in single-turn position
  mode (4096 counts per turn, centred at 2048). So the published limit is a software
  setting, kept short of a full turn, and the URDF value looks like a CAD-export
  placeholder. Nothing published says whether cabling would allow more. `--controller-wrist`
  runs the trials with ±157.5°. A full 180° roll still wouldn't help cups, because rolling
  a side-held cup into the rack puts the horizontal arm links through the upper rack.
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
