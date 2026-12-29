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
| Bowl | 0 of 3 | one hand fails; with two hands and the wire rack, 3 of 3 from one start spot, not yet reliable from varied starts (below) |

In total 24 of 30.

### What the real fingers and arm can't do yet, and why

- **Bowls.** The 15 cm bowl is wider than the gripper's 12 cm opening. With the stock
  gripper, the steps tested so far (`run_trial(seed, "bowl", regrasp=...)`, 2026-12-29):

  | Step | Result |
  | --- | --- |
  | Pinch the rim of an upright bowl from above, one finger inside, and carry it | works; it hangs about 37° off level |
  | Turn it over in the air and let go above the counter (`regrasp=True`) | fails: once the opening faces down, the inside finger can't leave without lifting the bowl, and it ends up leaning on the finger (axis 50° off upside down) |
  | Set it down upside down with the pinched rim 4 cm past the counter's front edge, then move the hand straight down so the inside finger leaves past the edge (`regrasp="edge"`, `flop_bowl_edge`) | **works, 4 of 4 layouts**. Pulling the fingers out sideways or along their length dragged the bowl off instead; 5.5 cm of overhang tipped it off |
  | Pick the upside-down bowl back up from above by its foot (`regrasp_foot`) | fails 4 of 4: the outside of an upside-down bowl narrows upward, so a squeeze from above has nothing to wedge against and slides off as it lifts |
  | Same edge move straight into the upper rack, over its front lip (`regrasp="rack_edge"`) | fails: with 1.5 to 4 cm of overhang the bowl tips off or rolls back upright as the finger leaves, because the 4 cm lip props up the near rim |

  | **Open wire rack** (`--wire-rack`, `WIRE_RACK`): base of 2.5 mm wires every 2.6 cm front to back, cross wires every 6 cm, plus a row of tines for bowls | other items: 23 of 27 on layouts 0-2, against 24 of 27 on the solid rack. The extra miss is a mug that ends up off-angle on layout 2 |
  | Turn it over straight onto the wire rack (`regrasp="wire"`) | fails: at rack height (0.5 m) no arm pose turns the bowl over, so it goes down still upright, and the arm then pushes it through the rack |
  | Turn it over at the counter edge, then pick it from the side under the overhanging rim, lower finger inside (`regrasp="under_rim"`, `regrasp_under_rim`) | the pick **works**, 3 of 3 layouts (0-2): it lifts the bowl about 50° off upside down |
  | ...carry it and put it in the wire rack tilted 15-30°, front rim up, fingers sliding out under the raised rim (`place_bowl_tilted`) | fails: during the carry the bowl pivots in the pinch until it hangs on its side (axis level), so it can't be set down upside down |

  | **Two hands** (`regrasp="two_hands"`, `bowl_two_hands`): after the edge flip, the right hand takes the rim from the side as above and the left clamps the foot from above, 3 cm below its top, fingers closing front to back. Both carry it (base accel 0.2 m/s²) and set it on the wire rack tilted 25°, front rim up; the right hand slides out under the raised rim, then the left lets go | **works, 3 of 3 layouts (0-2)**: the bowl ends upside down in the rack (axis about 20° off). With the left grip only 1.2 cm down the foot, or fingers closing side to side, the foot slipped out during the drive and the bowl swung over |
  | Upside-down bowl lying flat on the counter: slide it to the front edge first (`regrasp="slide"`, `slide_to_gap`): the closed hand, fingers down, pulls on the far side of the bowl just above the rim, in 3 cm steps, measuring and pushing again (the bowl lags the hand by about 4 cm) | slides 17 cm in 3 pushes to a 4.4 cm overhang, then the under-rim pick **works, 4 of 4 layouts** |
  | Slide, then the two-hand carry into the wire rack (`regrasp="slide_two_hands"`) | **2 of 3 layouts**. On layout 2 the bowl ended 57° off upside down after the hands let go. All three drives were flagged as passing through a base pose the planner counts as blocked |

  | **Varied bowl start** (`BOWL_JITTER = 0.12`: start moved by up to ±12 cm in x and y, layouts 0-3), turn-over at the counter edge | **fails 4 of 4**: the bowl goes down in the same place (centre about 2 cm inside the edge), but as the inside finger leaves it tips the bowl off the edge. The earlier 4 of 4 came from one start spot, so that release is marginal, not reliable |
  | Varied bowl start, upside-down bowl: slide to the edge and pick under the rim (`regrasp="slide"`) | **works 4 of 4**, slides of 9 to 20 cm, ending within 1.1 cm of the target |
  | Varied bowl start: slide, then the two-hand carry into the wire rack (`regrasp="slide_two_hands"`) | **1 of 4**. The two-hand pick held on 4 of 4 and the carry on 3 of 3 that drove. What fails is putting it down: no base pose for the two-hand placement (layout 0), the bowl 42° off upside down after the hands leave (layout 1), and upside down but outside the rack zone (layout 3). Not diagnosed further; the placement pose and release order are scripted for one approach |
  | **Sink** (`SINK`, `scene.SINK`: 45 x 40 cm basin, 20 cm deep, 8.4 cm square drain opening with a 4 cm recess), upside-down bowl over the drain: slide it back until 3.5 cm of rim hangs over the drain (`regrasp="sink"`) | the slide **works** (7 cm, 3 pushes). A bowl beside the drain can't be pushed sideways if the hand would be within about 7 cm of a sink wall: the 12 cm wide wrist housing hits the wall |
  | ...then pick it with the lower finger in the drain under the rim (`regrasp_under_rim_drain`) | **fails**: the arm's horizontal links have to stay above the counter top and the wrist-to-fingertip length is 21 cm, so in a 20 cm deep sink no hand tilt flatter than about 70° reaches the rim, and nothing reaches at 20 cm with the pre-grasp included. In a 15 cm deep sink a 70° tilt reaches but doesn't hook the rim (fingers nearly vertical) |

  So with the stock 12 cm gripper a bowl can get into the rack upside down, by using the
  counter edge for a gap under the rim and both hands for the carry, but only the pick
  and carry are reliable so far; the one-hand turn-over and the placement are not. Sliding an
  upside-down bowl to the edge and picking it under the rim holds up from varied starts;
  turning an upright bowl over at the edge with one hand does not. An untested fix for
  that: the left hand holds the foot down before the right hand lets go, since the
  two-hand pick puts it there anyway. In the sink the limit is the arm (it can't get a
  level hand down to the basin floor), not the gripper's width.
  `slide_to_gap` takes a list of gaps (`GAPS`): a straight edge, or a target point for a
  small opening such as the drain. Sliding the rim up onto a low object is untested.
  A wider gripper (17-18 cm) that clamps the outside hasn't been shown to work: the
  unloading task's 18 cm version picked 0 of 5 bowls and wasn't debugged.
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
