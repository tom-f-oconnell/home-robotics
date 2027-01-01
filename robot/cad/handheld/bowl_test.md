# Bowl test for the handheld gripper

Can the stock 12 cm hand manage real bowls, or is the 18 cm "wider hand", with its longer rails, needed? This test answers that with the
[handheld gripper](README.md) from step 1, before anything else is bought.

**Nothing here has been printed or tried yet.** The parts have only been checked in CAD.

**What simulation says:** bowls handled by the whole robot, out of 40 each, from the counter to the lower rack to a 1.55 m shelf.

| Hand | Friction 1.5 | 0.8 | 0.5 |
| --- | --- | --- | --- |
| Near tips (flat pads), rim pinch, bowl in a printed stand in the rack | 35 | 33 | 31 |
| Wider hand on 250 mm rails, across an upside-down bowl | 40 | 35 | 17 |
| Far tips, across (older run) | 34 | 20 | 15 |

So the stock hand with the near tips should do, and it copes best with slippery bowls. See [clips of each grip and how it fails](../../../sim/bowl_placement/README_grips.md). Those runs pinch the rim with 20 N (4.5 lbf) a finger.
Nearly all the far tips' misses come from pulling the bowl to the counter's edge, which they do badly because they can't pinch its rim. Two palms hold a bowl well, but both arms can't reach into the lower rack together.

**The most useful thing to measure is the real friction**, dry, wet and greasy: 0.8 is enough to grip across a bowl, and 0.5 isn't, because bowls slip up out of the pads. A rim pinch manages with 0.5. That is the tilt test [below](#before-the-bowls).
Of the grips, **B matters most**, with the near tips: the robot is meant to work that way. E comes second, as the fallback.

![The three sets of pads](../../../docs/img/handheld_pads.png)

## What to print and buy

Everything fits AhaRobot's stock gripper: same 200 mm rails, servo, racks and gear. `pad_base` takes the place of AhaRobot's `Finger` parts, with the same screws.
The tips then swap with five M3 screws each, without touching the rails.

| Part | Print | Needed for |
| --- | --- | --- |
| `pad_base_l`, `pad_base_r` | 1 each | All pads |
| `pad_tip_near_l`, `pad_tip_near_r` | 1 each | Flat 3 x 5 cm pads. The hand still closes fully and opens to 12 cm |
| `palm` | 2 | 6 x 6 cm pads, to squeeze a bowl from two sides. The gripper holds one by its tab, and a person holds the other |
| `pad_tip_far_l`, `pad_tip_far_r` | 1 each | The same pads 3 cm further out, so the hand goes from 6 to 18 cm. It grips across a bowl as the wider hand would, but can't pinch a rim or a plate |

- **Printing:** [files](print), already lying the right way up, no supports. PETG or PETG-CF, 4 walls, 25% infill. About 290 cm3 of solid volume.
- **Screws:** 10 M3x16 with 10 M3 nuts hold a pair of tips. The carriages and racks use the 20 M2x8 already counted for the stock fingers.
- **Silicone:** one [6 x 6 in sheet, 1/8 in, 40A, adhesive back](https://www.zoro.com/zoro-select-silicone-rubber-sheet-w-adhesive-40a-18t-x-6w-x-6l-bulk-rs-s40-227/i/G2416208/), $20.
  Cut two 60 x 60 mm pieces for the palms and four 30 x 50 mm pieces for the tips.
- **From the kitchen:** a luggage scale or a spring scale, a towel to catch falls, and three to five bowls: one straight-sided, one that flares, one with a
  clear foot ring, the heaviest and the widest. Use ones that may break.

## Before the bowls

1. **Check the grip: 20 N (4.5 lbf) a finger.** [Run the gripper](../../handheld/README.md) with `--force 20`, close it on nothing, hook the scale to one finger pad, and pull it open.
   The finger should start to move at about 4 kg (9 lb). If not, change `--force` until it does. One finger alone works against the whole servo, so that reading is twice the force of each finger in a grip.
   AhaRobot's model allows 40 N (9 lbf), but that twists the small carriages to about 90% of their [rated limit](https://www.lily-bearing.com/products/mgn7c1r70z0c/).
2. **Measure how slippery each bowl is.** Lay a palm, silicone down, on a glazed plate of the same kind and tilt the plate until the palm slides. Do it dry, then wet, then wet with a
   drop of cooking oil. **39 degrees or more (friction 0.8) is good, and 27 or less (0.5) is not enough.** Most simulations have assumed 56 degrees (1.5).

| Slides at | 56° | 45° | 39° | 35° | 27° | 17° |
| --- | --- | --- | --- | --- | --- | --- |
| Friction | 1.5 | 1.0 | 0.8 | 0.7 | 0.5 | 0.3 |

## The grips

Do each one ten times with each bowl, dry, then wet. Start with B on the near tips, then B on the stock fingers. Hold the handle in one hand and move slowly, about 10 cm a second.

| | Grip | Move | Counts as a pass |
| --- | --- | --- | --- |
| A | **Rim:** pinch the near rim from above, one finger inside | Slide the bowl 20 cm to the counter's edge, until about 4 cm of it sticks out | The rim stays in the fingers |
| B | **Rim, lifted:** the same pinch | Lift 10 cm, hold for 10 s, then set it down on its edge in the rack and let go. Note how far it swings in the pinch | It doesn't fall, and stays on edge when let go |
| C | **Foot:** bowl upside down, fingers either side of the foot ring | Lift, tip it on edge and back, set it down | It doesn't fall, and turns less than 10 degrees in the fingers |
| D | **Two sides:** one palm in the gripper, the other held by hand straight across from it, just below the rim | Press, lift, turn the bowl upside down, lower it into the dishwasher rack | It doesn't fall, and slides less than 1 cm |
| E | **Across:** far tips on an upside-down bowl, pads just below its widest part, hand level or rising about 20 degrees from the front | Lift, shake gently, turn the wrist half a turn and back, lower it into the rack | As D |

- **In D, press with 10 N (2.2 lbf) dry and 20 N (4.5 lbf) wet.** In simulation that was enough at friction 0.8 and 0.4. Press the palm on a kitchen scale first, to learn what 1 kg (2.2 lb) and 2 kg (4.4 lb) feel like.
- **Then pull.** For B to E, hook the scale to the bowl and pull down until it slips. Three times the bowl's own weight is a comfortable margin.
- **E fits bowls up to about 17 cm wide.** Beyond that, the widest part is past the end of the pads.

## The stand for the dishwasher rack

B ends with the bowl on edge, and a rack alone rarely holds it at the right angle. This printed stand does. It slips over the tips of four tines in the lower rack.
**Drawn and checked in CAD only.** It is needed for the last move of B, not for the friction and grip tests.

![The bowl stand](../../../docs/img/bowl_stand.png)

- **Measure the rack first**, because every rack differs. The files in [print](print) fit the simulated rack:

| Measure | Option | In the files |
| --- | --- | --- |
| From one tine to the next along a row | `--pitch` | 28.6 mm |
| From the front row's tips to the back row's | `--rows` | 124 mm |
| Thickness of a tine, with its coating | `--tine` | 2.0 mm |
| How far the tines lean towards the back | `--lean` | 26 degrees |
| Height of the tips above the rack's wires | `--tip` | 59 mm |

  Then run `python -m robot.cad.handheld.bowl_stand` with those numbers, and it writes new files and checks them. If the front row isn't about 5 cm in front of where
  the rim should rest, set `--front` too. Keep the sides 80 to 90 mm apart with `--apart` (3 tines here).
- **Print:** `bowl_stand_v` once and `bowl_stand_side` twice, flat as they lie, no supports. About 71 cm3 in all, if solid.
- **Material:** plain PETG or something more heat resistant, no carbon fibre, because it touches dishes. PETG goes soft at
  [about 75 to 85 °C, and under load is best kept below 65 °C](https://www.snapmaker.com/blog/petg-glass-transition-temperature/) (167 to 185 °F, and 149 °F).
  Home dishwashers rinse at [about 65 to 70 °C](https://qidi3d.com/blogs/print-lab/3d-print-dishwasher-rack-clips-petg-guide), so the arms of the V may slowly bend:
  use no sanitize cycle or heated drying, and compare the V with a flat table after a few washes.
- **Put together:** slide the V down into both sides' slots, and hold it with two stainless M3x16 screws and nuts, heads at the front.
- **Where:** midway between two tines. Two stands fit side by side 6 tines (17 cm) apart.
- **In CAD:** the parts clear each other and the tines, and the four bowls from the simulation rest within about 1 mm of where the simulated stand held them.

## What the result means

A grip passes if it works **9 times out of 10 with every bowl, dry and wet**.

| Result | What to do |
| --- | --- |
| B passes, and the bowl stays on edge | Keep the 12 cm hand, and handle bowls by the rim |
| E passes, B doesn't | The wider hand is worth it. It can also pinch rims, which the far tips can't |
| C or D passes, B and E don't | Foot or two hands could work outside the lower rack only, so look for another way in |
| Dry passes, wet doesn't | The wider hand alone won't fix it. Try softer or textured pads, or a 2 to 3 mm lip at the pad's tip that goes under the rim of an upside-down bowl (an idea, not drawn or simulated) |
| The stock fingers do as well as the near tips | Skip the pads |

A person holding the gripper corrects small errors without noticing, so a pass here means that the grip can work, not that the robot will do it.
A failure is stronger evidence.

Record every try with [the gripper's program](../../handheld/README.md), and type what happened as a note.

## What carries over to the robot

- **Moves over unchanged:** the whole gripper, with its servo, rails, carriages, racks, gear, pads and printed body. It bolts to the robot's wrist with the same four holes as the handle.
  The servo driver and the wrist camera move over too, and the trigger's servo once its gears are back in.
- **Left over:** the handle, trigger, cover, tag box and button. The robot also needs the wrist's thrust bearing, which the handle leaves out.
- **If the wider hand wins,** each gripper gets:

| Change | Why |
| --- | --- |
| Two 250 mm MGN7 rails for the 200 mm ones | At 18 cm the carriages reach 118 mm from the middle. The printed body stays, if the rail has a hole at its middle: its screws sit there and 15 mm to each side |
| Two printed racks, about 125 mm for 94 | 3 cm more travel for each finger |
| A printed gear with 20 teeth for 18, and racks to match | 9 cm of travel is 382 degrees with the stock gear, more than the servo counts in its normal mode. With 20 teeth it's 344, for 10% less grip |

  Print [`wide_gear`](print/wide_gear.stl) once and [`wide_rack`](print/wide_rack.stl) twice per gripper. In CAD they mesh over the whole 18 cm without touching anything else. The servo, carriages, screws, body, `pad_base` and near tips stay.
- **Rails not bought yet?** 250 mm ones also fit the stock hand, and stick out 2.5 cm more on each side. A [pack of two with four carriages](https://www.amazon.com/dp/B085LLNP72),
  enough for one gripper, was $53 on 2027-01-01. Two 200 mm rails with four carriages come to $45.

## What was checked

- **Fit:** nothing overlaps the real hand, from closed to fully open, with near or far tips, or with the palm. Discs of 12 to 17 cm fit between the far tips.
- **Strength, by hand calculation at 40 N (9 lbf) a finger:** at most about 5 MPa in the plastic. PETG takes several times that.
- **Pulling a dishwasher open at 40 N (9 lbf) a finger for a few seconds:** everything takes it, but the carriages have almost nothing to spare.

| Part | At 40 N (9 lbf) a finger, pulling with 45 N (10 lbf) |
| --- | --- |
| Servo | 11 kg·cm, of 10 rated and 30 at most. So briefly only: the [program](../../handheld/README.md) allows 10 s |
| Gear and rack teeth, PETG | about 15 MPa, if one tooth carries everything. PETG takes about 45 to 50 (typical, not tested) |
| Pads and base | 5 MPa |
| Worst carriage, handle at the pads' middle | 98% of its rated twist |
| Worst carriage, handle near the pads' inner end | 85%. **So hold a handle as deep in the hand as it goes** |

- **Grooved tips** (`pad_tip_groove_l`, `_r`) are near tips with a groove for a 14 mm bar at the pads' inner end, 3 mm deep with 45 degree sides. In one simulated run a groove opened the
  door at friction 0.7 with 20 N (4.5 lbf). **Don't print them yet:** whether the groove spoils the grip on bowls hasn't been tested. Glue the silicone in strips: one on each flat and one on each slope.

![Grooved tips on a handle](../../../docs/img/handheld_groove.png)

- **Weight:** a base and near tip have 59 cm3 of plastic, against 34 for AhaRobot's finger, so a hand gets about 30 to 60 g heavier, depending on infill.

```bash
python -m robot.cad.handheld.wide_hand                 # the wider hand's racks and gear; --hand Astra.STEP checks how they mesh
python -m robot.cad.handheld.bowl_stand                # the stand's print files and checks; --help lists the rack's measures
python -m robot.cad.handheld.pads                      # print files and pads.step
python -m robot.cad.handheld.pads --hand Astra.STEP    # also the fit check; add --pictures for the picture instead
```
