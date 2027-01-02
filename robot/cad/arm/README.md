# Our own arms

> **Experimental, at your own risk.** Nobody has built this, tested it under load or checked it for safety, and a robot can badly hurt people and animals. No warranty: [license](../../../README.md#license).

Both arms from the lift to the hand, drawn from [our own requirements](requirements.md) so that nothing of AhaRobot's is needed.
**Designed and calculated on 2027-01-02. Nobody has printed or measured any of it.** The chores still run with the earlier arms, until [our own model](../../own/README.md) takes over.

![The arm with our own hand](../../../docs/img/own_arm.png)

- **Shoulder and elbow swing level,** so no motor has to hold the arm up, and it doesn't fall when power goes.
- **Two servos for each of them,** back to back, pushing slightly against each other to take up their play.
- **Bearings carry the weight, not the servos:** a fork holds the joint from above and below, with bearings 81 mm apart.
- **Two servos bend the wrist,** because one can't hold 1.5 kg (3.3 lb) level.
- **8 servos an arm, 9 with the hand,** instead of 12 in the earlier parts list. All are the same kind.

## The numbers

| | This design | Wanted |
| --- | --- | --- |
| Reach from the shoulder's axis, hand level / down | 75.5 / 64 cm | 76 / 64 cm |
| Folds until upper arm and forearm are | 13 degrees apart | nearly flat |
| Wrist turns / rolls | ±180 / ±160 degrees | ±180 / ±158 |
| Wrist bends down / up, with the hand on | 90 / 65 degrees, [less when the hand is rolled over](#does-it-move-freely) | 90 / 48 |
| Height at shoulder and elbow | 102 mm | about 100 |
| Wrist, across | 117 mm, 88 high | 100 |
| Weight from the shoulder on, with the hand | 2.1 kg (4.6 lb). The earlier model said 1.6 (3.5 lb) | as little as possible |
| Parts for both arms | about $525, hands not counted. [List](#parts-for-both-arms) | the earlier arms: about $630 without their grippers' servos |

### How much does the hand sag?

Arm straight out, 1.5 kg (3.3 lb) in the hand, finite elements for the prints and formulas for the rest (`strength.py`):

| | At the fingertips |
| --- | --- |
| Shoulder's bracket | 1.8 mm |
| Shoulder's block | 1.6 mm |
| Elbow's fork and block | 1.4 mm |
| Wrist | 1.7 mm |
| Tubes | 0.4 mm |
| **Arm in all** | **about 7 mm**, 4 of them from the 1.5 kg (3.3 lb) itself |
| Touch sensors, and the left arm's post | 0.8 and about 2.4 mm more, from [their own page](../README.md#the-arms-touch-sensors) |

Real prints may bend half as much again. Sag that comes back every time is what the [arm calibration](../../vision/README_arms.md) takes out.

### Play

One servo has ±0.5 degrees by its data sheet. Each way, at the fingertips:

| | One servo | As designed |
| --- | --- | --- |
| Shoulder | 6.6 mm | 0.7 mm, if a pair leaves 0.05 degrees (assumed) |
| Elbow | 4.0 mm | 0.4 mm, same |
| Wrist turn | 1.7 mm | 1.7 mm |
| Wrist bend | 1.8 mm | 0.2 mm |
| Roll | 0.6 mm | 0.6 mm |
| Typical sum | 8.1 mm | 1.9 mm |

So the single servo that turns the wrist is now the largest part. A servo measures its own output, so the program knows about play that has settled; it can't know which way the next push will move it.

### Is it strong enough?

With 1.5 kg (3.3 lb) no print sees more than 5.3 MPa, and PETG-CF takes 45 to 60 along its layers by its makers. The worst case counted is the lift pushing the stretched arm's
wrist onto something solid with all its 150 N (34 lbf). Limits used: 30 MPa along the layers, 15 across.

| Part | Along | Across the layers |
| --- | --- | --- |
| Block at the shoulder | 1.3x | 1.5x |
| Bracket | 1.4x | 1.7x |
| Block at the elbow, elbow's fork | 2.5x | 3.0x |
| Wrist's housing, yoke, bent body | 4.9x | 3.0x |
| Tube | 9.4x | |
| Shoulder's bearings | 0.8x: the balls may leave dents, so replace them after such a crash. In use 3.4x | |

### Motors

Each servo is rated for 0.98 N·m for hours and stalls at 2.94. How they warm up is not known.

| | N·m on each servo | Of its rating |
| --- | --- | --- |
| Bend, empty hand | 0.23 | 23% |
| Bend, 0.79 kg (1.7 lb), a pet's water, the heaviest thing held level in the chores so far | 0.96 | 98% |
| Bend, 1.5 kg (3.3 lb) | 1.62 | 166%, so for a minute or so |
| Roll, 1.5 kg (3.3 lb), fingertips level with the axis | 1.36 | 139%, same |
| Shoulder / elbow, worst minute recorded in simulated chores | 1.45 / 1.65 | 148% / 168% |

Load above the rating should stop at a temperature limit, as the [gripper's program](../../handheld/gripper.py) does at 65 °C (149 °F).

### Does it move freely?

- **In the drawing** no two parts overlap in 144 places over every joint's range, the hand included.
- **Bending up** stops where the hand meets the wrist's yoke or the forearm: at 65 degrees with the hand upright, 35 with it rolled by 90, and level once it is rolled by 150 or more. That comes from the
  fingertips sitting 72 mm beside the roll axis; a hand on the axis would lift the limit.
- **In recorded chores** of the earlier robot (17 simulated chores, one layout each, the same joint angles, 50 minutes or so of loading, unloading, mopping and so on) the new arm with the new hand touches itself in none to 0.5% of the time.
  Wand play is the exception: 6%, with a finger 2 mm into the forearm while the hand is folded back under it. The planner has to keep clear of these, as it does now. The chores themselves haven't been run with this arm.

## Which joints, and why

Forces for 1.5 kg (3.3 lb) at full reach, 19.6 N·m at the shoulder. The bearing is a 6705, which takes 840 N (189 lbf) at rest.

| Shoulder and elbow | Bearings apart | Load on each | Height | Play | Extra cost a joint | |
| --- | --- | --- | --- | --- | --- | --- |
| One servo on the axis, its horns carry the arm | about 25 mm, inside the servo | 780 N (175 lbf) on the servo's own small bearings | 50 mm | all of one servo's | none | The servo's case and shaft would carry everything |
| Two servos nose to nose, the next link between them | 23 mm | 850 N (191 lbf), 101% | 101 mm | pair | bearings, $4 | Tilts 12 times as much for the same give |
| **Two servos back to back, a fork outside** | **81 mm** | **240 N (54 lbf), 29%** | **102 mm** | **pair** | **bearings, $4** | **Chosen. Cables pass through the middle** |
| Servos beside the joint, with toothed belts | 60 mm | 330 N (74 lbf), 39% | 80 mm | pair | about $45 for pulleys and belts (estimate) | The belt pulls 190 N (43 lbf) sideways on the servo's shaft, so that needs a bearing too |

| Wrist bend | Stalls at / rated | Needs 3.25 / 1.9 | Across | Cost | |
| --- | --- | --- | --- | --- | --- |
| One STS3215 | 2.9 / 1.0 N·m | no | 80 mm | $23 | Can't hold 1.5 kg (3.3 lb) |
| One [STS3250](https://aifitlab.com/collections/feetech/products/feetech-sts3250-servo-motor) | 4.9 / 1.6 | yes, warm | 80 mm | $88 | Slimmer. Worth it if 117 mm turns out too wide between dishes |
| **Two STS3215** | **5.9 / 2.0** | **yes** | **117 mm** | **$46** | **Chosen: cheapest, and no second kind of servo** |

Stiffness, play and the rest follow from simple formulas in `strength.py`; heights from the drawing or by adding up the parts.

![Cut open along the middle, straightened out](../../../docs/img/own_arm_cut.png)

![Shoulder and wrist taken apart](../../../docs/img/own_arm_exploded.png)

## Parts for both arms

Prices seen on 2027-01-02, before tax. The hands have [their own list](../belt_hand).

| Part | Quantity | Price |
| --- | --- | --- |
| [Feetech STS3215, 12 V, 30 kg·cm](../../../BUYING_GUIDE.md), horns and screws in the box | 16 | $368 |
| [6705-2RS bearings, 25 x 32 x 4 mm, 10 pieces](https://www.ebay.com/itm/405180252792), 16 used | 2 packs | $37 with shipping |
| [Aluminium tube 6061, 1 x 2 x 0.062 in, 36 in](https://www.onlinemetals.com/en/buy/aluminum/1-x-2-x-0-062-aluminum-rectangle-tube-6061-t6-extruded/pid/6993) | 1 | $19 and shipping |
| PETG-CF, 2.0 kg (4.4 lb) in the parts, so 3 rolls with supports and spares | 3 | $57 |
| M3 threaded rod, 1.4 m in all, with 32 nuts | | $8 (estimate) |
| M3 x 30 with nuts (32) and washers, for the tubes; 8 more for the wrists' turning hubs, and the hands' own 8 | 48 | $8 (estimate) |
| M3 x 10 (32), M3 x 8 countersunk (32), M3 x 6 countersunk (16), M5 x 20 with nuts (8) | | $10 (estimate) |
| M2 x 6 (68) and M2 x 8 (8), and M3 heat-set inserts, 4 mm long (32) | | $10 (estimate) |
| Silicone wire, 22 AWG red and black, 26 AWG for the signal; longer servo cables | | $10 (estimate) |
| **Total** | | **about $525** |

Servo drivers, sensor mounts and foam are in the [buying guide](../../../BUYING_GUIDE.md) already. **Not needed any more:** the needle thrust bearings, the 20 x 40 profile with its T-nuts, and 6 of the 24 servos.

## Printing

PETG-CF, 0.6 mm nozzle. 4 lines round and 30% inside, except where it says more. Files in [`print`](print), already turned the right way.

| File | Pieces | | Supports |
| --- | --- | --- | --- |
| `block_half` | 8 | 5 lines | under the plug |
| `bracket` | 2 | **solid** | under both fork ends |
| `elbow_fork` | 2 | 5 lines | no. The second arm's is turned over |
| `wrist_housing`, `wrist_housing_mirrored` | 1 of each | 5 lines | under the plug |
| `yoke` | 2 | | no |
| `tilt_body` | 2 | | no |
| `hub` | 8 | | no |
| `turn_hub`, `turn_disc`, `spacer`, `ring`, `dish`, `cap` | 4 of each | | no |
| `wire_cover` | 4 | | no |

**Print one `block_half` and one `hub` first.** They hold the riskiest assumptions: the servo's outline (taken from [its maker's picture](https://www.waveshare.com/st3215-servo.htm)), the fit of the bearing, and how stiff and strong the print is.

1. A servo must slide in, its horn must pass the hole, and a bearing must press into the seat by hand.
2. Then print a second half, join both with the rods, and clamp the plug in a piece of the tube. Hang 6.6 kg (14.6 lb) from a bar screwed to the top and bottom bearing seats, 30 cm out. That is the full load at the shoulder, and the
   block should give about 0.6 mm there. **Much more, or any cracking at twice that, and the design needs thicker walls** before the rest is printed.

## Making it

**Tubes:** saw two pieces of 200 mm and two of 143 mm. Drill 3.4 mm right through the narrow way, 12 and 36 mm from each end, 14 mm above and below the middle. The printed plugs can serve as a guide.

**Set the servos' numbers and their middle position first,** one at a time, before anything covers them. In a pair, one runs the other way round.

1. **Blocks.** Put a servo with its horn into each half from the open side and screw it with two M2 x 6 from outside. Plug in its cables, lead them out through the slot and the plug. Join two halves with four rods, 84 mm long, and nuts. Press in the bearings.
2. **Upper arm.** Push a block into each end of the tube, four M3 x 30 each.
3. **Shoulder.** Press four inserts into each fork plate of the bracket. Hold the block between the plates, push in the hubs from outside: four M3 x 10 into the horn, then four M3 x 8 into the plate. If the joint has any tilt left, take the hub out and file its inner face a little,
   or put a thin paper ring under the flange if it runs stiffly.
4. **Elbow.** The same with the fork. It folds away from the side where the forearm's tube stands out.
5. **Wrist's turn.** Servo into the housing, two M2 x 6 from below. Then from below: disc onto the horn, bearing, spacer, bearing, ring with four M2 x 6, dish with two M2 x 6.
6. **Cables through the dish.** Strip the jackets for the last 15 cm: only single wires go round. Lead them along the dish's outer wall, back in a U-turn, and along the hub's drum, so that the U rolls round as the wrist turns. Set the middle of its travel with the wrist in the middle.
7. **Yoke.** Four M3 x 30 with washers go through the yoke and the hub into the servo's horn. They hold all three.
8. **Roll.** Screw two horns to the sides of the bent body from inside, M3 x 6 countersunk, and push the bending servos onto them. Then put in the roll servo, bearings, ring and dish as in step 5, and the cap.
9. **Put it into the yoke** from below and screw the two servos with eight M2 x 6 from outside. Lead the cables up through the yoke's holes, and glue the wire covers on.
10. **Hand.** Four M3 x 30 with washers through the hand, the hub and into the horn. Taking the hand off loosens the hub, so hold it while you do.
11. **Foam,** 12 mm, under the tubes and under the forks' lower plates.

Turn every joint by hand over its whole range before the first power-up, and watch the cables. Start with the servos' torque limit at 20%.

## Cables

- **Shoulder and elbow:** they cross the joint's own axis, between the two servos, so they bend but hardly pull. Leave 3 cm of slack at the elbow; folded flat it makes a loop of about 10 mm radius.
- **Wrist's turn and roll:** a flat dish with one U-turn of wires, 9 mm deep and with a bend of 6 mm radius. It allows ±180 and ±160 degrees. That is tight for a USB cable, so open its jacket there and keep the two data wires twisted. Whether the camera's picture survives that is
  **not known:** try it on the bench, and turn it some thousand times.
- **Current:** the five servos behind the wrist's turn can draw 13 A if all stall. Limit their torque, run 22 AWG wires for 12 V straight to the yoke, and don't send it all through the servos' own plugs.

## Safety

- **Pushing sideways** the stalled shoulder gives 8 N (1.8 lbf) at full reach and 20 N (4.5 lbf) at 30 cm. That is a little less than the arm that [the safety plan](../../../docs/safety.md) counts on.
- **The wrist is stronger than before:** 31 N (7 lbf) at the fingertips when stalled, above the plan's 20 N (4.5 lbf). So set both servos' limit to 3.4 N·m together, 18 N (4 lbf), unless something heavy is in the hand.
- **Where fingers or paws could get caught:** between upper arm and forearm as they fold, above all near the elbow; between the hand and the yoke as the wrist bends up; and 10 mm high cable slots at shoulder and elbow, where nothing closes. Elbows always have such a place. Keep folds
  above 30 degrees while a pet or person is near, fold at 0.1 m/s as planned, and put a cloth sleeve over the elbow.
- **Without power** the shoulder and elbow stay where they are. The wrist may sink, as nobody has measured how hard these servos are to turn from outside.

## What it changes for the other parts

- **Weight on the lifts:** 2.65 kg (5.8 lb) right and 3.55 kg (7.8 lb) left, hands and post included, where [the base](../mast/README.md) was laid out for 2.3 and 3.2. About half of the increase is the new hand, half the stronger wrist. The limits in `robot/own/sizes.py` were raised for it, to 2.7 and 3.6,
  and the base was changed with it:
  - **Tipping:** two more weight plates, 6 instead of 4, about $15. With 4 it would fall at 12.6 degrees, and 13 is wanted. Now 13.3.
  - **Falling when the power goes:** the left arm is safe with its brake. **The right one isn't any more** if its motor is 15% weaker than its data sheet and the lift has little friction. Advised: [the same brake motor there](../../../sim/safety/README.md#our-own-base-a-brake-on-the-left-lift), $24 more. Until then no more than 1 kg (2.2 lb) in the right hand.
- **Touch sensors:** the same mount, with new holes for the M5 screws. Arm side, both arms: 30 mm either side of the middle, 78.5 mm above and below it. Carriage side: 42 mm either side, 40 mm above and below, into the carriage's threads. The old templates don't show these yet.
  At full reach more than 1.2 kg (2.6 lb) passes the 20 N·m that the mount's stops were set for, so they may touch and hide a light push. A slightly wider gap should cure that, but hasn't been worked out.
- **Left post:** the shoulder's screws go through both tubes at 62 mm above and below the shoulder's middle.
- **Hand:** unchanged, but its four screws become M3 x 30.
- **Simulation:** [our own model](../../own/README.md) has the new weights and the wrist's second servo, but still simple stand-in shapes. [`sim/arm.json`](sim/arm.json) has each link's weight, middle, inertia and convex shapes, all within 3 mm outside or inside of the drawing, and the joints' limits.

## Not known

- Everything that only a print can tell: fit, strength across layers, creep of plastic under load and in a hot car, and how much play a pair of servos really leaves.
- The servo's case sizes come from a picture with dimensions, and some small bosses were measured in that picture. **Measure yours.**
- How long the cables live in the dishes.
- Whether the chores work as well with a wrist 117 mm wide. That needs the new model.

## Files

| | |
| --- | --- |
| [`requirements.md`](requirements.md) | What it has to do, and where each number comes from |
| `arm.py` | The drawing. Every size is at the top |
| `build.py` | Checks, print files, weights, shapes for the simulation |
| `strength.py` | Sag, stress, play, motors |
| [`arm.step`](arm.step) | For any CAD program |

```bash
python -m robot.cad.arm.build --pictures      # about 4 minutes; --quick leaves out the movement check
python -m robot.cad.arm.strength              # about 1 minute
```

**Where it comes from:** the requirements, the servo's outline drawing (Waveshare, Feetech), [NTN's data for the 6705 bearing](https://bearingfinder.ntnamericas.com/item/deep-groove-ball-bearings/single-row-radial-ball-bearings/6705), and plain engineering. AhaRobot's CAD, meshes, pictures and the scripts that carry its
measurements were not opened. No other open design was used. Tried and dropped: a 20 x 40 profile (a closed tube is stiffer and lighter), ribs instead of a strut on the bracket (weaker across its layers), thinner blocks (the hand sagged twice as far), and putting the rear wrist bearing in from behind (it doesn't fit past the servo's pocket).
