# CAD and pictures

> **Experimental, at your own risk.** Nobody has built this, tested it under load or checked it for safety, and a robot can badly hurt people and animals. No warranty: [license](../../README.md#license).

| File | What |
| --- | --- |
| `pitch_arm.py`, `params.toml` | Concept CAD ([build123d](https://github.com/gumyr/build123d), [cad-build](https://github.com/tom-f-oconnell/cad-build)) of the swinging arms of modification 2. Writes `robot/aharobot/meshes/pitch/`, which the simulation shows |
| `tray.py` | The [carrying tray](../../sim/carrying_tray/README.md): parts, cut list, weight and `docs/img/tray_drawing.png`, with the simulated tray's sizes |
| [`handheld/`](handheld/README.md) | Printed handle and trigger for using the gripper by hand: print files, tags, assembly steps, screw list |
| [`mast/`](mast/README.md) | **Our own base, both lifts and the head:** drawings, cut list, parts, steps, and checks of stiffness, strength and tipping. `steps.py` there draws the [buying guide](../../BUYING_GUIDE.md)'s pictures of steps 2 to 4 |
| [`arm/`](arm/README.md) | **Our own arms, from the lift to the hand:** print files, parts, steps, and checks of fit, strength, sag, play and motors |
| [`rear_axle/`](rear_axle/README.md) | Brackets for the pivoting rear axle: cutting files, drawing, screw list, assembly steps, fit and strength checks |
| `base_layout.py`, `balance.py` | The earlier frame: [what sits in the base](../../docs/base-layout.md): battery, weight plates and electronics, their mount, fit checks, and how steep a slope the robot stands on |
| `robot_base.py` | Pictures of the complete robot and its base |
| `reach.py`, `reach.json` | Searches for the deepest each robot's hand gets onto two high shelves. Robots, lift length and shelf heights are options |
| `render.py` | The README's robot pictures ([cad-render](https://github.com/tom-f-oconnell/cad-render)), from the simulated models. No GPU or display needed |

```bash
pip install -r robot/cad/requirements.txt
python -m robot.cad.pitch_arm && python robot/aharobot/build_pitch_arm.py   # after a change to the arm
python -m robot.cad.reach                                                   # after a change to a robot or the shelves, 3 min
python -m robot.cad.robot_base                                              # docs/img/robot_base*, 15 s
python -m robot.cad.render                                                  # docs/img/robot_*, about 30 s
```

cad-render draws the pictures and the simple animation. Clips of a task being simulated
(contact, cloth, many frames) still use MuJoCo's own renderer.

The arm is a concept for looks and size, not parts to print: nothing is designed for load.
Link lengths come from `build_pitch_arm.py`, motor sizes are published ones, brackets are
estimates. Two things showed up while drawing it:

- The simulated shoulder has its yaw and pitch axes crossing at one point, and lets the
  upper arm swing 100 degrees both up and down. With a yaw motor right below (as drawn) the
  arm would hit the motor before it hangs straight down. A real one needs an offset between
  the axes, or less downward travel. The simulation doesn't model this.
- The shoulder's motor doesn't fit beside the column, so it is drawn inside the upper arm,
  8.5 cm out, walking round a fixed pulley. The simulation puts its 0.36 kg (0.79 lb) at the shoulder.

## Markers on the hands

![The marker holders](../../docs/img/hand_tags.png)

Each hand carries five printed AprilTags, 24 mm wide, by which the robot [calibrates its own arms](../vision/README_arms.md) with the head camera. They sit on two small holders beside the gripper's body.
**Drawn and checked in CAD only.** `python -m robot.cad.handheld.hand_tags` makes the files.

- **Print for each hand:** [`hand_tags_a`](handheld/print/hand_tags_a.stl) and [`hand_tags_b`](handheld/print/hand_tags_b.stl), as they lie, no supports, about 15 cm3 each. Both hands use the same two. With the wrist camera towards you and the fingertips up, a goes on the left.
- **Print once:** [the tags](handheld/print/hand_tags.pdf), at 100 percent on matte paper. Check that a black square measures 24.0 mm.
- **Fit:** push each holder against the body's side until it rests on the floor of the body and its small lip touches the front. Drill 2.5 mm holes, 7 mm deep, through the two screw holes, and screw it on with two M3x10. That makes 4 a hand.
- **Glue the tags** with a thin glue stick, edge to edge with the 30 mm faces, top towards the fingertips. The sheet says which goes where: 0 to 4 on the right hand, 5 to 9 on the left. A tag may be 0.5 mm and 0.5 degrees off.
- **Clear of everything in CAD:** rails, racks, fingers from closed to fully open, flat, far and grooved pads, and the wrist camera. Finger covers sit further out on the fingers. The simulated robot carries the holders, with their shape and weight, so a run fails if one hits another part of the robot (`HOMEBOT_HAND_TAGS=0` takes them off). They block 2 to 3% of random arm poses, nearly all with the wrist bent far over towards the upper arm.

Chores on the same layouts, without and with the holders:

| Chore | Layouts | Without | With |
| --- | --- | --- | --- |
| Finger covers, washing the fingers, dishwasher door | 3 each | 9 of 9 | 9 of 9 |
| Unloading dishes | 3 | 13 of 15 | 15 of 15 |
| Loading, 8 kinds of item | 3 | 13 of 24 | 12 of 24 |
| Loading with the wider hand, 4 kinds | 9 | 25 of 36 | 24 of 36 |
| Damp rag into its tub and the hamper | 5 | 5 of 5 | 4 of 5 |

The differences look like chance. The mug failed on three layouts where it had worked, and never the other way, but the holders touched nothing in the two that were rerun, and their 38 g (0.08 lb) a hand lower the hand by only 0.07 mm. On one of the two layouts 2 g was already enough to make it fail, and on the other it worked with 2 and 30 g but not with 5 or 10. The push that tips the mug over is that close to its limit: without the holders it failed on 5 of 9 layouts. The rag slipped out of the first grip, and the old way of trying again kept missing it. Refilling a pet's water and food wasn't compared. One calibration with the holders in the picture left the hands 1.6 and 3.2 mm (0.06 and 0.13 in) off.

- **One tag looks out past the fingers** on one side only, because a rack is in the way on the other.

## The arm's post

`python -m robot.cad.arm_post` checks the 45 cm post under the left arm, with the arm stretched out and 1.5 kg (3.3 lb) in the hand. By hand
formulas, with the sections of the slotted profiles partly estimated:

| Post | Bending stress, of what it can take | Hand sags | Sways at | Hand moves if shoved sideways as hard as the shoulder motor can hold |
| --- | --- | --- | --- | --- |
| Slotted 40 x 40 mm profile, 1.3 mm walls ($35) | 6 of 145 MPa | 1.6 mm | 1.6 to 2.7 Hz | 15 to 45 mm |
| Slotted 40 x 40 mm profile, [item "light"](https://www.item24.com/en-us/profile-8-40x40-light-natural-2633) | 4 of 195 MPa | 1.0 mm | 4 Hz | 7 mm |
| Two square tubes, 1 in with 1/8 in walls, 6063, 60 mm apart (with the touch sensors, below) | 5 of 145 MPa | 2.0 mm | 9 Hz | 1.4 mm |
| **Square tube, 1-3/4 in with 1/8 in walls, 6061-T6 ($25)** | 3 of 240 MPa | 0.6 mm | 16 Hz | under 1 mm |

- **Nothing breaks from bending.** Twist is the problem: a slotted profile is open along its sides, so it twists easily and the hand would
  swing after every sideways move. A closed tube of similar weight is over 20 times stiffer.
- **The slots are weak where T-nuts pull.** With two screws 8 cm apart, a jolt of twice the load brings 1.3 mm lips to about 106 of 145 MPa, and
  driving the stretched hand into a wall (200 N / 45 lbf, a guess) would bend them. Use bolts right through the tube instead: the same crash
  presses on the edges of two M6 holes with about 35 MPa.
- The earlier eBay profile (VEVOR, pack of 4) doesn't state its wall, so it can't be checked.
- The tube is 44 mm wide and the simulated post 40 mm. Its bracket isn't designed, and its own flex isn't counted. With the touch sensors, the
  two smaller tubes take its place and bolt straight to the sensor mount, so no bracket is needed.

## The arms' touch sensors

Two load cells between each lift carriage and its arm feel anything that pushes on the arm, its post or what it holds, so that the lift can stop
([why](../../docs/safety.md)). **Designed and checked in CAD, not built.** The simulated `tall_onepost` has its arms where this design puts them; `HOMEBOT_ARM_SENSORS=0` gives the earlier position, 20 mm closer on the right and 15 mm on the left.

![The sensor mount on both arms](../../docs/img/arm_sensor.png)

| | Right arm | Left arm, with its post |
| --- | --- | --- |
| Arm sits further out from the carriage by | 20 mm | 45 mm (the simulated post: 30 mm) |
| Hand sags more with 1.5 kg (3.3 lb) held, arm stretched sideways | 0.84 mm | 0.87 mm, and about 2 mm from the post itself with the arm's own weight |
| The same, arm stretched forwards | 0.11 mm | 0.09 mm |
| Highest stress at twice the worst load (34 N·m and 90 N / 20 lbf) | 57 MPa, in the cell | 60 MPa, in the cell |
| Extra weight (estimate) | 0.3 kg (0.7 lb) | 0.6 kg (1.3 lb), with the two tubes instead of one |

The angles see at most 46 MPa there, and 6063 yields at about 145. Stress and sag are from finite elements; the post's sag is by hand formula.

**How it works.** An aluminium angle on the carriage holds one end of each cell, and an angle on the arm holds the other end. The second set hangs upside
down below. Four M5 bolts per arm pass loosely through the arm's angles: their nuts stop the arm 0.3 mm up or down, and the bolts hold it if a cell breaks.

### Parts, for both arms

| Part | Quantity | Price, 2027-01-01 |
| --- | --- | --- |
| [20 kg bar load cells with HX711 amplifiers, set of two](https://www.amazon.com/dp/B0CRDG24R8), 80 x 12.7 x 12.7 mm | 2 | $24 |
| [Aluminium angle, 3/4 x 3/4 x 1/8 in, 36 in](https://www.amazon.com/dp/B0FT2LLYQ7), cut into eight pieces of 106 mm | 1 | $19 |
| [Square aluminium tubes, 1 in, 24 in long, set of two](https://www.amazon.com/dp/B0F98KYFWS), the left arm's post | 1 | $29 |
| M5 and M4 screws, nuts and washers. Any hardware store | 1 set | $8 (estimate) |
| [Amplifier tray](arm_sensor/tray.stl), printed | 2 | - |

That is about **$80**. It replaces the $25 post tube and the $10 for its brackets, so the sensors add about **$45**.
With foam under the arms, and without the switch strips they replace, the whole change is [about $51](../../docs/safety.md#what-the-force-sensors-cost-and-what-they-change).

### Making it

1. Print the [full-size templates](arm_sensor/templates.pdf) at 100 percent, and check the 100 mm line. Fold them over the angles and drill. **The lower
   pieces are mirror images**, so fold their paper the other way.
2. Drill the right shoulder's four new holes, countersunk from the inside, before the servos go in. AhaRobot's own holes end up behind the angles.
3. Drill both tubes straight through for M5, 30 mm either side of the middle: at 7 and 164 mm from the bottom end for the sensor mount, and at 495,
   535 and 575 mm for the shoulder. Snug the screws, so that they don't crush the tube.
4. Put a 0.8 mm washer or shim between each cell and its angle, at the screwed end only. The rest of the cell must not touch anything.
5. Use button head screws at the cells' arm ends: a socket head would meet the nuts of the arm's screws.
6. Clamp each pair of angles together and drill the stop bolts' holes through both at 5 mm, then open only the arm's to 5.5 mm. So the bolts sit in the
   middle and don't rub. Set their nuts last, with the arm hanging on the cells: 0.3 mm (a feeler gauge) on each side of the arm's angle. Glue them with threadlocker.
7. Leave a loop in the cells' cables and in every cable to the arm. A tight cable carries force past the cells.

### The hard stops

`arm_sensor_stops.py` adds the four bolts to the finite element stiffness. Each load is the worst level direction, per arm:

| Load | Do the stops touch? | Stress in the worse cell | Stress in the worst bolt |
| --- | --- | --- | --- |
| Normal use: 100 N (22 lbf) down, 80 N (18 lbf) up, 50 N (11 lbf) level, 20 N·m tilt, or 7 N·m twist | No, so they can't hide a touch | up to 45 MPa | 0 |
| 1,000 N (225 lbf) down | Yes | 71 MPa (63% of its rated load) | 16 MPa |
| 400 N (90 lbf) up | Yes | 63 MPa | 6 MPa |
| 200 N (45 lbf) level | No | 24 MPa | 0 |
| 40 N·m tilt | Barely | 71 MPa | 3 MPa |
| 80 N·m tilt, left arm on its post | Yes | 85 MPa | 173 MPa |
| 15 N·m twist | Yes | 62 MPa | 44 MPa |
| One cell broken, 20 N·m tilt | Yes, the arm stays on | 41 MPa | 104 MPa |

A cell at its rated 20 kg (44 lb) is at about 100 MPa in the same model, so every crash load stays below that. The bolts are class 8.8 (640 MPa).
A falling arm isn't covered: that is about 3,700 N (832 lbf), so the relay that holds the lift when power fails is still needed.

**To check the gap:** hang a known weight from the arm's plate and watch the reading. It should follow the weight up to about 20 kg (44 lb) in all,
and then rise much more slowly. If it goes flat earlier, the gap is too small or a stop rubs.

### What isn't known

- **Sideways load on the cells.** With the arm stretched out and 1.5 kg (3.3 lb) held, each cell is pushed about 145 N (32 lbf) level, and twice that in a jolt. The
  makers I checked give no limit for that direction. By the stress above it's fine, but the cells' inside shape is assumed.
- **The cells' stiffness.** The stop gap of 0.3 mm assumes that a cell bends about 0.5 mm at its rated load, from the same assumed shape. Hence the weight check above.
- **How much the reading moves** when the arm turns or warms up. That decides how light a touch can be felt, and has to be measured.

One single-point cell an arm would be simpler, but it costs $27 to $50, and is thicker, so the arm would sit about 30 mm out. It would also have to take the whole
turning force alone, near what such cells are usually made for (not checked against a datasheet).

```bash
python -m robot.cad.arm_sensor                       # templates, tray and STEP files, and a check that no parts overlap
python -m robot.cad.arm_sensor --hand Astra.STEP     # also against AhaRobot's carriage and shoulder, and the picture
python -m robot.cad.arm_sensor_strength              # finite elements, about 11 minutes
python -m robot.cad.arm_sensor_stops                 # the hard stops, with the stiffness from the line above
```
