# Handle and trigger for the handheld gripper

> **Experimental, at your own risk.** Nobody has built this, tested it under load or checked it for safety, and a robot can badly hurt people and animals. No warranty: [license](../../../README.md#license).

A printed pistol grip that holds AhaRobot's own gripper, for [step 1 of the buying guide](../../../BUYING_GUIDE.md#step-1-handheld-gripper).
The gripper bolts on with the same four holes that hold it to the robot's wrist, so it moves to either robot unchanged.

**Not built or printed yet.** It has only been checked in CAD, against AhaRobot's published model.

![The handheld gripper](../../../docs/img/handheld_gripper.png)

- **Trigger:** squeezing it closes the gripper, in proportion. It turns a second STS3215 servo that is never powered as a motor and only
  reports its angle. A rubber band returns it, and a peg in the body stops it at both ends. It moves 29 degrees, about 330 steps of the servo.
- **Button:** under the thumb at the back, to start and stop a recording.
- **Tag box:** five printed AprilTags that let a fixed camera see where the hand is.
- **For the right hand.** For the left hand, mirror `body`, `trigger` and `cover` left to right in the slicer.

**Bowls:** [the bowl test](bowl_test.md) adds swappable flat pads and a larger palm pad, and says what to try and what counts as a pass. It also lists which parts move to the robot.

## Print

All in [`print/`](print), already lying the right way up. No supports needed. Total about 280 cm3 of solid volume, so 150 to 250 g depending on infill.

| File | Size on the bed (mm) | Notes |
| --- | --- | --- |
| [`body.stl`](print/body.stl) | 110 x 173 x 39 | PETG-CF, 4 walls, 25% infill. Lies on its side so that the layers run along the load |
| [`trigger.stl`](print/trigger.stl) | 34 x 70 x 37 | PETG-CF, 4 walls, 40% infill |
| [`cover.stl`](print/cover.stl) | 88 x 37 x 9 | Any |
| [`tag_plate.stl`](print/tag_plate.stl) | 55 x 55 x 10 | Any |
| [`tag_box.stl`](print/tag_box.stl) | 60 x 60 x 72 | Any, 2 walls |
| [`tags.pdf`](print/tags.pdf) | Letter paper | At 100 percent, on matte paper. Each black square must measure 48 mm |

The gripper itself is printed from [AhaRobot's files](https://github.com/hilookas/astra_hardwares/tree/main/Astra/STL): `Effector`, `Finger`,
`FingerOppo`, `Gear`, two `Rack` and a camera mount (`CamMount` fits their camera; ours needs changing once the camera is chosen).

## Screws

| Screw | Gripper | Handle | Total |
| --- | --- | --- | --- |
| M2x6 socket head | 6 (rails) | 4 (servo driver) | 10 |
| M2x8 socket head | 20 (16 fingers to carriages, 4 fingers to racks) | | 20 |
| M2x6 countersunk | 4 (servo) | 4 (trigger servo) | 8 |
| M2 heat-set insert, 3 mm long, 3.5 mm outside | 10 (6 rails, 4 racks) | | 10 |
| M3x8 socket head | 4 (gear to horn) | 8 (4 trigger to horn, 4 tag box) | 12 |
| M3x10 socket head | | 7 (3 cover, 4 tag plate) | 7 |
| M3x16 socket head | | 1 (post for the rubber band) | 1 |
| M3x20 socket head, with nut | | 4 (hand to handle) | 4 |

The gripper's numbers are read from AhaRobot's CAD, which shows only some of its screws; its documentation doesn't list them. The screws into the carriages have about
2 mm of thread there, and the [holes are about 2.5 mm deep](https://www.lily-bearing.com/products/mgn7c2r130z0cm/), so don't use longer ones. In the handle, screws without a nut cut their own thread in the plastic:
turn them in slowly, and don't overtighten.

## Which button

A **momentary, normally open push button**: it connects while pressed and springs back. It only switches a 3.3 V signal, so any current rating works.

- The hole takes a round 12 mm panel button with a nut, up to 20 mm deep behind the panel and 22 mm across the nut.
- For another size, rebuild the body: `python -m robot.cad.handheld.build --button 16.2`. Up to about 16 mm fits.
- Not suitable: latching (push on, push off), toggle or rocker switches, and tiny four-legged circuit board buttons, unless they're on a cap or plate.

## Put it together

![Exploded view](../../../docs/img/handheld_exploded.png)

1. **Set the servo numbers** one at a time, [with the program](../../handheld/README.md#set-up-once): 1 for the gripper and 2 for the trigger. They come with the same number.
2. **Take the gears out of the trigger servo**, or it is too stiff to squeeze. [LeRobot does this for its hand-moved arm](https://huggingface.co/docs/lerobot/so100) and has a video.
   The angle sensor still works. Keep the gears, so that the servo can go into the robot later.
3. Press the M2 inserts into AhaRobot's `Effector` and `Rack` parts with a soldering iron, and build the gripper.
4. Put four M3 nuts into the back of the handle's upright plate. Bolt the hand on with four M3x20 screws from the gripper's side. Leave out the thrust bearing, which only the robot needs.
5. Slide the trigger servo in from the open side, output first, and fix it with four countersunk screws from the trigger's side.
6. Put the trigger on with its peg in the slot, and four M3x8 screws into the horn.
7. Screw in the M3x16 post and loop a small rubber band from it to the trigger's top hook.
8. Fit the button, then the cover, leading the cables out through its window. Tie them to the two slots so that a pull doesn't reach the plugs.
9. Screw the servo driver to the cover, the tag plate to the body, and the tag box to the plate. Glue on the tags as labelled in the PDF, with their text upright. The top one has its bottom edge to the front.

**Wiring:** both servos share the driver's servo bus. The driver takes 12 V from the adapter and USB from the PC. The camera has its own USB cable. The button goes between a pin and
ground of a separate ESP32 board, with the pin's internal pull-up on, because Waveshare's page doesn't say whether the driver has free pins.

## What was checked

- **Fit:** no part overlaps another or the real hand, with the fingers closed to fully open (12 cm) and the trigger through its whole travel.
- **Hand size:** 20 mm between guard and trigger for the finger, 95 mm of grip, 32 x 34 mm thick. Tight with gloves.
- **Strength:** by hand calculation, a 30 N (6.7 lbf) squeeze against the stop bends the peg at about 7 MPa, and 30 N (6.7 lbf) at the fingertips bends the upright plate at about 5 MPa. PETG takes several times that.
- **Tags:** in simulated pictures from the OV9281 camera (75 degrees, 1280 x 800, some blur and noise), from random directions behind and around the hand:

| Camera distance | Found | Fingertip error, median | 95% below |
| --- | --- | --- | --- |
| 50 cm | 58 of 60 | 0.5 mm | 1.7 mm |
| 80 cm | 57 of 60 | 1.1 mm | 2.6 mm |
| 120 cm | 55 of 60 | 3.0 mm | 17 mm |

This assumes perfect lens calibration, tags glued on exactly, no motion blur, and nothing in the way, so expect worse. Keep the camera within about 80 cm. Inside a bag the tags are hidden.

**Software:** [the program that drives the gripper from the trigger](../../handheld/README.md), and records it. It doesn't record the cameras yet.

## Files

```bash
pip install -r robot/cad/requirements.txt
python -m robot.cad.handheld.build                      # print files and handheld.step
python -m robot.cad.handheld.build --hand Astra.STEP    # also the fit check, 1 min; add --pictures for the pictures instead
python -m robot.cad.handheld.tags                       # tag sheet, and tags.json with the corners for solvePnP
python -m robot.cad.handheld.tags --test                # the table above
```

`Astra.STEP` is in [AhaRobot's hardware repository](https://github.com/hilookas/astra_hardwares) (GPL-3.0, non-commercial). The handle copies only its hole positions.
