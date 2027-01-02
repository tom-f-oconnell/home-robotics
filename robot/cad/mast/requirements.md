# What the base, lift and head have to do

Written before the parts were drawn, from our own chores and safety plan, makers' data and plain engineering. **No drawing, model, picture or
cut list of AhaRobot's base was used for these sizes.** Everything is calculated or simulated; nothing has been built.

## Where it goes

| Need | Number | Comes from |
| --- | --- | --- |
| Width with cover | at most 60 cm (24 in) | A 28 in door leaves about 66 cm: [safety plan](../../../docs/safety.md#parts) |
| Turns in | a circle of at most 1.44 m, in a 1 m aisle | The same |
| Height with the lifts down | at most 1.95 m | Ordinary doors are 2.03 m (80 in); what the chores were planned with |
| Thresholds | 1/2 in, and bevelled 3/4 in; higher is better | [Base rolling](../../../sim/base_rolling/README.md): bigger front wheels do more than anything else |
| Air under the base | 50 mm | The same, with a tilted base |
| Wheel force | 175 N (39 lbf) in all | Crossing a 1/2 in saddle at 0.18 m/s: [safety plan](../../../docs/safety.md#worst-case-how-hard-and-for-how-long) |

## What it carries

| Need | Number | Comes from |
| --- | --- | --- |
| Lift travel | 1,550 mm for each arm, separately | High shelves and the floor: [main README](../../../README.md) |
| On each carriage | 2.3 kg (5.1 lb) right, 3.2 kg (7.1 lb) left with its 45 cm post, and 1.5 kg (3.3 lb) in the hand, 77 cm out | [Lift when power is lost](../../../sim/safety/README.md), [arm's post](../README.md#the-arms-post) |
| Turning force at a carriage | 17 N·m in use, 34 as a jolt, 80 once without breaking | [Arm sensors](../README.md#the-arms-touch-sensors) |
| Level push at a hand | 20 N (4.5 lbf) in use, 200 N (45 lbf) in a crash | The same |
| Stop on a touch | 10 m/s², so about 100 N (22 lbf) in the belt | [Lift motor](../../../sim/lift_drive/README.md) |
| Belt and motor | 75 mm a turn with a 3 N·m NEMA 23 stepper, so that the relay and resistors still slow a falling arm | [Lift when power is lost](../../../sim/safety/README.md) |
| Hand moves under the load | a few mm | Chores aim within about 5 to 10 mm |
| Sway | as quick and small as the money allows; no number was found | |
| Battery | 24 V 50 Ah: 260 x 168 x 210 mm, 9.6 kg (21 lb) | [Maker](https://ipowerqueen.com/products/power-queen-24v-50ah-smart-lifepo4-battery) |
| Tipping, arms out with 1.5 kg (3.3 lb) each at the top | not before 13 degrees | What the earlier base reached: [layout](../../../docs/base-layout.md) |

## Head

| Need | Number | Comes from |
| --- | --- | --- |
| Camera | Luxonis OAK-D, 115 g, two M4 holes 75 mm apart on the back; colour 69 x 55 degrees, grey 72 x 49 | [Maker](https://docs.luxonis.com/hardware/products/OAK-D), [data sheet](https://www.mouser.com/datasheet/2/1139/Luxonis_OAK_D_Datasheet_4_12_22-2937047.pdf) |
| Turns left and right, and nods | from straight down in front of the base to above a 1.83 m shelf | Floor chores and shelves |
| Steady | bolted, no play, so that one calibration lasts | [Vision](../../vision/README.md) |
| Sees past the arms | both hands in view in front at any lift height | Same |

## Safety plan that has to fit

From [the plan](../../../docs/safety.md): cover with 13 switches on sprung skirts, emergency stop, two lift relays with resistors, base relay, ESP32 for the switches and one per
lift, load cell amplifiers, current sensor, tower light with buzzer, a rear camera, main fuse and fuse block.

## Making and buying

- A saw, a drill press, a tap and files, or a laser shop for the flat plates. No welding, no milling.
- Parts from shops that sell to the US. So far the belt slides, wheel motors and forks were the two things without a confirmed US shop: [buying guide](../../../BUYING_GUIDE.md#parts-without-a-confirmed-us-match).
- Cheaper where it's as good, but never the safety parts.
