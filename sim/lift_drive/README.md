# Which motor and driver for the arm lifts?

For `tall_onepost`. 2027-01-01. Calculated from shop pages and one recorded simulated chore. **Nothing is measured.**

**Suggestion: keep the slides' own steppers, and replace the DM542T driver with a TMC5160 board that the lift's ESP32 controls.** It costs about $7 more a lift, takes the battery's voltage,
and lets the ESP32 set the motor's force at any moment. Brushless motors work, but on this lift their speed is of no use, and they don't replace the force sensors at the arm's mount.

## What the lift needs

| | |
| --- | --- |
| Hold | 3.2 kg (6.9 lb) left arm with its post, plus 1.5 kg (3.3 lb) in the hand: 46 N (10 lbf), or 0.54 N·m at the pulley (75 mm a turn) |
| Go up | About 56 N (13 lbf) with 10 N (2.2 lbf) of friction (guessed) |
| Speed | AhaRobot's firmware allows 0.3 m/s. Near a pet (worked out for a cat), [0.24 to 0.35 m/s down](../../docs/safety.md#feeling-a-touch-in-the-lift-instead-of-switches) is the limit whatever the motor |
| Supply | 24 V LiFePO4: about 26.5 V at rest, 28.8 V while charging |

In a recorded glass unloading (142 s, one run) each lift moved 7 to 9% of the time, and either one went faster than 0.2 m/s for only 2% of it. **So a faster lift would save almost no time.** Most of what the motor does is hold still.

## Comparison

Prices are for both lifts, without shipping or tax, seen on 2027-01-01 or in saved copies of the pages.

| | Price | Heat in each motor, holding the loaded arm | Fastest up, loaded | Takes the battery directly? | Main problem |
| --- | --- | --- | --- | --- | --- |
| **Stepper, [DM542T](https://www.omc-stepperonline.com/digital-stepper-driver-1-0-4-2a-20-50vdc-for-nema-17-23-24-stepper-motor-dm542t)** (fallback in the buying guide) | $48 | 16 W at 4.2 A, 3 W if set to 80 N (18 lbf) | 0.5 m/s | Yes | One force setting for everything, set by switches |
| **Stepper, [TMC5160T Plus](https://www.amazon.com/dp/B0CHFK7VBL)** | **$52, plus about $10 for carriers (est.)** | **1 to 2 W** | 0.5 m/s | [Yes, up to 60 V](https://biqu.equipment/products/bigtreetech-tmc5160-v1-0-driver-spi-mode-silent-high-precision-stepstick-stepper-motor-driver-with-heatsink-for-skr-v1-3-gen-v1-4-reprap) | A bare 3D printer board: needs a carrier, wiring and new lift firmware |
| Stepper, [MKS SERVO57D](https://www.amazon.com/dp/B0DFMKTM8D), which follows the load by itself | $58 | 1 W | 0.5 m/s | **No**, see below | May overheat its protection diode when lowering |
| [Closed-loop stepper kit](https://www.omc-stepperonline.com/ts-series-3-0-nm-424-92oz-in-1-axis-closed-loop-stepper-cnc-kit-nema-23-motor-driver-w-2m-cable-1-cl57t-s30a), 3 N·m motor included | $129 | Not stated | 0.5 m/s | Yes, 24 to 48 V | No force reading mentioned. Pays for a second motor |
| Brushless, [Damiao DM-H6215](https://aifitlab.com/products/damiao-dm-h6215-servo-motor), driver built in | $150, plus brakes | About 7 W | About 0.2 m/s | Yes, up to [32 V](https://wiki.aifitlab.com/damiao-docs/dm-h6215-v10-motor-instruction-manual) | Slower than now when loaded. Its windings can't be reached, so the relay against falling doesn't fit |
| Brushless, [RobStride 05](https://aifitlab.com/products/robstride-05-motor), 7.75:1 gears, driver built in | $220, plus brakes | Not stated | 0.3 m/s at most | Yes, 15 to 60 V | Gear friction hides touches, and the geared rotor hits like several extra kilograms |
| Brushless, two [6374 skateboard motors](https://www.amazon.com/dp/B07PNMYHFT) straight on the pulleys, a second [56 V ODrive copy](https://www.newegg.com/p/2TP-005J-00J22) like the base's, two encoders | $186, plus mounts | 7.5 W at 11 A | 5 m/s | Yes | Magnets pull it from step to step (cogging), and I found no figure for this. Mounts to design |

- **Smaller drone motors** need gearing of about 3:1 to 5:1 to hold the arm. Gearing multiplies the rotor's felt weight by its square: a 6374 behind a 3:1 belt would feel like 22 kg (49 lb) more on a pet (rotor guessed). Straight on the pulley is the gentle way, and needs a big motor.
- **SimpleFOC** on ST's small [B-G431B-ESC1](https://www.st.com/en/evaluation-tools/b-g431b-esc1.html) is out: it's made for up to 6 lithium cells, 25.2 V. SimpleFOC can also [drive a stepper](https://community.simplefoc.com/t/driving-two-phase-bilpolar-steppers-with-three-phase-bldc-driver-hybrid-stepper-motor/5043?page=3) from a brushless board with current sensing, but its author called that only quickly tested.
- **When power is lost,** a stepper with [relay and resistors](../safety/README.md) sinks at up to 0.17 m/s, loaded. A 6374 with its windings shorted would do the same without resistors. The two with built-in drivers need a brake, $33 or more a lift.
- **Noise:** brushless motors and the TMC5160's quiet mode should both be quieter than the DM542T. I found no measurements to compare.
- **Power density** matters little here: the motor sits at the slide's end and doesn't travel with the arm.

## Why not the SERVO57D, which looks ideal on paper

It screws onto the motor and its [manual](https://github.com/makerbase-motor/MKS-SERVO57D) (V1.0.9) has a current reading, a force limit that can be changed while running, and a stop when commands stop. But:

- It is rated for 12 to 24 V, and the battery is above that.
- On its published V1.1 schematic a diode stops current from flowing back to the battery, and a small SMF26A diode clamps the board's own supply from somewhere near 29 V.
  A loaded arm coming down at 0.24 m/s gives back 7 to 10 W, less what motor and board use up. What is left has nowhere to go but that diode, which isn't made for steady power.
- The manual describes a V1.3 board with stronger transistors. Its schematic isn't in the repository, so this may be fixed. Worth asking Makerbase before ruling it out for good.

## Does a motor that knows its force replace the force sensors?

**No.** A brushless motor can be told to carry all but 5 N (1.1 lbf) of the arm's weight, so it can never press hard for long. That needs no detection at all. But the arm's own moving weight still hits, and friction then holds it there.
Fastest safe lowering onto a trapped cat (20 N (4.5 lbf) over 0.1 s and 40 N (9 lbf) at any moment, backs off 12 ms after it slows):

| | Bare | With 12 mm of foam |
| --- | --- | --- |
| Small motor straight on the pulley | 0.12 to 0.14 m/s | 0.14 to 0.18 m/s |
| 6374 straight on the pulley | 0.10 to 0.12 m/s | 0.12 to 0.16 m/s |
| Small motor with 7.75:1 gears | 0.06 to 0.08 m/s | 0.08 to 0.10 m/s |
| **[Force sensors at the mount](../../docs/safety.md#feeling-a-touch-in-the-lift-instead-of-switches), any of these motors** | **0.16 m/s** | **about 0.35 m/s** |

The lower number is with friction 3 N (0.7 lbf) lower than assumed. Rotor weights are guessed.

A stepper can't do even that: when it is blocked on the way down it pushes with its full set force on top of the arm's weight. Its driver's own load reading ([StallGuard](https://www.analog.com/en/resources/app-notes/AN-002.html)) fades at low speed and shifts with temperature and supply, so it is only good for noticing a hard stop.

## What the TMC5160 adds to the force sensors

- **Force that follows the load.** The sensors say what the arm weighs, and the ESP32 sets the current to about 1.5 times that while still, and more while moving up.
  The two motors then use a few watts instead of the roughly [40 W assumed so far](../power/README.md), out of 113 W for the whole robot. Turning the DM542T's switches down gets most of that saving for nothing.
- **Full strength for stopping.** At a fixed 80 N (18 lbf), the loaded left arm can be braked at only about 6.5 m/s², not the 10 m/s² the safety plan asks for. Here the current can go up in the moment of the touch.
- **Nothing else changes:** same motor, slide, relay against falling, and ESP32.

An encoder on the motor's shaft ($15 each) is a useful extra: it notices lost steps. It isn't needed for touch.

**Test first:** one board on one lift. Check that it holds 4.7 kg (10 lb) at reduced current, doesn't lose steps when braked at 10 m/s², and stays cool. If it disappoints, the DM542T goes back in.

## Run it

```bash
python sim/lift_drive/compare.py                  # under 20 s
MUJOCO_GL=egl python sim/safety/feel_record.py u.npz sim/design_study/unload_onepost.py --robot tall_onepost --seeds 0
python sim/lift_drive/compare.py --chore u.npz
```
