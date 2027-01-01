# Parts on hand and ordered

Parts for the robot that are already here or on order, as of 2027-01-01, and which lines of the buying guide they cover. Prices are what was paid, before tax.

## Ordered

| Part | Qty | Paid | Covers |
| --- | --- | --- | --- |
| HitLights 12 V, 5 A plug-in adapter | 1 | $18.02 | Step 1 |
| SUNLU PETG-CF filament, 1 kg (2.2 lb), black | 1 | $17.05 | Step 1 |
| MGN7C carriages, packs of 2 | 2 packs | $20.90 | Steps 1 and 3, the second carriage on each rail |
| MGN7 rails, 200 mm, listed with one MGN7C carriage each (Walmart) | 4 | $71.96 | Steps 1 and 3, all the rails |
| E3D ObXidian V6 nozzle, 0.6 mm | 1 | $54.99 | Tool, not in the guide's totals |
| **Total** | | **$182.92** | |

The rails and extra carriages should make four rails with two carriages each. Check on arrival that each rail did come with its carriage.

## Already here, and what it replaces

| Part | Replaces in the guide | Check first |
| --- | --- | --- |
| Arducam B0165 (OV9281, 1 MP, black and white, global shutter, 75°, ribbon cable) with a Raspberry Pi 4 | Step 1: fixed camera that tracks the tags, $49.99 | Sharp from about 30 cm |
| 3 ESP32-DevKitC boards (WROOM-32U, needs an external antenna for wireless) | Step 1: the ESP32 sets, $20.99; the safety plan's board if one is left | Separate [breakout boards](https://www.amazon.com/dp/B0DYD168RC) are $9.99; measure the boards' width first |
| Luxonis OAK-D (original; needs a 5 V, 3 A supply) | Step 2: depth camera, later the head camera, $329 | Needs its extended disparity mode for things closer than about 80 cm. One lens cover looked smudged |
| Bench supply SE-24-1500, 24 V, 62.5 A, marked 43.75 A max | Step 2: 24 V supply, $62 | No earth wire was visible. If there's none, the $9 cord is still needed |
| Mushroom stop button | Step 2: emergency stop, $8.99 | Needs a normally closed contact |
| SEGGER J-Link EDU v11 with an Olimex 20-pin to 10-pin adapter | Step 4: ST-Link, $14.95 | Needs jumper wires to the motor board |
| A couple of USB board cameras and loose screw-in lenses | Maybe the wrist cameras, $56 each | Model and lens not known. The printed mount is for the Arducam B0200 |
| Any push button that fits | Step 1, $7.99, if it is momentary and normally open | Fits a 12 mm hole |

If all but the last two work out, that's about $486 less from the guide, minus $9.99 for breakout boards and possibly $9 for the cord, on top of what's ordered.

## Already here, but not in the plan

| Part | Why not, or what for |
| --- | --- |
| ODrive v3.6, 24 V version, with a 100 W, 2 ohm brake resistor | Shuts off above 25.7 V, and the battery sits near 26.5 V. Can test a wheel motor from the bench supply |
| 6374 motor, probably Mingchuan, 170 KV, 63 mm across, 10 mm shaft, 7 pole pairs, with hall sensors | Could drive one lift, but a lift gains little from it ([comparison](../sim/lift_drive/README.md)) |
| AS5048A magnetic encoder, and one that looks like an AS5600 | Spare |
| Jetson Nano 2GB | Too small for the vision models |
| Raspberry Pi 4B, at least 3 in all (one 4 GB, the others not checked) | The 4 GB one is the cheaper [robot computer](../BUYING_GUIDE.md#the-robots-computer), which leaves about $35 to buy. The others: cameras and motor commands |
| Raspberry Pi ribbon cameras, and an Arducam B0120 multi-camera adapter | Early grasp recordings; the adapter reads one camera at a time |
| DSSERVO 20 kg·cm servos (2 or more), mightyZAP L12-40PT-3 actuator, MG90S servos | Test gripper only; they can't replace the Feetech servos |
| Wantai 57BYGH420-2 stepper (NEMA 23) | Probably too weak for a lift |
| Adafruit 324 steppers (2 or 3), JGY-370 12 V worm motor | Side projects |
| A4988, DRV8825, SparkFun L6470 and Pololu VNH5019 drivers | Side projects |
| 16-tooth pulleys for 10 mm belt, three belts, a clamp coupler | Sizes not known; the 5 m belt is only 6 mm wide |
| Prusa MK3S | Prints the parts, with the nozzle above for carbon-filled filament |
| PCs with an RTX 2070 and an RTX 3060 | Simulation and vision models. Either can be the Raspberry Pi's helper |

## Why the cable machine may have cut out at 10 to 15 lbf

From the [epuller](https://github.com/tom-f-oconnell/epuller) notes, the FreeCAD file of November 2025 and [ODrive's 0.5.6 source](https://github.com/odriverobotics/ODrive/tree/fw-v0.5.6). The firmware version and settings used are not known, so these are suspects, not findings.

The cable drum is 1 in across, so 44 to 67 N (10 to 15 lbf) is 0.56 to 0.85 N·m, or 12 to 17 A with a 170 KV motor. The motor itself can do that easily.

| Suspect, at default settings | What it does | Fits? |
| --- | --- | --- |
| Motor current limit 10 A | Gives way above about 38 N (8.6 lbf), less with cable wound on the drum. Doesn't switch off | Right force |
| Speed limit 2 turns a second | Switches off above 2.4 turns a second, so when the cable is pulled out faster than 0.19 m/s (7.5 in/s) | Right moment: only when pulling back |
| Brake resistor off, and no current allowed back into the supply | Switches off once pulling back makes more power than the windings burn, about 2 turns a second at 10 A | Right moment too |
| Encoder misaligned | Less force for the same current, and a "spinout" error when pulled back | Possible |

`dump_errors(odrv0)` right after it stops tells them apart: overspeed, DC bus over-regen current, or spinout. To fix the first three: raise the current limit, raise or switch off the speed limit, and switch on the brake resistor with its real value of 2 ohms.
