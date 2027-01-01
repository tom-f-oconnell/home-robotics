# Buying guide, one step at a time

What to order to build up to the robot with the taller lift and stock arms (`tall_onepost`). Each step works by itself and adds
to the one before, so you can stop after any of them. Nothing has been ordered or built.

Updated 2026-12-31. This replaces the plan from 2026-12-29, which was written before the [battery sizing](sim/power/README.md).

| Step | New parts | Delivered (est.) | What it teaches | Move on when |
| --- | --- | --- | --- | --- |
| [1. Handheld gripper](#step-1-handheld-gripper) | $234 | $270 to $290 | Where and how to grab laundry and dishes | The fingers hold your clothes and dishes reliably |
| [2. One arm on a fixed rail](#step-2-one-arm-on-a-fixed-rail) | $756 | $1,010 to $1,110 | Unattended practice at real bed, counter and dishwasher heights | It runs for an hour without help |
| [3. Second arm and rail](#step-3-second-arm-and-rail) | $568 | $830 to $930 | Two-handed folding, bowls | Two-handed folds work on your own clothes |
| [4. Wheeled base, head and battery](#step-4-wheeled-base-head-and-battery) | $996 | $1,160 to $1,280 | Driving between places | |
| **All four** | **$2,554** | **$3,270 to $3,610** | | |

**Prices.** "Shop" was read from the linked page or a recently saved copy of it, so check it before paying. "List" is
[AhaRobot's parts list](https://aharobot.readthedocs.io/en/latest/get_parts.html) at 7.2 RMB per dollar; I couldn't open those Chinese shops to check today's price or stock.
"Est." is a guess, used where I couldn't read a price. Delivered prices add 40% duty to parts that probably ship from China and a guess for freight from there.
They leave out sales tax, shipping within the US, agents' charges, tools and an onboard computer.

The total is higher than in the [main parts list](README.md#candidate-modifications-and-their-parts-bom), which uses AhaRobot's Chinese prices and the small battery,
and leaves out what only the steps need.

## Ordering without a Taobao account

Almost everything links to a shop that sells to the US. These parts are the exception. I found them only in Chinese shops, and they're marked **Chinese shop only** in the tables:

| Part | Step | What else you could do |
| --- | --- | --- |
| Belt slide for each lift | 2, 3 | [FUYU FPB45 on Amazon](https://www.amazon.com/FUYU-Linear-Actuator-Motorized-Stepper/dp/B0BKSJ28NT) comes in travels from 100 to 2,200 mm. [VXB](https://vxb.com/products/fpb45-linear-stage-with-belt-drive-for-cnc-machine) lists it at $345 without saying the travel, so expect more than that for 1,550 mm. Its standard motor is a shorter one than AhaRobot's. Ask how much it can lift vertically, and compare its mounting holes with AhaRobot's CAD |
| Hub motors and their forks | 4 | No match found. ODrive's [BotWheels](https://shop.odriverobotics.com/products/botwheels) ($269 a pair) work at 24 V, but were sold out, are larger (171 mm instead of 139 mm) and need a new mount |
| Cut and drilled 30 mm profiles, flat brackets, T-nuts | 4 | Buy plain 30 x 30 and 30 x 60 mm profile with 8 mm slots, and cut and drill it yourself |
| Casters | 4 | Any 5 in swivel casters of the same height |

A buying agent can order these for you. With [Superbuy](https://www.superbuy.com/en/page/noviceguide/) you paste the Taobao, Tmall or JD link, pay, and it buys the part, then ships it to you.
It says it charges [no service fee](https://ex.superbuy.com/en/page/guide/feecomposition) for those shops, only freight and customs. I haven't used it.
The profile shop isn't one of those, so ask about that order. If you use an agent anyway, the [servos](https://item.taobao.com/item.htm?id=677268765345) are about $7 cheaper each there. **Ask about the slides before paying for anything**, because a box about 1.9 m long may be refused or cost a lot to send.

## What you already have

| Yours | Replaces |
| --- | --- |
| Arducam OV9281 (B0165) with a Raspberry Pi 4 | The fixed camera in step 1, which tracks the printed tags |
| OAK-D | The head camera, and the depth camera in steps 2 and 3 |
| 3 ESP32-DevKitC boards | The ESP32 for each lift |
| 24 V bench supply (SE-24-1500) | Both supplies in steps 2 and 3. **Check first that it has an earth wire.** If not, fit a [3-prong cord, 16 AWG](https://www.superbrightleds.com/pwrc3-16-2m) ($9) |
| Mushroom stop button | The emergency stop, if it has a normally closed contact. Otherwise get [one with normally open and normally closed contacts](https://www.zoro.com/rees-emergency-stop-push-button-22-mm-1no1nc-red-22102-102/i/G9999376/) |
| J-Link EDU | The ST-Link, for the [motor board's firmware](docs/odrive-firmware.md) |

Your **24 V ODrive isn't used**. It shuts off above 25.7 V, and the battery sits near 26.5 V. It can still test a wheel motor from the bench supply.

**Tools:** a 3D printer (carbon-filled filament needs a hardened nozzle), a soldering iron, and a crimper for ring terminals. For neat ends in screw terminals, a
[ferrule crimper with 1,250 ferrules](https://www.newegg.com/p/0SV-00U8-000S5) is $60.

## Step 1: handheld gripper

AhaRobot's real gripper and wrist camera on a printed handle that you move by hand. It fits either robot design.

**Wait for the handle and trigger design before ordering the screws**, because their lengths depend on it. The rest won't change.

| Part | Qty | Subtotal | Price | Used in the robot |
| --- | --- | --- | --- | --- |
| [Feetech STS3215 servo, **12 V, 30 kg·cm** (ST3215-C047)](https://www.seeedstudio.com/STS3215-30KG-Serial-Servo-p-6340.html), horns and screws in the box (1 gripper, 1 trigger) | 2 | $44 | Shop | Yes |
| [MGN7 rail, 200 mm, with one MGN7C carriage](https://www.walmart.com/ip/19999150725) | 2 | $36 | Shop | Yes |
| [MGN7C carriages, pack of 2](https://www.amazon.com/TEN-HIGH-linear-Miniature-Linear-Slider/dp/B078M5B1XZ), so each rail has two | 1 pack | $15 | Est. | Yes |
| [Arducam B0200 USB camera, 1080p, 100° view](https://www.arducam.com/arducam-1080p-low-light-wdr-usb-camera-module-for-computer-2mp-1-2-8-cmos-imx291-100-degree-wide-angle-mini-uvc-spy-webcam-board-with-microphone-3-3ft-1m-cable-for-windows-linux-mac-os.html), for the wrist. **Wait**, one of yours may do | 1 | $56 | Shop | Yes |
| [Waveshare Servo Driver with ESP32](https://www.waveshare.com/servo-driver-with-esp32.htm) | 1 | $16 | Shop | Yes |
| [SUNLU PETG-CF filament, 1.75 mm, 1 kg](https://sunlu.com/products/petg-cfpetg-carbon-fiber-3d-printer-filament-1kg) | 1 | $20 | Shop | Partly |
| [12 V, 5 A plug-in adapter](https://www.adafruit.com/products/352), 5.5 x 2.1 mm plug | 1 | $25 | Shop | Bench use |
| [M2 socket head screws](https://us.store.bambulab.com/products/m2-socket-head-cap-machine-screws-shcs), packs of 20: 1 of M2x4 (carriages, 16 used) and 2 of M2x6 (rails, 28 used) | 3 packs | $3.09 | Shop, "from" price | Yes |
| [M2x6 countersunk Phillips screws](https://www.zoro.com/i/G409277130/), 100, servos to printed parts | 1 pack | $8.00 | Est. | Yes |
| [M3x6 socket head screws, 100](https://www.zoro.com/i/G2651026/), servo horns to printed parts | 1 pack | $5.55 | Shop | Yes |
| [USB-C to USB-A data cable, 1 m](https://www.adafruit.com/product/4474), servo driver to PC | 1 | $5.00 | Est. | Yes |
| **Total** | | **$234** | | |

- **Carriage screws:** the [holes appear to be only 2.5 mm deep](https://www.lily-bearing.com/products/mgn7c2r130z0cm/), so a screw that's too long won't clamp.
- **Carriages:** the US set has one per rail and the gripper needs two. Carriages from another brand may run a little loose or tight on the rail.
  AhaRobot's own [rail with both](https://detail.tmall.com/item.htm?id=692620394964) is $5 at a Chinese shop.
- **Servo:** AhaRobot's list doesn't name the version, but it powers them from 12 V. Don't buy the 7.4 V one.
- **Camera:** this isn't AhaRobot's camera, so its printed mount must be changed to fit (38 x 38 mm board, holes 28 or 34 mm apart). Send me photos of your USB board cameras first.
- **Tags:** nothing to buy. Print AprilTags on matte paper and glue them to something flat.
- **Lamp:** skip it unless pictures inside a laundry bag turn out too dark.

## Step 2: one arm on a fixed rail

In our model the hand, pointing down, reaches from 2 cm to 1.46 m above the floor and up to 60 cm out from the shoulder. That covers a bag, bed, counter
or open dishwasher beside it. The check covers the bare arm only, with no furniture in the way.

The gripper, wrist camera, servo driver and two of the arm's servos come from step 1.

| Part | Qty | Subtotal | Price | Used in the robot |
| --- | --- | --- | --- | --- |
| **Chinese shop only:** [GT45 belt slide, **1,550 mm travel**](https://item.taobao.com/item.htm?id=802774996256), with 57115 stepper and photoelectric switch, motor on the left | 1 | $106 | Est., needs a quote | Yes |
| [Feetech STS3215 servo, **12 V, 30 kg·cm** (ST3215-C047)](https://www.seeedstudio.com/STS3215-30KG-Serial-Servo-p-6340.html), horns and screws in the box (10, plus 1 spare) | 11 | $242 | Shop | Yes |
| [DM542T stepper driver](https://www.omc-stepperonline.com/digital-stepper-driver-1-0-4-2a-20-50vdc-for-nema-17-23-24-stepper-motor-dm542t), from its US stock | 1 | $24 | Shop | Yes |
| [ESP32 breakout boards, 38 pins, screw terminals, pack of 3](https://www.ebay.com/itm/166875802310) (open box). Check that it fits your DevKitC's width. Also covers step 3 | 1 pack | $18 | Shop | Yes |
| [2040 aluminium profile, 24 in, pack of 2](https://www.zoro.com/powertec-2pcs-24in-2040-t-slot-aluminum-extrusion-profile-linear-rail-20mm-x-40mm-2pk-74003/i/G822706774). Saw each into 300 mm (upper arm) and 200 mm (forearm). Also covers step 3. Ask Zoro whether the slots are 6 mm wide | 1 pack | $37 | Shop | Yes |
| [M5 T-nuts for 20-series profile, 6 mm slot, 100](https://www.ebay.com/itm/156742412502) (about 45 per arm). Also covers step 3 | 1 pack | $12 | Est. | Yes |
| [M5x12 socket head screws, 100](https://www.zoro.com/zoro-select-m5-080-socket-head-cap-screw-socket-zinc-plated-steel-12-mm-length-100-pk-sc22050120-14-100p1/i/G1883551/). Also covers step 3 | 1 pack | $9.79 | Shop | Yes |
| [AXK2035 thrust needle bearings with washers, 6](https://www.walmart.com/ip/5048838859) (4 used) | 1 pack | $11 | Shop | Yes |
| [SUNLU PETG-CF filament, 1.75 mm, 1 kg](https://sunlu.com/products/petg-cfpetg-carbon-fiber-3d-printer-filament-1kg) | 2 | $40 | Shop | Yes |
| [Sabrent HB-UMP3 USB 3.0 hub, 4 ports, with power adapter](https://www.walmart.com/ip/45074514) | 1 | $20 | Est. | Yes |
| [StarTech USB 3.0 extension cable, 6 ft](https://www.newegg.com/blue-startech-6-ft-usb-3-0/p/N82E16812200670) | 1 | $22 | Shop | Yes |
| [Plug with screw terminals, 5.5 x 2.1 mm](https://www.adafruit.com/products/369), from the 12 V wiring to the servo driver | 1 | $2.00 | Shop | Yes |
| [Jumper wires, male to male, 6 in, 20](https://www.sparkfun.com/jumper-wires-connected-6-m-m-20-pack.html), ESP32 to stepper driver | 1 pack | $2.95 | Shop | Yes |
| [24 V to 12 V converter, 30 A, **18 to 36 V input**](https://www.newegg.com/p/0Y3-0680-00144) | 1 | $37 | Shop | Yes |
| [4-way fuse block, 32 V](https://powerwerx.com/fbc4-led-compact-4-circuit-fuse-block) | 1 | $18 | Shop | Yes |
| [ATO blade fuses](https://powerwerx.com/5-amp-ato-blade-fuse), 32 V: two 7.5 A (lift), two 20 A (converter), so one spare each | 4 | $1.56 | Shop | Yes |
| [24 V, 40 A SPDT relay with socket and leads](https://www.ebay.com/itm/234848654312); the emergency stop switches it | 1 | $12 | Shop, with shipping | Yes |
| [14 AWG silicone wire, red and black, 50 ft](https://www.walmart.com/ip/3635118751). Also covers step 4 | 1 | $34 | Shop | Yes |
| [XT30 connectors, 10 male and female pairs](https://hobbyking.com/en_us/10-pair-xt30-plug-connectors-male-and-female.html) (3 pairs used) | 1 pack | $4.99 | Shop | Yes |
| [WAGO 221-415 lever connectors](https://www.walmart.com/ip/5338736329), 5 wires each, 24 to 12 AWG, to split 12 V and 24 V. About 10; the wiring diagram will settle the number | 10 | $12 | Est. | Yes |
| Crimp ring terminals for 14 AWG wire: 10 for #8 studs and 2 for #10 studs (fuse block). Any hardware store | 12 | $5.00 | Est. | Yes |
| [SWB-03 power-off brake, 24 V, 2 N·m, NEMA 23](https://www.omc-stepperonline.com/dc-electromagnetic-brake-24v-2-0nm-283oz-in-for-nema-23-24-stepper-motor-swb-03). **Ask the slide seller first** for a motor with a brake built in | 1 | $33 | Shop | Yes |
| Wall mount: 3/4 in plywood, about 2 x 5 ft, with 1/4 x 3 in lag screws into studs. **Don't buy yet**, not designed | 1 | $50 | Est. | No |
| **Total** | | **$756** | | |

- **Power:** the bench supply feeds the fuse block. One output runs the lift, the other runs the converter for the 12 V servos. All of it moves to the robot later.
  The converter was chosen because its page states an input range that covers the battery's 28.8 V while charging; AhaRobot's $14 one doesn't say.
- **Emergency stop:** it should switch off the servos through the relay but leave the lift holding, or the arm may drop.
- **Brake:** the lift may drop when power is cut, so don't leave it running alone without one. The separate brake only fits a motor with a shaft at the back.
- **Slide:** get a quote for the slide, a motor with a brake, and shipping together. The [FUYU one from Amazon](#ordering-without-a-taobao-account) would probably cost at least $200 more each, but avoids shipping it from China.

**Before ordering:**
- Choose the robot design. The other one (`pitch_onepost`) has different arms and a shorter lift, so most of this step wouldn't carry over.
- Check the number of servos per arm against AhaRobot's CAD. Its list has 24 for two arms.
- Ask me for a wiring diagram, the wall mount design, the software for the real motors, and practice code for one arm. None of them exists yet.

## Step 3: second arm and rail

A second copy of the arm. Design the step 2 mount to hold both rails, spaced as on the robot, or you'll pay for a second mount.

| Part | Qty | Subtotal | Price | Used in the robot |
| --- | --- | --- | --- | --- |
| **Chinese shop only:** [GT45 belt slide, **1,550 mm travel**](https://item.taobao.com/item.htm?id=802774996256), with 57115 stepper and photoelectric switch, motor on the right | 1 | $106 | Est., needs a quote | Yes |
| [Feetech STS3215 servo, **12 V, 30 kg·cm** (ST3215-C047)](https://www.seeedstudio.com/STS3215-30KG-Serial-Servo-p-6340.html), horns and screws in the box | 12 | $264 | Shop | Yes |
| [MGN7 rail, 200 mm, with one MGN7C carriage](https://www.walmart.com/ip/19999150725) | 2 | $36 | Shop | Yes |
| [MGN7C carriages, pack of 2](https://www.amazon.com/TEN-HIGH-linear-Miniature-Linear-Slider/dp/B078M5B1XZ), so each rail has two | 1 pack | $15 | Est. | Yes |
| [Arducam B0200 USB camera, 1080p, 100° view](https://www.arducam.com/arducam-1080p-low-light-wdr-usb-camera-module-for-computer-2mp-1-2-8-cmos-imx291-100-degree-wide-angle-mini-uvc-spy-webcam-board-with-microphone-3-3ft-1m-cable-for-windows-linux-mac-os.html), for the wrist. **Wait**, one of yours may do | 1 | $56 | Shop | Yes |
| [Waveshare Servo Driver with ESP32](https://www.waveshare.com/servo-driver-with-esp32.htm) | 1 | $16 | Shop | Yes |
| [DM542T stepper driver](https://www.omc-stepperonline.com/digital-stepper-driver-1-0-4-2a-20-50vdc-for-nema-17-23-24-stepper-motor-dm542t), from its US stock | 1 | $24 | Shop | Yes |
| [AXK2035 thrust needle bearings with washers, 2](https://www.newegg.com/p/325-003X-01AM2), with the 2 left from step 2 | 1 pack | $6.99 | Shop | Yes |
| [M2 socket head screws](https://us.store.bambulab.com/products/m2-socket-head-cap-machine-screws-shcs), packs of 20: 1 of M2x4 (carriages, 16 used) and 2 of M2x6 (rails, 28 used) | 3 packs | $3.09 | Shop, "from" price | Yes |
| [Plug with screw terminals, 5.5 x 2.1 mm](https://www.adafruit.com/products/369), from the 12 V wiring to the servo driver | 1 | $2.00 | Shop | Yes |
| [USB-C to USB-A data cable, 1 m](https://www.adafruit.com/product/4474) | 1 | $5.00 | Est. | Yes |
| [ATO blade fuses](https://powerwerx.com/5-amp-ato-blade-fuse), 32 V, 7.5 A (second lift) | 2 | $0.78 | Shop | Yes |
| [SWB-03 power-off brake, 24 V, 2 N·m, NEMA 23](https://www.omc-stepperonline.com/dc-electromagnetic-brake-24v-2-0nm-283oz-in-for-nema-23-24-stepper-motor-swb-03), or a motor with a brake built in, as in step 2 | 1 | $33 | Shop | Yes |
| **Total** | | **$568** | | |

Measure how much one arm and lift really draw before ordering. The converter gives 30 A for both arms' servos.

## Step 4: wheeled base, head and battery

Both arms and rails move onto the base.

### Frame, wheels and head

| Part | Qty | Subtotal | Price |
| --- | --- | --- | --- |
| **Chinese shop only:** [aluminium profiles, cut and drilled](https://www.jlcfa.com/serial/1874267829433.html), the 13 pieces listed below | 13 | $34 | List |
| **Chinese shop only:** [flat 3060 corner bracket, 4 holes](https://item.taobao.com/item.htm?id=712704506157) | 8 | $2.89 | List |
| **Chinese shop only:** [30-series M6 T-nuts, 50](https://item.taobao.com/item.htm?id=720521078724) (28 used) | 1 pack | $0.35 | List |
| **Chinese shop only:** [HB-139 hub motor](https://item.taobao.com/item.htm?id=701653320007) | 2 | $61 | List |
| **Chinese shop only:** [front fork bracket for the HB-139](https://item.taobao.com/item.htm?id=587475331040) | 2 | $6.77 | List |
| **Chinese shop only:** [5 in swivel casters, set of 4](https://detail.tmall.com/item.htm?id=770033791115) (2 used). Lowe's has [similar ones](https://www.lowes.com/pd/VEVOR-5-inch-Swivel-Plate-Caster-Wheels-4-Pack-5-in-Polyurethane-Swivel-Caster/5014869113), 155 mm tall, but I don't know if that height matches | 1 set | $6.38 | List |
| [M8x30 socket head screws, 50](https://www.zoro.com/zoro-select-m8-125-socket-head-cap-screw-plain-stainless-steel-30-mm-length-50-pk-m510400800030/i/G1723220/) (20 used) | 1 pack | $18 | Shop |
| [M6x12 socket head screws, 50](https://www.zoro.com/zoro-select-m6-100-socket-head-cap-screw-plain-stainless-steel-12-mm-length-50-pk-m510500600012/i/G5355716/) (40 used) | 1 pack | $12 | Est. |
| M8x16 socket head screws, head bracket. Any hardware store | 2 | $2.00 | Est. |
| [Feetech STS3215 servo, **12 V, 30 kg·cm** (ST3215-C047)](https://www.seeedstudio.com/STS3215-30KG-Serial-Servo-p-6340.html), horns and screws in the box, head pan and tilt | 2 | $44 | Shop |
| [Waveshare Servo Driver with ESP32](https://www.waveshare.com/servo-driver-with-esp32.htm), head | 1 | $16 | Shop |
| [Plug with screw terminals, 5.5 x 2.1 mm](https://www.adafruit.com/products/369), from the 12 V wiring to the servo driver | 1 | $2.00 | Shop |
| [USB-C to USB-A data cable, 1 m](https://www.adafruit.com/product/4474) | 1 | $5.00 | Est. |
| [Sabrent HB-UMP3 USB 3.0 hub, 4 ports, with power adapter](https://www.walmart.com/ip/45074514) | 1 | $20 | Est. |
| [StarTech USB 3.0 extension cable, 6 ft](https://www.newegg.com/blue-startech-6-ft-usb-3-0/p/N82E16812200670) | 1 | $22 | Shop |
| Braided cable sleeve, 16 mm (5/8 in), 25 ft, and a roll of double-sided mounting tape. Any hardware store | 1 each | $18 | Est. |
| [40 x 40 mm aluminium profile, 600 mm, pack of 4](https://www.ebay.com/p/3079358520): cut one to 450 mm for the left arm's post | 1 pack | $40 | Shop |
| Brackets for the post. **Don't buy yet**, not designed | 1 set | $10 | Est. |
| **Chinese shop only:** braces for the tall slides, [3030 profile](https://www.jlcfa.com/serial/1874267829433.html), 1,200 mm, with brackets. May not be needed | 2 | $24 | Est. |
| [Cast iron plates, 4 x 5 lb](https://www.walmart.com/ip/CAP-Barbell-20-lb-Standard-1-Weight-Plate-Set-5-lb-x-4/1971621709), low in the base. **Weigh the robot first** | 2 sets | $60 | Shop |
| **Total** | | **$404** | |

The 13 profiles, as AhaRobot's list names them (enter the code at the [profile shop](https://www.jlcfa.com/serial/1874267829433.html)):

| Model code | Use | Qty | Each |
| --- | --- | --- | --- |
| `LCF8-3030-500.0-Z8-XA15.0-XB235.0-XC265.0-XD485.0-YA120.0-YB205.0-YC295.0-YD380.0` | Base, across | 2 | 22.6 RMB |
| `LCF8-3030-380.0-TPW` | Base, front to back | 2 | 11.59 RMB |
| `LCF8-3060-380.0-TPW` | Base, front to back | 1 | 18.48 RMB |
| `LCF8-3030-230.0-TPW` | Computer frame, upright | 2 | 8.2 RMB |
| `LCF8-3030-290.0-Z8-XA15.0-XB275.0-YA130.0-YB160.0` | Computer frame, across | 1 | 13.33 RMB |
| `LCF8-3060-260.0-TPW` | Computer frame, front to back | 1 | 13.59 RMB |
| `LCF8-30120-330.0-TPW-Z8-YA15.0` | Upright supports for the slides | 2 | 48.43 RMB |
| `LCF8-3060-90.0-TPW` | Block joining the slides, middle | 1 | 11.42 RMB |
| `LCF8-3060-60.0-TPW` | Block joining the slides, top | 1 | 5.46 RMB |

Our tipping check assumed 30 kg low in the base, including the battery (9.6 kg) and computer. The two sets of plates add 18 kg.

### Wheel motors' board, battery and charging

| Part | Qty | Subtotal | Price |
| --- | --- | --- | --- |
| [Makerbase XDrive 3.6, **56 V, two motors**](https://www.newegg.com/p/2TP-005J-00J22), a copy of the ODrive 3.6 | 1 | $66 | Shop |
| [CANable USB to CAN adapter](https://www.walmart.com/ip/CANable-USB-to-CAN-Module-CAN-Debug-Adapter-CAN-Bus-Analyzer-Debugging-Assistant-Non-Isolated-Version/10381457312). Ask the seller if it works with Linux SocketCAN (candleLight firmware) | 1 | $12 | Shop |
| USB cable from the computer to the CANable, 1 m. The page doesn't say which plug it has, so wait until it arrives | 1 | $4.00 | Est. |
| [22 nF, 50 V ceramic capacitors, Vishay K223K15X7RF5TH5](https://www.digikey.com/en/products/detail/vishay-beyschlag-draloric-bc-components/K223K15X7RF5TH5/286719), one per hall wire (6 used) | 10 | $1.66 | Shop |
| [Jumper wires, male to male, 6 in, 20](https://www.sparkfun.com/jumper-wires-connected-6-m-m-20-pack.html), hall sensors to the board | 1 pack | $2.95 | Shop |
| [Power Queen 24 V, 50 Ah LiFePO4 battery](https://ipowerqueen.com/products/power-queen-24v-50ah-smart-lifepo4-battery), 1,280 Wh, M8 terminals | 1 | $268 | Shop |
| [Victron Blue Smart IP22, 24 V, 8 A, 1 output, **120 V**](https://nvnmarine.com/products/110881-victron-blue-smart-ip22-24vdc-8a-1) charger, model BPC240845102 | 1 | $146 | Shop |
| [MAXI fuse holder, 8 AWG](https://powerwerx.com/maxi-inline-fuse-holder-8-gauge-red) and [40 A MAXI fuse](https://powerwerx.com/40-amp-maxi-fuse), at the battery's plus terminal | 1 each | $14 | Shop |
| [Blue Sea 6006 battery switch](https://www.wholesalemarine.com/blue-sea-mini-battery-switch-onoff/), 48 V, 300 A, 3/8 in studs | 1 | $35 | Shop |
| [8 AWG battery cables, 1 ft, red and black](https://www.walmart.com/ip/Windy-Nation-8-Gauge-Red-Black-Pure-Copper-Inverter-Cables-1-ft-3-8-in-Lugs-Both-Ends/826515915). Choose the **5/16 and 3/8 in** lugs: 5/16 for the battery, 3/8 for the switch | 1 pair | $19 | Shop, price of the 3/8 in version |
| [ATO blade fuses](https://powerwerx.com/5-amp-ato-blade-fuse), 32 V: two 20 A, for the wheel motors | 2 | $0.78 | Shop |
| [24 V, 40 A SPDT relay with socket and leads](https://www.ebay.com/itm/234848654312), for the dock's strips | 1 | $12 | Shop, with shipping |
| [Spring contacts for the dock, Same Sky CPG-86-TH-B](https://www.digikey.ca/en/product-highlight/s/same-sky/cpg-series-high-current-pogo-pins), 10 A each. **Don't buy yet**, the dock isn't designed | 6 | $10 | Shop |
| **Total** | | **$593** | |

**Step 4 total: $996.**

- **Battery:** this is the one suggested by the [battery sizing](sim/power/README.md): about 9 hours with a small computer, or 3 with a gaming PC on board. It isn't decided.
  AhaRobot's own [24 V, 20 Ah battery with a 3 A charger](https://item.taobao.com/item.htm?id=616044134291) (a Chinese shop) is $53 instead of $414 for this battery and charger, and gives about 3.4 hours
  with a small computer if it really holds 480 Wh. Its chemistry and current limit aren't stated.
- **Charger:** the shop's page also describes a 230 V version, so confirm 120 V and a US plug.
- **Motor board:** it needs [newer firmware](docs/odrive-firmware.md). Don't buy the "S" or "Mini", which drive only one motor.
- **Fuses:** 14 AWG wire shouldn't be fused above 20 A. The two lifts, the converter and the wheel motors use all four outputs of the fuse block, so the computer needs its own fused output.
- **Not included:** an onboard computer and its power supply. Nobody has chosen one.
- **Dock:** wait until it's designed. Until then, plug the charger in by hand.

## More detail

- [Main parts list](README.md#candidate-modifications-and-their-parts-bom): what changes from the stock robot, for both designs
- [Battery, power and dock sizing](sim/power/README.md)
- [Other ways to start collecting grasps](docs/starter-grasping-setups.md), including the tabletop arm with a short lift and ready-made designs
