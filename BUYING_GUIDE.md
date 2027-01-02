# Buying guide, one step at a time

> **Experimental, at your own risk.** Nobody has built this, tested it under load or checked it for safety, and a robot can badly hurt people and animals. No warranty: [license](README.md#license).

What to order to build up to the robot with the taller lift and stock arms (`tall_onepost`). Each step works by itself and adds
to the one before, so you can stop after any of them. Nothing has been built. The totals assume you start with nothing but the [tools](#tools) and a PC.

Updated 2027-01-01. This replaces the plan from 2026-12-29, which was written before the [battery sizing](sim/power/README.md).

| Step | New parts | Delivered (est.) | What it teaches | Move on when |
| --- | --- | --- | --- | --- |
| [1. Handheld gripper](#step-1-handheld-gripper) | $340 | $385 to $405 | Where and how to grab laundry and dishes | The fingers hold your clothes and dishes reliably |
| [2. One arm on a fixed rail](#step-2-one-arm-on-a-fixed-rail) | $1,119 | $1,370 to $1,470 | Unattended practice at real bed, counter and dishwasher heights | It runs for an hour without help |
| [3. Second arm and rail](#step-3-second-arm-and-rail) | $563 | $825 to $925 | Two-handed folding, bowls | Two-handed folds work on your own clothes |
| [4. Wheeled base, head and battery](#step-4-wheeled-base-head-and-battery) | $1,467 | $1,570 to $1,670 | Driving between places | |
| **All four** | **$3,489** | **$4,150 to $4,470** | | |

**Prices.** "Shop" was read from the linked page or a recently saved copy of it, so check it before paying. "List" is
[AhaRobot's parts list](https://aharobot.readthedocs.io/en/latest/get_parts.html) at 7.2 RMB per dollar; I couldn't open those Chinese shops to check today's price or stock.
"Amazon" was looked up there on 2027-01-01. "Est." is a guess. Delivered prices add 40% duty to parts that probably ship from China and a guess for freight from there.
They leave out sales tax, shipping within the US, agents' charges, tools and [the robot's computer](#the-robots-computer), which adds about $150 or $450.
The part most likely to need regular replacing is [the battery](#battery-life): allow about $40 to $60 a year, or up to about $135 with heavy use and a gaming PC on board.

The total is higher than in the [main parts list](README.md#candidate-modifications-and-their-parts-bom), which uses AhaRobot's Chinese prices and the small battery,
and leaves out what only the steps need.

**Where to buy:** Amazon, whenever it's cheaper or about the same once the other shop's shipping is counted. Its prices mostly include shipping, on orders over $35. Other shops' shipping mostly couldn't be seen,
so a part there may cost more than the table says. These stay elsewhere:

| Part | Here | Amazon | Why |
| --- | --- | --- | --- |
| Servos, steps 2 to 4 | $22 each | $23 each | Too close to call without Seeed's shipping, and they're the biggest cost. Compare at checkout |
| Wrist camera | $56 | [$73](https://www.amazon.com/dp/B07ZRJDTBQ) | Dearer |
| Waveshare servo driver | $16 | [$25](https://www.amazon.com/dp/B09SZ41RJW) | Dearer, unless Waveshare charges over $9 for shipping |
| DM542T stepper driver (the fallback) | $24 | [$33](https://www.amazon.com/dp/B06Y5VPSFN) | Dearer |
| Lift brake | $33 | $33 | Amazon's has no brand and one 1-star review |
| Belt slides | $106 before freight and duty | [$392](https://www.amazon.com/dp/B07SSLVJQB) to [$732](https://www.amazon.com/dp/B0G48P8CZD) | Dearer, and the $392 one is 50 mm short and has no motor |
| Hub motors | $30 each before freight and duty | [$92 each](https://www.amazon.com/dp/B07GF4VF3Q) | Dearer, and another size |
| Motor board, 56 V | $66 | [$58](https://www.amazon.com/dp/B0FXXQ12PC) | Unknown seller and brand, and the firmware has to fit |
| Battery | $268 | [$260](https://www.amazon.com/dp/B0DC6TKLPJ), or [$189](#cheaper-battery) | The $260 one is another brand; the $189 one is the [cheaper option](#cheaper-battery) |
| Charger | $146 | Unavailable | The [IP65 model](https://www.amazon.com/dp/B07FGFRMCX) is $143 |
| M8x30 screws, 50 | $18 | [$168](https://www.amazon.com/dp/B00BNCAJQE) | Dearer. Amazon's small mixed packs hold too few of this length |
| WAGO connectors, 10 | $12 (est.) | [$22 for 25](https://www.amazon.com/dp/B0107SYYGU) | No price shown for 10 |
| Weights, 4 x 5 lb | $30 | [$32](https://www.amazon.com/dp/B00IHM82VW) | The same |

**Not looked up on Amazon:** the capacitors, the dock contacts, the USB cable for the CAN adapter and the brackets. Ring terminals, M8x16 screws and cable sleeve are quicker from a hardware store. The [Amazon price check](docs/amazon-prices.md) has the details.

## Parts without a confirmed US match

Almost everything links to Amazon or another shop that sells to the US. Two kinds of part don't have a match I could confirm, and are marked **Chinese shop only** in the tables.
Amazon sells similar ones, but they cost more ([price check](docs/amazon-prices.md#dearer-on-amazon-buy-elsewhere)), and sizes and loads need checking there:

| Part | On Amazon | Check before buying |
| --- | --- | --- |
| Belt slide for each lift (steps 2, 3) | [FUYU FPB45](https://www.amazon.com/FUYU-Linear-Actuator-Motorized-Stepper/dp/B0BKSJ28NT), choosing 1,600 mm if offered, or [FUYU FBL60, 1,700 mm](https://www.amazon.com/FUYU-Driven-Linear-Actuator-High-Speed/dp/B0G48T3TSH). [Another seller](https://www.amazon.com/clp/B0DJV5VXG8) has 1,500 mm, 50 mm short of the plan | How much it can lift **vertically**, whether the length is travel or total length, and whether the arm's mount fits its carriage. VXB lists the FPB45 at [$345](https://vxb.com/products/fpb45-linear-stage-with-belt-drive-for-cnc-machine) without saying the travel, against $106 in this guide |
| Hub motors and their forks (step 4) | [5 in, 24 V, gearless, with hall sensors](https://www.amazon.com/L-faster-Scooter-Brushless-Gearless-Sensor/dp/B07GF89WHW), a [5.5 in one](https://www.amazon.com/Inch-Brushless-Motor-Electric-Scooter/dp/B0B81RKWZP), or a [6.5 in one](https://www.amazon.com/24V36V48V-Scooter-Sensor-Diameter-Brushless/dp/B08R9T98QG), which climbs taller thresholds in simulation. [Brackets for 10 or 12 mm shafts](https://www.amazon.com/mounting-Bracket-Motors-shafts-2-piece/dp/B0HGRKLZJX) | The shaft size, so that the bracket fits. AhaRobot's wheel is 139 mm, so another size changes the base's height and its software settings |

If you'd rather have AhaRobot's exact parts, a buying agent should be able to order them. With [Superbuy](https://www.superbuy.com/en/page/noviceguide/) you paste the Taobao, Tmall or JD link, pay, and it buys
the part, then ships it to you. It says it charges [no service fee](https://ex.superbuy.com/en/page/guide/feecomposition) for those shops, only freight and customs. I haven't used it.
**Ask about the slides before paying for anything**, because a box about 1.9 m long may be refused or cost a lot to send.

## Tools

If you already have some of the electronics, check three things before using them instead of the parts below:

- **A 24 V bench supply** can replace step 2's, if it gives about 25 A and has an earth wire.
- **An ODrive** has to be the 56 V version. The 24 V one shuts off above 25.7 V, and the battery sits near 26.5 V.
- **A J-Link** can replace the ST-Link in step 4.

You need a 3D printer (carbon-filled filament needs a hardened nozzle, such as the [E3D ObXidian V6, 0.6 mm](https://www.amazon.com/E3D-ObXidian-Nozzles-1-75mm-V6-NOZZLE-OBX-0600-SPK/dp/B0C74WS5YF) for printers with a V6 hot end, about $55 and not in the totals; plain PETG does for step 1), a soldering iron, and a crimper for ring terminals. For neat ends in screw terminals, a
[ferrule crimper with 1,250 ferrules](https://www.newegg.com/p/0SV-00U8-000S5) is $60.

## Step 1: handheld gripper

AhaRobot's real gripper and wrist camera on a printed handle that you move by hand. It fits either robot design.

<img src="docs/img/handheld_gripper.png" width="750" alt="After step 1: the gripper on a printed handle">

The [handle and trigger](robot/cad/handheld/README.md) are fully 3D printed and now designed, with print files, assembly steps and the count behind each screw below.
Nobody has printed or built one yet, so print the handle before ordering the rest if you want to try how it feels.

| Part | Qty | Subtotal | Price | Used in the robot |
| --- | --- | --- | --- | --- |
| [Feetech STS3215 servo, **12 V, 30 kg·cm** (ST3215-C047), pack of 2](https://www.amazon.com/dp/B0FMXVR77Y) from Feetech's own store, free shipping and 30-day returns (1 gripper, 1 trigger). Fallback: [Seeed](https://www.seeedstudio.com/STS3215-30KG-Serial-Servo-p-6340.html), $44 plus shipping | 1 pack | $49 | Amazon | Yes |
| [MGN7 rails, 200 mm, each with one MGN7C carriage, pack of 2](https://www.amazon.com/dp/B085LMKM79). Fallback: [Walmart](https://www.walmart.com/ip/19999150725), $18 each | 1 pack | $34 | Amazon | Yes |
| [MGN7C carriages, pack of 2](https://www.amazon.com/dp/B078M5B1XZ), so each rail has two | 1 pack | $11 | Amazon | Yes |
| [Arducam B0200 USB camera, 1080p, 100° view](https://www.arducam.com/arducam-1080p-low-light-wdr-usb-camera-module-for-computer-2mp-1-2-8-cmos-imx291-100-degree-wide-angle-mini-uvc-spy-webcam-board-with-microphone-3-3ft-1m-cable-for-windows-linux-mac-os.html), for the wrist | 1 | $56 | Shop | Yes |
| [Waveshare Servo Driver with ESP32](https://www.waveshare.com/servo-driver-with-esp32.htm) | 1 | $16 | Shop | Yes |
| [SUNLU PETG-CF filament, 1.75 mm, 1 kg](https://www.amazon.com/dp/B0FS6H51LT), black | 1 | $18.99 | Amazon | Partly |
| [HitLights 12 V, 5 A plug-in adapter](https://www.amazon.com/dp/B0FKN57K2Y), 5.5 x 2.1 mm plug, center positive, UL | 1 | $18.02 | Amazon | Bench use |
| [M2 socket head screw kit, 4 to 16 mm](https://www.amazon.com/dp/B0GRVH63V5), for M2x6 (10 used) and M2x8 (20 used). Also covers step 3; the page doesn't say how many of each size. Fallback: [Bambu](https://us.store.bambulab.com/products/m2-socket-head-cap-machine-screws-shcs), $3.09 plus shipping | 1 kit | $8.99 | Amazon | Yes |
| [M2x6 countersunk Phillips screws, 100](https://www.amazon.com/dp/B0CG4SRSB6), servos to printed parts. One pack was left. Fallback: [Zoro](https://www.zoro.com/i/G409277130/), about $8 | 1 pack | $6.99 | Amazon | Yes |
| [M2 and M3 socket head screw and nut kit](https://www.amazon.com/Taiss-540PCS-Assortment-Washers-Printing/dp/B0D6R67GHD), for M3x8 (12 used), M3x10 (7), M3x16 (11), M3x20 (4) and M3 nuts (14) | 1 | $9.99 | Amazon | Yes |
| [M2 heat-set inserts, 3 mm long, 3.5 mm outside, 100](https://www.amazon.com/dp/B0DPQJD576) (10 used). Pressed in with a soldering iron | 1 pack | $7.19 | Amazon | Yes |
| [Push buttons, 12 mm, momentary, normally open, with wires, pack of 5](https://www.amazon.com/dp/B08L49F7DV) (1 used). Check [the size that fits](robot/cad/handheld/README.md#which-button) | 1 pack | $7.99 | Amazon | No |
| [ESP32 boards, 38 pins, each with a screw terminal breakout board, 3 sets](https://www.amazon.com/dp/B0DPS44HCQ). One reads the button; the other two run the lifts in steps 2 and 3 | 1 pack | $20.99 | Amazon | Partly |
| [Arducam B0332 USB camera, OV9281, global shutter, black and white, 70° view](https://www.amazon.com/dp/B096M5DKY6), fixed above the work area to track the printed tags. Same price [from Arducam](https://www.arducam.com/product/arducam-120fps-global-shutter-usb-camera-board-1mp-720p-ov9281-uvc-webcam-module-with-low-distortion-m12-lens-without-microphones-for-computer-laptop-android-device-and-raspberry-pi/) | 1 | $49.99 | Amazon | No |
| [USB-C to USB-A cable, 3 ft, carries data](https://www.amazon.com/dp/B085SBKFJR), servo driver to PC | 1 | $4.88 | Amazon | Yes |
| [Silicone sheet, 40A, 1/8 in, adhesive back, 6 x 6 in](https://www.zoro.com/zoro-select-silicone-rubber-sheet-w-adhesive-40a-18t-x-6w-x-6l-bulk-rs-s40-227/i/G2416208/), for the pads in the [bowl test](robot/cad/handheld/bowl_test.md) | 1 | $20 | Shop, price from October | Yes |
| **Total** | | **$340** | | |

**Optional, about $16, not in the total:** [two load cells](https://www.amazon.com/dp/B0CRDG24R8) ($12), a few screws and an LED. They [measure the real grip force and friction](robot/cad/handheld/bowl_test.md#optional-addendum-load-cells-and-lined-up-recordings),
line the force up with the wrist camera, and later go into the arms' touch sensors. So buy one set less in step 4 then.

**Test bowls here.** They are the hardest dish for the 12 cm hand. [The bowl test](robot/cad/handheld/bowl_test.md) tries four grips, dry and wet, with printed pads that swap on and off. In simulation the
stock hand is enough, with larger pads and a [printed stand in the dishwasher](sim/bowl_placement/README_grips.md), so don't buy longer rails unless this test shows otherwise.

<img src="docs/img/handheld_pads.png" width="900" alt="Flat pads, palm pad and the far tips on the gripper">

- **Screws changed:** an earlier version listed M2x4 and M3x6. AhaRobot's CAD shows 6 mm of plastic under the finger screws, so M2x4 wouldn't reach.
- **Carriage screws:** the [holes appear to be only 2.5 mm deep](https://www.lily-bearing.com/products/mgn7c2r130z0cm/), so a screw that's too long won't clamp.
- **Carriages:** the gripper needs two on each rail. The rails above come with one each, so the extra pack makes up the rest. Carriages from another brand may run a little loose or tight on the rail.
- **Servo:** AhaRobot's list doesn't name the version, but it powers them from 12 V. Don't buy the 7.4 V one, or the Hiwonder HX-30HM, which looks the same.
- **Camera:** this isn't AhaRobot's camera, so its printed mount must be changed to fit (38 x 38 mm board, holes 28 or 34 mm apart). Another USB camera would need its own mount.
- **Trigger servo:** its gears come out so that it turns freely. Keep them for when it goes into the robot.
- **Tags:** nothing to buy. Print [the tag sheet](robot/cad/handheld/print/tags.pdf) at 100 percent on matte paper.
- **From home:** a small rubber band and two cable ties.
- **Lamp:** skip it unless pictures inside a laundry bag turn out too dark.

## Step 2: one arm on a fixed rail

<img src="docs/img/guide_step2.png" width="650" alt="After step 2: one arm on a slide on the wall">

The wall mount and where the electronics go are only a suggestion so far.

In our model the hand, pointing down, reaches from 2 cm to 1.46 m above the floor and up to 60 cm out from the shoulder. That covers a bag, bed, counter
or open dishwasher beside it. The check covers the bare arm only, with no furniture in the way.

The gripper, wrist camera, servo driver and two of the arm's servos come from step 1.

| Part | Qty | Subtotal | Price | Used in the robot |
| --- | --- | --- | --- | --- |
| **Chinese shop only:** [GT45 belt slide, **1,550 mm travel**](https://item.taobao.com/item.htm?id=802774996256), with 57115 stepper and photoelectric switch, motor on the left | 1 | $106 | Est., needs a quote | Yes |
| [Feetech STS3215 servo, **12 V, 30 kg·cm** (ST3215-C047)](https://www.seeedstudio.com/STS3215-30KG-Serial-Servo-p-6340.html), horns and screws in the box (10, plus 1 spare). Amazon: [6 for $137.99](https://www.amazon.com/dp/B0HSRMH2BR), $23 each with free shipping, so compare with Seeed's total at checkout | 11 | $242 | Shop | Yes |
| [BIGTREETECH TMC5160T Plus stepper driver](https://www.amazon.com/dp/B0CHFK7VBL), 8 to 60 V. A bare board that needs [wiring and new lift firmware](#lift-driver). Fallback: [DM542T](https://www.omc-stepperonline.com/digital-stepper-driver-1-0-4-2a-20-50vdc-for-nema-17-23-24-stepper-motor-dm542t), $24 | 1 | $26 | Amazon | Yes |
| Carrier for that driver: perfboard, sockets and screw terminals | 1 | $5 | Est. | Yes |
| ESP32 board with its breakout board, from step 1's pack | 1 | $0 | In step 1 | Yes |
| [Mean Well LRS-600-24 supply, 24 V, 25 A](https://bravoelectro.com/lrs-600-24.html), on the wall, for this step and the next. Amazon: [$70](https://www.amazon.com/dp/B0FNRY45DL) | 1 | $62 | Shop | Bench use |
| [3-prong power cord, 16 AWG, bare ends](https://www.superbrightleds.com/pwrc3-16-2m), for that supply | 1 | $9 | Shop | Bench use |
| [Emergency stop in a box, one normally open and one normally closed contact](https://www.amazon.com/dp/B00NTT91Y0) | 1 | $8.99 | Amazon | Yes |
| [Luxonis OAK-D depth camera](https://shop.luxonis.com/products/oak-d), looking at the work area. It becomes the robot's head camera in step 4. Check what's in the box: it needs a 5 V, 3 A supply | 1 | $329 | Shop | Yes |
| [2040 aluminium T-slot profile, 600 mm, pack of 2](https://www.amazon.com/dp/B09N3PL2P4). Saw each into 300 mm (upper arm) and 200 mm (forearm). Also covers step 3. Check that the slots are 6 mm wide. Fallback: [Zoro, 24 in](https://www.zoro.com/powertec-2pcs-24in-2040-t-slot-aluminum-extrusion-profile-linear-rail-20mm-x-40mm-2pk-74003/i/G822706774), $37 | 1 pack | $28 | Amazon | Yes |
| [M5 T-nuts for 20-series profile, 6 mm slot, 100](https://www.amazon.com/dp/B0BK75LJNF) (about 45 per arm). Also covers step 3 | 1 pack | $6.99 | Amazon | Yes |
| [M5x12 socket head screws, 100](https://www.amazon.com/dp/B07NTYF2FZ). Also covers step 3 | 1 pack | $9.49 | Amazon | Yes |
| [AXK2035 thrust needle bearings with washers, 4 sets](https://www.amazon.com/dp/B0F4X2QCFP) (4 used). Fallback: [Walmart, 6](https://www.walmart.com/ip/5048838859), $11 | 1 pack | $6.99 | Amazon | Yes |
| [SUNLU PETG-CF filament, 1.75 mm, 1 kg](https://www.amazon.com/dp/B0FS6H51LT) | 2 | $38 | Amazon | Yes |
| [Sabrent HB-UMP3 USB 3.0 hub, 4 ports, with power adapter](https://www.amazon.com/dp/B00TPMEOYM) | 1 | $18 | Amazon | Yes |
| [StarTech USB 3.0 extension cable, 6 ft](https://www.amazon.com/dp/B0037ECAQ8). Fallback: [Newegg](https://www.newegg.com/blue-startech-6-ft-usb-3-0/p/N82E16812200670), $22 | 1 | $14 | Amazon | Yes |
| [Plugs with screw terminals, 5.5 x 2.1 mm, pack of 10](https://www.amazon.com/dp/B07KQZZGT9), from the 12 V wiring to the servo driver. Also covers steps 3 and 4 | 1 pack | $5.99 | Amazon | Yes |
| [Jumper wires, male to male, 8 in, 40](https://www.amazon.com/dp/B0BRTJQZRD), ESP32 to stepper driver. Also covers step 4 | 1 pack | $4.59 | Amazon | Yes |
| [24 V to 12 V converter, 30 A, **18 to 60 V input**](https://www.amazon.com/dp/B08LDBJC1K). Fallback: [Newegg, 18 to 36 V](https://www.newegg.com/p/0Y3-0680-00144), $37 | 1 | $28 | Amazon | Yes |
| [6-way fuse block, 32 V, with negative bus](https://www.amazon.com/dp/B07GBV2MHN). Fallback: [Powerwerx, 4-way](https://powerwerx.com/fbc4-led-compact-4-circuit-fuse-block), $18 | 1 | $12 | Amazon | Yes |
| [Blade fuse kit, standard (ATO) size, 32 V, 60 pieces](https://www.amazon.com/dp/B0FRYF2D4V), 5 of each rating. Uses 7.5 A (lift) and 20 A (converter). Also covers steps 3 and 4. Fallback: [Powerwerx](https://powerwerx.com/5-amp-ato-blade-fuse), $0.39 each plus shipping | 1 kit | $6.59 | Amazon | Yes |
| [24 V, 40 A SPDT relays with sockets and 12 AWG leads, pack of 2](https://www.amazon.com/dp/B089NFSP21); the emergency stop switches one, and the other is for step 4's dock. Fallback: [eBay](https://www.ebay.com/itm/234848654312), $12 each | 1 pack | $8.99 | Amazon | Yes |
| [14 AWG silicone wire, red and black, 50 ft](https://www.amazon.com/dp/B0B748C3PB). Also covers step 4 | 1 | $34 | Amazon | Yes |
| [XT30 connectors, 10 male and female pairs](https://www.amazon.com/dp/B07CTRH86M) (3 pairs used). Fallback: [HobbyKing](https://hobbyking.com/en_us/10-pair-xt30-plug-connectors-male-and-female.html), $4.99 plus shipping | 1 pack | $8.99 | Amazon | Yes |
| [WAGO 221-415 lever connectors](https://www.walmart.com/ip/5338736329), 5 wires each, 24 to 12 AWG, to split 12 V and 24 V. About 10; the wiring diagram will settle the number | 10 | $12 | Est. | Yes |
| Crimp ring terminals for 14 AWG wire: 10 for #8 studs and 2 for #10 studs, sized for the Powerwerx fuse block. Measure the Amazon one's screws before buying these. Any hardware store | 12 | $5.00 | Est. | Yes |
| [SWB-03 power-off brake, 24 V, 2 N·m, NEMA 23](https://www.omc-stepperonline.com/dc-electromagnetic-brake-24v-2-0nm-283oz-in-for-nema-23-24-stepper-motor-swb-03). **Ask the slide seller first** for a motor with a brake built in | 1 | $33 | Shop | Yes |
| Wall mount: 3/4 in plywood, about 2 x 5 ft, with 1/4 x 3 in lag screws into studs. **Don't buy yet**, not designed | 1 | $50 | Est. | No |
| **Total** | | **$1,119** | | |

- **Mains wiring:** the supply has open screw terminals at wall voltage. Connect the earth wire, cover the terminals and clamp the cord before plugging it in.
- **Power:** the supply feeds the fuse block. One output runs the lift, the other runs the converter for the 12 V servos. All of it except the supply moves to the robot later.
  The converter was chosen because its page states an input range that covers the battery's 28.8 V while charging; AhaRobot's $14 one doesn't say.
- **Depth camera:** the biggest single item here. In simulation it finds things [about as well](robot/vision/README.md#with-the-oak-d) as two ordinary cameras 12 cm apart, which would be cheaper but need building and calibrating.
- **Emergency stop:** it should switch off the servos through the relay but leave the lift holding, or the arm may drop.
- <a id="lift-driver"></a>**Lift driver:** the ESP32 sets the TMC5160's current over SPI, so the motor's force can follow the load. [Chosen by calculation](sim/lift_drive/README.md), nothing measured. AhaRobot's lift firmware only sends
  steps, so it needs new code, which isn't written yet, and so does the wiring. Its page didn't show whether the price is for one board or two. Buy one and test it here before ordering step 3's. The DM542T has screw terminals and works with AhaRobot's firmware as it is,
  so take that one to get going sooner.
- **Brake:** the lift may drop when power is cut, so don't leave it running alone without one. The separate brake only fits a motor with a shaft at the back.
- **Slide:** get a quote for the slide, a motor with a brake, and shipping together. The [FUYU one on Amazon](#parts-without-a-confirmed-us-match) costs $732 for 1,600 mm, but avoids shipping it from China.

**Before ordering:**
- Choose the robot design. The other one (`pitch_onepost`) has different arms and a shorter lift, so most of this step wouldn't carry over.
- Check the number of servos per arm against AhaRobot's CAD. Its list has 24 for two arms.
- Still missing: a wiring diagram, the wall mount design, the software for the real motors, and practice code for one arm.

## Step 3: second arm and rail

<img src="docs/img/guide_step3.png" width="650" alt="After step 3: two arms on slides on the wall">

A second copy of the arm. Design the step 2 mount to hold both rails, spaced as on the robot, or you'll pay for a second mount.

| Part | Qty | Subtotal | Price | Used in the robot |
| --- | --- | --- | --- | --- |
| **Chinese shop only:** [GT45 belt slide, **1,550 mm travel**](https://item.taobao.com/item.htm?id=802774996256), with 57115 stepper and photoelectric switch, motor on the right | 1 | $106 | Est., needs a quote | Yes |
| [Feetech STS3215 servo, **12 V, 30 kg·cm** (ST3215-C047)](https://www.seeedstudio.com/STS3215-30KG-Serial-Servo-p-6340.html), horns and screws in the box. Amazon: [6 for $137.99](https://www.amazon.com/dp/B0HSRMH2BR), $23 each with free shipping, so compare with Seeed's total at checkout | 12 | $264 | Shop | Yes |
| [MGN7 rails, 200 mm, each with one MGN7C carriage, pack of 2](https://www.amazon.com/dp/B085LMKM79). Fallback: [Walmart](https://www.walmart.com/ip/19999150725), $18 each | 1 pack | $34 | Amazon | Yes |
| [MGN7C carriages, pack of 2](https://www.amazon.com/dp/B078M5B1XZ), so each rail has two | 1 pack | $11 | Amazon | Yes |
| [Arducam B0200 USB camera, 1080p, 100° view](https://www.arducam.com/arducam-1080p-low-light-wdr-usb-camera-module-for-computer-2mp-1-2-8-cmos-imx291-100-degree-wide-angle-mini-uvc-spy-webcam-board-with-microphone-3-3ft-1m-cable-for-windows-linux-mac-os.html), for the wrist | 1 | $56 | Shop | Yes |
| [Waveshare Servo Driver with ESP32](https://www.waveshare.com/servo-driver-with-esp32.htm) | 1 | $16 | Shop | Yes |
| [BIGTREETECH TMC5160T Plus stepper driver](https://www.amazon.com/dp/B0CHFK7VBL), 8 to 60 V. A bare board that needs [wiring and new lift firmware](#lift-driver). Fallback: [DM542T](https://www.omc-stepperonline.com/digital-stepper-driver-1-0-4-2a-20-50vdc-for-nema-17-23-24-stepper-motor-dm542t), $24 | 1 | $26 | Amazon | Yes |
| Carrier for that driver: perfboard, sockets and screw terminals | 1 | $5 | Est. | Yes |
| [AXK2035 thrust needle bearings with washers, 4 sets](https://www.amazon.com/dp/B0F4X2QCFP) (4 used). Fallback: [Newegg, 2](https://www.newegg.com/p/325-003X-01AM2), $6.99, if step 2's came from Walmart's pack of 6 | 1 pack | $6.99 | Amazon | Yes |
| M2 socket head screws: M2x6 (rails, 6 used) and M2x8 (fingers, 20 used), from step 1's kit | | $0 | In step 1 | Yes |
| Plug with screw terminals, 5.5 x 2.1 mm, from step 2's pack | 1 | $0 | In step 2 | Yes |
| [USB-C to USB-A cable, 3 ft, carries data](https://www.amazon.com/dp/B085SBKFJR) | 1 | $4.88 | Amazon | Yes |
| Blade fuses, 7.5 A (second lift), from step 2's kit | 2 | $0 | In step 2 | Yes |
| [SWB-03 power-off brake, 24 V, 2 N·m, NEMA 23](https://www.omc-stepperonline.com/dc-electromagnetic-brake-24v-2-0nm-283oz-in-for-nema-23-24-stepper-motor-swb-03), or a motor with a brake built in, as in step 2 | 1 | $33 | Shop | Yes |
| ESP32 board with its breakout board, from step 1's pack | 1 | $0 | In step 1 | Yes |
| **Total** | | **$563** | | |

Measure how much one arm and lift really draw before ordering. The converter gives 30 A for both arms' servos.

## Step 4: wheeled base, head and battery

Both arms and rails move onto the base.

**Before you buy steps 2 to 4's slides, frame or wheel motors:** [our own base and lifts](robot/cad/mast/README.md) replace them with parts from US shops for about the same money. It is designed, not built, and its arms and hands are still being drawn.

<img src="docs/img/guide_step4.png" width="600" alt="After step 4: the whole robot">

The [cover, touch switches and status light](docs/safety.md) aren't in this list, so they aren't drawn. The force sensors are, but the picture doesn't show them yet.

### Frame, wheels and head

| Part | Qty | Subtotal | Price |
| --- | --- | --- | --- |
| [3030 aluminium profile, 500 mm, pack of 4](https://www.amazon.com/dp/B0DP27149R), 8 mm slots. Cut as listed below | 2 packs | $78 | Amazon |
| [3060 aluminium profile, 500 mm, pack of 2](https://www.amazon.com/dp/B0FKB7XRXG) | 1 pack | $40 | Amazon |
| [30120 aluminium profile, 800 mm](https://www.amazon.com/dp/B0C6FFBRXZ) | 1 | $77 | Amazon |
| [Flat plates for joining 30-series profile, pack of 10](https://www.amazon.com/dp/B0FQB9CN4D) (8 used). Check that the holes are 30 mm apart | 1 pack | $14 | Amazon |
| [30-series M6 T-nuts, 8 mm slot, 50](https://www.amazon.com/dp/B09B3H4XM1) (44 used) | 1 pack | $6.99 | Amazon |
| **Chinese shop only:** [HB-139 hub motor](https://item.taobao.com/item.htm?id=701653320007), 139 mm. See [Amazon candidates](#parts-without-a-confirmed-us-match) | 2 | $61 | List |
| **Chinese shop only:** [front fork bracket for the HB-139](https://item.taobao.com/item.htm?id=587475331040) | 2 | $6.77 | List |
| [5 in swivel plate casters, set of 4](https://www.amazon.com/dp/B07D4PK7P9) (2 used). Their height sets how level the base sits, so shim or change the mounting to match | 1 set | $77 | Amazon |
| [M8x30 socket head screws, 50](https://www.zoro.com/zoro-select-m8-125-socket-head-cap-screw-plain-stainless-steel-30-mm-length-50-pk-m510400800030/i/G1723220/) (20 used) | 1 pack | $18 | Shop |
| [M6x12 socket head screws, 50](https://www.amazon.com/dp/B07X1RVVC1) (40 used) | 1 pack | $8.99 | Amazon |
| M8x16 socket head screws, head bracket. Any hardware store | 2 | $2.00 | Est. |
| [Feetech STS3215 servo, **12 V, 30 kg·cm** (ST3215-C047)](https://www.seeedstudio.com/STS3215-30KG-Serial-Servo-p-6340.html), horns and screws in the box, head pan and tilt | 2 | $44 | Shop |
| [Waveshare Servo Driver with ESP32](https://www.waveshare.com/servo-driver-with-esp32.htm), head | 1 | $16 | Shop |
| Head camera, from step 2 | 1 | $0 | In step 2 |
| Plug with screw terminals, 5.5 x 2.1 mm, from step 2's pack | 1 | $0 | In step 2 |
| [USB-C to USB-A cable, 3 ft, carries data](https://www.amazon.com/dp/B085SBKFJR) | 1 | $4.88 | Amazon |
| [Sabrent HB-UMP3 USB 3.0 hub, 4 ports, with power adapter](https://www.amazon.com/dp/B00TPMEOYM) | 1 | $18 | Amazon |
| [StarTech USB 3.0 extension cable, 6 ft](https://www.amazon.com/dp/B0037ECAQ8). Fallback: [Newegg](https://www.newegg.com/blue-startech-6-ft-usb-3-0/p/N82E16812200670), $22 | 1 | $14 | Amazon |
| Braided cable sleeve, 16 mm (5/8 in), 25 ft, and a roll of double-sided mounting tape. Any hardware store | 1 each | $18 | Est. |
| Braces for the tall slides, 3030 profile, 1,200 mm, with brackets. **Don't buy yet**, they may not be needed | 2 | $40 | Est. |
| [Cast iron plates, 4 x 5 lb](https://www.walmart.com/ip/CAP-Barbell-20-lb-Standard-1-Weight-Plate-Set-5-lb-x-4/1971621709), low in the base. **Weigh the robot first** | 1 set | $30 | Shop |
| [Mount for the battery and plates](docs/base-layout.md#the-mount): steel bar, plywood, strap, screws | 1 set | $55 | Est. |
| [Pivoting rear axle](README.md#optional-for-either-robot-bigger-casters-and-a-pivoting-rear-axle), uses two of the casters above | 1 | $140 | Mixed |
| **Total** | | **$770** | |

Cut the profiles like this, which needs a saw with an aluminium blade, a drill press and a tap:

| Bar | Pieces |
| --- | --- |
| 3030, 6 of the 8 bars | 500, 500, 380, 380, 230 + 230, and 290 mm |
| 3060, 2 bars | 380 + 90, and 260 + 60 mm |
| 30120, 1 bar | 330 + 330 mm |

The holes are in AhaRobot's model codes below. TPW appears to mean that both ends are tapped, for M8 judging by the screws on its list; check that against its CAD first.
The same pieces come cut, drilled and tapped from the [Chinese shop it uses](https://www.jlcfa.com/serial/1874267829433.html), for $34 before shipping, if you can order there.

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

One set of plates, opposite the battery, gets most of the benefit against tipping, and the pivoting axle helps too: [the base's layout](docs/base-layout.md).

### Markers on the hands

Nothing to buy. The robot calibrates its arms by looking at printed markers on its hands: [holders and tags to print](robot/cad/README.md#markers-on-the-hands), about 60 cm3 of filament for both hands,
and 8 M3x10 screws from step 1's kit. Designed, not built.

### Force sensors and the left arm's post

They let each lift stop when its arm comes down on something, such as a pet ([why](docs/safety.md#what-the-force-sensors-cost-and-what-they-change)). Designed, not built: [drawings and steps](robot/cad/README.md#the-arms-touch-sensors).

| Part | Qty | Subtotal | Price |
| --- | --- | --- | --- |
| [20 kg (44 lb) bar load cells, each with an HX711 amplifier, set of 2](https://www.amazon.com/dp/B0CRDG24R8). Few reviews, and the page doesn't give the holes, so measure them before drilling | 2 sets | $24 | Amazon |
| [ADS1220 amplifier board](https://www.amazon.com/dp/B0HFBYX6GX), one an arm, faster than the HX711. Fallback: the HX711s above, with a [slower arm](docs/safety.md#which-amplifier) | 2 | $17 | Amazon |
| [Aluminium angle, 3/4 x 3/4 x 1/8 in, 36 in](https://www.amazon.com/dp/B0FT2LLYQ7) | 1 | $19 | Amazon |
| [Square aluminium tubes, 1 in, 24 in, set of 2](https://www.amazon.com/dp/B0F98KYFWS), the left arm's post | 1 set | $29 | Amazon |
| M4 and M5 screws, nuts and washers. Any hardware store | 1 set | $8.00 | Est. |
| [Plain soft foam, 1/2 in, 4 sheets of 16 x 12 in](https://www.amazon.com/dp/B0G1HBTDFS), under both arms | 1 pack | $15 | Amazon |
| Filament for 2 small trays | | $1.00 | Est. |
| **Total** | | **$113** | |

### Wheel motors' board, battery and charging

| Part | Qty | Subtotal | Price |
| --- | --- | --- | --- |
| [Makerbase XDrive 3.6, **56 V, two motors**](https://www.newegg.com/p/2TP-005J-00J22), a copy of the ODrive 3.6 | 1 | $66 | Shop |
| [ST-Link V2 programmer](https://www.adafruit.com/products/2548), for the board's [firmware](docs/odrive-firmware.md). Not needed if you have a J-Link | 1 | $14.95 | Shop |
| [DSD TECH SH-C30A USB to CAN adapter](https://www.amazon.com/dp/B0BQ5G3KLR), sold as working with Linux SocketCAN, which the software needs. Fallback: [CANable](https://www.walmart.com/ip/CANable-USB-to-CAN-Module-CAN-Debug-Adapter-CAN-Bus-Analyzer-Debugging-Assistant-Non-Isolated-Version/10381457312), $12, if its seller confirms the same | 1 | $17 | Amazon |
| USB cable from the computer to the CANable, 1 m. The page doesn't say which plug it has, so wait until it arrives | 1 | $4.00 | Est. |
| [22 nF, 50 V ceramic capacitors, Vishay K223K15X7RF5TH5](https://www.digikey.com/en/products/detail/vishay-beyschlag-draloric-bc-components/K223K15X7RF5TH5/286719), one per hall wire (6 used) | 10 | $1.66 | Shop |
| Jumper wires, male to male, hall sensors to the board, from step 2's pack | | $0 | In step 2 |
| [Power Queen 24 V, 50 Ah LiFePO4 battery](https://ipowerqueen.com/products/power-queen-24v-50ah-smart-lifepo4-battery), 1,280 Wh, M8 terminals. [Cheaper option](#cheaper-battery): LGECOLFP, $189. [Wears out](#battery-life) in roughly 4 to 7 years | 1 | $268 | Shop |
| [Victron Blue Smart IP22, 24 V, 8 A, 1 output, **120 V**](https://nvnmarine.com/products/110881-victron-blue-smart-ip22-24vdc-8a-1) charger, model BPC240845102 | 1 | $146 | Shop |
| [MAXI fuse holder, 8 AWG, with 40 A fuse](https://www.amazon.com/dp/B07C46HD9L), at the battery's plus terminal. Check that the fuse is rated 32 V. Fallback: Powerwerx [holder](https://powerwerx.com/maxi-inline-fuse-holder-8-gauge-red) and [fuse](https://powerwerx.com/40-amp-maxi-fuse), $14 | 1 | $9.99 | Amazon |
| [Blue Sea 6006 battery switch](https://www.amazon.com/dp/B00445KFZ2), 300 A, 3/8 in studs. Fallback: [Wholesale Marine](https://www.wholesalemarine.com/blue-sea-mini-battery-switch-onoff/), $35 | 1 | $28 | Amazon |
| [8 AWG battery cables, 1 ft, red and black](https://www.amazon.com/dp/B07GNTG55Y). Choose the **5/16 and 3/8 in** lugs: 5/16 for the battery, 3/8 for the switch | 1 pair | $19 | Amazon |
| Blade fuses, 20 A, for the wheel motors, from step 2's kit | 2 | $0 | In step 2 |
| 24 V, 40 A SPDT relay with socket and leads, for the dock's strips: the second one from step 2's pack | 1 | $0 | In step 2 |
| [Spring contacts for the dock, Same Sky CPG-86-TH-B](https://www.digikey.ca/en/product-highlight/s/same-sky/cpg-series-high-current-pogo-pins), 10 A each. **Don't buy yet**, the dock isn't designed | 6 | $10 | Shop |
| **Total** | | **$585** | |

**Step 4 total: $1,467.**

- <a id="cheaper-battery"></a>**Cheaper battery:** [LGECOLFP 24 V, 50 Ah LiFePO4](https://www.amazon.com/dp/B0FPFZ7XNF) is $189 with shipping ($179 + $10, seen 2027-01-01), $79 less. It isn't in the totals.
  Its page gives the same 50 A continuous current and M8 terminals, and practically the same size, so it should fit the [mount](docs/base-layout.md). 4.5 stars from 168 reviews. Its limits:
  - **Warranty:** 12 months.
  - **Cold:** the page doesn't mention anything that stops it charging below freezing, which damages this kind of battery. That doesn't matter while the robot only charges
    indoors in a living space. Don't charge it in an unheated garage or outdoors.
  - **Not stated:** its highest charging current. 8 A is probably fine: the Power Queen recommends 10 A and allows 50 A, and [another 24 V, 50 Ah battery](https://electricscooterparts.com/LiFePO4-battery-24V-50Ah-A.html)
    allows 10 A. Ask the seller anyway. At 5 A instead, recharging after one chore would take about an hour instead of 35 to 45 minutes.
  - **Brand:** I don't know it, and its real capacity hasn't been checked. At least one reviewer got much less than expected, so run a full discharge test while it can still be returned:
    1. Charge it until the charger says it's full.
    2. Connect a [150 W electronic load with a capacity readout](https://www.amazon.com/dp/B0BZYLSP6V) ($34, not in the totals) across the battery, with a 10 A fuse at the plus terminal. Check the polarity first.
    3. Set constant current at 4 A (about 100 W) and the stop voltage at 22 V, then start it. It takes about 12 hours and counts the amp-hours. Use a hard surface, away from anything
       that burns, with its fan clear, and only run it while someone is home and awake. Pausing and carrying on later is fine if the count isn't reset.
    4. About 47 Ah or more is good. Under about 45 Ah, test again, then return it. Recharge it straight after.
- **Battery:** this is the one suggested by the [battery sizing](sim/power/README.md): about 9 hours with a small computer, or 3 with a gaming PC on board. It isn't decided.
  AhaRobot's own [24 V, 20 Ah battery with a 3 A charger](https://item.taobao.com/item.htm?id=616044134291) (a Chinese shop) is $53 instead of $414 for this battery and charger, and gives about 3.4 hours
  with a small computer if it really holds 480 Wh. Its chemistry and current limit aren't stated.
- <a id="battery-life"></a>**How long the battery lasts:** set aside about $40 to $60 a year, for a new one every 4 to 7 years with a small computer on board. These are rough estimates; nothing has been measured.
  "Worn out" here means down to 80% of its capacity. That still leaves about 7 hours with a small computer, so it could stay in use for longer. Costs leave out tax and shipping.

  | Time away from the dock, every day | Small computer | Gaming PC on board |
  | --- | --- | --- |
  | 2 h: load and unload one dishwasher | 6 to 7 years, about $40 a year | 4.5 to 6 years, $45 to $60 a year |
  | 6 h: a heavy day, such as the dishwasher, laundry and floors | 4 to 5.5 years, $50 to $60 a year | 2.5 to 4 years, $70 to $110 a year |
  | 12 h, or 8 h with the PC: about the most that fits around charging | 3 to 4 years, $60 to $90 a year | 2 to 3 years, $85 to $135 a year |

  - **Cycles:** one dishwasher load uses about a tenth of the battery (a quarter with the PC), so short top-ups add up to one full cycle only every few days. The 6 h row is 0.6 full cycles a day, or 1.5 with the PC.
    The shop claims 4,000 full cycles; the shorter times assume 2,000. Cells of this type lasted [2,500 to 9,000](https://www.osti.gov/pages/servlets/purl/1650174) in a lab study.
  - **Current:** the robot shouldn't wear it out by pulling too hard. It averages about 5 A (13 A with the PC), with estimated peaks near 30 A, against the 50 A it allows continuously. The 8 A charger is under the recommended 10 A.
  - **Age:** it fades even when unused, by about [2.4% a year at 25 °C](https://iopscience.iop.org/article/10.1149/2.0411609jes) and 6% at 50 °C, so keep it away from hot electronics and the sun.
  - **Warranty:** 5 years. The battery's built-in electronics could fail before the cells wear out.
  - **The $189 battery** may not save money in the long run. If it lasts half as many cycles (a guess), it costs about the same per year: 3 to 4.5 years at 6 h a day with a small computer, or $45 to $65 a year.
  - The sums are in [battery_life.py](sim/power/battery_life.py).
- **Charger:** the shop's page also describes a 230 V version, so confirm 120 V and a US plug.
- **Motor board:** it needs [newer firmware](docs/odrive-firmware.md). Don't buy the "S" or "Mini", which drive only one motor.
- **Fuses:** 14 AWG wire shouldn't be fused above 20 A. The two lifts, the converter and the wheel motors use four of the fuse block's six outputs, which leaves one for the computer. The 4-way fallback has none to spare.
- **Not included:** the robot's computer, next.

<a id="the-robots-computer"></a>

## The robot's computer

Buy one of these when the robot first has to move by itself (step 2 or later). Until then any PC will do. They aren't in the totals above.
The chores' code is the same for both, and you can change later. How they compare in simulated chores, and how to set them up: [robot/compute](robot/compute/README.md).

| | Cheaper: Raspberry Pi 4 and a desktop | Dearer: Jetson Orin Nano Super |
| --- | --- | --- |
| Cost | about $150, of which the Pi is $100 | about $450 |
| Also needs | A desktop with a 6 GB graphics card on the home network, on while the robot works | Nothing |
| A 37 minute dish load (est.) | 37 min; about an hour if the desktop is off | 37 min |
| Gives up | Slow without the desktop or Wi-Fi. [Watches for pets](robot/compute/README.md#watching-for-the-cat) well only with the OAK-D from step 2, which isn't tested on a real one yet; without it, it drives slower, and pets have to be shut out while it handles knives or works near the floor | $300 more |

**Option A: Raspberry Pi 4**

| Part | Qty | Subtotal | Price |
| --- | --- | --- | --- |
| Raspberry Pi 4, **4 GB or more** | 1 | $100 | Est. from Raspberry Pi's [price](https://raspberrypi.com/news/more-memory-driven-price-rises) [rises](https://www.raspberrypi.com/news/a-new-3gb-raspberry-pi-4-for-83-75-and-more-memory-driven-price-increases/) in 2026. Ask a Raspberry Pi reseller. Amazon has it only dearer: $139 for the board from an unknown brand, or a [kit at $137](https://www.amazon.com/dp/B07TKFKKMP) with a fan case and plug-in supply, which makes the case below unnecessary |
| [Converter, 24 V to 5 V, 5 A, USB-C plug](https://www.amazon.com/dp/B0CRVW7N2J), 8 to 32 V input. The battery reaches 28.8 V while it charges | 1 | $8.99 | Amazon |
| [SanDisk Extreme microSD card, 64 GB, A2](https://www.amazon.com/dp/B09X7C7LL1) | 1 | $29 | Amazon |
| [Geekworm P122 heatsink case](https://www.amazon.com/dp/B07VD568FB), because it slows down when hot | 1 | $12 | Amazon |
| ATO fuse, 3 A, for the last output of the fuse block | 1 | $0 | In step 2's fuse kit |
| **Total** | | **about $150** | |

A Pi 5 works too, and roughly halves what the Pi itself takes (est.), at [$110 for 4 GB or $175 for 8 GB](https://hwbusters.com/news/raspberry-pi-5-16gb-price-jumps-to-385-and-the-extra-8gb-now-costs-more-than-a-whole-8gb-board/).
Feed the OAK-D from its own 5 V plug, not from the Pi's USB ports, which may not give it enough.

**Option B: Jetson Orin Nano Super**

| Part | Qty | Subtotal | Price |
| --- | --- | --- | --- |
| [Jetson Orin Nano Super developer kit, 8 GB](https://www.amazon.com/dp/B0BZJTQ5YP). [SparkFun](https://www.sparkfun.com/nvidia-jetson-orin-nano-developer-kit.html) has the same price | 1 | $399 | Amazon |
| [Converter, 24 V to 12 V, 10 A](https://www.amazon.com/dp/B0CFKMXR6D), 16 to 58 V input. The kit's plug is [said to take 9 to 20 V](https://forums.developer.nvidia.com/t/orin-nano-dev-kit-input-voltage/251158) | 1 | $15 | Amazon |
| [Plugs with screw terminals, 5.5 x 2.5 mm, pack of 5](https://www.amazon.com/dp/B08MZ4RW23). The 2.1 mm ones from step 2 don't fit | 1 pack | $6.29 | Amazon |
| [SanDisk Extreme microSD card, 64 GB, A2](https://www.amazon.com/dp/B09X7C7LL1) | 1 | $29 | Amazon |
| ATO fuse, 5 A, for the last output of the fuse block | 1 | $0 | In step 2's fuse kit |
| **Total** | | **about $450** | |

The Jetson was $249 until [July 2026](https://www.cnx-software.com/2026/07/22/nvidia-increases-the-price-of-jetson-modules-and-devkits-by-up-to-101/).

**Option C, if you find one cheaply: a used mini PC with an i5-8500T and 16 GB**, such as a ThinkCentre M720q or M920q. By the same estimate it loads dishes as fast as the Jetson without a desktop,
because the slow part is planning, which runs on the processor and not on the graphics chip. [One was listed at $212](https://www.ebay.com/itm/157551991530) in November, since sold out; shops ask [$355](https://www.newegg.com/p/1vk-0003-1ghm2) to
[$406](https://www.pcliquidations.com/lenovo-thinkcentre-m920q-tiny/p/167594), and then the Jetson is the better buy. It needs about 20 V at 90 W, so a bigger converter (not chosen), and has no graphics chip worth using for larger models later.

**Not recommended**
- **Jetson Nano, 2 or 4 GB:** its software [ended in 2024](https://ubuntu.com/blog/jetpack-4-eol) on Ubuntu 18.04, and its processor is no faster than a Pi 4's.
- **Pi 5 with the [26 TOPS AI board](https://www.sparkfun.com/raspberry-pi-ai-hat-26-tops.html):** about $307 with 8 GB, and the board is on backorder. It doesn't run the dish-finding model as it is.
- **Dock:** wait until it's designed. Until then, plug the charger in by hand.

## More detail

- [Main parts list](README.md#candidate-modifications-and-their-parts-bom): what changes from the stock robot. The design with new arms is [on its own page](docs/custom-arms.md)
- [Battery, power and dock sizing](sim/power/README.md)
- [Other ways to start collecting grasps](docs/starter-grasping-setups.md), including the tabletop arm with a short lift and ready-made designs
