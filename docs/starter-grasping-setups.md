# Starter setups for collecting real grasps

What it would cost to collect real grasping data before buying a whole robot. Pricing and
advice only: nothing has been ordered or built. Prices checked 2026-12-29.

**To order parts, use the [buying guide](../BUYING_GUIDE.md) instead.** It is newer, has exact parts and links that work without
a Taobao account, and its prices replace the ones here.

| Setup | Parts | Landed in the US (est.) | Works for which robot |
| --- | --- | --- | --- |
| 1. Handheld: the robot's own gripper and camera on a handle | about $130 | $200 to $230 | both candidates (same gripper) |
| 2a. Stock AhaRobot arm on a short lift, clamped to a table | about $440 | $630 to $720 | `tall` (and stock) |
| 2b. New swinging arm (`pitch`) on a post, clamped to a table | about $890 | $1,220 to $1,280 | `pitch`; **can't be built yet** |
| 1, then 2a (shared parts bought once) | about $475 | $700 to $820 | |

Landed cost uses the same assumptions as the [main parts list](../README.md#candidate-modifications-and-their-parts-bom):
7.2 RMB per USD and 40% duty on Chinese parts. Freight is my guess: $30 to $60 (1), $60 to
$150 (2a), $40 to $100 (2b). Sales tax, a computer and tools aren't included. "List" below
is a price from [AhaRobot's parts list](https://aharobot.readthedocs.io/en/latest/get_parts.html).

**Recommendation:** the handheld gripper first. It is cheap, it doesn't depend on which robot is
chosen, and nearly all of it goes into the arm later. Buy the arm once a design is chosen,
because only the arm can practise by itself for hours.

## 1. Handheld gripper

The hand is AhaRobot's gripper with its real motor, rails, fingers and wrist camera, on a
printed handle. A second servo, unpowered, is the trigger: its angle sets how far the
gripper opens. Using the real motor means the fingers, opening (12 cm) and squeeze match
the robot. The hand's position comes from printed AprilTags on the handle, seen by a second,
fixed camera. AhaRobot's own [remote-control handles](https://arxiv.org/html/2503.10070v1)
are tracked this way with a webcam. The [handle and trigger](../robot/cad/handheld/README.md)
are designed, but not built yet.

| Part | Qty | Subtotal | Price status | Used in the full robot |
| --- | --- | --- | --- | --- |
| [Feetech STS3215 servo](https://item.taobao.com/item.htm?id=677268765345) (gripper, trigger) | 2 | $31 | List, 110 RMB each | Yes |
| [MGN7C rail, 200 mm, 2 carriages](https://detail.tmall.com/item.htm?id=692620394964) | 2 | $11 | List | Yes |
| [Hikvision USB camera](https://item.taobao.com/item.htm?id=683102400308) (wrist, fixed) | 2 | $33 | List, 120 RMB each | Yes: wrist and head |
| [Waveshare servo driver with ESP32](https://item.taobao.com/item.htm?id=666784245057) | 1 | $11 | List, 77 RMB | Yes |
| [Filament spool](https://item.taobao.com/item.htm?id=711223264671) | 1 | $9 | List | Partly |
| 12 V, 5 A plug-in supply | 1 | $15 | Est. | No |
| Screws, USB cables, small lamp, printed tags | | $20 | Est. | Partly |
| **Total** | | **about $130** | | about $95 |

From Western shops the same kind of parts cost more but skip the forwarding agent: the servo is
[$22](https://www.seeedstudio.com/STS3215-30KG-Serial-Servo-p-6340.html), the driver
[$18.99](https://www.waveshare.com/product/modules/motors-servos/bus-servo-driver-hat-a.htm),
and a [120 degree USB camera](https://www.arducam.com/arducam-1080p-low-light-wdr-usb-camera-module-for-computer-2mp-1-2-8-cmos-imx291-120-degree-wide-angle-mini-uvc-spy-webcam-board-with-microphone-3-3ft-1m-cable-for-windows-linux-mac-os.html)
$55.99. If a different camera is used here, use that one on the robot too.

**Why not a ready-made design:**

- [UMI](https://umi-gripper.github.io) was [$73 plus $298 for a GoPro and accessories](https://arxiv.org/html/2402.10329v3)
  in 2024. A HERO13 is now [about $430](https://rank1one.com/gopro-hero13-price-guide-usa/) by itself.
  Its fingers open 8 cm, not 12, and its method needs the same gripper and GoPro on the robot.
- [Grabette](https://huggingface.co/blog/grabette) (Hugging Face, open source) is about €490,
  plus about €120 for the matching robot gripper, which would replace AhaRobot's.

**Can teach:** where to grab cloth and dishes, from which direction, how hard, what the wrist
camera sees before a good or bad grasp, and moving things in and out of a bag, the bed or
the dishwasher. It can go anywhere in the home.

**Can't teach:** anything without a person holding it, so no unattended practice. It doesn't
show the robot's own reach, sag, position error or collisions, and a person can make moves
the arm can't. Two-handed folds and bowls need a second one. Tracking drops out when
the tags are hidden, such as deep inside a bag; whether a grasp held is still recorded.

## 2a. Stock arm clamped to a table

The stock shoulder and elbow only swing sideways, so without a lift the hand can't go up or
down. This setup gives it a short lift (50 cm of travel) on a post. In our model, pointing
straight down, the hand reaches up to 64 cm from the shoulder and sits 28 cm below it. The
lift must therefore travel from about 28 to 78 cm above the table.

| Part | Qty | Subtotal | Price status | Used in the full robot |
| --- | --- | --- | --- | --- |
| [Feetech STS3215 servo](https://item.taobao.com/item.htm?id=677268765345) | 12 | $183 | List: 24 for two arms | Yes |
| [Slide module, GT45, about 500 mm, stepper and switch](https://item.taobao.com/item.htm?id=802774996256) | 1 | $50 | Est.: the 1,200 mm one is 615 RMB | Motor and switch only |
| [DM542 stepper driver](https://item.taobao.com/item.htm?id=669382647038) and [ESP32](https://item.taobao.com/item.htm?id=724748055478) | 1 each | $15 | List | Yes |
| [Waveshare servo driver](https://item.taobao.com/item.htm?id=666784245057) | 1 | $11 | List | Yes |
| [MGN7C rails](https://detail.tmall.com/item.htm?id=692620394964) | 2 | $11 | List | Yes |
| [Hikvision USB camera](https://item.taobao.com/item.htm?id=683102400308) (wrist; overhead, where the head would be) | 2 | $33 | List | Yes |
| [USB hub](https://item.jd.com/100002408530.html) and [extension](https://item.jd.com/100030171894.html) | 1 each | $7 | List | Yes |
| [2040 profiles](https://www.jlcfa.com/serial/2021388190883.htm) and [thrust bearings](https://detail.tmall.com/item.htm?id=612254646912) | 2, 4 | $2 | List | Yes |
| [Filament spool](https://item.taobao.com/item.htm?id=711223264671) | 2 | $19 | List price, est. amount | Yes |
| [12 V, 150 W supply](https://www.omc-stepperonline.com/lrs-150-12-mean-well-150w-12vdc-12-5a-115-230vac-enclosed-switching-power-supply.html) | 1 | $15 | Listed, US stock | No (battery) |
| [24 V, 150 W supply](https://trcelectronics.com/products/mean-well-lrs-150-24) | 1 | $20 | Listed | No (battery) |
| Emergency stop | 1 | $8 | Est. | Yes |
| Post, base plate and clamps | | $40 | Est.; not designed | Partly |
| Screws, wire, connectors | | $25 | Est. | Mostly |
| **Total** | | **about $440** | | about $315 |

- The short slide is the main thing not reused. The full-length one could be bought now and
  stood on the floor beside the table, but its length depends on the design and it costs more to ship.
- A comparable slide from a Western shop is [$234](https://www.oyostepper.com/goods-1404-FSL40-Linear-Guide-Table-Ball-Screw-Motion-CNC-Linear-Guide-Stage-With-Nema-23-Stepper-Motor.html)
  (ball screw, 500 mm, motor included), but moves only 88 mm/s when lifting its full load.
- A belt lift may drop when power is cut, so the emergency stop needs a stop block or a
  brake under the arm. Not included above.

## 2b. New swinging arm clamped to a table

This arm swings up and down, so it needs no lift. In our model, with the shoulder about 45 cm
above the table, the hand reaches 55 to 60 cm out while pointing down, from the table up to
45 cm above it. **It can't be ordered yet:** the motors collide with the arm and column in the
current concept, and the brackets aren't designed.

| Part | Qty | Subtotal | Price status |
| --- | --- | --- | --- |
| [Damiao DM-J4340-2EC](https://aifitlab.com/collections/damiao/products/damiao-dm-j4340-2ec-servo-motor) | 3 | $465 | Listed "from" price |
| [Damiao DM-J4310-2EC](https://aifitlab.com/collections/damiao/products/damiao-dm-j4310-2ec-v1-1-servo-motor) | 1 | $125 | Listed "from" price |
| Damiao USB to CAN module, power board, 4 cables | | $26 | Listed, see main parts list |
| Pulleys, belt, shaft, bearings, forearm profile | | $43 | Mostly est. |
| STS3215 servos (roll, gripper), driver, rails | 2, 1, 2 | $52 | List |
| Cameras, USB hub and extension, filament | | $60 | List |
| 24 V supply (about 350 W) and 12 V supply | 1 each | $50 | Est. |
| Emergency stop, post, clamps, screws, wire | | $73 | Est. |
| **Total** | | **about $890** | |

About $750 of it would go into the full robot.

## What a fixed arm can and can't teach

**Can teach:** unattended practice with the real motors, position error and camera. Examples are moving
laundry between two open baskets, picking one item from a pile, dishes on a mat, and plates or
cutlery in a dishwasher rack set on the table. It also tests the practice, recording and
safety code on real hardware.

**Can't teach:** two-handed folds, carrying bowls, driving up to things, a full-size bed, the
real dishwasher or a cupboard, unless they are within about 60 cm. A deep bag is also doubtful, because the
hand is 20 cm wide at the wrist.

A cheaper arm, the [SO-101](https://www.seeedstudio.com/SO-101-Low-Cost-AI-Arm-Kit-Pro-p-6427.html)
($288 with printed parts, a second arm to control it and a camera), would test the code. It
carries 500 g and has a different gripper, so its grasps would carry over poorly.

## What Tom already has

| Item | Use here |
| --- | --- |
| Prusa MK3S, if it's available | Prints the parts. Each part of the hand model fits its bed. AhaRobot's list advises against this style of printer for tall parts, and carbon-filled filament needs a hardened nozzle; plain PETG is fine for a first handle. |
| PC with a 2070 or 3060 | Enough to record both cameras and the servos. No purchase needed. |
| Jetson | Could record instead of the PC, once the model is known. |
| Depth camera | Could be the fixed overhead camera if it's supported on Linux. Worth checking first: new RealSense ones are listed at [$499 to $650](https://roboticscenter.ai/learn/robot-camera-depth-sensor-comparison). Keep the ordinary wrist camera, to match the robot. |
| ODrive v3.6 and 6374 motor | Not needed for either setup. Keep the ODrive for the full robot's wheels. |

## Before buying

- Confirm the Hikvision camera's exact model and how wide it sees. The parts list doesn't say.
- Get a quote for the short slide and for freight. They are the least certain numbers in 2a.
- The parts list has 24 servos for two arms. The paper says two motors per joint, while our simulation
  assumes one at each wrist joint. The CAD should settle it before ordering 12.
