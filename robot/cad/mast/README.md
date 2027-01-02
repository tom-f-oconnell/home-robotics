# Our own base, lifts and head

> **Experimental, at your own risk.** Nobody has built this, tested it under load or checked it for safety, and a robot can badly hurt people and animals. No warranty: [license](../../../README.md#license).

The wheeled base, the mast with both arms' lifts, and the camera's head, drawn from [our own requirements](requirements.md) so that nothing of AhaRobot's is needed.
**Designed and calculated on 2027-01-02. Nothing has been built or measured.** The robot in the simulator still has the earlier base until [our own model](../../own/README.md) takes over.

![The whole robot](../../../docs/img/mast_robot.png)

- **One square tube carries both lifts.** A linear rail sits on its left and right face, and each arm's carriage has its own belt and motor, so the arms move up and down separately as before.
  The closed tube is what makes it stiff: twisting is the weak point of two thin slides side by side.
- **Two struts** hold the mast back from falling forwards, and their threaded ends set it plumb. They can't be left out: without them the hands would sag 29 mm under 1.5 kg (3.3 lb) each, and sway at 1 Hz.
- **Wheels:** two 6.5 in hoverboard motors in front, and the [pivoting rear axle](../rear_axle/README.md) behind.
- **Everything to make** is sawn and drilled bar and flat plate, and four small prints. No welding or milling.

## The numbers

| | This design | Wanted |
| --- | --- | --- |
| Width with the cover, length | 60 cm (24 in), 78 cm | at most 60 cm wide |
| Narrowest door, with 2 cm of air each side | 64 cm (25 in) | A 28 in door leaves about 66 cm |
| Turns in a circle of | 1.41 m | 1.44 m |
| Height, lifts down, camera level | 1.92 m (1.94 m when it looks up) | at most 1.95 m |
| Lift travel | 1,490 mm | 1,550 mm was asked: see [below](#what-is-different-from-before) |
| Air under it | 50 mm | 50 mm |
| Weight, with battery, weight plates and [our arms](../arm/README.md) as drawn | 80 kg (176 lb) | |

### Does it stand?

The slope at which it falls over, both arms stretched out at the top with 1.5 kg (3.3 lb) in each hand. Braking counts the same: 13 degrees is 2.2 m/s².

| Weight plates | Forwards | Left | Right | Backwards | Driving, arms folded |
| --- | --- | --- | --- | --- | --- |
| none, 66 kg (146 lb) | 10 | 11 | 12 | 25 | 22 |
| two of 5 lb | 11 | 12 | 13 | 25 | 24 |
| four of 5 lb | 12.6 | 12.7 | 13 | 26 | 26 |
| **six of 5 lb (chosen)** | **14** | **13** | **14** | **27** | **27** |

**Four were enough** until [our own arms and hands](../arm/README.md) were drawn: each is about 0.35 kg (0.8 lb) heavier than what was assumed. The pictures here still show four.


A steel bar of 2.3 kg (5.1 lb) between the two rear beams makes up for the rails high up. That is as good as the [earlier base](../../../docs/base-layout.md). It is a static sum for a rigid robot: soft tyres, swaying and a push from a person aren't in it. Weigh the real robot before trusting it, and lower the arms before driving.

### How stiff is it?

Beams, with both arms stretched and the lifts at the top. The arms themselves and the rails' blocks count as rigid, and the bolted corners' stiffness is a guess.

| On a hard floor | This mast | Two bought 45 mm belt slides, tied together, with the same struts (sections guessed) |
| --- | --- | --- |
| Hand moves under 1.5 kg (3.3 lb), arms forwards / sideways | 1.4 / 2.2 mm | 2.6 / 1.5 mm |
| Hand moves when pushed sideways with 20 N (4.5 lbf) | 4.1 mm | 27.9 mm |
| Hands move when braking at 2.2 m/s² | 2.5 mm | 3.7 mm |
| Slowest sway | 3.8 Hz | 1.9 Hz |

On tyres (stiffness guessed) the mast sways at 2.8 Hz, and 20 N (4.5 lbf) moves the hand 6.7 mm.

### Is it strong enough?

By hand formulas. A crash is 200 N (45 lbf) level at the left hand, as high as it goes, and a jolt is three times the robot's weight. The lowest margins:

| Part | Margin | |
| --- | --- | --- |
| Lift motor's own front bearing, belt pulling sideways | 1.1x | So a second bearing sits in front of the pulley. Never run the lift without it |
| Battery's hangers, jolt | 1.6x | Then they bend, they don't snap |
| Foot plate's T-nuts, crash | 1.7x | **Their hold in a light profile is a guess: test one.** The robot would tip before this load is reached |
| Axle clamp, motor at its peak | 1.9x | The flat on the axle against a set screw adds to it |
| Wheel motor's axle, jolt | 2.2x | Its steel is a guess |
| Rails' M5 screws, arm hits something | 2.7x | |
| Everything else | 2.6x or more | Mast 17x, struts 17x, belt 4.5x |

`python -m robot.cad.mast.strength` prints all of them.

### Thresholds and mats

Driven over common thresholds in [simulation](../../../sim/base_rolling/README.md#our-own-base), at 74 kg (163 lb) and with the earlier robot's arms on top, not yet again at the 80 kg (176 lb) above. What decides is how hard the wheel motors turn:

| Each motor gives | Tallest square edge at 0.3 m/s, and at 0.1 m/s | 1/2 in oak or bevelled | 3/4 in bevelled |
| --- | --- | --- | --- |
| 5 N·m | 13 mm, none | only at 0.3 m/s | stuck forwards |
| 7.5 N·m | 17 mm, 10 mm | only at 0.3 m/s | only at 0.3 m/s |
| **10 N·m** | **21 mm, 14 mm** | **yes** | **yes** |

**So the motor board has to allow 10 N·m for a moment**, about 20 A in the winding at the 0.52 N·m per amp that ODrive's guide gives for these motors. A new one states 5 N·m for long and 10 at its peak. Measure it with a spring scale on the first wheel.
A 1-1/16 in outside threshold stops it in every case. The smaller wheels on the lighter earlier base reached 17 to 18 mm.

### What the camera sees

![The head](../../../docs/img/mast_head.png)

The camera sits in front of the mast, not on it, so it can look down to the floor right in front of the cover. It nods from 75 degrees down to 30 up and turns 90 degrees each way without touching the mast.
With both hands working at a counter, a table or the floor, the arms hide 4 to 5% of the picture, and at most 7% at any two lift heights. Turned more than about 40 degrees left, the left arm's post can stand in the way while that lift is high.

## Making it

![Plates](../../../docs/img/mast_plates.png)

[`cut/`](cut) has this drawing as a PDF, a DXF of each plate in mm for a cutting shop, and the four prints. The DXFs show threads and countersinks only as holes, so tell the shop about those.
`mast.step` is the whole thing, lifts halfway. `python -m robot.cad.mast.build` prints the cut list and checks that nothing touches.

| Piece | From | Qty | Size in mm | What to do |
| --- | --- | --- | --- | --- |
| Side rail | 3030 T-slot bar, 500 mm | 2 | 500, uncut | 9 mm holes right through, side to side, 15 mm up: 57.5, 410 and 485 mm from the front end |
| Middle and rear beam | 3030 T-slot bar, 500 mm | 2 | 360 | tap both ends M8, 25 deep |
| Front beam | 3060 T-slot bar, 500 mm | 1 | 360 | tap both holes of both ends M8, 25 deep |
| Rear axle's beam | 3060 T-slot bar, 500 mm | 1 | 456 | see rear_axle |
| Mast | 3 x 3 x 1/8 in square tube, 6 ft | 1 | 1706 | holes for the plates: drill through the plates; M5 threads for the rails: drill through the rails |
| Struts' bracket | the mast's offcut | 1 | 60 | saw in half along its length, one U is enough; 6.6 mm hole through both sides, 24.9 mm from the base and in the middle |
| Strut | 2020 T-slot bar, 600 mm | 2 | 588 | tap both ends M6, 25 deep |
| Linear rail HGR20 | 2,000 mm | 2 | 1655 | abrasive disc; take the same amount off both |
| Axle clamp | 1 x 2 in 6061 bar | 2 | 88 | axle hole to your motor, 28 mm from the bottom; saw a slit from the bottom into it; 6.6 mm hole across below the axle; M8 threads for the plate |
| Belt block | 3/4 x 1 in 6061 bar | 2 | 60 | two M5 threads and two M4 threads |
| Hanger | 1/8 x 1-1/2 in steel bar, 3 ft | 2 | 556 | bend to a U, 323 wide and 123 high outside |
| Steel bar at the back | 1-1/2 x 1 in hot-rolled steel bar | 1 | 305 | two M8 threads 20 mm either side of the middle; hangs under the rear axle's bearing plate |
| Foot sleeve | 12 mm tube, 8.4 mm or more inside | 6 | 69.9 | file to length so that it just slides into the mast |
| Foot spacer | 12 mm tube | 1 | 76.2 |  |
| Wheel plate's spacer | 16 mm tube, 8.4 mm inside | 2 | 30 |  |
| Lift shaft | 10 mm ground steel rod | 2 | 82 |  |
| Boards | 9 mm plywood | 1 | 132 x 410, two of 102 x 78, 177 x 276 | front, rear, battery floor |
| Foot back | 1/4 in 6061 plate | 1 | 152.4 x 205.0 | cut the two upper corners off; sink the two lower middle holes from behind |
| Foot front | 1/4 in 6061 plate | 1 | 101.6 x 205.0 | cut the two upper corners off |
| Top plate | 1/4 in 6061 plate | 2 | 101.6 x 108.0 | cut the two lower corners off |
| Wheel plate | 1/4 in 6061 plate | 2 | 101.6 x 119.0 | drill the axle's hole to YOUR motor's axle |
| Carriage plate | 1/4 in 6061 plate | 2 | 101.6 x 140.0 | tap the ten outer holes M5; sink the ten others on the arm's side: on this face of one plate and on the back of the other |

**Check two things on your own parts before drilling:** the axle of your wheel motors (makers differ; drawn for 16 mm) and the head's servos and camera (their boxes are from drawings, the camera's thickness is a guess).

### Parts

"Seen" prices were on the shop's page on 2027-01-01 or 02, before tax and mostly before shipping. "Est." is a guess. Electronics, battery, camera and cover are in the [buying guide](../../../BUYING_GUIDE.md) and the [safety plan](../../../docs/safety.md#parts).

| Part | Qty | Price | |
| --- | --- | --- | --- |
| [3030 T-slot bar, 500 mm, pack of 4](https://www.amazon.com/dp/B0DP27149R) | 1 | $39 | Seen |
| [3060 T-slot bar, 500 mm, pack of 2](https://www.amazon.com/dp/B0FKB7XRXG), one for the rear axle | 1 | $40 | Seen |
| Square tube, 6061-T6, 3 x 3 x 1/8 in, 6 ft, the mast. OnlineMetals, product 18020, $12.24 a foot | 1 | $73 | Seen |
| **Order first:** [HGR20 rails, 2,000 mm, two with four HGH20CA blocks](https://www.vevor.com/linear-guide-rail-c_10531/vevor-linear-rail-guide-kit-hgr20-2pcs-2000-mm-78-74-inch-linear-motion-rails-and-4pcs-bearing-slide-blocks-anti-rust-and-high-precision-kit-for-diy-cnc-routers-lathes-mills-3d-printers-p_010347443641). In stock on 2027-01-02 | 1 set | $130 | Seen |
| Two small lever switches, the lifts' home position | 1 set | $7 | Est. |
| [NEMA 23 stepper, 3 N·m, 4.2 A, 10 mm shaft](https://www.omc-stepperonline.com/nema-23-stepper-motor/e-series-nema-23-bipolar-1-8deg-3-0-nm-425oz-in-4-2a-57x57x113mm-4-wires.html) (23HE45-4204S), from the US warehouse, right lift | 1 | $28 | Seen |
| [NEMA 23 stepper with a spring brake, 4.2 A, 10 mm shaft](https://www.omc-stepperonline.com/nema-23-stepper-motor-4-2nm-594-77oz-in-with-24v-4-5w-electromagnetic-brake-23hs45-4204d-b280) (23HS45-4204D-B280), left lift. From China, so duty and freight come on top | 1 | $52 | Seen |
| HTD 5M pulley, 15 teeth, 10 mm wide, 10 mm bore | 2 | $24 | Seen |
| HTD 5M belt, 10 mm, polyurethane, 2 x 3.7 m; two smooth idlers on M8; two rigid 10 to 10 mm couplings; two KFL000 bearings | 1 set | $59 | Est. |
| 2020 bar, 600 mm (2), M6 rod ends, 2 left-hand and 2 right-hand if you can | 1 set | $27 | Est. |
| 6.5 in hoverboard motors with hall sensors, 36 V, used, from eBay | 2 | $80 | Seen, $24 to $40 each |
| 1/4 in 6061 plate and 1 x 2 in bar, small tube, 10 mm rod, steel bar, plywood | 1 set | $103 | Est., uncut |
| M4 to M8 screws, nuts and T-nuts, corner brackets | 1 set | $45 | Est. |
| **Total** | | **about $700** | |
| [Rear axle](../rear_axle/README.md) and its casters, [weight plates](../../../BUYING_GUIDE.md#frame-wheels-and-head), battery strap | | as before | |

**What it replaces:** the two belt slides, the wheel motors and forks, all profile, and the braces, $540 before freight, or about $650 with the 40% duty on the $280 of it that only Chinese shops sell. So the price is
about the same, as far as estimates can tell. What changes is that nothing has to come from a Chinese shop, and the lifts are stiffer.

### Cheaper choices

- **Used wheel motors** are as good here and $80 instead of $210 to $290 for new ones. A hoverboard motor's magnets and bearings wear little; check that it turns smoothly and that the hall sensors answer.
- **Saw and drill the plates yourself** instead of a cutting shop: only the two foot plates have to line up with each other, so drill them clamped together.
- **Don't save on:** the front bearings, the struts, the weight plates, the left lift's brake, and the relays and resistors that slow a falling arm.
- **One lift for both arms** would save about $80 to $130 (estimated) but isn't worth it: the hands would always be 45 cm apart in height, or level and unable to reach a 72 in shelf. Loaded, both arms
  weigh 9.5 kg (21 lb) on one belt, which is more than the relay and resistors can slow (about 63 N / 14 lbf), so it would need a real brake, about $33.
- **A smaller battery** saves nothing useful:

| Battery | Price | Runs, at 113 W / with lift drivers that save current | Gives | Falls over at, with four plates |
| --- | --- | --- | --- | --- |
| 24 V 50 Ah | $189 to $268 | 9 / 13 h | 50 A | 13 degrees |
| [Two 12 V 30 Ah](https://www.dchousepower.com/products/12v-30ah-deep-cycle-lifepo4-low-temp-protection-battery) | $180 | 5.4 / 8 h | 30 A | 12, or 13.5 with two more plates ($16) |
| [Two 12 V 20 Ah](https://www.ebay.com/itm/389364698531) | $90 | 3.6 / 5.3 h | 20 A by similar ones | 12, or 13 with two more plates |

  The motors may pull 30 A for a moment ([estimate](../../../sim/power/README.md)), so the 20 Ah pair could switch itself off. `python -m robot.cad.mast.cheaper` has the sums.

### Putting it together

1. **Frame.** Drill the side rails, tap the cross beams' ends, and screw them together: front beam on edge. Measure both diagonals; they must agree within 1 mm.
2. **Wheels.** Bolt an axle clamp to each wheel plate, push the motor's axle in and close the clamp. Each plate is held by one T-nut in the side rail and two screws into the front beam's end.
3. **Mast.** Lay the tube on a table. Clamp a rail to one face, 60 mm above the tube's lower end and 3 mm behind the face's middle, and line it up with the tube's edge within 0.2 mm all along. Drill and tap M5 through its holes, a few at a time, from the middle outwards.
   Do the other side the same way. The blocks must run with one finger.
4. **Foot.** Put the sleeves inside the tube and bolt the two foot plates on, with the spacer at the bottom. The front plate carries the two bearings, the back one the motors, the one with the brake on the left.
5. **Lift drives.** Coupling, pulley and shaft go between the plates. A lever switch on a printed angle sits below each rail, so that the carriage presses it at its lowest place. The pulley sits 26 mm in front of the mast's middle, so half the belt runs inside the tube.
6. **Carriages and belts.** Screw a plate to its two blocks. Lay the belt round the pulley, up the tube, over the idler, and clamp both ends to the block on the carriage. Push the idler's bolt up in its slot until the belt gives about 15 mm when you press halfway up with 0.5 kg (1.1 lb), then tighten. That is about 130 N (29 lbf).
7. **Stand it up.** Bolt the back foot plate to the front beam with four M8 T-nuts. Hold the mast while you fit both struts, then turn their rod ends until a level says plumb both ways. Lock the nuts.
8. **Rear axle,** as on [its page](../rear_axle/README.md): its two bearings sit on the rear and middle beams. Screw the steel bar under its bearing plate.
9. **Battery and weight plates.** Bend the two hangers and hang them between front and middle beam, then floor, cleat, battery and strap. Three weight plates go on the inside of each side rail on a long M8 bolt with a T-nut and a wide washer.
10. **Boards, wiring, cover.** Then the head: the socket slides into the top of the mast with the pan servo in it.
11. **Before an arm goes on:** lift each carriage to the top by hand, hold it, switch the power off, and load it with 5 kg (11 lb) and something soft below, to see that the relay slows it. On the left one, hold the brake's button for that, then let go of it: the brake has to stop it.

![The base from behind](../../../docs/img/mast_base.png)
![The lifts' drive](../../../docs/img/mast_foot.png)
![A carriage](../../../docs/img/mast_carriage.png)

### Where the electronics and safety parts go

| Place | What |
| --- | --- |
| Front board, between the mast and the battery | Computer, 12 V converter, motor board, fuse block, stop relay and base relay |
| Left rear board | Lift drivers, the two lift relays and their resistors |
| Next to the emergency stop | Push button that opens the left lift's brake while it's held |
| Right rear board | ESP32 for the cover's switches, current sensor |
| Back of the mast, 30 to 37 cm up, under the roof | Main battery switch |
| Back of the mast, 1.05 m up | Emergency stop |
| Top of the mast, behind | Light and buzzer |
| Each carriage | The arm's [touch sensors](../README.md#the-arms-touch-sensors), on its ten M5 threads |
| Cover | 13 switches, front and rear cameras: [safety plan](../../../docs/safety.md). The roof needs a hump where the struts go through |

- **Cables to the head** go up inside the tube, between the belts, in a sleeve tied to the back wall. Cables to the arms hang in a loop from the top, as before.
- **When the power goes,** the relays and 4.7 ohm let the right arm sink at 0.2 m/s, loaded, and a brake in the left lift's motor stops that arm within 3 cm. On the relay alone both arms would fall with a motor 15% weaker than its data sheet, if the lift has little friction. **That was found for the right arm only once [our own arm](../arm/README.md) was drawn:** it needs the same motor with a brake, $24 more, or no more than 1 kg (2.2 lb) in the hand.
  With the brake, one part gone bad isn't enough to drop it. [What was compared](../../../sim/safety/README.md#our-own-base-a-brake-on-the-left-lift), and the test the robot should do at every start.

## What is different from before

- **Lift travel is 1,490 mm instead of 1,550.** The motors, belts and head need the rest within the same height. The lowest place stays, so the top of each arm's reach drops by up to 6 cm. The left arm on its post still works above a 1.83 m (72 in) shelf by the shared sizes; the chores are being tried on the new model.
- **The mast stands right above the drive wheels,** 4 cm further forwards than the lifts before.
- **The battery lies crosswise behind the lift motors,** and the weight plates moved to the side rails, so nothing leans to one side.

## Not known

- Whether cheap 3030 profile holds a T-nut at 3,000 N (674 lbf), as assumed.
- The stiffness of tyres, blocks and bolted corners, so the sway is only roughly right.
- How much play the head's servos have. If the picture jumps, an elastic band pulling the head to one side takes it out.
- The rails' shop doesn't give the blocks' size. The drawing uses HIWIN's: 77.5 x 44 mm, 30 mm high with the rail, M5 holes 32 x 36 mm apart. Measure yours before drilling.
- The chores on this base: they are being tried on a model of it.

## Sources, tries and choices

- **Where the shapes come from:** requirements and the first layout were written and committed before any of our older scripts with AhaRobot's measurements were opened (commit 0391912), and its CAD, meshes, drawings and pictures weren't opened at all.
  The rear axle, battery mount, cover and foam are our own earlier designs, now fitted to this frame.
- **Makers' data:** HIWIN's catalogue for rails and blocks, Gates' tables for the belt's strength, StepperOnline for the motor, Luxonis for the camera, Feetech for the servo, and [ODrive's guide](https://docs.odriverobotics.com/v/0.5.5/hoverboard.html) for hoverboard motors.
- **Nothing was taken** from other open robot designs.
- **Tried and dropped:** 15 mm rails, which are 2.5 kg (5.5 lb) lighter and strong enough, but cost [$406 for the pair](https://motionconstrained.com/store/hiwin-linear-guides/hiwin-hg-series-linear-guides/hg-rails-only/hiwin-hg15-linear-guides/) with blocks, cut to length in the US (the cheap sets stop short or were sold out); two bought slides (they twist, and the only US ones were $392 to $732 each, the cheapest too short), two 40 mm profiles side by side (4.6 times less stiff, heavier), a mast without struts, side rails on edge (3060: a little stiffer, but a turned caster would hit them), lower struts (they hit the battery),
  two weight plates instead of six (falls at 11 degrees), and a camera on top of the mast (the mast hides the floor).

```bash
python -m robot.cad.mast.build --pictures   # parts, check, cut/, mast.step, pictures
python -m robot.cad.mast.steps              # the buying guide's pictures of steps 2 to 4
python -m robot.cad.mast.stiffness          # also strength, tipping, cover, view, cheaper
python -m pytest tests/test_mast.py
```
