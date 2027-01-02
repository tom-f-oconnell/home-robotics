# Pivoting rear axle: brackets

> **Experimental, at your own risk.** Nobody has built this, tested it under load or checked it for safety, and a robot can badly hurt people and animals. No warranty: [license](../../../README.md#license).

Five flat plates that hang the robot's two rear casters on a beam that rocks about its middle, so all
four wheels stay on uneven floor. It hangs on [our own frame](../mast/README.md), whose sizes it takes. Nothing
has been built or load-tested. What it does for driving is in [sim/base_rolling](../../../sim/base_rolling/README.md),
and prices are in the [main README](../../../README.md#optional-for-either-robot-bigger-casters-and-a-pivoting-rear-axle).

![The axle seen from behind](../../../docs/img/rear_axle.png)
![The axle tilted to its stop](../../../docs/img/rear_axle_tilted.png)

A 20 mm shaft turns in two bearings on top of the robot's frame. The beam hangs from the shaft's tail,
behind the frame. Two rubber-sleeved screws in the frame sit in big holes in the front plate, which stops
the beam after 4 degrees each way and holds it up if the shaft fails.

The casters sit 17.7 cm to each side. Turned sideways they then stay within the front wheels' width, which lets the [cover](../../../docs/safety.md) be 60 cm wide.
Further out the robot would stand a little better sideways, but fit through fewer doors.

Since 2027-01-02 the axle is drawn for our own frame: the bearings sit on its rear and middle beams, 75 mm apart instead of 85, and the bearing plate needs no screws of its own.
The plates for the earlier frame are in the history before that day. The robot in the simulator still has that one.

## Plates

All are straight pieces of 1/4 x 4 in 6061 aluminium bar with round holes. One 3 ft bar makes all five.

![Plate drawing](../../../docs/img/rear_axle_plates.png)

`cut/` has the same drawing as a PDF, a DXF per plate for a laser shop (in mm), and the stop sleeve to print
in TPU (2 of them). The DXFs show the countersunk holes as plain 9 mm holes, so tell the shop about the
countersinks. `rear_axle.step` is the whole assembly.

By hand you need a saw, a drill press, 6.6, 9 and 21 mm drills (or a step drill), a 90° countersink and a
35 mm (1-3/8 in) hole saw. The hole saw's size sets how far the axle swings.

## Other parts

| Part | Qty |
| --- | --- |
| 3060 aluminium profile, 8 mm slots, 456 mm | 1 |
| KP004 pillow block, 20 mm bore | 2 |
| SHF20 shaft clamp | 2 |
| Steel shaft, 20 mm x 200 mm | 1 |
| M8 x 16 button head: front and rear plates to the beam | 8 |
| M8 x 16 flat head: caster plates to the beam | 8 |
| M8 x 25 flat head and lock nut: casters to their plates | 8 |
| M8 x 25: both pillow blocks, through the bearing plate into the beams | 4 |
| M8 x 20 button head: stops | 2 |
| M6 x 25 and lock nut: shaft clamps | 4 |
| M8 T-nuts for 30-series profile | 20 |

## Putting it together

1. Support the frame so that it stands level.
2. Put the casters' four screws through each caster plate from above, because the beam will cover their heads.
   Bolt the plates under the beam with the inner screws, then hang the casters on the outer ones.
3. Bolt the front and rear plates to the beam, with a shaft clamp on each, and slide the shaft through.
4. Bolt the bearing plate and both pillow blocks to the rear and middle beams.
5. Fit the stop screws and sleeves to the back of the frame now, because the beam will cover them.
6. Push the whole axle on from behind: the shaft goes into the bearings and the front plate's big holes go over
   the sleeves. Check that the beam swings freely, then tighten the clamps and the bearings' set screws.

## Checks

| Check | Result |
| --- | --- |
| Parts overlapping, 8 caster angles, axle level and tilted 4° both ways | none |
| Shaft bending | 194 of 370 MPa, 1.9x margin |
| Rear pillow block | 2,870 of 5,050 N (1,140 lbf), 1.8x margin |
| Stop screw | 317 of 640 MPa, 2.0x margin |
| Beam and plates | over 10x margin |

The loads are hand calculations for a 63 kg (139 lb) robot (with battery, weight plates and cover) with three times its normal weight on the casters, plus
a 300 N (67 lbf) knock backwards on one caster. That load is my guess. There is no finite element analysis.

Check before ordering or cutting:

- **Pillow blocks:** KP004 sizes vary by maker. The plate assumes the shaft 28 mm above the foot and holes 80 mm apart.
- **T-nuts:** the rear pillow block's two see about 1,000 N (225 lbf) each. I haven't found a rating for
  light profile, so test that joint first.
- **6 in casters don't fit as the robot stands.** They would hit the frame when it backs up. They use the
  same plates and holes, but the frame would have to sit higher.

## Change it

```bash
python3 -m robot.cad.rear_axle.build --pictures   # sizes are at the top of build.py
python3 -m pytest tests/test_rear_axle.py
```
