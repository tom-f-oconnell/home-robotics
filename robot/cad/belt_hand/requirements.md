# What the hand has to do

Written before anything was drawn, from what the simulated chores need, makers' data sheets and plain engineering. **No drawing, model or
measured size of AhaRobot's gripper was used.** Of that gripper only its function is matched: opening, grip force, weight, and where the
fingertips are from the wrist. All chore numbers come from simulation, not from real objects.

## Grip

| Need | Number | Comes from |
| --- | --- | --- |
| Opening | 0 to at least 120 mm, better 125 | Mugs 104 to 120, a 106 mm paperback 118, thick sweaters 121, a pet's water jug 114. [`items.py`](../../../sim/rooms/items.py), [`dresser.py`](../../../sim/clothes_storage/dresser.py), [`pitcher.py`](../../../sim/household/pitcher.py) |
| Not needed | 180 mm, only for gripping across a bowl | Bowls by the rim work with a printed stand in the rack: [`README_grips.md`](../../../sim/bowl_placement/README_grips.md) |
| Closes fully, and keeps pressing | 0 mm; the thinnest thing is a 1.1 mm steel sheet, then 3 to 5 mm rims | [`print_bed`](../../../sim/print_bed/README.md), dishes |
| Steady force | 20 N (4.5 lbf) a finger | [Stress test](../../../sim/stress/README.md): at 10 N (2.2 lbf) the dishwasher door and a pet's water fail |
| Short force | 40 N (9 lbf) a finger for some seconds | Same: needed for the door and the can opener if the pads grip less well than hoped (friction 0.7) |
| Gentle force | 2.5 N (0.6 lbf) a finger | Detergent pods, which must not burst |
| Speed | 5 cm/s a finger | [`homebot/robot.py`](../../../homebot/robot.py) |
| Force read from the motor | no slip or play between motor and fingers | The wish to feel contact without extra sensors |

## Shape

| Need | Number | Comes from |
| --- | --- | --- |
| Free depth between the fingers | over 80 mm from the tips | A plate's rim sits about 80 mm in when loading |
| Motor, guides and palm stay dry | at least 87 mm from the tips | 62 mm of water plus 25 mm of air: [hand washing](../../../sim/hand_washing/README.md) |
| Smooth, washable fingers | first 55 mm | Same |
| Pads | flat silicone, 30 x 50 mm, 3.2 mm thick, ending at the tips | The pads that helped with bowls: 99 of 120 against 88 |
| Thin tips | at most about 9 mm with the pad, chamfered | 27 mm between plates, 11 mm behind a real dishwasher handle |
| Narrow across the opening | as narrow as the travel allows | Two hands side by side when folding, things near walls on the floor |
| Slim the other way | within about 40 mm of the hand's middle | Sinks, and low things taken from the front |
| Fingertips from the wrist | 195 mm out to the point that chores aim, and 15 mm more to the tips; 72 mm to the side of the roll axis | The chores count on the 15 mm. The offset isn't useful in itself and could go with a new arm |

## Weight, camera, markers

| Need | Number | Comes from |
| --- | --- | --- |
| Weight | as near to 0.27 kg (0.60 lb) as possible; that is the simulated hand with its marker holders | The wrist uses 2.9 of 3.4 N·m with 1.5 kg (3.3 lb) held, arm stretched |
| Wrist camera | sees both fingertips and between them at 50 and 100 mm opening; sharp finger edges | [`wrist_eyes.py`](../../../homebot/wrist_eyes.py) |
| Markers | five 24 mm tags, two in front, one behind, one on each side, rigid with the body, within 0.5 mm | [Arm calibration](../../vision/README_arms.md) |
| Mount | bolts to a standard servo horn: four M3 on a 14 mm circle | Feetech's drawing of the horn |

## Safety

From [the safety plan](../../../docs/safety.md): at most 40 N (9 lbf) squeezed and 20 N (4.5 lbf) from a moving part on a cat.

- **No sensor covers closing on a paw or tail.** So the motor has to be able to close gently first, and the fingers must be easy to push open.
- **Nobody has decided what happens when the power fails:** hold on, or let go. The hand should at least not lock.

## Making it

- Printed in PETG-CF on a 25 x 21 cm bed, no supports if possible.
- Parts that the [buying guide](../../../BUYING_GUIDE.md) already has, where they fit: one STS3215 servo (12 V), MGN7 rails with MGN7C carriages, M2 and M3 screws, 40A silicone.
