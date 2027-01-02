# What the arms have to do

Written before the parts were drawn, from our own chores and safety plan, makers' data and plain engineering. **No drawing, mesh, picture or
measured part of AhaRobot's arm was used.** Kept is only what the chores count on: two level-swinging joints on a lift, then a wrist, with the
same servos and about the same reach. All chore numbers come from simulation, not from a real robot.

## Reach and room

| Need | Number | Comes from |
| --- | --- | --- |
| Reach from the shoulder's axis | 76 cm with the hand level or slanting, 64 cm pointing down | Loading, the dishwasher's door and the tap's lever use all of it, in recorded simulated chores |
| Folds in to | 20 cm, hand down | Counters, litter box |
| Right hand | touches the floor pointing down | [Clearing the floor](../../../docs/new_tasks/clear_floor.md) |
| Left arm | stands 45 cm higher, for shelves up to 1.83 m (72 in) | [Custom arms](../../../docs/custom-arms.md) |
| Near the hand | within about 10 cm across for the first 40 cm behind the fingertips; lowest part of the forearm at least 21 cm above the fingertips, hand down | A cupboard bay 21 cm high, a sink 20 cm deep, a dishwasher's upper rack |
| Elbow | at most about 10 cm high | It came within 5 cm of a counter's edge |
| Joints after the lift | 2 level swings, then turn, bend, roll, with the last three axes through one point | Stored poses and planning count on it: [shared sizes](../../own/README.md) |
| Wrist turns / bends / rolls | ±180 / ±90 / ±158 degrees | The chores use 48 degrees up to straight down, and 158 each way in rolling |

## Loads

| Need | Number | Comes from |
| --- | --- | --- |
| In the hand | 1.5 kg (3.3 lb), arm stretched, for a minute or so | The chores' limit. What they really carry: a pet's water 0.79 kg (1.7 lb), a dinner plate 0.55 kg (1.2 lb) |
| The hand | 0.48 kg (1.1 lb), its middle 94 mm out | [`belt_hand`](../belt_hand) |
| **Bending the wrist** | **3.3 N·m** at 1.5 kg (3.3 lb), 1.9 at 0.79 kg (1.7 lb), 0.45 empty | The two lines above, fingertips 190 mm out. One servo gives 2.94 stalled, 0.98 for hours |
| Rolling | 1.4 N·m at 1.5 kg (3.3 lb), because the fingertips sit 72 mm beside the axis | The same |
| Shoulder, elbow | no weight, only friction, speeding up and pushes: 2.9 and 1.8 N·m over the worst minute of loading, 3.3 at the elbow while mopping | Recorded simulated chores |
| Pull along the arm | 45 N (10 lbf), dishwasher door. The wheels pull, the arm holds | [Stress test](../../../sim/stress/README.md) |
| Crash | 200 N (45 lbf) at the hand, a guess | [`arm_post.py`](../arm_post.py) |
| Speed | 1.6 rad/s at the big joints, 2 to 2.5 at the wrist, half with something in the hand | [`planning.py`](../../aharobot/planning.py) |

## Exactness

| Need | Number | Comes from |
| --- | --- | --- |
| Error a joint | under 0.25 degrees; chores begin to fail from there to 0.5 | [Stress test](../../../sim/stress/README.md) |
| Play | taken up at shoulder, elbow and wrist bend, by two servos pushing against each other or by weight | 1 degree at the shoulder is 13 mm at the hand. One servo has ±0.5 degrees by its data sheet |
| Sag with 1.5 kg (3.3 lb) | as little as the money allows, a few mm. What comes back every time is calibrated away | [Arm calibration](../../vision/README_arms.md) |

## Fits to

| | |
| --- | --- |
| Lift's carriage | M5 threads 84 mm apart, in rows 20 mm apart up the plate: [`mast`](../mast) |
| Touch sensors | two bar load cells an arm between carriage and shoulder. 20 N·m of tilt and 7 N·m of twist before their stops touch: [mount](../README.md#the-arms-touch-sensors) |
| Left arm's post | two 1 in square tubes, 60 mm apart |
| Hand | four M3 on a 14 mm circle, its face 30 mm from the wrist's middle |
| Foam | 12 mm of soft foam under upper arm and forearm, so flat undersides |
| Cables | the servos' 12 V and signal, and the wrist camera's USB. Slack, never tight: a tight cable carries force past the load cells |

## Safety

From [the plan](../../../docs/safety.md): at most 20 N (4.5 lbf) on a pet (worked out for a cat) from a moving part, 40 N (9 lbf) squeezed. Its speed limits count on a weak shoulder,
so this one must not be stronger than about 6.8 N·m. No gaps that close on fingers or paws where that can be avoided, round edges, and the arm
must not fall when the servos lose power.

## Making it

- Printed in PETG-CF on a 25 x 21 cm bed. Saw, drill and hand tools for aluminium. No milling.
- One kind of servo, one kind of bearing, and the same printed parts for both arms, as far as it goes.
- About what the earlier arm costs: 12 servos, needle bearings, profile and plastic, about $330 with its gripper's servo.
