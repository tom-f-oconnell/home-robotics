# What can the base roll over?

Thresholds, rug edges and carpet, for both robot designs, with the published base and with two
optional changes: **bigger casters** (6 in instead of 5 in) and a **pivoting rear axle** (both
casters on a beam that rocks about its middle, so all four wheels stay on the floor).
Parts and prices are in the [main README](../../README.md#optional-for-either-robot-bigger-casters-and-a-pivoting-rear-axle).

Everything here is simulated or calculated. No robot has been built or driven.

## Short version

- **Neither change makes it climb taller thresholds.** The published casters are already 125 mm,
  nearly as big as the 139 mm driven wheels, and it is the front wheels that get stuck.
- **What it crosses either way** (0.3 m/s, straight on): every shape tried up to 1/2 in, and a 3/4 in
  threshold with 1:2 bevels. Square edges of about 12 mm at 0.1 m/s and 17 to 20 mm at 0.3 m/s. Two 1/2 in
  oak saddle tries failed, both at 0.1 m/s, so cross at 0.2 to 0.3 m/s. Results
  move by 1 to 3 mm with small changes, so don't plan on more than about 12 mm without a ramp.
- **What the pivoting axle does help with:** grip on uneven floor. Standing with one front wheel on
  a 10 mm bump, the lighter front wheel keeps about 165 to 180 N (37 to 40 lbf) instead of 55 to 70 N (12 to 16 lbf). It also got
  over a 5/8 in square edge at 30 degrees with `tall_onepost`, where the published base stuck.
- **What it costs:** up to about 2 degrees less sideways slope before a wheel lifts, slightly more
  lean on one-sided bumps, and a longer tail (turning circle about 1.4 m instead of 1.23 m).
- **6 in casters hit the frame** when the robot backs up, unless its front is raised 39 mm. The results for
  `casters` and `both` ignore that, so treat them as what you'd get after solving it.
- **What does climb more:** bigger, stronger front motors (170 mm, 18 N·m), about 27 mm square
  at 0.3 m/s. Stronger motors alone don't: at 12 N·m the small wheels run out of grip.
- **Carpet:** drag, not the edge, is the issue, and casters change it by only about 3%. See below.

## Run it

```bash
python sim/base_rolling/crossings.py thresholds   # or square, rugs, uneven, tipping, sensitivity
```

Each takes from 5 seconds to about a minute and a quarter on 4 CPU cores.

The robots are the two current candidates: `tall_onepost` (modification 1) and `pitch_onepost`
(modification 2), each with the left arm on a 45 cm post. Bases: `stock`; `casters` (6 in, on a solid
beam); `axle` (stock casters on a pivoting beam); `both`; `both_8in` (8 in air-filled, pivoting);
`front_170` (6.5 in hub motors in front) and `front_170_both`, for comparison only.

## Real thresholds

Four tries each: 0.3 m/s, 0.1 m/s, at 30 degrees, and backwards. "Yes" means all four worked, and
anything listed is the try that failed.

tall_onepost: crossed forwards, slowly, at 30 degrees and backwards?
| Threshold | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| transition strip, 1/4 in | yes (lean 1.1°) | yes (lean 0.9°) | yes (lean 1.2°) | yes (lean 1.2°) |
| oak saddle, 3/8 in | yes (lean 1.6°) | yes (lean 1.3°) | yes (lean 1.6°) | yes (lean 1.6°) |
| oak saddle, 1/2 in | yes (lean 2.2°) | slowly (0.1 m/s): stuck (lean 1.6°) | slowly (0.1 m/s): stuck (lean 1.9°) | yes (lean 1.9°) |
| ADA bevelled, 1/2 in | yes (lean 2.1°) | yes (lean 1.6°) | yes (lean 2.0°) | yes (lean 2.0°) |
| marble, square edge, 5/8 in | slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 2.2°) | slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 1.8°) | slowly (0.1 m/s): stuck (lean 3.2°) | slowly (0.1 m/s): stuck (lean 3.2°) |
| ADA bevelled, 3/4 in (older homes) | yes (lean 2.6°) | yes (lean 2.5°) | yes (lean 2.8°) | yes (lean 2.8°) |
| marble, square edge, 3/4 in | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 2.6°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 2.1°) | forwards: stuck; slowly (0.1 m/s): stuck (lean 3.9°) | forwards: stuck; slowly (0.1 m/s): stuck (lean 3.6°) |
| exterior oak, 1-1/16 in | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.6°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.0°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck; backwards: stuck (lean 2.9°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck; backwards: stuck (lean 3.0°) |


pitch_onepost: crossed forwards, slowly, at 30 degrees and backwards?
| Threshold | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| transition strip, 1/4 in | yes (lean 1.0°) | yes (lean 0.8°) | yes (lean 1.1°) | yes (lean 1.1°) |
| oak saddle, 3/8 in | yes (lean 1.4°) | yes (lean 1.2°) | yes (lean 1.4°) | yes (lean 1.4°) |
| oak saddle, 1/2 in | yes (lean 1.8°) | yes (lean 1.6°) | yes (lean 1.9°) | yes (lean 1.9°) |
| ADA bevelled, 1/2 in | yes (lean 1.8°) | yes (lean 1.6°) | yes (lean 1.8°) | yes (lean 1.8°) |
| marble, square edge, 5/8 in | slowly (0.1 m/s): stuck (lean 2.2°) | slowly (0.1 m/s): stuck (lean 2.4°) | slowly (0.1 m/s): stuck (lean 2.7°) | slowly (0.1 m/s): stuck (lean 2.8°) |
| ADA bevelled, 3/4 in (older homes) | yes (lean 2.6°) | yes (lean 2.5°) | yes (lean 2.8°) | yes (lean 2.8°) |
| marble, square edge, 3/4 in | slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 2.6°) | slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 2.1°) | slowly (0.1 m/s): stuck (lean 3.2°) | slowly (0.1 m/s): stuck (lean 3.2°) |
| exterior oak, 1-1/16 in | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.6°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.0°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 2.9°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.0°) |

Heights: [Frost King oak saddles](https://www.frostking.com/products/door-sweeps-door-bottoms-door-thresholds/clear-oak-interior-saddle-thresholds)
(3/8, 1/2, 1-1/16 in), [marble saddles](https://dgfloors.com/marble-door-threshold/) (5/8 or 3/4 in thick;
usually partly sunk between floors, so the real lip is often lower), and the
[ADA limits](https://www.corada.com/documents/guide-to-the-ada-standards/thresholds-404-2-5): 1/2 in new, 3/4 in
existing, bevelled 1:2 above 1/4 in. Homes don't have to follow those limits. The 1/4 in strip is a typical size I
assumed, and the side slopes of the wooden ones are guesses.

## Our own base

[Our own base](../../robot/cad/mast/README.md) has 168 mm wheels and weighs 74 kg (163 lb). Here it carries the earlier robot's arms. `python crossings.py own`, one run a case, seconds of computing each:

| Motors give, each | Tallest square edge forwards at 0.3 m/s | at 0.1 m/s | backwards at 0.3 m/s |
| --- | --- | --- | --- |
| 5 N·m | 13 mm | 0 | 16 |
| 7.5 N·m | 17 | 10 | 18 |
| 10 N·m | 21 | 14 | 19 |

| Threshold | 5 N·m | 7.5 N·m | 10 N·m |
| --- | --- | --- | --- |
| transition strip 1/4 in, oak saddle 3/8 in | stuck at 0.1 m/s | yes | yes |
| oak saddle 1/2 in, ADA bevelled 1/2 in | stuck at 0.1 m/s | stuck at 0.1 m/s | yes |
| ADA bevelled 3/4 in | stuck forwards | stuck at 0.1 m/s | yes |
| marble 5/8 in, square edge | stuck forwards | stuck at 0.1 m/s | stuck at 0.1 m/s |
| marble 3/4 in, square edge | stuck | stuck | stuck at 0.1 m/s |
| exterior oak 1-1/16 in | stuck | stuck | stuck |

"Yes" is forwards at both speeds and backwards. It climbs less than `front_170` below because its motors are weaker and it is heavier.

## Tallest square edge, mm

tall_onepost: tallest square edge crossed, mm
| Base | 0.1 m/s | 0.3 m/s | 0.5 m/s | backwards 0.1 | backwards 0.3 |
| --- | --- | --- | --- | --- | --- |
| stock | 12 | 17 | 20 | 15 | 27 |
| casters | 12 | 17 | 20 | 14 | 26 |
| axle | 12 | 18 | 19 | 14 | 26 |
| both | 12 | 18 | 20 | 14 | 26 |
| both_8in | 13 | 18 | 20 | 14 | 27 |
| front_170 | 16 | 27 | 29 | 18 | 33 |
| front_170_both | 16 | 27 | 30 | 18 | 32 |


pitch_onepost: tallest square edge crossed, mm
| Base | 0.1 m/s | 0.3 m/s | 0.5 m/s | backwards 0.1 | backwards 0.3 |
| --- | --- | --- | --- | --- | --- |
| stock | 12 | 20 | 21 | 15 | 24 |
| casters | 13 | 20 | 21 | 15 | 27 |
| axle | 13 | 20 | 22 | 15 | 23 |
| both | 13 | 19 | 22 | 15 | 28 |
| both_8in | 14 | 20 | 21 | 15 | 29 |
| front_170 | 17 | 27 | 32 | 19 | 31 |
| front_170_both | 16 | 24 | 32 | 18 | 33 |

Backwards at 0.3 m/s looks better than forwards, but I haven't checked why, so don't rely on it.

With other guesses (0.2 m/s):

tall_onepost: tallest square edge crossed forwards at 0.2 m/s, mm
| Case | stock | both | front_170 |
| --- | --- | --- | --- |
| as assumed | 15 | 15 | 20 |
| slippery (grip 0.5) | 13 | 13 | 16 |
| grippy (grip 0.9) | 16 | 15 | 24 |
| motors 4 N·m | 10 | 9 | 10 |
| motors 12 N·m | 17 | 17 | 19 |
| light cargo | 16 | 17 | 22 |
| cargo 10 cm further back | 16 | 16 | 21 |


pitch_onepost: tallest square edge crossed forwards at 0.2 m/s, mm
| Case | stock | both | front_170 |
| --- | --- | --- | --- |
| as assumed | 16 | 16 | 20 |
| slippery (grip 0.5) | 13 | 13 | 15 |
| grippy (grip 0.9) | 18 | 16 | 23 |
| motors 4 N·m | 11 | 10 | 10 |
| motors 12 N·m | 17 | 17 | 19 |
| light cargo | 18 | 18 | 22 |
| cargo 10 cm further back | 17 | 17 | 21 |

The motor's peak torque matters most. 7 N·m is published for [a similar 5.5 in hub motor](https://aifitlab.com/products/secure-hub-motor),
not for AhaRobot's own HB-139, whose torque I couldn't find. At 4 N·m the limit falls to about 10 mm.

## Rugs and carpet

Each cell: whether it gets onto the rug, the steady torque each front motor needs, and how much of the
turning speed it reaches when asked to turn on the spot.

tall_onepost: gets onto it at 0.3 m/s?; steady torque per front wheel; share of the turning speed asked for
| Rug | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| low pile, no pad (1/4 in) | ok; 1.9 N·m; turns at 88% | ok; 1.8 N·m; turns at 94% | ok; 1.9 N·m; turns at 96% | ok; 1.8 N·m; turns at 87% |
| medium pile and pad (3/4 in) | ok; 3.4 N·m; turns at 47% | ok; 3.3 N·m; turns at 51% | ok; 3.4 N·m; turns at 46% | ok; 3.3 N·m; turns at 50% |
| high pile and pad (1 in) | ok; 4.5 N·m; turns at 22% | ok; 4.3 N·m; turns at 19% | ok; 4.5 N·m; turns at 16% | ok; 4.3 N·m; turns at 16% |
| shag and pad (1-3/4 in) | ok; 6.4 N·m; turns at 15% | ok; 6.2 N·m; turns at 14% | ok; 6.4 N·m; turns at 12% | ok; 6.2 N·m; turns at 14% |


pitch_onepost: gets onto it at 0.3 m/s?; steady torque per front wheel; share of the turning speed asked for
| Rug | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| low pile, no pad (1/4 in) | ok; 1.9 N·m; turns at 93% | ok; 1.8 N·m; turns at 97% | ok; 1.9 N·m; turns at 91% | ok; 1.8 N·m; turns at 87% |
| medium pile and pad (3/4 in) | ok; 3.4 N·m; turns at 48% | ok; 3.3 N·m; turns at 51% | ok; 3.4 N·m; turns at 46% | ok; 3.3 N·m; turns at 50% |
| high pile and pad (1 in) | ok; 4.5 N·m; turns at 24% | ok; 4.3 N·m; turns at 19% | ok; 4.5 N·m; turns at 15% | ok; 4.3 N·m; turns at 15% |
| shag and pad (1-3/4 in) | ok; 6.4 N·m; turns at 15% | ok; 6.2 N·m; turns at 14% | ok; 6.4 N·m; turns at 12% | ok; 6.2 N·m; turns at 14% |

**These are worst cases.** The drag assumes a pile that never springs back: 0.75 x sqrt(sink / wheel
diameter). Real carpet returns some of that energy. Commercial carpet measured with full-size wheelchair
wheels gave [about 0.02](https://www.resna.org/sites/default/files/conference/2018/wheelchair_seating/Dickey.html),
where this formula gives 0.09 for the low pile. How far the wheels sink (2, 8, 14 and 30 mm) is a guess.

- The similar motor is rated for 3.5 N·m continuously. Medium pile with a pad is about at that limit, and
  thicker rugs are above it, so the motors could overheat there if the drag is this high.
- Turning on the spot is harder than driving, because the casters have to swing sideways. On thick rugs,
  drive through and turn on hard floor.
- Loose rugs that bunch up, tassels and cables aren't simulated.

[Pile heights](https://schoolhouse.com/blogs/how-to/rug-pile-height-guide): low under 1/4 in, medium 1/4 to 1/2 in,
high 1/2 to 3/4 in. A [pad](https://wellwoven.com/rug-pads/guides/rug-pad-thickness) adds about 1/4 in.
The shag height is my assumption.

## Uneven floor

tall_onepost: parked with one wheel on a bump: least load on a front wheel (N); lean; hand moves
| Bump | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| 6 mm under a front wheel | 68 N (15 lbf); 0.7°; 3 mm | 96 N (22 lbf); 0.7°; 2 mm | 177 N (40 lbf); 0.8°; 2 mm | 178 N (40 lbf); 0.8°; 2 mm |
| 6 mm under a caster | 118 N (27 lbf); 0.6°; 6 mm | 147 N (33 lbf); 0.5°; 4 mm | 196 N (44 lbf); 0.3°; 4 mm | 196 N (44 lbf); 0.3°; 4 mm |
| 10 mm under a front wheel | 69 N (16 lbf); 1.2°; 18 mm | 99 N (22 lbf); 1.2°; 9 mm | 180 N (40 lbf); 1.4°; 2 mm | 181 N (41 lbf); 1.4°; 2 mm |
| 10 mm under a caster | 101 N (23 lbf); 1.0°; 24 mm | 136 N (31 lbf); 0.9°; 14 mm | 196 N (44 lbf); 0.5°; 8 mm | 197 N (44 lbf); 0.5°; 7 mm |
| 15 mm under a front wheel | 78 N (18 lbf); 1.8°; 46 mm | 105 N (24 lbf); 1.8°; 30 mm | 185 N (42 lbf); 2.1°; 5 mm | 185 N (42 lbf); 2.1°; 5 mm |
| 15 mm under a caster | 103 N (23 lbf); 1.6°; 45 mm | 134 N (30 lbf); 1.4°; 32 mm | 198 N (45 lbf); 0.7°; 17 mm | 198 N (45 lbf); 0.8°; 15 mm |

| Driving over | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| 3/8 in saddle, left wheels only | ok; lean 1.3°; turned 1°; hand 8 mm | ok; lean 1.3°; turned 1°; hand 10 mm | ok; lean 1.6°; turned 1°; hand 9 mm | ok; lean 1.6°; turned 1°; hand 11 mm |
| 11 mm rug edge, left wheels only | ok; lean 1.5°; turned 2°; hand 16 mm | ok; lean 1.5°; turned 3°; hand 18 mm | ok; lean 1.7°; turned 5°; hand 35 mm | ok; lean 1.7°; turned 4°; hand 32 mm |


pitch_onepost: parked with one wheel on a bump: least load on a front wheel (N); lean; hand moves
| Bump | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| 6 mm under a front wheel | 55 N (12 lbf); 0.7°; 2 mm | 82 N (18 lbf); 0.7°; 2 mm | 164 N (37 lbf); 0.8°; 2 mm | 165 N (37 lbf); 0.8°; 2 mm |
| 6 mm under a caster | 104 N (23 lbf); 0.6°; 2 mm | 133 N (30 lbf); 0.5°; 2 mm | 182 N (41 lbf); 0.3°; 2 mm | 183 N (41 lbf); 0.3°; 2 mm |
| 10 mm under a front wheel | 54 N (12 lbf); 1.2°; 8 mm | 85 N (19 lbf); 1.2°; 5 mm | 167 N (38 lbf); 1.4°; 2 mm | 168 N (38 lbf); 1.4°; 2 mm |
| 10 mm under a caster | 89 N (20 lbf); 1.0°; 9 mm | 125 N (28 lbf); 0.9°; 5 mm | 183 N (41 lbf); 0.5°; 3 mm | 184 N (41 lbf); 0.5°; 3 mm |
| 15 mm under a front wheel | 71 N (16 lbf); 1.8°; 16 mm | 90 N (20 lbf); 1.8°; 12 mm | 171 N (38 lbf); 2.1°; 4 mm | 172 N (39 lbf); 2.1°; 4 mm |
| 15 mm under a caster | 92 N (21 lbf); 1.6°; 15 mm | 120 N (27 lbf); 1.4°; 12 mm | 184 N (41 lbf); 0.8°; 7 mm | 185 N (42 lbf); 0.8°; 7 mm |

| Driving over | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| 3/8 in saddle, left wheels only | ok; lean 1.2°; turned 1°; hand 4 mm | ok; lean 1.2°; turned 1°; hand 5 mm | ok; lean 1.4°; turned 1°; hand 5 mm | ok; lean 1.4°; turned 1°; hand 4 mm |
| 11 mm rug edge, left wheels only | ok; lean 1.5°; turned 2°; hand 6 mm | ok; lean 1.5°; turned 2°; hand 6 mm | ok; lean 1.6°; turned 5°; hand 16 mm | ok; lean 1.6°; turned 4°; hand 14 mm |

## Tipping

Slope at which a wheel first lifts
| Robot | Lifts at | stock, forwards | stock, sideways | stock, backwards | both, forwards | both, sideways | both, backwards |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tall | 0.0 m | 30° | 29° | 28° | 41° | 29° | 27° |
| tall | 1.0 m | 22° | 25° | 27° | 33° | 24° | 27° |
| tall_onepost | 0.0 m | 29° | 27° | 27° | 40° | 28° | 26° |
| tall_onepost | 1.0 m | 20° | 22° | 27° | 25° | 22° | 26° |
| pitch | 0.0 m | 39° | 34° | 29° | 43° | 32° | 28° |
| pitch | 1.0 m | 23° | 26° | 29° | 35° | 24° | 28° |
| pitch_onepost | 0.0 m | 30° | 31° | 28° | 42° | 30° | 27° |
| pitch_onepost | 1.0 m | 21° | 23° | 28° | 26° | 21° | 27° |

| Robot | Base | Lifts at | 1/2 in threshold at 0.5 m/s | Lean |
| --- | --- | --- | --- | --- |
| tall_onepost | stock | 0.0 m | ok | 1.7° |
| tall_onepost | stock | 1.0 m | ok | 1.8° |
| tall_onepost | casters | 0.0 m | ok | 1.3° |
| tall_onepost | casters | 1.0 m | ok | 1.5° |
| tall_onepost | axle | 0.0 m | ok | 1.4° |
| tall_onepost | axle | 1.0 m | ok | 1.5° |
| tall_onepost | both | 0.0 m | ok | 1.4° |
| tall_onepost | both | 1.0 m | ok | 1.5° |
| pitch_onepost | stock | 0.0 m | ok | 1.6° |
| pitch_onepost | stock | 1.0 m | ok | 1.9° |
| pitch_onepost | casters | 0.0 m | ok | 1.3° |
| pitch_onepost | casters | 1.0 m | ok | 1.5° |
| pitch_onepost | axle | 0.0 m | ok | 1.3° |
| pitch_onepost | axle | 1.0 m | ok | 1.5° |
| pitch_onepost | both | 0.0 m | ok | 1.3° |
| pitch_onepost | both | 1.0 m | ok | 1.5° |

Thresholds lean the robot by 1 to 4 degrees, far from these limits. Hands are empty and arms are in the
ready pose. Reaching far out with a load, and hard braking, are worse and aren't covered here.

## What the model assumes

- Measured in the upstream CAD: wheel sizes, where the wheels are, frame underside 147 mm up, and front forks
  48 mm up (so the frame doesn't touch any of these thresholds).
- Weight: the published 51 kg (112 lb) for the stock robot. The battery, computer and power station (22.5 kg / 49.6 lb) sit
  25 cm behind the front axle and 30 cm up, which is a guess. `tall` gets 4 kg (8.8 lb) more for the longer lift.
- Guesses: grip 0.7, tyre and frame stiffness, rigid bumps. The air-filled 8 in casters are only softer
  up and down, not wrapping around an edge.
- On 2027-01-01 the pivoting axle's casters moved 3.6 cm inwards on each side, to make the base narrower. The uneven floor and tipping tables
  were run again with that; the thresholds and rugs weren't.
- The axle stops after 4 degrees each way (rubber stops). The casters sit 10 cm further back than
  now, as in the [bracket design](../../robot/cad/rear_axle/README.md).
- `tests/test_base_rolling.py` checks the weight and the rolling drag against a hand calculation.
