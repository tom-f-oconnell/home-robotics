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
  threshold with 1:2 bevels. Square edges of about 12 mm at 0.1 m/s and 18 mm at 0.3 m/s. Results
  move by 1 to 3 mm with small changes, so don't plan on more than about 12 mm without a ramp.
- **What the pivoting axle does help with:** grip on uneven floor. Standing with one front wheel on
  a 10 mm bump, the lighter front wheel keeps about 165 to 175 N instead of 60 to 70 N. It also got
  over a 5/8 in square edge at 30 degrees with `tall`, where the published base stuck.
- **What it costs:** up to about 2 degrees less sideways slope before a wheel lifts, slightly more
  lean on one-sided bumps, and a longer tail (turning circle about 1.4 m instead of 1.23 m).
- **What does climb more:** bigger, stronger front motors (170 mm, 18 N·m), about 23 to 28 mm square
  at 0.3 m/s. Stronger motors alone don't: at 12 N·m the small wheels run out of grip.
- **Carpet:** drag, not the edge, is the issue, and casters change it by only about 3%. See below.

## Run it

```bash
python sim/base_rolling/crossings.py thresholds   # or square, rugs, uneven, tipping, sensitivity
```

Each takes from 5 seconds to about a minute and a quarter on 4 CPU cores.

`tall` is modification 1 and `pitch` is modification 2. Bases: `stock`; `casters` (6 in, on a solid
beam); `axle` (stock casters on a pivoting beam); `both`; `both_8in` (8 in air-filled, pivoting);
`front_170` (6.5 in hub motors in front) and `front_170_both`, for comparison only.

## Real thresholds

Four tries each: 0.3 m/s, 0.1 m/s, at 30 degrees, and backwards. "Yes" means all four worked, and
anything listed is the try that failed.

tall: crossed forwards, slowly, at 30 degrees and backwards?
| Threshold | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| transition strip, 1/4 in | yes (lean 1.1°) | yes (lean 0.9°) | yes (lean 1.2°) | yes (lean 1.2°) |
| oak saddle, 3/8 in | yes (lean 1.6°) | yes (lean 1.3°) | yes (lean 1.5°) | yes (lean 1.5°) |
| oak saddle, 1/2 in | yes (lean 2.0°) | yes (lean 1.7°) | yes (lean 1.9°) | yes (lean 1.9°) |
| ADA bevelled, 1/2 in | yes (lean 1.9°) | yes (lean 1.6°) | yes (lean 1.9°) | yes (lean 1.9°) |
| marble, square edge, 5/8 in | slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 2.2°) | slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 1.9°) | slowly (0.1 m/s): stuck (lean 3.1°) | slowly (0.1 m/s): stuck (lean 3.1°) |
| ADA bevelled, 3/4 in (older homes) | yes (lean 2.6°) | yes (lean 2.5°) | yes (lean 2.8°) | yes (lean 2.8°) |
| marble, square edge, 3/4 in | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 2.6°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 2.3°) | forwards: stuck; slowly (0.1 m/s): stuck (lean 3.8°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 2.3°) |
| exterior oak, 1-1/16 in | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.6°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.2°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.1°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.2°) |


pitch: crossed forwards, slowly, at 30 degrees and backwards?
| Threshold | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| transition strip, 1/4 in | yes (lean 0.9°) | yes (lean 0.8°) | yes (lean 1.0°) | yes (lean 1.0°) |
| oak saddle, 3/8 in | yes (lean 1.3°) | yes (lean 1.2°) | yes (lean 1.4°) | yes (lean 1.4°) |
| oak saddle, 1/2 in | yes (lean 1.8°) | yes (lean 1.7°) | yes (lean 1.9°) | yes (lean 1.9°) |
| ADA bevelled, 1/2 in | yes (lean 1.7°) | yes (lean 1.7°) | yes (lean 1.9°) | yes (lean 1.9°) |
| marble, square edge, 5/8 in | slowly (0.1 m/s): stuck (lean 2.2°) | slowly (0.1 m/s): stuck (lean 2.3°) | slowly (0.1 m/s): stuck (lean 2.5°) | slowly (0.1 m/s): stuck (lean 2.6°) |
| ADA bevelled, 3/4 in (older homes) | yes (lean 2.6°) | yes (lean 2.5°) | yes (lean 2.8°) | yes (lean 2.8°) |
| marble, square edge, 3/4 in | slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 2.6°) | slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 2.3°) | slowly (0.1 m/s): stuck (lean 3.1°) | slowly (0.1 m/s): stuck (lean 3.1°) |
| exterior oak, 1-1/16 in | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.6°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.2°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.1°) | forwards: stuck; slowly (0.1 m/s): stuck; at 30 degrees: stuck (lean 3.2°) |

Heights: [Frost King oak saddles](https://www.frostking.com/products/door-sweeps-door-bottoms-door-thresholds/clear-oak-interior-saddle-thresholds)
(3/8, 1/2, 1-1/16 in), [marble saddles](https://dgfloors.com/marble-door-threshold/) (5/8 or 3/4 in thick;
usually partly sunk between floors, so the real lip is often lower), and the
[ADA limits](https://www.corada.com/documents/guide-to-the-ada-standards/thresholds-404-2-5): 1/2 in new, 3/4 in
existing, bevelled 1:2 above 1/4 in. Homes don't have to follow those limits. The 1/4 in strip is a typical size I
assumed, and the side slopes of the wooden ones are guesses.

## Tallest square edge, mm

tall: tallest square edge crossed, mm
| Base | 0.1 m/s | 0.3 m/s | 0.5 m/s | backwards 0.1 | backwards 0.3 |
| --- | --- | --- | --- | --- | --- |
| stock | 12 | 18 | 20 | 15 | 28 |
| casters | 12 | 18 | 20 | 14 | 27 |
| axle | 13 | 18 | 20 | 14 | 27 |
| both | 12 | 18 | 20 | 14 | 27 |
| both_8in | 13 | 18 | 20 | 15 | 27 |
| front_170 | 16 | 28 | 30 | 18 | 33 |
| front_170_both | 16 | 27 | 30 | 18 | 32 |


pitch: tallest square edge crossed, mm
| Base | 0.1 m/s | 0.3 m/s | 0.5 m/s | backwards 0.1 | backwards 0.3 |
| --- | --- | --- | --- | --- | --- |
| stock | 13 | 21 | 23 | 14 | 22 |
| casters | 13 | 19 | 23 | 15 | 28 |
| axle | 13 | 19 | 23 | 15 | 24 |
| both | 13 | 19 | 23 | 15 | 28 |
| both_8in | 13 | 19 | 22 | 15 | 29 |
| front_170 | 17 | 23 | 33 | 19 | 27 |
| front_170_both | 17 | 24 | 32 | 18 | 33 |

Backwards at 0.3 m/s looks better than forwards, but I haven't checked why, so don't rely on it.

With other guesses (0.2 m/s):

tall: tallest square edge crossed forwards at 0.2 m/s, mm
| Case | stock | both | front_170 |
| --- | --- | --- | --- |
| as assumed | 16 | 15 | 20 |
| slippery (grip 0.5) | 13 | 13 | 15 |
| grippy (grip 0.9) | 17 | 16 | 23 |
| motors 4 N·m | 10 | 9 | 10 |
| motors 12 N·m | 17 | 17 | 19 |
| light cargo | 17 | 18 | 23 |
| cargo 10 cm further back | 17 | 16 | 21 |


pitch: tallest square edge crossed forwards at 0.2 m/s, mm
| Case | stock | both | front_170 |
| --- | --- | --- | --- |
| as assumed | 16 | 17 | 21 |
| slippery (grip 0.5) | 13 | 13 | 15 |
| grippy (grip 0.9) | 18 | 17 | 24 |
| motors 4 N·m | 11 | 10 | 11 |
| motors 12 N·m | 17 | 17 | 19 |
| light cargo | 18 | 18 | 21 |
| cargo 10 cm further back | 18 | 17 | 21 |

The motor's peak torque matters most. 7 N·m is published for [a similar 5.5 in hub motor](https://aifitlab.com/products/secure-hub-motor),
not for AhaRobot's own HB-139, whose torque I couldn't find. At 4 N·m the limit falls to about 10 mm.

## Rugs and carpet

Each cell: whether it gets onto the rug, the steady torque each front motor needs, and how much of the
turning speed it reaches when asked to turn on the spot.

tall: gets onto it at 0.3 m/s?; steady torque per front wheel; share of the turning speed asked for
| Rug | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| low pile, no pad (1/4 in) | ok; 1.9 N·m; turns at 95% | ok; 1.8 N·m; turns at 97% | ok; 1.9 N·m; turns at 84% | ok; 1.8 N·m; turns at 91% |
| medium pile and pad (3/4 in) | ok; 3.4 N·m; turns at 48% | ok; 3.3 N·m; turns at 52% | ok; 3.4 N·m; turns at 49% | ok; 3.3 N·m; turns at 53% |
| high pile and pad (1 in) | ok; 4.5 N·m; turns at 23% | ok; 4.3 N·m; turns at 21% | ok; 4.5 N·m; turns at 15% | ok; 4.3 N·m; turns at 16% |
| shag and pad (1-3/4 in) | ok; 6.4 N·m; turns at 15% | ok; 6.2 N·m; turns at 15% | ok; 6.4 N·m; turns at 13% | ok; 6.2 N·m; turns at 15% |


pitch: gets onto it at 0.3 m/s?; steady torque per front wheel; share of the turning speed asked for
| Rug | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| low pile, no pad (1/4 in) | ok; 1.9 N·m; turns at 93% | ok; 1.8 N·m; turns at 94% | ok; 1.9 N·m; turns at 86% | ok; 1.8 N·m; turns at 89% |
| medium pile and pad (3/4 in) | ok; 3.4 N·m; turns at 48% | ok; 3.3 N·m; turns at 52% | ok; 3.4 N·m; turns at 48% | ok; 3.3 N·m; turns at 52% |
| high pile and pad (1 in) | ok; 4.5 N·m; turns at 27% | ok; 4.3 N·m; turns at 21% | ok; 4.5 N·m; turns at 15% | ok; 4.3 N·m; turns at 16% |
| shag and pad (1-3/4 in) | ok; 6.4 N·m; turns at 15% | ok; 6.2 N·m; turns at 15% | ok; 6.4 N·m; turns at 13% | ok; 6.2 N·m; turns at 15% |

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

tall: parked with one wheel on a bump: least load on a front wheel (N); lean; hand moves
| Bump | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| 6 mm under a front wheel | 69 N; 0.7°; 3 mm | 89 N; 0.7°; 3 mm | 173 N; 0.8°; 1 mm | 174 N; 0.8°; 1 mm |
| 6 mm under a caster | 111 N; 0.6°; 5 mm | 131 N; 0.5°; 4 mm | 188 N; 0.3°; 3 mm | 188 N; 0.3°; 3 mm |
| 10 mm under a front wheel | 70 N; 1.2°; 16 mm | 92 N; 1.2°; 11 mm | 176 N; 1.4°; 0 mm | 177 N; 1.4°; 2 mm |
| 10 mm under a caster | 92 N; 1.0°; 24 mm | 120 N; 0.9°; 16 mm | 188 N; 0.5°; 6 mm | 189 N; 0.5°; 5 mm |
| 15 mm under a front wheel | 75 N; 1.8°; 50 mm | 104 N; 1.8°; 27 mm | 180 N; 2.1°; 10 mm | 181 N; 2.1°; 8 mm |
| 15 mm under a caster | 95 N; 1.6°; 48 mm | 113 N; 1.4°; 39 mm | 188 N; 0.8°; 12 mm | 189 N; 0.8°; 10 mm |

| Driving over | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| 3/8 in saddle, left wheels only | ok; lean 1.3°; turned 0°; hand 8 mm | ok; lean 1.3°; turned 1°; hand 9 mm | ok; lean 1.6°; turned 2°; hand 16 mm | ok; lean 1.5°; turned 2°; hand 15 mm |
| 11 mm rug edge, left wheels only | ok; lean 1.5°; turned 2°; hand 15 mm | ok; lean 1.5°; turned 2°; hand 16 mm | ok; lean 1.7°; turned 4°; hand 32 mm | ok; lean 1.7°; turned 4°; hand 28 mm |


pitch: parked with one wheel on a bump: least load on a front wheel (N); lean; hand moves
| Bump | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| 6 mm under a front wheel | 55 N; 0.7°; 2 mm | 76 N; 0.7°; 2 mm | 161 N; 0.8°; 1 mm | 162 N; 0.8°; 1 mm |
| 6 mm under a caster | 96 N; 0.6°; 2 mm | 116 N; 0.5°; 2 mm | 175 N; 0.3°; 1 mm | 176 N; 0.3°; 1 mm |
| 10 mm under a front wheel | 58 N; 1.2°; 6 mm | 79 N; 1.2°; 4 mm | 163 N; 1.4°; 2 mm | 164 N; 1.4°; 2 mm |
| 10 mm under a caster | 85 N; 1.0°; 7 mm | 111 N; 0.9°; 5 mm | 175 N; 0.5°; 2 mm | 176 N; 0.5°; 2 mm |
| 15 mm under a front wheel | 61 N; 1.8°; 16 mm | 86 N; 1.8°; 11 mm | 167 N; 2.1°; 3 mm | 167 N; 2.1°; 3 mm |
| 15 mm under a caster | 75 N; 1.6°; 18 mm | 102 N; 1.4°; 12 mm | 175 N; 0.8°; 5 mm | 176 N; 0.8°; 5 mm |

| Driving over | stock | casters | axle | both |
| --- | --- | --- | --- | --- |
| 3/8 in saddle, left wheels only | ok; lean 1.2°; turned 1°; hand 5 mm | ok; lean 1.2°; turned 2°; hand 6 mm | ok; lean 1.4°; turned 2°; hand 6 mm | ok; lean 1.4°; turned 2°; hand 5 mm |
| 11 mm rug edge, left wheels only | ok; lean 1.5°; turned 2°; hand 6 mm | ok; lean 1.5°; turned 2°; hand 6 mm | ok; lean 1.7°; turned 5°; hand 15 mm | ok; lean 1.7°; turned 4°; hand 13 mm |

## Tipping

Slope at which a wheel first lifts
| Robot | Lifts at | stock, forwards | stock, sideways | stock, backwards | both, forwards | both, sideways | both, backwards |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tall | 0.0 m | 30° | 29° | 28° | 38° | 29° | 27° |
| tall | 1.0 m | 22° | 25° | 27° | 22° | 23° | 27° |
| tall_riser | 0.0 m | 30° | 28° | 27° | 34° | 27° | 27° |
| tall_riser | 1.0 m | 21° | 23° | 27° | 21° | 22° | 27° |
| pitch | 0.0 m | 39° | 34° | 29° | 44° | 32° | 28° |
| pitch | 1.0 m | 23° | 26° | 29° | 26° | 24° | 28° |
| pitch_riser | 0.0 m | 35° | 31° | 29° | 41° | 29° | 29° |
| pitch_riser | 1.0 m | 22° | 24° | 29° | 22° | 22° | 28° |

| Robot | Base | Lifts at | 1/2 in threshold at 0.5 m/s | Lean |
| --- | --- | --- | --- | --- |
| tall | stock | 0.0 m | ok | 1.6° |
| tall | stock | 1.0 m | ok | 1.8° |
| tall | casters | 0.0 m | ok | 1.4° |
| tall | casters | 1.0 m | ok | 1.5° |
| tall | axle | 0.0 m | ok | 1.4° |
| tall | axle | 1.0 m | ok | 1.5° |
| tall | both | 0.0 m | ok | 1.4° |
| tall | both | 1.0 m | ok | 1.5° |
| pitch | stock | 0.0 m | ok | 1.5° |
| pitch | stock | 1.0 m | ok | 1.8° |
| pitch | casters | 0.0 m | ok | 1.3° |
| pitch | casters | 1.0 m | ok | 1.5° |
| pitch | axle | 0.0 m | ok | 1.3° |
| pitch | axle | 1.0 m | ok | 1.5° |
| pitch | both | 0.0 m | ok | 1.3° |
| pitch | both | 1.0 m | ok | 1.5° |

Thresholds lean the robot by 1 to 4 degrees, far from these limits. Hands are empty and arms are in the
ready pose. Reaching far out with a load, and hard braking, are worse and aren't covered here.

## What the model assumes

- Measured in the upstream CAD: wheel sizes, where the wheels are, frame underside 147 mm up, and front forks
  48 mm up (so the frame doesn't touch any of these thresholds).
- Weight: the published 51 kg for the stock robot. The battery, computer and power station (22.5 kg) sit
  25 cm behind the front axle and 30 cm up, which is a guess. `tall` gets 4 kg more for the longer lift.
- Guesses: grip 0.7, tyre and frame stiffness, rigid bumps. The air-filled 8 in casters are only softer
  up and down, not wrapping around an edge.
- The axle stops after 4 degrees each way (rubber stops). The beam sits 7 cm further back than the casters
  do now, because a 6 in caster is 189 mm tall and the frame's underside is at 147 mm.
- `tests/test_base_rolling.py` checks the weight and the rolling drag against a hand calculation.
