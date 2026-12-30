# Mopping with a Swiffer WetJet: input needed and time taken

Asked for by Tom on 2026-12-30 at 02:01 UTC, as one of six new tasks. Simulation only.
How it works and how to run it: [sim/mopping/README.md](../../sim/mopping/README.md).

## Input needed from Tom

| Time (UTC) | Question | Answer |
| --- | --- | --- |
| | None asked | |

## Time

| Time (UTC) | After | What |
| --- | --- | --- |
| 02:01 | 0:00 | Asked |
| about 02:15 | 0:14 | Furnished room and route planner on main |
| 02:46 | 0:45 | **First plausible solution, on both `tall_onepost` and `pitch_onepost`**: picks the mop up, sprays, mops one spot (about 1 m2), hangs it back up; all five final checks pass |
| 03:26 | 1:25 | First whole-room run ended and failed: 70% of the planned floor, wheels on sprayed floor, the button arm hit the mop |
| 04:10 | 2:09 | First whole room mopped (`pitch_onepost`, layout 0): 97% of the planned floor, wheels dry, mop hung up; the arm still brushed the base and the wall beside the door |
| 05:16 | 3:15 | First whole room with every check passed (`tall_onepost`, layout 1). `pitch_onepost` still leaned its wrist on the tilted handle, and its button arm once hit the camera head |
| 06:08 | 4:07 | Whole room, layout 0, every check passed on both robots with the same code |
| 06:18 | 4:17 | **Both layouts on both robots, every check passed, same code** |

## Results

The last whole-room runs, all with the same code, one round per room:

| Robot | Layout | Of the planned floor | Of all open floor | Spots | Robot time | Checks passed |
| --- | --- | --- | --- | --- | --- | --- |
| `tall_onepost` | 0 | 95.9% | 54.3% | 19 | 39 min | 5 of 5 |
| `pitch_onepost` | 0 | 96.9% | 56.7% | 20 | 40 min | 5 of 5 |
| `tall_onepost` | 1 | 96.3% | 53.0% | 29 | 60 min | 5 of 5 |
| `pitch_onepost` | 1 | 98.0% | 53.5% | 20 | 47 min | 5 of 5 |

The checks: at least 90% of the planned floor mopped, no wheel on wet floor, mop back in its holder,
the robot does not touch itself, and it touches nothing it should not.

- **Coverage is the weak point.** About 65% of the open floor (14.8 and 16.3 m2) can be reached at
  all, and one round from the far end to the doorway plans 50 to 53% of it.
- **It is slow:** 39 to 60 minutes for 8 to 9 m2.
- Spray lands directly on less than half of the mopped floor, and a few spots beside furniture get none:
  there the pad only wipes with the liquid it already holds.

Videos (60x speed) are in the project files under `home-robotics-sim/mopping/`.

## Choices made without asking

- The mop leans in an open fork on the hall wall beside the doorway. How Tom stores it is not known.
- The spray button is on the upper face of the grip, where a thumb would be. It started on the
  lower face, where the pitch arm could not reach it. The listings only say "on the handle".
- 8 N to press the button, 4 mm of travel, pad friction 0.45, and how the weight is spread are guesses.
  Length (46 in), head (11 x 5 in), and spray reach (about 48 cm) come from shop listings and reviews.
- One round, from the far end to the doorway. A second round after the floor dries is possible
  (`rounds=2`); on paper it adds about 4% of the open floor. Not run yet.
- Chairs stay where they are. Under the dining table and between its chairs is most of what is missed.
- The floor map, furniture and walls are known beforehand.
- The handle may rest against the palm of the hand that holds it; that does not count as a stray contact.
- The right hand holds the mop and the left presses the button.

## Still faked

- Water is a mark on 5 cm floor cells: sprayed where the nozzle points while the button is down,
  mopped where the pad lies flat and presses. No puddles, streaks, dirt, or pad getting full.
- Where the mop head, its foot and the furniture are comes from the simulator. On a robot the head
  camera has to see the mop head to steer it.
- The base does not drift, and its wheels do not slip or leave tracks.
- The spray can go up to about 20 cm past the end of the strokes, so it may wet furniture feet.

## Useful to know from Tom, when convenient

1. A photo of the grip with its button, and of how the mop is stored.
2. Whether chairs may be moved out of the way first.
