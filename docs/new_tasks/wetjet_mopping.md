# Mopping with a Swiffer WetJet: input needed and time taken

Asked for by Tom on 2026-12-30 at 02:01 UTC, as one of six new tasks. Simulation only.
How it works and how to run it: [sim/mopping/README.md](../../sim/mopping/README.md).

## Input needed from Tom

| Time (UTC) | Question | Answer |
| --- | --- | --- |
| | None asked up to the first working run | |

## Time

| Time (UTC) | After | What |
| --- | --- | --- |
| 02:01 | 0:00 | Asked |
| about 02:15 | 0:14 | Furnished room and route planner on main |
| 02:46 | 0:45 | **First plausible solution, on both `tall_onepost` and `pitch_onepost`**: picks the mop up, sprays, mops one spot (about 1 m2), hangs it back up; all five final checks pass |
| 03:26 | 1:25 | First whole-room run ended and failed: 70% of the planned floor, wheels on sprayed floor, the button arm hit the mop |
| 04:10 | 2:09 | First whole room mopped (`pitch_onepost`, layout 0): 97% of the planned floor, wheels dry, mop hung up; the arm still brushed the base and the wall beside the door |
| WHOLE | | WHOLETEXT |

## Results
RESULTS

A video of the 04:10 run and later ones are in the project files under `home-robotics-sim/mopping/`.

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
