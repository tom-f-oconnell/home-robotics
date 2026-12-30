# Clearing the floor for a robot vacuum

Simulation only, December 2026. Task: `homebot/tasks/clear_floor.json`, scene and code map:
[sim/clear_floor](../../sim/clear_floor/README.md). The robot lists what lies on the floor, puts away
what has a home, sets the rest on a cabinet or table, waits outside while the vacuum runs, then puts
the rest back where it lay. No language model was called: Claude wrote the task and the skills by hand.

## Time and input

| | |
| --- | --- |
| Asked | 2026-12-30 02:01 UTC |
| Questions put to Tom | none |
| Input from Tom | the one-line request |
| First run that left the floor clear for the vacuum | 02:55 UTC (54 min), `tall_onepost`, room 0; two things were not put back right |
| First run passing every final check | 03:31 UTC (90 min), `tall_onepost`, room 1 |
| End of the last round of runs | 05:10 UTC (3 h 9 min) |

Most of the time went into three things that other tasks can now reuse: finding where to stand
quickly (`homebot/reach.py`), routes between furniture for a base that can't move sideways
(`homebot/nav.py`), and grasps worked out from a thing's shape (`homebot/skills/tidy.py`).

## Result

Six rooms per robot, nine loose things in each (six with a home, three without), one run each, same code.

| Room | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| 0 | ball back on the floor, its basket was blocked | ball left on the cabinet, way blocked |
| 1 | pass | pass |
| 2 | pass | pass |
| 3 | one sock out of reach, left on the floor | same sock; the base also bumped the bottle |
| 4 | cat's box not put back, one shoe not on its mat | cat's box not put back |
| 5 | upper arm leaned on the coffee table (61 N) | charger not put back |

| Over all 12 runs | |
| --- | --- |
| Pass every check | 4 (2 per robot) |
| Floor clear for the vacuum | 10 (5 per robot) |
| Things that ended up in their home | 67 of 72 |
| Things without a home back within 10 cm | 32 of 36 |
| Simulated time until the vacuum can start | 9 to 13 minutes |
| Whole task, without the vacuum's own time | 12 to 18 minutes |

The rooms were also used while fixing problems, so they are not a fresh test. The runs are of the code
at the commit "Clear the floor: keep what is set down clear of the base, don't back out over it".

## Choices made instead of asking

| Choice | Why |
| --- | --- |
| "Non organized" things are those without a home in the house tool list; they go back within 10 cm of where they lay | the likeliest reading of the request |
| Homes: hamper (socks, T-shirt), shoe mat, toy basket, coffee table (book, remote). No home: cat's toy mouse, cat's box, charger, bottle | ordinary guesses; Tom's real list goes in the house tool list |
| Things without a home wait on the side cabinet, or a table when it is full | no carrying tray needed |
| One thing at a time, nearest first | simplest; see next steps |
| The robot waits outside the doorway while the vacuum runs | it is in the vacuum's way too |
| A thing whose home can't be reached waits with the others and gets a second try once the floor is clear | things in the way of each other |

## What was learned

- Only the right hand gets to the floor on either robot (the left arm sits on its 45 cm post), so everything is done one-handed.
- A wrongly placed object looked like an arm fault: things held off-centre landed half a turn round,
  up to 20 cm from the aim. Checks after each step found it.
- A grasp that closes much further than the thing is wide has caught an edge or a cable. Rejecting
  those stopped the charger being dropped.
- The base needs a gap of about 70 cm. In tight rooms part of the floor is out of its reach: over the
  twelve rooms tried, it could serve 59% to 96% of the floor the vacuum covers. Things are only placed where it can reach.

## What is faked

- Where things are and their shapes come from the simulator. A real robot needs to spot and tell apart
  small things on the floor with its cameras, which is the main untested part.
- Socks and the T-shirt are chains of soft blocks, not cloth.
- The vacuum doesn't drive. The floor its body could cover is worked out on a grid, and "start" goes to a stand-in.
- Furniture, hamper and basket can't be pushed over.
- Nobody walks through, and there is no cat (its guard, `homebot/animals.py`, is not switched on here).

## Still open

1. Putting back is the weak half: things already put back block the way to the next spot or basket, which is behind most of the misses.
   Next: finish the things with a home first, then put back the farthest from the door first.
2. Slow, over a minute per thing. Carrying several at once on the tray (`sim/carrying_tray`) would help, but only the
   right hand reaches the floor and the tray is loaded by the left, so it needs a hand-over.
3. Things wider than 12 cm and flat (a large book, a magazine) can't be pinched from above. They would have to be slid or picked by an edge.
4. Round things on the cabinet can be knocked and roll off: a full bottle once rolled onto the base.
5. What it can't reach or grasp should be reported to a person before the vacuum starts. Now it is only listed in the run's report and the vacuum starts anyway.
