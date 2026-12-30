# Playing with the cat (wand toy)

Simulation only, December 2026. Task: `homebot/tasks/play_with_cat.json`. The robot takes a wand
toy from a cabinet, drives to open floor, plays for about 90 s, ends on a catch, and puts the wand
away. No language model was called: Claude wrote the task and the skill by hand.

```bash
python -m homebot.run play_with_cat --robot tall_onepost --seeds 0      # or pitch_onepost
CAT_MOOD=grabby python -m homebot.run play_with_cat --robot tall_onepost --seeds 0
```

## Time and input

| | |
| --- | --- |
| Asked | 2026-12-30 02:01 UTC |
| Questions put to Tom | none |
| Input from Tom | the one-line request |
| First run passing all final checks | about 02:22 UTC (21 min), `tall_onepost`, bold cat; one step check on the rod's height still failed |
| First run passing every step and every final check | about 02:37 UTC (36 min), `pitch_onepost`, bold cat |
| End of the last round of runs | about 03:09 UTC (68 min) |

## Result

Six layouts per robot, one run each, same code. The cat's mood goes with the layout.

| Layout, cat | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| 0 playful | pass | pass |
| 1 bold (walks up to the robot, jumps at its hands) | string jerked, 17 N; rod pressed on the cat, 5.5 N | pass |
| 2 grabby (holds on and pulls with 12 N) | cat sat in the way, no play | string jerked, 23 N; wand put back crooked |
| 3 lazy | pass | pass |
| 4 playful | pass | string jerked, 18 N |
| 5 bold | cat stayed in the way, wand not put back | cat stayed at the hands, wand not put back |

6 of 12 pass everything, 3 per robot. In all 12 the base never touched the cat while moving and no
arm part touched it faster than 5 cm/s. The cat walking into the standing robot is allowed.
The limits (15 N in the string over 0.1 s, 5 N from the rod) are Claude's choice.

## Safety rules

- The base and arms slow down so that they can stop before a cat running at 3 m/s gets there
  (`homebot/animals.py`). The base stops with the cat within 70 cm, the arms with it within 35 cm. No sighting of the cat for
  0.6 s: nothing moves.
- During play the base stands still, the hand is at 84 cm and the rod's tip aims to stay above 45 cm.
- The toy moves away from the cat, not at it. With the cat at the robot, darting stops and the rod goes up.
- A pull is answered with slack. A pull that goes on for 6 s makes the hand let go.
- The wand goes back on the cabinet after play, because the string is a swallowing hazard. If the
  robot can't do that, a person has to: watch for this step failing.
- For now this should only run with a person in the room.

## What was learned

- Two fingers can't hold a bare round foam handle against a tugging cat: 2 N near the tip turned it
  64 degrees. A small printed clip on the handle cut that to 6 degrees at 5 N (`sim/household/cat_wand.py`).
  `CAT_WAND_CLIP=0` runs without it.
- The string is tied off at 60 cm. A longer one hung in the way of the hand, and is easier to get wrapped in.
- An elastic string would soften the jerks, but by hand calculation a stretched one could fling the 10 g toy
  back at several metres a second, so it was not used.
- The arm that swings up and down (`pitch_onepost`) swept through the cabinet when each pose was solved by itself. Two new robot
  calls fix that and are open to other tasks: `arm_line` (straight lines in one arm shape) and
  `arm_to` (a planned big move). `pick_tool(from_above=False)` and `put_back_tool(back=...)` use them.
- The wrist feels its own starts and stops about as strongly as a light tug, so it has to test for a held toy slowly.

## Still open

1. A cat that settles at the robot blocks the end of play. The robot waits, tries five times, then stops with the wand in its hand.
2. Hard tugs jerk the string. Options: a softer wrist, or a clip that opens (which leaves the cat with a loose toy).

## What is faked

- The cat is made up: a box that chases, pounces, holds and wanders by simple rules. Whether a real cat likes
  any of this, or is scared of the robot, is unknown.
- The string is only a length limit. It can't wrap round a paw or neck, which is the main real danger.
- The cat's position comes from the simulator, made worse with noise, delay and missed sightings. The wand's and toy's are exact.
- The wand is already extended, stands in a cup at a known place, and has the clip on.
- The simulated base has no brakes, so a tugging cat drags it up to 13 cm.

## Choices made instead of asking

| Choice | Why |
| --- | --- |
| Wand 1.02 m long, foam handle 3 cm thick | shop listing for a 40 in telescoping wand (Pet Fit For Life) for the length; the thickness is a guess |
| 90 s of play | keeps runs short; animal charities advise longer sessions |
| End on a catch, let the cat catch it regularly | common advice from animal charities |
| Printed clip on the handle | see above |
| Wand kept on a cabinet, out of the cat's reach | string hazard |
| Reuse the living room made for the mopping task | shared scenes |
