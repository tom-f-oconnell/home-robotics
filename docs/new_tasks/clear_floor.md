# Clearing the floor for a robot vacuum

<img src="../clips/clear_floor.webp" width="560" alt="The robot picks things up off the living room floor and later puts some back">

*`tall_onepost` clears a room, waits outside for the vacuum, and puts back what has no home. **Exact positions:** the simulator told it where things lay. The whole job is 12 to 18 simulated
minutes, shown in 22 seconds. This run passed every check; by camera it does less well ([results](#by-camera-2027-01-01)).*

Simulation only, December 2026. Task: `homebot/tasks/clear_floor.json`, scene and code map:
[sim/clear_floor](../../sim/clear_floor/README.md). The robot lists what lies on the floor, puts away
what has a home, sets the rest on a cabinet or table, waits outside while the vacuum runs, then puts
the rest back where it lay. No language model was called: Claude wrote the task and the skills by hand.

## Time and input

| | |
| --- | --- |
| Asked | 2026-12-30 02:01 UTC |
| Questions put to the user | none |
| Input from the user | the one-line request |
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
| 4 | cardboard box not put back, one shoe not on its mat | cardboard box not put back |
| 5 | upper arm leaned on the coffee table (61 N / 14 lbf) | charger not put back |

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

## Follow-up: the order of putting back

Separate from the times above. The coordinator asked for it (not the user), 05:14 UTC; no questions to the user. Ended 06:13 UTC.

What changed:

- `plan_put_back` orders the things before the first is fetched: those with a home first, while the floor is
  clear, then the ones that go back on the floor, from the far end towards the door. Before each choice it checks
  that a thing lying in its place would not cut off what is still to be fetched or put down.
- The final route is checked every 2 cm. The search checks every 12 cm, and the base brushed the cardboard box (16 N / 3.6 lbf) in between.
- A hanging cable that boxes the robot in is lifted higher; if it still can't be set down anywhere, its loose end may brush the table.
- Things on a surface get 10 cm between them if there is room. One shoe had pushed the other off its mat.
- What ended up somewhere unplanned is put back too.

Rooms 0, 4 and 5, second half replayed from the state the earlier runs had when the vacuum was done: all six passed
every check that the second half decides by the end of the fixing (before, five of the six left something not put back or not in its home).

Six rooms not used before (6 to 11), full runs, nine things each, before the last two changes in the list:

| Room | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| 6 | pass | toy mouse left on the cabinet: three slips pushed it to the back |
| 7 | pass | pass |
| 8 | pass | couldn't set the charger down, so two things stayed on the floor |
| 9 | pass | forearm leaned on the coffee table (11 N / 2.5 lbf) |
| 10 | pass | pass |
| 11 | ball not in its basket, charger left on the cabinet | ball not in its basket |

| Over these 12 runs | |
| --- | --- |
| Pass every check | 7 (5 `tall_onepost`, 2 `pitch_onepost`) |
| Floor clear for the vacuum | 11 |
| Things that ended up in their home | 68 of 72 |
| Things without a home back within 10 cm | 33 of 36 |

The five runs that failed were repeated with the last two changes. `pitch_onepost` in room 8 then passed, floor clear included; the
other four missed the same things again. The seven that had passed were not repeated with those changes.

In room 11 the toy basket stands in the corner beside the door wall, where neither robot's arm fits. That is
for the room to fix, not the robot. The rooms differ from 0 to 5, so the two tables don't compare like for like.

## By camera (2027-01-01)

Until now the simulator told the robot where each thing lay, its exact shape, which thing it was, and what the arms and
base had to keep clear of. With `HOMEBOT_EYES=1` it goes by its head camera instead:

1. It looks from the doorway, then drives to wherever most of the floor still unseen shows, until little is left. Spots where it
   saw something only once are looked at again, the ones most like a thing it still misses first.
2. `robot/vision/floor.py` draws the room as the robot's map has it, without loose things, and takes for a thing whatever isn't the
   floor's colour (shadows left out) or sticks up. The colour picture gives the outline, the camera pair the height.
3. Size and colour against the household's list say which thing it is, and so where it belongs.
4. Grasps, routes and arm moves go by boxes round what was seen (`homebot/loose.py`), not by the simulator's shapes. An open box of
   known size is laid over its edges in the picture.
5. It looks again from nearer before a grasp if the first sighting was poor, after a slip, and after letting go.
6. If the last look round before the vacuum still shows something, it tidies once more.

The camera sits up to about 3 mm and 0.3 degrees off, different in each run; the robot works most of that out from its own arms, and its
place in the room from the furniture. With the exact positions nothing changes, except for the second tidying.

![What tall_onepost finds in one picture, room 1](clear_floor_found.jpg)

### Time and input

| | |
| --- | --- |
| Asked | 2027-01-01 03:39 UTC |
| Questions put to the user | none |
| First run by camera passing every final check | 06:47 UTC (3 h 8 min), `tall_onepost`, room 1 |
| End of the last round of runs | 09:05 UTC (5 h 26 min) |

### Result

Finding, first look round in rooms 6 to 9 with both robots (72 things): 71 found. Half of them were within 7 mm, 59 within 20 mm, and six were more than
50 mm off (the worst, a shoe partly seen, 41 cm). The robot looks again from nearby before it grasps.

Whole runs, one per robot and room, nine things each. The code changed in between, so the rounds are kept apart.

| Room | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| 6, first round | pass | charger on the low table, its cable hung to the floor and the vacuum met it; toy mouse not put back |
| 7, first round | all done, but the base brushed things on the floor (up to 5 N / 1.1 lbf) | paperback missed, then no grasp fitted; base drove into the door frame (644 N / 145 lbf) |
| 8, later code | all done, but the arm leaned on a table (37 N / 8.3 lbf) and the base hit the door frame (206 N / 46 lbf) | all done, but the hand knocked the cabinet (115 N / 26 lbf) |
| 9, later code | toy mouse slipped, was lost sight of and met by the vacuum | floor clear, one shoe not on its mat; base bumped a chair (554 N / 125 lbf) |
| 7, last code | floor clear and all homes right, charger lost on the way back; while turning, the base hit a chair, was pushed 60 cm along it and ended against the dining table, 17 s in all (over 4,000 N / 899 lbf in the simulation, so a real collision) | floor clear, then the hand got stuck holding the T-shirt: five things not put back |
| 9, last code | all done, but the base brushed a shoe and the charger (11 N / 2.5 lbf) | all done, but the base pushed a shoe (91 N / 20 lbf) |

| | Rooms 6 to 9, first go (8 runs) | Rooms 7 and 9 again, last code (4 runs) |
| --- | --- | --- |
| Floor clear for the vacuum | 5 | 4 |
| Floor clear, and everything home or back in its place | 4 | 2 |
| Every check passed, touches included | 1 | 0 |

"All done" means floor clear and everything home or back. The last code stops about every 1.2 m on a long drive to look where it is; in those four runs it no longer hit a door frame,
and in three of them no furniture. In the fourth it turned into a chair (see the table) and didn't notice, because it kept moving.
Rooms 7 and 9 had been used to find the faults, so they are not a fresh test. For comparison, with exact positions the same rooms gave 7 passes in 12 runs (rooms 6 to 11), so going by camera still costs something.

False sightings: the camera also reports things that aren't there (furniture edges, shadows). In these runs the simulator still threw those out. Since then the robot decides that itself, see the follow-up below.
Checked in rooms 7 and 9 on both robots: keeping only what was seen from two places or looks like a household thing would have dropped 27 of the 30 false ones; the other three were all in room 7. It would have
kept every real thing but one (a shoe by its mat, last look round).

### What was learned

- The worst fault wasn't in seeing. When a finger lost touch with a held thing for a moment, the robot's own copy left the thing behind,
  and took it up again some centimetres off. Over one drive this added up to 16 cm. It is fixed in `homebot/eyes.py`, for all chores.
- A turn error of 2 degrees early on a long drive puts the base 14 cm off. A first look at the furniture then doesn't match, so the robot
  now searches wider: 14 of 14 tries ended within 3 mm (12 of 14 before).
- White and grey things on the grey cabinet, and small grey things beside a wall, are the hardest to see.

## Follow-up: bumping into things, and false sightings (2027-01-01)

Separate from the times above. The coordinator asked for it (not the user), 09:07 UTC; no questions to the user.

What the 12 runs by camera showed, and what changed (only with `HOMEBOT_EYES=1`, unless it says otherwise):

| Cause | Change |
| --- | --- |
| The base went past or stopped 14 to 20 mm from furniture and shoes, less than it can be wrong about its place, and then leaned on them for 10 s or more | It prefers ways and places with 7 cm to spare and takes tighter ones only when they are much shorter (`Navigator.room`) |
| It didn't notice it was pushing, because it kept moving | A drive stops when the wheels push 60 N (13 lbf) more than they need for 0.04 s (an undisturbed drive reads up to 21 N / 4.7 lbf). It backs off the way it came, looks where it is and finds another way (`AhaRobotSim.bump_force`; on a real robot the motor current) |
| The first grasp missed, or a finger landed on the thing, because its place came from an earlier, farther look | One more look from where it stands, just before the hand goes down; if the thing is over 1 cm from where it seemed, it plans again (`LooseEyes.glance`) |
| The hand dipped about 1 cm as it stopped and its fingertips met the cabinet | The last 2 cm are a separate, slower move (also without the camera) |
| The arm brushed what stood beside the place for the held thing | Arms and hands, fingers aside, keep 15 mm off everything where they work |

Found in the runs below, and fixed as they came up:

| What happened | Change |
| --- | --- |
| The base pushed a T-shirt along for half a minute: a glimpse of one corner had replaced the earlier view of the whole shirt | A piece of something seen whole before no longer replaces it |
| A toy mouse was set down inside an open box on the cabinet and carried off with it: the camera had seen only the box's rim | The room inside an open box doesn't count as free |
| The base stopped so close to a sock that it found no way out, and every step after that failed | It backs out the way it came, then plans again |
| Pieces of the shoes on their mat counted as false things on the floor; a shirt with the arm in front of it counted as two things | Both are now told apart from false sightings |

False sightings are no longer thrown out by the simulator. The robot believes what looks like something in the household, or what shows from
two places at least 30 cm apart, or what looks only roughly like something it knows when no clear second view was to be had; before it gives up on anything else it goes there to look again (up to eight times a round). Something real that it doesn't believe is
unknown to it, and something it believes in that isn't there makes the floor count as not clear.

Whole runs in rooms not used before, without the simulator's help on false sightings. Code changed between the rounds and once within the second:

| Room | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| 12 | toy brick set down by the cabinet where the hand couldn't get at it again, and a real bottle not believed in, so the vacuum met both; base touched the bottle (51 N / 11 lbf) | floor clear, everything home or back; the base pushed the T-shirt along (73 N / 16 lbf), no furniture hit |
| 13 | floor clear; toy mouse carried off in the box; base turned into the toy basket (110 N / 25 lbf) and stopped within 0.3 s | floor clear; toy mouse not put back, the fingers pressed on the cabinet twice reaching for it (91 N / 20 lbf); base brushed a door frame (10 N / 2.2 lbf) |
| 14 | pass | floor clear, everything home; toy mouse missed on the cabinet and not put back; fingers knocked the cabinet (116 N / 26 lbf, under 0.2 s) |
| 15 | pass | pass; a sock missed in the first look round was found in the last one and put away |

| | By camera before (rooms 6 to 9, 12 runs) | Rooms 12 and 13 | Rooms 14 and 15 |
| --- | --- | --- | --- |
| Floor clear for the vacuum | 9 of 12 | 3 of 4 | 4 of 4 |
| Floor clear, and everything home or back in its place | 6 of 12 | 1 of 4 | 3 of 4 |
| Every check passed, touches included | 1 of 12 | 0 of 4 | 3 of 4 |

With four runs a round, and rooms that differ in difficulty, the size of the gain is uncertain. The runs in rooms 14 and 15 had not all the same code:
both by `tall_onepost` started before the T-shirt fix and the backing out; `pitch_onepost` had the T-shirt fix in both and the backing out only in room 15, where a first try had got stuck
and was stopped and replaced. That stuck try isn't counted in the table. All runs in rooms 14 and 15 had the open box fix.

False sightings in the eight runs: a round of looking reported up to five. The robot rejected nearly all of them. Three rounds believed in something that wasn't loose
on the floor: once two pieces of shoes on their mat, once a T-shirt seen as two things, both since fixed, and once one spot in room 15 that is unexplained.
One real thing was wrongly rejected, the bottle in room 12, which led to the rule about having no clear second view.

In rooms 14 and 15 the base touched nothing that counts in any of the four runs.

Finished 11:38 UTC, 2 h 31 min after it was asked.

## Choices made instead of asking

| Choice | Why |
| --- | --- |
| "Non organized" things are those without a home in the house tool list; they go back within 10 cm of where they lay | the likeliest reading of the request |
| Homes: hamper (socks, T-shirt), shoe mat, toy basket, coffee table (book, remote). No home: a pet's toy mouse and cardboard box, charger, bottle | ordinary guesses; the user's real list goes in the house tool list |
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

- Without `HOMEBOT_EYES=1`, where things are and their shapes come from the simulator. With it the head camera finds them (see "By camera"), but still exact are:
  the map of the room with its furniture, hamper and basket; the list of things the household owns, with sizes and colours; and the arms' angles and the feeling in the fingers.
  The floor and light are also plainer than in a real home, and every thing differs from the rest in size or colour. Which real thing a sighting belongs to is looked up
  in the simulator for the bookkeeping; a wrong name is still acted on. Whether to believe a sighting at all is the robot's own decision.
- Socks and the T-shirt are chains of soft blocks, not cloth.
- The vacuum doesn't drive. The floor its body could cover is worked out on a grid, and "start" goes to a stand-in.
- Furniture, hamper and basket can't be pushed over.
- Nobody walks through, and there are no pets (the guard for them, `homebot/animals.py`, is not switched on here).

## Still open

1. A thing can end up on the cabinet where the hand no longer fits (against the wall, or behind other things). It should
   be set down nearer the front edge.
2. The rest of the misses are single slips and touches: a soft toy slipping from the fingers, an arm leaning on a table.
3. Slow, over a minute per thing. Carrying several at once on the tray (`sim/carrying_tray`) would help, but only the
   right hand reaches the floor and the tray is loaded by the left, so it needs a hand-over.
4. Things wider than 12 cm and flat (a large book, a magazine) can't be pinched from above. They would have to be slid or picked by an edge.
5. Round things on the cabinet can be knocked and roll off: a full bottle once rolled onto the base.
6. By camera (`HOMEBOT_EYES=1`): close to the cabinet the robot's own hand hides a small thing it is about to grasp. It then goes by a look from
   over a metre away, which can be 4 cm off; it misses, and the fingers press on the cabinet (about 90 N / 20 lbf). The toy mouse was not put back in three of the last eight runs: once for this reason, once because of the open box (fixed), and once after a missed grasp that wasn't looked into. It should look with the arm out of the way.
   A T-shirt hanging from the hand can leave the robot with no way to move or set it down.
7. What it can't reach or grasp should be reported to a person before the vacuum starts. Now it is only listed in the run's report and the vacuum starts anyway.
