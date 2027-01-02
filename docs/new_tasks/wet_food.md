# Serving the cat wet food

<img src="../clips/wet_food.webp" width="640" alt="The robot opens a can, turns the food out and serves it">

*`tall_onepost` serves a can **by camera**: it finds the can, its tab, the dish and the rest with its head and wrist cameras. Left: the whole kitchen. Right: close up. 20x speed, one whole run of 8 minutes
(layout 7), which passed every check. What the simulator still tells it is listed [below](#by-camera-follow-up-1-january-2027).*

Simulation only, December 2026. Task: `homebot/tasks/serve_wet_food.json`, 16 steps. The robot puts a
clean dish out, slides the can into a holder, pulls the lid off with a hook, runs a spoon round the food,
turns the can over above the dish, throws the can and the lid away in a trash can that it opens with its base, and
then puts the dish on the floor. No language model was called: Claude wrote the task and the skills by hand.
How to run it, and which parts other scenes can use: [sim/cat_wet_food/README.md](../../sim/cat_wet_food/README.md).

## Time and input

| | |
| --- | --- |
| Asked | 2026-12-30 02:01 UTC |
| Questions put to the user | none |
| Input from the user | the request, with its hints about the tab, the spoon and the pedal |
| Every step works, tested piece by piece | about 03:18 UTC (77 min) `tall_onepost`; 03:43 UTC (102 min) `pitch_onepost` |
| First run without a break that served the food and put can and lid in the trash | about 05:00 UTC (3 h), both robots |
| First run without a break passing every step and every check | about 05:15 UTC (3 h 15 min) `tall_onepost`; about 05:55 UTC (3 h 55 min) `pitch_onepost` |
| End of the last round of runs | 07:07 UTC (5 h) |

A plausible solution, in pieces, took 1 h 20 min. Making it run in one go on several layouts took more than twice as long again. Part of that was merging:
four other threads changed the same arm code at the same time.

## The user's two questions

**A separate tool to get under the tab? Yes.** The gap under a tab is about 2 mm (assumed), too thin for these
fingertips. The simulated tool is a handle with a thin steel toe, held by the hand pointing down. The toe slides under
the tab's ring and the arm's lift pulls straight up. The lid stays hanging on the toe, so neither the robot nor a person
touches its sharp edge, and the robot tips it off over the trash.

- A can also needs something to hold it down. Here that is a holder on the counter with two lips over the rim.
  The can may shift up to 8 mm in it while the lid comes off. The next steps look for it again.
- Raising the ring took up to 49.5 ± 10.3 N (11 ± 2.3 lbf) on an 8.5 cm can
  ([Wenk et al. 2016](https://srv-clst-301-data66.zhaw.ch/bitstream/11475/2073/2/2016_Wenk_Evaluation%20of%20the%20Accessibility%20of%20Selected%20Packaging.pdf)).
  A patent gives about 18 N (4 lbf) to pop and 44 N (9.9 lbf) to pull for ordinary ends
  ([WO2009002715A2](https://patents.google.com/patent/WO2009002715A2/en)). The simulation uses 50 N (11 lbf) and 45 N (10 lbf).
- The lift can pull 150 N (34 lbf), so the arm is strong enough. The grip is the weak spot: 20 N (4.5 lbf) from each finger with friction 1.5
  (assumed) holds 60 N (13 lbf), and on one of the first four layouts the opener was pulled out of the hand at 59 N (13 lbf). The handle should have
  a ridge that sits in a groove across the finger pads. The simulation stands in for that with a higher friction on that handle.
- A level hand resists only about 17 to 20 N (3.8 to 4.5 lbf) up or down, because the small wrist and elbow motors carry it. So the hand has to point down for this pull.

**The pedal: let the base press it.** A small wedge on the robot's front and a 3 cm block taped to the pedal are enough. Both hands
stay free: one holds the can, the other the hook with the lid. In the simulation the base pushes with 75 to 120 N (17 to 27 lbf) to press a 35 N (7.9 lbf) pedal (assumed), because the wedge is steep.
A longer wedge or a roller should cut that to about 35 to 45 N (7.9 to 10 lbf, estimate, not simulated). The trash can has to stand against a wall.
An arm could press it too, by estimate, with the hand pointing down, but the robot would then have to put down either the can or the sharp lid. That was not simulated.

## Results

Full runs without a break, about 6 simulated minutes each, 3 oz can. "Pass" means every step and every final check:
the food on the mat, can and lid in the trash, the trash can shut, the tools hung up, no part of the robot hitting itself or the furniture.

| Layout | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| 0 to 3 (used while writing the skills) | 4 of 4 | 3 of 4, then the fourth after a last fix |
| New ones, never tried before | 2 of 2 (layouts 4, 5) | 1 of 1 (layout 4) |

The last fix, for `pitch_onepost` layout 2, tilts the hook to 90 degrees where it can, and shakes again if the lid still hangs. After it, that layout and the three new
ones were run in full. The other layouts were not run in full again; the throwing-away step alone was repeated on four cases and passed.

The strongest pull on the tab was 50 to 55 N (11 to 12 lbf). The larger can (`CAN_SIZE=5.5oz`) has not been run.

### What went wrong on the way, and what fixed it

- **The hook landed on the tab instead of in its ring.** It had 0.9 mm of clearance on one side and 2.9 mm on the other. It is now centred, checks that it reached the lid, and tries again if not.
- **The arm sprang up when the tab popped**, tore the lid and threw it off the hook. Under a 50 N (11 lbf) pull the pitch arm gives about 14 mm. The arm now brakes as soon as the pull is gone. A real arm will do this too, so test it with a cheap can and no cat.
- **The can jammed in its holder** when the hand moved fast, trailed its commands and tilted by 2 degrees. It now slides slowly.
- **The pitch arm hit its own base at the trash can.** It can only tilt a hand in the upright plane through its shoulder, so the skill now works that angle out, and lets go of the can with the hand pointing down.
- **On one layout the lid stayed on the hook**, tilted by only 60 degrees, and the task went on to serve the dish. The hook now tilts further, and the task stops if the lid is not in the trash can.

## By camera (follow-up, 1 January 2027)

The user asked at 03:39 UTC on 2027-01-01 for the places that still came from the simulator to be found by camera. Claude asked no questions.
With `HOMEBOT_EYES=1` the robot starts with a map that is centimetres out, cans turned any way, and cameras that sit a little differently than it
believes. It finds the can, which of two foods it is, the way its tab points, the dish, the mat, the holder, the tools in their stand and the trash can itself.

- **From the head camera**, things come out 0.6 to 3 mm from where they are in the middle case, and within 8 mm in 95% of looks (372 looks at six things, 12 whole runs).
  That is enough to drive there and to grip a can.
- **The tab needs the camera on the hand.** It looks from 12 cm above the lid: the can comes out within 0.7 mm in all 36 looks that found it, the tab's direction within 2.2 degrees.
  Before that, the robot looks at its own fingers to learn how that camera really sits.
- **It looks when it arrives, not only once**, and stands again if things are not where it thought.

Full runs by camera without a break, about 8 simulated minutes each, 3 oz can, every step and every final check passed:

| Layout | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| 2, 3, 4, 6 (used while fixing things) | 4 of 4 | 3 of 4, and the fourth (6) after a fix |
| 7, 8, 9, 10 (new), first try | 4 of 4 | 2 of 4, and 9 and 10 when run again |

On layout 9 the lid fell off the hook, and the elbow brushed the robot's base. On layout 10 the opened can did not slide fully out of its holder. In both cases the robot stopped.
Layout 9 passed after two fixes. Layout 10 passed when run again with the newest code, but why the can got stuck there was not found at the time (a likely cause is [below](#changed-robot-2-january-2027)).
The fixes came between runs, so no single version was run on all layouts.

Later on 1 January the simulated arms moved 15 to 20 mm (0.6 to 0.8 in) outward, to sit on their touch sensors. `tall_onepost` was run again by camera on layouts 7, 8 and 9 before and after that: 3 of 3 both times. The clip shows the older arm position.

With exact places, layouts 0, 1 and 2 pass on `pitch_onepost` and 0 and 1 on `tall_onepost`. One run on layout 1 passed every step, but the right arm leaned on the trash can's open lid; it did not when run again.

Time: asked at 03:40 UTC, every step worked by camera on both robots by 04:45, first full run without a fault about 06:20, last runs 10:45 (7 h).

What went wrong, and what fixed it:

- **The robot's own arm hid things**, and once another round thing was taken for the can. It now backs off, folds its arms and looks again, and does not
  accept a can from afar unless the colour of its side shows.
- **Folding an arm just above the counter knocked a can over.** It now goes up and back first.
- **The spoon missed some of the food**, because the can was 1 to 2 mm off. It goes round again, closer to the wall, if some food still sticks.
- **The new-arm robot could not tip the lid into the trash**, when it had taken the hook with its arm bent the other way. Nothing can change that on the way without tipping the
  hook. It now checks, before it takes the hook, that the arm will be able to tip it.
- **The dish hung on a finger** when it was let go. This was a fault of the simulation: the dish's wall had gaps, and its rim got wedged between the blocks the simulated finger is made of.
  The dish is now gripped 5 mm higher.
- **The hook slipped off the tab as it popped** (`pitch_onepost`, layout 6). The jerk tilts the hook by about 5 degrees in the hand, so that its toe slides back out of the ring, and the robot does not notice. It now brakes for a shorter time and then
  reaches 6 mm further into the ring. That step then worked 9 of 9 times.

Two limits were eased for runs by camera: the can may sit 6 mm off in its holder instead of 4 (one at 4.1 mm opened fine), and the spoon may go round up to three times.

### Changed robot, 2 January 2027

The simulated robot changed: the arms moved outward, the hands got holders for calibration tags, and contact between robot parts now fails a run. By camera,
`tall_onepost` then failed on all seven layouts that ran to the end (1, 2, 6, 7, 8, 9, 10; runs on 3 and 4 ended when the computer ran out of memory). Six causes were found and fixed:

- **The tag holders on the hand hit the dish** while it turned the can over, with 62 to 340 N (14 to 76 lbf), on layouts 2, 8 and 9. The path is now checked every 15 degrees of the turn, with 8 mm to spare.
- **An arm joint ran out of travel partway round the can**, so the spoon jammed (layouts 1 and 6). The robot now picks a place to stand from which the arm can do the whole round.
- **The camera on the hand never found the opened can.** It looked for the tab, which is gone by then. This was so in the earlier runs by camera too, and they passed without it.
- **The hand hangs about 1.5 mm lower than it is told**, which pressed the can onto its rail, where it stuck (layout 10). The robot now makes up for that. It may also be why the can once got stuck on `pitch_onepost`; that was not checked.
- **The hook sat up to 2 degrees askew in the hand**, so its toe landed on the tab (layout 7). It now touches more gently, so a touch no longer turns it further. If it misses, it also feels over a wider area, but
  that search did not save the one run in which the aim was put 4 mm off on purpose. A hook that is far off will still stop the task.
- **The dish was put down 37 mm beside its place** (layout 8, after the other fixes; 30 mm is allowed). Its look on arrival showed the robot that it stood 1 cm off its plan. At the end of the arm's reach, the hand
  then stopped short, and the robot did not notice. It now checks that the hand got there, and if not, stands somewhere else.

Whole runs after the fixes, all with the same code (46f89f2), `tall_onepost` by camera: **12 of 12 layouts** passed every step and every check, in 7.0 to 7.8 simulated minutes each. Nine of them (1 to 4 and 6 to 10)
were used to find the faults, three (11, 12 and 13) had never been tried. `pitch_onepost` was not run again, nor were runs with exact places. The clip at the top is from before the robot changed.

## Choices Claude made without asking

- The food is turned out by tipping the can over the dish after the spoon has gone round once, as the user does with a spoon.
- The spoon has the same handle as the opener, and both hang in a stand next to the can holder.
- The dish is 17 cm across. On a 14 cm one the food lay where the inner finger has to go.
- 3 oz can (85 g of food, 6.4 cm across). `CAN_SIZE=5.5oz` builds the larger one.
- Dish on the mat in front of the water and food bowls.
- The can and the lid go in the trash before the dish goes to the floor, so the sharp lid is gone before the cat comes to eat.
  This also saves two steps, because the hand never has to put the empty can down.

## What is still faked

- The lid is six strips that come off one by one above a set pull, and the food is eight rigid pieces. There is no gravy, no smearing, and nothing sticks to the spoon.
- Holder, opener, spoon handle, stand, wedge and pedal block are designs. None of them is made.
- By camera (see above), these still come from the simulator: whether the tab has popped and the lid is off, whether food still sticks, how far the trash can's lid is open, whether a step worked, and the areas
  the base keeps clear of. The two foods are told apart by the colour of the can's side, in place of a label. Pictures are drawn, so real light, reflections and clutter are untested.
- Finding the can in a cupboard is not done: it stands on the counter.
- The clean dish is already on the counter. Washing the spoon, and rinsing the can, are left out.
- No cat is about. A real one will be at the robot's wheels when a can opens; `homebot/animals.py` can slow the robot down but is not switched on here.
- The trash can's size, weight and pedal force are assumed.

## Before a real robot does this

- Watch the lid. If it falls off the hook or does not end up in the trash can the task stops, and a person has to pick it up. Keep the cat out until the lid is in the trash.
- Measure the pull on the user's own cans with a luggage scale through the tab, and the pedal with a kitchen scale.
