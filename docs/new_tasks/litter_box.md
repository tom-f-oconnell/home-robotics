# Cleaning the litter box: input needed and time taken

<img src="../clips/litter_box.webp" width="640" alt="The robot takes the lid off the litter box, scoops it and puts the lid back">

*`tall_onepost` cleans the box. Left: the whole corner. Right: close up. **By camera:** it finds the box, scoop and trash can itself. It can't see buried clumps, so it combs the whole bed.
33x speed. This run passed every check.*

Asked for by the user on 2026-12-30 at 02:01 UTC, as one of six new tasks. Simulation only. Task:
`homebot/tasks/clean_litter_box.json`. No language model was called by the robot: Claude wrote the task and skills.

The robot takes the lid off, puts it on the floor, drags a small open trash can to the box, scoops
and sifts out four clumps one by one, tips them into the can, puts scoop and lid back, and
pulls the drawstring bag shut by its two tape loops.

```bash
python sim/litter_box/film.py tall_onepost 1 --out /tmp/litter     # or pitch_onepost; about 10 min, then the film
python -m homebot.run clean_litter_box --candidates --robot tall_onepost --seeds 1   # full record, much slower
```

## Input needed from the user

| Time (UTC) | Question | Answer |
| --- | --- | --- |
| | None asked | |

## Time

| Time (UTC) | After | What |
| --- | --- | --- |
| 02:01 | 0:00 | Asked |
| about 03:57 | 1:56 | Whole chore runs from start to end on both robots, 3 of 4 clumps in the can |
| about 04:19 | 2:18 | **First plausible solution: `tall_onepost`, layout 1, all eight final checks pass** |
| about 05:29 | 3:28 | Same on `pitch_onepost`, layout 0, and again on `tall_onepost` with a corrected bag model (see "What was learned") |

These are clock times for one Claude thread, most of it spent waiting for simulations.

## Results

This section is with exact positions from the simulator. For the robot finding everything by camera, see the next one.

Corrected on 2026-12-30 at about 10:00 UTC. The first version of this table was made with MuJoCo's sleep on, which can freeze a thing
that is nearly still, even one just starting to tip. Now nothing sleeps in this scene. The three middle columns count the
checks passed, of eight: as first published, the same code with nothing asleep, and the code as it is now.
The last four columns are for the code as it is now. Layouts differ in where the box, clumps, can and scoop are.

| Robot | Layout | First published | Same, no sleep | Now | Clumps in the can | Scoops tried | Bag's mouth after | Simulated time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tall_onepost` | 0 | 8 | 8 | 8 of 8 | 4 of 4 | 4 | 8.1 cm | 6 min 29 s |
| `tall_onepost` | 1 | 8 | 8 | 8 of 8 | 4 of 4 | 4 | 8.1 cm | 6 min 28 s |
| `tall_onepost` | 2 | 8 | 8 | 8 of 8 | 4 of 4 | 4 | 8.3 cm | 6 min 24 s |
| `tall_onepost` | 3 | not run | 1 | **1 of 8** | 2 of 4 | 4 | 27.0 cm | 4 min 11 s |
| `pitch_onepost` | 0 | 8 | 5 | 8 of 8 | 4 of 4 | 4 | 8.2 cm | 7 min 34 s |
| `pitch_onepost` | 1 | 8 | 8 | 8 of 8 | 4 of 4 | 4 | 8.3 cm | 7 min 28 s |
| `pitch_onepost` | 2 | 5 | 7 | **7 of 8** | 3 of 4 | 3 | 8.3 cm | 6 min 45 s |
| `pitch_onepost` | 3 | not run | not run | 8 of 8 | 4 of 4 | 4 | 8.2 cm | 7 min 16 s |

- Layouts 0 and 1 were used while building. Layout 3 was run only for this correction, so it is the best guide to a new room.
  Each robot passes three of the four, so neither is dependable yet.
- `tall_onepost`, layout 3: while it carried the third clump to the can, the scoop hit the robot's own base (86 N / 19 lbf), the clump fell on the base, and
  the scoop came out of the hand on the next try, so the chore stopped there. Not fixed.
- `pitch_onepost`, layout 2: it finds no way to reach one clump. Not fixed.
- `pitch_onepost`, layout 0, went from 8 to 5 without sleep. The cause was not a frozen thing but a move of the arm that was not planned:
  small differences brought it to another spot, and there the straight way to the scoop's stand led through its own base.
  `put_back_tool` and the arm folding now plan these moves, which also ended the self-hits on layout 2.
- The bag's limit is 9 cm, so it passes by less than 1 cm. All 160 loose grains stayed in the box in every run. In the runs that passed, the lid ended
  within 3 mm and the scoop met at most 3.2 N (0.72 lbf) in the litter. Sifting takes about half the time.
- One run per layout. As layout 0 shows, tiny differences can change the outcome.

## Finding everything by camera

Whole runs, 2027-01-01, one per layout, everything found by camera (`af8420e`, `sim/litter_box/film.py <robot> <seed> --no-film`):

| Robot | Layout | Clumps out | Checks passed | Scoops | Robot time | What went wrong |
|---|---|---|---|---|---|---|
| tall_onepost | 0 | 3 of 4 | 6 of 8 | 12 | 14 min | one clump missed; lid lay 7 mm off and didn't drop onto the box |
| tall_onepost | 1 | 0 of 4 | stopped | 0 | | let go of the lid: closing moved the hand 8.7 mm, 8 were allowed |
| tall_onepost | 2 | 4 of 4 | **8 of 8** | 12 | 14 min | |
| tall_onepost | 3 | 4 of 4 | **8 of 8** | 10 | 12 min | |
| pitch_onepost | 0 | 1 of 4 | stopped | 14 | | box 9 to 13 cm from where it was thought to be, not found; combed blind, dropped the scoop |
| pitch_onepost | 1 | 4 of 4 | 6 of 8 | 8 | 16 min | only 71% combed, rest out of reach; scoop put back 6 cm off its place, hand pressed on the stand |
| pitch_onepost | 2 | 4 of 4 | 6 of 8 | 12 | 16 min | an elbow brushed the box for 0.25 s |
| pitch_onepost | 3 | 4 of 4 | stopped | 11 | | no clear route to the scoop's stand, so lid and bag weren't done |

Three of these were run again after fixing what stopped them (`0d34d27` for the first two, `e7ac3b9` for the last):

| Robot | Layout | Clumps out | Checks passed | Scoops | Robot time | What went wrong |
|---|---|---|---|---|---|---|
| tall_onepost | 1 | 4 of 4 | **8 of 8** | 11 | 13 min | |
| pitch_onepost | 3 | 4 of 4 | stopped | 11 | | again no clear place to stand for putting the scoop back, also after backing out; open |
| pitch_onepost | 0 | 2 of 4 | stopped | 12 | | box now found to 1 cm from afar, but 6 cm off again after fetching the scoop, and the base drove into its corner (600 N / 135 lbf for 0.4 s); 80% combed; scoop dropped 29 cm off its place; open |

Counting each layout's latest run, everything by camera: tall_onepost passes three of four, pitch_onepost none of four, though it got all four
clumps out on three. Runs, their looks and two videos: `/mnt/project-files/home-robotics-sim/litter_box/by_camera/`.

All four layouts were used while building this, so none of them is a fair test of a new room, and one run each says little
about how often it works. With exact positions (above) each robot passed three of four.

### 2027-01-02: after the finer arm shapes and the rule for low hands

A batch of six layouts on another computer, meant to be by camera, had run with exact positions: the files say `"eyes": false`. Layout 2 failed in it. Three faults, two of them
new with that day's other changes, on `tall_onepost`:

- **The can was carried, not dragged.** Hands that are low now go up before a drive, so that they needn't creep. The hand on the can's rim did too, and lifted the can 76 cm;
  it came down 10 cm off its place. This failed layouts 2 and 3. `robot.dragging` now keeps hand and can down, and the robot creeps.
- **The hand pressed on the box's edge (up to 202 N / 45 lbf).** The scoop's side had caught on a clump. The robot went back and tried again a little higher,
  caught again, and this time pushed on, until the arm was 28 cm behind its orders and the scoop had turned in the fingers. Each push is now checked every 3 cm, and a scoop that is caught twice goes
  out the way it came in. That lane is dropped, and the bed around it is combed again from elsewhere.
- **A clump flew off on the way to the can.** A wrist joint came to its end stop and went round a full turn the other way in about a second, still holding the scoop level.
  Ways to the can are now refused if any joint has to turn that fast (`straight_in="steady"`).

Afterwards, exact positions, `tall_onepost` with the load cell mounts (arms 20 mm further out, the default now), one run per layout (`7996c88`):

| Layout | Clumps out | Checks passed | Scoops | Robot time |
|---|---|---|---|---|
| 0 | 4 of 4 | **8 of 8** | 11 | 11 min |
| 1 | 4 of 4 | **8 of 8** | 12 | 12 min |
| 2 | 4 of 4 | **8 of 8** | 12 | 12 min |
| 3 | 4 of 4 | **8 of 8** | 10 | 10 min |
| 4 | 4 of 4 | **8 of 8** | 10 | 10 min |
| 5 | 4 of 4 | **8 of 8** | 13 | 13 min |

The batch before the fixes (`ae3dea2`) passed four of these six: layout 2 failed as above, and on layout 5 the fingers brushed the box's edge (13 N / 2.9 lbf). On layout 5 the new way out was
used once, and the clump came out on a later pass. Layouts 4 and 5 were not used for building, but layout 5's failure was known by the time it was run again. **By camera this code has not had a full run yet.** One run on
layout 2 took all the sifting and put the lid back on, and was then stopped by a memory shortage on the computer, before the bag.

### How it works

(`HOMEBOT_EYES=1`, `homebot/eyes.py`, `sim/household/litter_box.py`, `sim/household/trash_can.py`):

- The robot, its planner and its controller run on a copy of the room that holds only what the robot believes. Box, scoop and can start
  about 3 cm and 8 degrees (1 sigma) from where it thinks they are, the wheels drift, and the head camera sits up to a few mm and tenths of a degree
  off (3 mm, 0.3 degrees, 1 sigma). Before the left arm is parked the robot works out the camera's seat from its own arms.
- It looks before planning and again on arrival. Lid: edges of its known shape. Can and loops: the red tape. Open box: the grey of its walls.
  Scoop, also while held: its blue.
- **The clumps are not looked for.** Most are buried and no camera can see them. The scoop combs the whole bed blind in overlapping lanes along the
  floor of the box, and the robot looks at the scoop after each one. A lane that brought something up is combed again.
  It stops when at least 92% of the bed has been combed without a find; the corners are out of the scoop's reach. The earlier version was told where each
  clump lay, so it needed 4 scoops; this one needs 8 to 14.
- The box is the robot's landmark: nothing else in this room is on its map, and its idea of its own place drifted by 5 cm until it used the box.

What the whole runs taught, beyond the first version:

- A blue-grey can behind the blue scoop was taken for part of it, and each further look made it worse, up to 60 degrees. Colours have to be
  told apart from everything they can be seen in front of.
- A thing seen 3 cm from where it was expected was found only halfway there (the expectation holds the fit back). Now it is fitted again from there.
- Both fingers brushing the box's rim made the robot believe it carried the box. `stays` rules that out for a thing that is never lifted.
- Between two close poses a folding arm may swing its elbow right over. It knocked the scoop out of the hand. Such a move now takes a planned way.
- Carrying the clump, half a turn of the shoulder in a second flung it off. The move now takes as long as the turn needs.
- Wedged between box and can, hardly any route is clear. It now backs out to open floor first.

Open:

- **The lid is the weak spot.** Its corner tabs leave 5 mm of play, and the looks leave 3 to 6 mm. Shifting it about while pressing down does nothing:
  it stays where it lies and the fingers slide on the handle. Lifting it between tries made it wander. Sloped edges on the lid, as many real ones have, would likely solve this.
  Not tried.
- After a drive of 3 m the robot is 4 to 9 cm off until it sees the box again.
- pitch_onepost, layout 0: the base drove into the box because its place was 6 cm and 3 degrees off by then, 30 s after the last look at it. Looking
  once more before driving close should help; not tried. A real base should also stop on contact; this one doesn't yet.
- pitch_onepost, layout 3: finding a place to stand for putting the scoop back.
- The new arms can't reach every part of the box, and their elbows come close to its rim.

Still passed on from the simulator: the joints, which finger touches what, where the scoop's stand is (fixed), and the shapes and colours
of everything. The colours were picked to be easy to tell apart (red tape, blue scoop, dark clumps on pale litter). A grey scoop or pale
clumps would need another way of looking.

## Tying the bag

Agreed: leave tying out. A knot takes two hands that each hold thin, slippery film and pass it
round each other by feel. These hands have two flat fingers and no touch sensing, and only the low arm reaches the can.
Pulling the loops up closed the mouth from 27 cm to about 8 cm across, and one
hand can do that, one loop after the other. The pull has to go straight up first and then in: the same height
reached by another path left the mouth 13 cm open.

## Keeping the hands clean

The same hands handle dishes. CDC says to change litter daily, because *Toxoplasma* only becomes infectious
[1 to 5 days after a cat sheds it](https://www.cdc.gov/toxoplasmosis/prevention/).

- The hands only touch the lid's handle, the scoop's handle, the can's rim and the bag's loops. The final check
  `hands_off_litter` fails a run in which any part of the robot touches litter, a clump or the pan. It can't see dust.
- Since simulated: [a wash station and slip-on covers](../../sim/hand_washing/README.md). The robot washes its own fingers
  after litter and trash, in about 85 s. No chore calls this by itself yet, and litter wasn't tried with covers on.
- Do litter after the day's dish work, never between.
- The can's rim and the loops are dirty too, so taking the trash out needs the same wash.

## Choices made without asking

- The box has a lift-off hood with a handle on top and no side clips. Clips would need another step.
- The scoop lies on a stand, handle out. A scoop hanging on the box would need another grasp.
- The can is small, light (1 kg / 2.2 lb with rubbish) and has no lid. It is dragged by its rim, not lifted.
- The can goes to the box's front corner, and the box stands 20 cm from the wall. A clump near one wall of the
  box can only be scooped from the far side, so the robot needs to stand on both sides and in front.
  The corner takes about 3.6 m of wall as laid out here, which is a lot.
- The bag's loops already stick out 4 cm. Someone pulls them out when putting the bag in.
- The right (low) arm does everything. The left arm on its post can't reach the floor.

## Still faked

- **Litter.** The bed is a formula for how sand resists a plough, with 160 loose 8 mm grains on top and four solid
  clumps. This leaves unproven: whether clumps break or stick to the pan, how well real litter
  falls through the slots, how much clean litter is thrown away, dust, and scraping the bottom. "No clean litter lost"
  mostly shows that nothing was flung out.
- **Finding things**, in the results above: all positions, the buried clumps' too, came from the simulator. See "Finding everything
  by camera" for the version without that.
- **The bag.** The hem is 12 points on two tapes. It can't tear, stick or slip under the rim, and the fingers pass through the film.
  It stays shut because of an assumed friction, so whether a real bag springs open again is unproven.
- The base can move sideways here. AhaRobot's real base can't.
- There is no cat in the room. `homebot/animals.py` has a guard for that, not switched on in these runs.

## What was learned

- Pull a thing that is dragged, don't push it: pushed, the can swung round in the fingers into the base and tipped.
- Go into litter along the scoop's own axis. Pushed in any other way, it needed more than the wrist motor's 3.4 N m.
- Shake with the nose 18 degrees up. At 8 degrees, one clump walked off the front and out of the box.
- The new arms reach most poses in several shapes. The one that was checked has to be the one that is used, or an elbow
  lands on the can: `move_hands(joints=...)`.
- Look at what a check is complaining about before loosening it. In the first version a loop that was let go stayed up in the air
  and caught on the palm during the second pull. The contact check caught it, and for one round it was
  wrongly excused as harmless. Now the loop falls, the arm rises with the lift alone, and the check is as strict as before.
- Passing on the layouts used while building says little: each new layout so far broke one of the robots.
- After a long way down the lift trailed behind and the hand overshot by 6 cm. `move_hands` now waits for it (all tasks).

## If this goes further

A box the robot can reach from one side would save most of the space and driving: a shallow
pan without a hood, or a sifting box where lifting an inner tray does the sieving in one move.
