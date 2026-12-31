# Practice sessions

The robot practises picking things up without a person putting them back: laundry from a bag to
the bed and back again, dishes around the counter, into the dishwasher rack and out. It decides
from its own cameras, fingers and motors what happened, records everything, and the recordings
are used to choose better grasps next time.

The code is written for a real robot. **There is no driver for one yet**; until then a simulated
stand-in takes its place, for finding mistakes in the code. The practice code gets the robot only
through `robot_api.OnlySensors`, so it can't use anything a real robot wouldn't know. After
each attempt the simulator's truth is saved next to the robot's own verdict, to see how often
the verdict is right.

```
python -m homebot.practice.run laundry --robot tall_stock_gripper --attempts 6
python -m homebot.practice.run dishes --robot pitch --item mug --attempts 6
python -m pytest tests/test_practice.py -q                   # PRACTICE_SLOW=1 adds sessions on four robot designs (up to 6 minutes each)
```

| File | What |
| --- | --- |
| `robot_api.py` | What a robot must be able to do. A driver for the real one implements `PracticeRobot` |
| `session.py` | One session: choose, grasp, lift, check, carry, put down, check, record; when to stop and ask |
| `laundry.py`, `dishes.py` | Possible grasps and the checks for each task |
| `choose.py`, `strategies/` | How a grasp is picked from the possible ones; learned choosers are JSON files |
| `record.py` | What is saved, how much space it takes, trimming |
| `review.py` | Reports, labels, learning, retesting, comparing, rebuilding a problem in simulation |
| `scan.py` | Pictures of a dish from all round, for a 3D model |
| `stations.py`, `homes/` | Where the bag, bed, counter and rack are |
| `standin.py` | The simulated robot, laundry and kitchen |

## A session on the real robot

1. Copy a file from `homes/` and measure your bag, bed, counter and rack. Put the bag right
   beside the bed and keep its walls low (fold them down): the arm follows the hand in, so the
   fingertips get only about 20 cm below the rim on either robot design.
2. Start with a few old towels and T-shirts, and with plastic dishes.
3. Stand by with the stop button. A session ends by itself after `--attempts` or `--minutes`, or
   when a file named `STOP` appears in its folder. It asks for a person after six failures in a
   row, when it can't find anything to pick up, or when an arm is caught. If an arm move is
   refused or a motor is stuck while a dish is in the hand, the robot puts the dish back where it
   was, or stops and asks; it doesn't let go in the air.
4. Use the `random` strategy for the first sessions. It varies depth, opening, angle and place,
   and nothing can be learned from grasps that were all alike.

Outcomes: `moved`, or a problem: `missed`, `slipped`, `dropped`, `misplaced`, `stuck_to_hand`,
`stopped`, `out_of_reach`, `crashed`. A `moved` can still carry a warning (`doubtful`,
`stopped_short`, `losing_grip`, `off_target`, `pushed_base`); those near misses are treated like problems.

## What is saved

One folder per attempt in `practice_data/` (or `--data`), never committed:

- `attempt.json`: every grasp that was considered with its numbers, the one chosen, what each
  check said, the outcome, the code version;
- `traces.npz`: joints, motor effort, hand poses and finger openings, 25 times a second;
- video from the head and the working hand (10 a second), depth from the head (5 a second);
- colour and depth stills with the camera's pose at every step that matters.

After a problem or near miss the wrist camera also goes round the spot where it went wrong and
takes up to four more pictures with depth.

Depth takes the most space. Raw, the head camera's depth clip is at most 8 GB per hour of practice at
640 x 360 and 33 GB at 1280 x 720; compressed it should be less, but noisy depth compresses badly
and this hasn't been measured on a real camera. Everything else came to 3 to 9 MB per attempt in
the stand-in.

`python -m homebot.practice.record usage DATA` shows what takes the space.
`... record trim DATA --gb 20` says what it would drop to free 20 GB, and drops it only with
`--apply`. It takes parts of ordinary successes, bulkiest first: depth clips, then video, then
stills during the move, then traces. Problems, near misses, anything a person labelled and one
success in ten always stay whole, and `attempt.json` with the first and last pictures is never
dropped. To save less from the start, lower the rates in `record.Settings`, or set `lean_successes`.

## From recordings to better grasps

After each session, or every 50 to 100 attempts:

1. `python -m homebot.practice.review report DATA`: how often it works, the problems by kind, and
   how grasps that held differ from those that didn't.
2. `... review sheet DATA --problems --out sheets/`: one picture per problem. Where the robot got
   the outcome or the cause wrong, correct it:
   `... review label DATA SESSION/0007 slipped --why "caught the seam"`. Attempts marked
   `doubtful` (cutlery and glass in the rack always are, because depth hardly shows them; laundry
   is when the fingers and the camera disagree about whether something is held, or when the hand arrived with cloth and left without but the goal looks no fuller; a mug or bowl is when the fingers stay much further apart than it is wide) aren't learned from until somebody labels them. Check a few successes too.
3. Fix what isn't a matter of choosing the grasp first: a wrong map, a check that misjudges, an
   arm caught on something.
4. `... review learn DATA laundry_v2 --task laundry`. This fits a new chooser and says how well it
   predicts sessions it wasn't fitted on. An `auc` near 0.5 means that it has learned nothing yet.
5. `... review retest DATA laundry_v2` ranks the saved possibilities of every past problem again:
   would it now avoid the grasp that failed? This is a prediction on paper.
6. Let old and new take turns on the robot: `... run laundry --strategy random,laundry_v2`, then
   `... review compare DATA random laundry_v2`. Only this shows that the new one is better.
   Strategies are never overwritten, so going back is always possible.

**Where simulation comes in.** For dishes, `... review rebuild DATA SESSION/0007` puts the same dish
in the same place in the simulator and repeats the grasp, exactly and with small shifts. If it fails
the same way there, a fix can be tried in simulation first. If it doesn't, the cause is
something the simulator lacks, such as a wet or slippery dish. Crumpled laundry can't be rebuilt from
pictures, so for laundry the real recordings are the test. The saved colour, depth, hand pose and
outcome are also what training a larger grasp model needs (see `sim/laundry_folding/` for the
demonstrations from LeHome).

## 3D scans of dishes

`python -m homebot.practice.scan mug --robot pitch` carries a wrist camera round a dish and saves
pictures, depth and camera poses as `transforms.json`, which Nerfstudio and similar programs
read. It also joins the depth pictures and measures the dish. A mug came out within 3 mm on both
robots in simulation, where camera positions are exact; expect worse from a real calibration.
That needs a depth camera on the wrist (`HOMEBOT_DEPTH=active` in the stand-in). Two ordinary cameras can't
measure depth at 30 cm, so the scan then saves only the pictures and poses, and says so.

It is worth doing for dishes that the robot keeps failing on, if they are opaque and have some
pattern, and for the dishwasher's own racks. Clear glass, shiny cutlery and plain white plates scan
badly; for those, measure with calipers and use a simple shape.

## What the stand-in can and can't show

It shows whether the program runs through, whether the arms reach, whether the checks match what
really happened, and whether the bookkeeping is right. Success rates in it say nothing about
real laundry: its cloth is a sheet of points 4 cm apart that passes through itself and can't
stretch or tangle. Dishes are closer to the truth, but dry, rigid and of exactly known size. Its dish
finder compares with a picture of the empty counter; `--detector` uses the neural one in
`robot/vision` instead, which wants a GPU.

Known limits, from sessions on `tall_stock_gripper` and `pitch` (2026-12-29):

- Cutlery is moved around the counter, but neither robot found a clear way to hold it upright over
  the basket, so moves into the rack are skipped as `out_of_reach`.
- Plates must stick out about 8 cm over the counter's front edge, or no finger gets under them.
  Few positions work for the pitch arms, so many grasps are passed over before one fits.
- Plates roll along their slot in the rack; the robot looks for them there.
- Pieces in the stand-in often come up as one bundle. Don't read anything into that.

## What a driver has to provide

Everything in `PracticeRobot`. The parts that aren't in AhaRobot's own software: a map of the
furniture for `reachable`, straight-line hand moves (`robot/aharobot/grasping.py`; and
`planning.py` for bigger moves), motor load for `joints` and for stopping when a motor is stuck, a
depth from the head and ideally from the wrists (a depth camera, or two ordinary cameras side by
side, which is what the stand-in imitates by default) with the cameras' positions calibrated, and one clock
for everything. `outline` should say where the robot sees its own arm: matching two pictures
smears the arm's depth over what is next to it, and those readings looked like cloth in an empty hand. A stop button must work without this program.
