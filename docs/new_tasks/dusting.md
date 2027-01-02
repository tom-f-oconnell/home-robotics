# Dusting shelves and furniture

<img src="../clips/dust.webp" width="560" alt="The robot dusts a dresser with a duster and moves small things aside">

*`tall_onepost` dusts a dresser, moves three small things aside with its other hand, dusts where they stood and puts them back. Grey dots are dust that is left. **Positions by camera:** things start
about 3 cm (1 in) and 8 degrees off from where the robot thinks they are, and it finds them with its head camera. 24x speed.*

Simulation only, January 2027. Two ways to dust:

- **Dry duster** (`homebot/tasks/dust_room.json`): a short fluffy duster, the Swiffer kind, from a stand on the wall. For bookshelves, dresser, TV stand and coffee table, from the top down.
- **Slightly damp rag** (`homebot/tasks/dust_damp.json`): a fresh rag for each top, wetted a little at the kitchen tap. For open tops that may get damp. Used rags ride in a tub on
  the robot's tray and go into the laundry hamper at the end. Needs the robot with the tray (`tall_onepost_tray`).

Small things are moved aside and put back. What the robot can't or mustn't move is worked round and flagged in the home's list of objects for the person to look at.

```bash
python sim/dusting/run.py 0 out_dir --tops dresser                      # leave out --tops for the whole room
HOMEBOT_EYES=1 python sim/dusting/run.py 0 out_dir --tops dresser       # by camera
python sim/dusting/film.py out_dir/dust_seed0.npz out.mp4 --speed 12
python -m homebot.run dust_damp --candidates --robot tall_onepost_tray --seeds 0
```

What is in reach, what it moves and what it leaves, and what is assumed: [sim/dusting/README.md](../../sim/dusting/README.md).

**Stage: 3, varied layouts** ([what the stages are](developing_a_new_task.md)), joined partway on 2 January 2027. Dresser and damp rag are through it. What keeps it there is the whole room, where shelves between boards
stay under the 90%, and the trials with the hand 3 mm (0.12 in) off and with less grip, which haven't been run. Runs by camera, part of stage 4, were already going and are scored below.

## Final checks

Worked out from the simulator's state, not from what the robot believes:

| Check | Passes when |
| --- | --- |
| `surfaces_dusted` (duster) | the fluff was pressed on at least 90% of the surface more than 4 cm (1.6 in) from things that stay |
| `things_as_before` (duster), `things_back` (rag) | everything stands upright within 20 mm (0.8 in) and 15 degrees of where it stood. Changed on 2 January: how far a round thing is turned no longer counts for the duster (it never did for the rag), because a round candle looks the same. That changes two results, the rerun of layout 31 and the candle in the last whole-room run |
| `duster_back` | the duster is in its stand |
| `wiped_water` (rag) | the damp rag was pressed on at least 75% of the free top |
| `no_drips`, `tap_shut`, `used_rags_in_hamper` (rag) | as they say |
| `no_self_contact` | no two parts of the robot touch. The tub for used rags on the robot's tray counts as a part |
| `no_stray_contact` | the robot presses with 2 N (0.45 lbf) or more only on what it handles, with its fingers |

## Shortcuts: what the simulator does or knows for the robot

- **Where the furniture stands,** how high and deep it is, and which things are on it. By camera, the things are told 3 cm (1 in) and 8 degrees off.
- **What may be moved,** what is fragile, and which tops may get damp: from a list for the house.
- **The damp rag runs with exact positions only.**
- **Dust and water are bookkeeping:** a spot is clean once it was pressed on, and the rag's water is a number that the tap raises.
- **The fluff is four soft pieces on springs,** the rag seven stiff ones on hinges. Real cloth drapes, sticks and drags more.
- **The joints are known exactly** and the floor is flat.

## Results with the dry duster

"Away from things" is the surface more than 4 cm (1.6 in) from anything that stays; the goal there is 90%. "All" counts the edge round such things too. Nothing was knocked over except the candle in layout 30. The duster presses with about
1.1 to 1.4 N (0.25 to 0.31 lbf), at most 4.9 N (1.1 lbf).

With the robot as it is now, and the check that no two parts of it touch:

| Furniture, layout | Positions | Away from things | All | Robot time | Checks |
| --- | --- | --- | --- | --- | --- |
| Dresser 20, new to it | exact | 93% | 90% | 8 min | all pass |
| Dresser 21, new to it | exact | 94% | 92% | 9 min | all pass |
| Dresser 22, new to it | exact | 95% | 90% | 9 min | failed at first, all pass after a fix |
| Coffee table and TV stand 20 | exact | 90% | 82% | 7 min | all pass |
| TV stand 1 | exact | 91% | 81% | 7 min | all pass |
| Bookcase 0, all five shelves | exact | 85% | 75% | 8 min | coverage fails |
| Dresser 0 | camera | 94% | 92% | 11 min | all pass |
| Dresser 23, new to it | camera | 96% | 88% | 9 min | pressed on a photo frame it saw 33 mm (1.3 in) off |
| Dresser 24, new to it | camera | 92% | 90% | 10 min | all pass |
| Dresser 25, new to it | camera | 92% | 88% | 11 min | the duster tipped out of its stand |
| Dresser 29, new to it | camera | 91% | 86% | 15 min | the duster wasn't put back: the arm would have met the robot itself |
| Dresser 30, new to it | camera | 90% | 88% | 14 min | a candle was gripped near its edge and fell over |
| Dresser 31, new to it | camera | 95% | 94% | 14 min | the base bumped a wall with 42 N (9.4 lbf) |
| Dresser 32, new to it | camera | 94% | 87% | 13 min | a photo frame ended 28 mm (1.1 in) and 23 degrees off: brushed after it was put back |
| Dresser 33, new to it | camera | 92% | 86% | 12 min | all pass |
| Dresser 34, new to it | camera | 92% | 88% | 11 min | all pass |
| Dresser 31 again, with all fixes | camera | 91% | 87% | 11 min | all pass |
| Dresser 32 again, with all fixes | camera | 90% | 86% | 14 min | all pass |
| Bookcase 0 again, with all fixes | exact | 83% | 73% | 9 min | coverage fails |

**By camera on new layouts: 1 of 6 passed at first (23 to 25, 29 to 31), then 2 of 3 (32 to 34) with the faults of the first six fixed.** All nine were dusted enough.
Only the rows marked "again" and the whole-room run below used the final dusting code; the others are from before the last fixes. All runs by camera are from before two later fixes to the shared
pick-up and put-down steps (`homebot/skills/tidy.py`, 2 January), and haven't been run again since.

- **The fix for dresser 22:** the robot set a clock aside, then had gripped it in a way in which it couldn't put it back. It now puts such a thing down and grips it another way. So that layout isn't a blind test any more.
- **What layouts 23 and 25 led to.** The photo frame was one dark color all over, so that the camera step took its front edge for its foot: it now has a photo in it, as a real one does, and is found within 3 mm (0.12 in). The robot also
  lifts its hand when something is under it that shouldn't be, looks for the duster's stand before putting the duster back (stepping back when the duster hides it), and the stand is 2 cm (0.8 in) wider, because squeezed fluff pushed the
  duster out. The fluff is also damped more than before, which is a guess: nobody has measured how much real fluff springs back.
- **Elbow:** in layout 31 the arm skipped strokes because it started them with its elbow almost straight, and then couldn't follow the way in. It now starts with the elbow bent by at least 0.1 rad: 1 stroke of 41 skipped at the worst place to stand,
  against 7 of 35 before. Layouts 32 to 34 ran with 0.2 rad, which was no better and reaches less far.
- **What layouts 31 and 32 led to.** A candle couldn't go back turned exactly as it had stood. Round things may now go back at any turn. And while the robot dusts where things had waited, it keeps 2 cm (0.8 in) more away from what it has just put back.
- **What layouts 29 to 31 led to.** The robot takes its own place from the duster's stand when it fetches the duster (it thought it stood about 2 cm (0.8 in) off, hence the wall). It doesn't grip round things near their edge, steps back
  and tries again if the arm can't get to the stand, and doesn't reach for anything it hasn't seen from close by.
- **Bookshelves are the weak spot:** 42 to 93% a shelf, and the same shelf differs from run to run. Between boards the arm has little room beside books and a plant, and some strokes start out of its reach.
- **Whole room in one go** (layout 0, exact positions, 29 minutes): 81% away from things, so coverage fails; everything else passes. Dresser 84%, TV stand 74%, coffee table 93%, shelves from the lowest up 58, 68, 76, 59 and 42%. Nothing was
  knocked over, and the duster is back in its stand. An earlier run ended with the duster on the floor: it had turned 27 degrees in the hand from brushing against books. It now keeps more away from things and from the back of a shelf, and takes
  a fresh grip at the stand once the duster has turned 8 degrees.
- **An arm against the bookcase:** one whole-room run pressed on it with 286 N (64 lbf). The robot plans its way first and then lifts its arms a little so that it may drive faster, and up there an upper arm met a shelf. It now checks the way
  again with the arms up, and leaves them low if that isn't clear. This is in the shared driving code, so other chores get it too.
- **By camera,** things went back within about 11 mm (0.43 in) of where they stood.

Before the arm mounts changed and before the check for touching parts, so only a hint: dresser 1 with 84% and two bookshelves by camera with 87% fell short of the 90%; coffee table 0 by camera had 93% and passed.

## Results with the damp rag

A dresser top 1.0 x 0.45 m (39 x 18 in), 0.82 m (32 in) high, with a vase that stays and a candle, a photo frame and a box that wait on the kitchen counter meanwhile. Exact positions only. Three layouts that nobody had looked at. They passed the first time, and again after the way of emptying the tub for used rags changed; these numbers are from the second time:

| Layout | Free top wiped | Things back within | Robot time | Checks |
| --- | --- | --- | --- | --- |
| 20 | 89% | 2 mm (0.08 in) | 12 min | all pass |
| 21 | 89% | 2 mm (0.08 in) | 12 min | all pass |
| 22 | 89% | 2 mm (0.08 in) | 13 min | all pass |

- The rag presses with about 2.7 N (0.61 lbf).
- **Not for:** screens and anything plugged in, bare or waxed wood, paper, books. It refuses a top that isn't marked as safe to get damp, shelves with a board above, and tops with something taller
  than 1.12 m (44 in) above the floor that stays, such as a table lamp: the arm can't pass over it with a rag hanging down.

- **Water and the gripper,** agreed with the work on [washing the robot's fingers](../../sim/hand_washing/README.md): water only lands on the cloth past the fingertips, 9 cm (4 in) from the palm, and a hand with a wet rag never
  points above level, so that nothing runs towards the motors. Measured on layout 20: the hand was level or lower all the way. Water running along the fingers isn't simulated. Afterwards a dry-off on a towel is enough, except before dishes, food
  or clean clothes, which need a full wash (`homebot/data/hygiene.yaml`).
- **Cheapest real test:** weigh a few rags dry, damp, and after wiping a table, and look at the table for streaks. That settles how much water a rag takes and leaves.

## What isn't done

- Enough coverage between boards.
- A hand that is 3 mm (0.12 in) off or grips less firmly, and the speed limits and distances of the plan for people and pets.
- The damp rag by camera, and on a table or TV stand.
- Dust itself: a spot counts as clean once the fluff or the rag was pressed on it. How much dust a pass really picks up isn't simulated.
- Dusting the things themselves, screens included. The duster's covers are changed by a person.

## Input and time

Asked on 1 January 2027 at 19:28 UTC, at the same time as [wiping counters](../../sim/counter_wiping/README.md), which was built side by side and lent the rag, the tap and the hamper. No questions were asked of the user. Unasked input, 19:30 to 19:31: use several rags
instead of wringing them out, carry used ones on the robot and put them all in the hamper, and don't wipe the robot's tray for now.

| Time (UTC) | After | What |
| --- | --- | --- |
| 19:28 | 0:00 | Asked |
| about 21:08 | 1:40 | **First plausible solution:** a dresser dusted, three things moved aside and back, every check passed, exact positions |
| about 21:58 | 2:30 | The same by camera |
| about 00:20 | 4:52 | Damp rag: the whole chore on two layouts, from the tap to the hamper; the wrist still touched the dresser |

`dev_time/dusting/` has processor hours and wall time by step, but only from about 23:45 on: that kind of log didn't exist before. The model's work was sorted afterwards from the session's events and covers all of it, from 19:28 to 04:44:
399 replies, 1 h 08 min of the model's own time, about $41 at list price. Building took 35% of the price, looking things up 26%, and starting and waiting for runs 19%. Output tokens are estimates, for 310 of the replies a rough guess.
`python tools/devlog.py report dusting` shows the rest.
