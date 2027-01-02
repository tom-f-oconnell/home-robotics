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

**Stage: 3, varied layouts** ([what the stages are](developing_a_new_task.md)), joined partway on 2 January 2027. Runs by camera were already done on some layouts, @@STAGE@@

## Final checks

Worked out from the simulator's state, not from what the robot believes:

| Check | Passes when |
| --- | --- |
| `surfaces_dusted` (duster) | the fluff was pressed on at least 90% of the surface more than 4 cm (1.6 in) from things that stay |
| `things_as_before` (duster), `things_back` (rag) | everything stands upright where it stood |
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

"Away from things" is the surface more than 4 cm (1.6 in) from anything that stays; the goal there is 90%. "All" counts the edge round such things too. Nothing was knocked over in any of these runs. The duster presses with about
1.1 to 1.4 N (0.25 to 0.31 lbf), at most 4.8 N (1.1 lbf).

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
@@CAM2@@

- **The fix for dresser 22:** the robot set a clock aside, then had gripped it in a way in which it couldn't put it back. It now puts such a thing down and grips it another way. So that layout isn't a blind test any more.
- **What layouts 23 and 25 led to.** The photo frame was one dark color all over, so that the camera step took its front edge for its foot: it now has a photo in it, as a real one does, and is found within 3 mm (0.12 in). The robot also
  lifts its hand when something is under it that shouldn't be, looks for the duster's stand before putting the duster back (stepping back when the duster hides it), and the stand is 2 cm (0.8 in) wider, because squeezed fluff pushed the
  duster out. The fluff is also damped more than before, which is a guess: nobody has measured how much real fluff springs back.
- **Elbow:** in layout 31 the arm skipped 18 strokes because it started them with its elbow almost straight, which can then fold the wrong way. It now starts with the elbow bent.
- **Bookshelves are the weak spot,** 57 to 93% a shelf. Between boards the arm has little room beside books and a plant.
- **Whole room in one go** (layout 0): every thing ended where it stood, but the duster had turned 27 degrees in the hand from brushing against books, and fell on the way back to its stand. Since then it keeps 6 mm (0.24 in) more
  away from things, and it sets the duster back in its stand for a fresh grip once that has turned 8 degrees. The bookcase alone passes everything but coverage now. In that run the duster never turned that far, so the fresh grip itself
  hasn't been tried, and the whole room hasn't been run again.
- **By camera,** things went back within about 11 mm (0.43 in) of where they stood.

Before the arm mounts changed and before the check for touching parts, so only a hint: dresser 1 with 84% and two bookshelves by camera with 87% fell short of the 90%; coffee table 0 by camera had 93% and passed.

## Results with the damp rag

A dresser top 1.0 x 0.45 m (39 x 18 in), 0.82 m (32 in) high, with a vase that stays and a candle, a photo frame and a box that wait on the kitchen counter meanwhile. Exact positions only. Three layouts that nobody had looked at, each run once:

| Layout | Free top wiped | Things back within | Robot time | Checks |
| --- | --- | --- | --- | --- |
| 20 | 88% | 2 mm (0.08 in) | 12 min | all pass |
| 21 | 89% | 2 mm (0.08 in) | 12 min | all pass |
| 22 | 87% | 1 mm (0.04 in) | 12 min | all pass |

- The rag presses with about 2.7 N (0.61 lbf).
- **Not for:** screens and anything plugged in, bare or waxed wood, paper, books. It refuses a top that isn't marked as safe to get damp, shelves with a board above, and tops with something taller
  than 1.12 m (44 in) above the floor that stays, such as a table lamp: the arm can't pass over it with a rag hanging down.

- **Water and the gripper,** agreed with the work on [washing the robot's fingers](../../sim/hand_washing/README.md): water only lands on the cloth past the fingertips, 9 cm (4 in) from the palm, and a hand with a wet rag never
  points above level, so that nothing runs towards the motors. Measured on layout 20: the hand was level or lower all the way. Water running along the fingers isn't simulated. Afterwards a dry-off on a towel is enough, except before dishes, food
  or clean clothes, which need a full wash (`homebot/data/hygiene.yaml`).
- **Cheapest real test:** weigh a few rags dry, damp, and after wiping a table, and look at the table for streaks. That settles how much water a rag takes and leaves.

## What isn't done

- Coverage between boards, and the whole room in one go since the last changes.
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

`dev_time/dusting/` has processor hours and wall time by step, but only from about 23:45 on: that kind of log didn't exist before. Tokens weren't recorded.
