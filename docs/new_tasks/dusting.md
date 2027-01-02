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
python -m homebot.run dust_damp --candidates --seeds 0
```

What is in reach, what it moves and what it leaves, and what is assumed: [sim/dusting/README.md](../../sim/dusting/README.md).

**Stage: 3, varied layouts** ([what the stages are](developing_a_new_task.md)), joined partway on 2 January 2027. Runs by camera were already done on some layouts, but no layout set aside for it has passed yet.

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
1 to 1.4 N (0.22 to 0.31 lbf), at most 4.4 N (0.99 lbf).

| Furniture, layout | Positions | Away from things | All | Robot time | Checks |
| --- | --- | --- | --- | --- | --- |
| Dresser 0 | exact | 93% | 89% | 11 min | all pass |
| Dresser 1 | exact | 84% | 80% | 11 min | coverage fails |
| Dresser 2 | exact | 94% | 87% | 10 min | all pass |
| TV stand 1 | exact | 95% | 85% | 7 min | all pass |
| Coffee table 0 | camera | 93% | 91% | 9 min | all pass |
| Dresser 0 | camera | 94% | 92% | 11 min | all pass |
| Dresser 1 | camera | 83% | 82% | 11 min | coverage fails |
| TV stand 1 | camera | 95% | 81% | 7 min | all pass |
| Two bookshelves, 1 | camera | 87% | 71% | 4 min | coverage fails |

- **Bookshelves are the weak spot.** With exact positions, single shelves came out between 65 and 97%. Between boards the arm has little room beside books and vases.
- **By camera,** things went back within 8 to 13 mm (0.3 to 0.5 in) of where they stood; on the coffee table within 5 mm.
- **A later change to the shared code broke the dresser run:** a lifted candle met the arm that holds the duster. That arm now goes up while the other one moves things. @@RERUN@@

## Results with the damp rag

A dresser top 1.0 x 0.45 m (39 x 18 in), 0.82 m (32 in) high, with a vase that stays and a candle, a photo frame and a box that wait on the kitchen counter meanwhile. Exact positions only.

@@DAMP@@

- The rag presses with about 2.7 N (0.61 lbf).
- **Not for:** screens and anything plugged in, bare or waxed wood, paper, books. It refuses a top that isn't marked as safe to get damp, shelves with a board above, and tops with something taller
  than 1.12 m (44 in) above the floor that stays, such as a table lamp: the arm can't pass over it with a rag hanging down.

## What isn't done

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
