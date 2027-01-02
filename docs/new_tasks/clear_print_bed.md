# Clearing a 3D printer's bed

<img src="../clips/clear_print_bed.webp" width="480" alt="The robot lifts the steel sheet off a 3D printer, bends it over a small stand, tips the print into a bin, puts the sheet back and wipes it">

*`tall_onepost` takes the sheet off, bends it over the yellow stand so that the print lets go, tips the print into the bin, puts the sheet back, wipes it and starts the next print.
**Exact positions:** the simulator told it where things stood. 13x speed.*

Simulation only, January 2027. Task: `homebot/tasks/clear_print_bed.json`. Scene and what it fakes: [sim/print_bed](../../sim/print_bed/README.md). Why it was the first task, and older results with the stock robot: [task-learning.md](../task-learning.md).

**Stage: `varied`.** Exact positions throughout. Finding things by camera and the stress tests (hands 3 mm off, less grip) have not been done.

## Results

| Robot | Layouts | Passed every check |
| --- | --- | --- |
| `tall_onepost` | 30 to 44 | 13 of 15 |
| `tall_onepost` | 50 to 69, after fixing what those showed | 17 of 20 |
| `tall_onepost` | 70 to 79, after one more fix | 6 of 10 |
| `tall_onepost` | 80 to 89, same chore code with the finer arm shapes of 2 January | 8 of 10 |
| stock | 30 to 37, same code as the first row | 7 of 8 |
| stock | 0, 40, 70, final code | 3 of 3 |

Nobody had looked at a layout before it was scored: 44 of 55 for `tall_onepost` in all. The last two rows ran on the final code for this chore: 14 of 20, so expect about 7 in 10. Two runs were first counted as passes although a step had failed its check (layouts 76 and 85). The stock robot hasn't been run with the finer arm shapes. The print came off in every run that got as far as bending the sheet.

The eleven misses:

| What went wrong | Layouts |
| --- | --- |
| A wrist rests on the table while the sheet goes back (15 to 20 N / 3.4 to 4.5 lbf) | 30, 40 (both pass since), 71 |
| An upper arm hits the table's edge beside the bin (70 to 197 N / 16 to 44 lbf) | 53 (passes since), 77 |
| The gripper knocks the printer's frame while wiping | 78 |
| No clear way straight back from the printer | 56 |
| No place to stand from which the sheet can be put back | 60 |
| The arm would have folded to within 3 mm of itself while putting the sheet back, so the robot stopped | 88 |
| The sheet bent 7.4 and 7.5 degrees where the step asks for 7.6. The print still came off and the rest of the chore went well | 76, 85 |

Layout 18, looked at earlier, fails too: the printer stands so far back that the left wrist can't clear the table. **The most common cause is the table's edge** (5 of the 11, and layout 18). Standing the printer a few cm nearer the edge, or on a 2 cm (0.8 in) board, should help. Neither has been tried.

## What changed for `tall_onepost`

- **A loose stand instead of a bar on the bin.** The left arm sits on a 45 cm post, so its lowest level grip is 60 cm above the floor, and the bar was at 38 cm. The stand is 17 cm (6.7 in) high, weighs 1 kg (2.2 lb), is held only by its own weight and can be put away. It moved 0.2 mm at most in the first 45 runs.
- **Fingers 5 degrees down at the sheet,** which lifts the wrist off the table. At 7 degrees and more the sheet turned in the fingers and its back edge stayed on the magnet.
- **The sheet drops the last 4 mm** onto its magnet, so the wrists stay higher.
- **Wiping:** it stands where it has 15 mm of reach to spare, and wipes a row that is still out of reach from a second spot.
- **It backs away from the printer** before returning the pad. The straight way led through the printer's frame.

## Changes to the simulation

- **The magnet weakens with distance** (to about a third for every 3 mm). Before, it kept its full 30 N (6.7 lbf) on the back edge of a sheet that was already peeled. This makes peeling easier. The 3 mm is a guess.
- **`noslip_iterations` is now 10** instead of 3, as in the other chores.
- **No check was loosened,** and one was added: the stand must stay within 2 cm and 2 degrees of where it was.
- **A bug in the shared arm code:** turning a hand between two poses that differ only by rounding sent invalid commands. Fixed in `homebot/robot.py`, with a test.

## Shortcuts

The full list is in the scene's [README](../../sim/print_bed/README.md). The ones that matter most:

| Shortcut | Why it matters |
| --- | --- |
| Positions come from the simulator | The hands have to meet two tabs on a 1 mm sheet |
| The sheet has two tabs for the fingers | The real one has none; its front edge overhangs the bed |
| The print lets go once the sheet bends 6 degrees | Depends on the plastic and the temperature. The robot reaches 7.4 to 7.8 degrees, with both wrist motors at their limit |
| OctoPrint is a stand-in | No real printer has been connected |

## A cheap real test

Lay the cooled sheet with a print on it over a 17 cm high edge, such as a box, and push down both sides by 12 mm. See whether the print lets go, and with a kitchen scale under the box, how hard that is. If 8 degrees isn't enough, the arms need another way to bend it, as their wrists have nothing to spare.
