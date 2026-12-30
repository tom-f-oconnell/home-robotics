# Pulling a finished fold along the table with pressed fingertips: it doesn't move, 2026-12-29, RTX 3090

`--pull 0.05 PRESS` at 1ce3f33: after folding, one hand presses its fingertips into the pile and pulls, to leave
the fold 5 cm out over the front edge. One long top, long trousers and short trousers (Seen_3) on both designs,
two depths of press and two guesses at the friction. 24 runs, no crashes.

| Friction, cloth on cloth / on table | Press | Out over the edge (mm, of 50) | Met LeHome's rule before / after |
| --- | --- | --- | --- |
| 0.25 / 0.61 | 4 mm | 0 to 8 | 6/6, 6/6 |
| 0.25 / 0.61 | 10 mm | 0 to 20 | 6/6, 6/6 |
| 0.5 / 0.4 | 4 mm | 0 | 2/6, 2/6 |
| 0.5 / 0.4 | 10 mm | 0 | 2/6, 2/6 |

- The hand moved 5 to 23 cm, and the fold's corner points mostly less than 1.2 cm (once 3.7, for one corner). The
  fingertips slide over the cloth.
- Pressing harder or more friction between layers didn't help.
- The folds were not harmed: every run that met the rule before the pull met it after.
- With friction 0.5 / 0.4 the long top and the long trousers already fail before the pull, on both designs. The
  folding routines depend on that guess.
- `stab_check.py`: no cloth deep in a finger after opening.

The recordings (.npz) and videos are on hal in `fold_runs/pull_*`.
