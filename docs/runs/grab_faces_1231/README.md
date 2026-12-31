# Which grab holds a hem when the fingers can't go through the cloth: hand tipped 30 or 45 degrees, 7 of 120, 2026-12-31, RTX 3090

`run_grab_sweep.sh` at b6e3976: `grasp_bench.py --faces`, one floating hand on a 12 cm wide patch of two layers, 5 mm cells. One run
per case. The fingers of tall_onepost and pitch_onepost are the same in the model, so it holds for both; whether their arms reach
these poses wasn't checked.

A case is good if both layers are held, nothing comes up with the open hand, no cloth is cut by a finger (all `deep_*` 0) and no edge
is stretched 1.5 times or more.

| Sweep | Cases | Both layers held | Not cut | Stretched under 1.5 | Good |
| --- | --- | --- | --- | --- | --- |
| Straight down (`down.csv`, layers 0.5) | 24 | 20 | 6 | 0 | 0 |
| Tipped (`lean.csv`, layers 0.5) | 48 | 32 | 24 | 21 | 5 |
| Tipped, slippery (`lean_slippery.csv`, layers 0.25) | 48 | 32 | 18 | 19 | 2 |

The good ones, all across the edge (yaw 90) and closed to 3.5 mm. Off: how far the edge ends from a clean fold, mean over the edge.

| Layers' friction | Lean | Lean at the drop | Inset, mm | Clear at the drop, mm | Held, lower / upper | Off, cm | Crossings | Longest edge |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 30 | 0 | 15 | 12 | 23 / 42 | 3.0 | 2 | 1.32 |
| 0.5 | 45 | 0 | 15 | 12 | 45 / 57 | 3.6 | 4 | 1.27 |
| 0.5 | 30 | 0 | 25 | 12 | 36 / 58 | 4.5 | 2 | 1.28 |
| 0.5 | 30 | 0 | 25 | 4 | 36 / 60 | 4.9 | 5 | 1.35 |
| 0.5 | 30 | -45 | 25 | 4 | 36 / 79 | 6.2 | 18 | 1.32 |
| 0.25 | 30 | -45 | 25 | 12 | 53 / 72 | 4.1 | 56 | 1.26 |
| 0.25 | 30 | 0 | 25 | 4 | 36 / 65 | 5.3 | 7 | 1.28 |

- Only one setting is good at both frictions: lean 30, 0 at the drop, inset 25 mm, clear 4 mm.
- No case closed to 2.5 mm is good, and none at lean 60.
- Even the best lands the edge 3 cm off on average.

The recordings are on hal in `fold_runs/grab_lean`, `grab_lean025` and `grab_down`.
