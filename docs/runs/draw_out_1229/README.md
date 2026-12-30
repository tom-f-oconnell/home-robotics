# Drawing a finished fold out by its near edge with both hands: moves it, but spoils the fold, 2026-12-29, RTX 3090

`--pull 0.05 0` at f91406e: both hands take the two ends of the fold's near edge and draw it out, to leave it 5 cm over
the table's front edge. Two garments of each kind (Seen_3, Seen_8) on both designs, seed 0, 12 runs, no crashes.

| Garment | Out over the edge (mm, of 50), tall / pitch | Met LeHome's rule before, tall / pitch | After |
| --- | --- | --- | --- |
| Long top Seen_3 | 29 / 17 | yes / yes | no / yes |
| Long top Seen_8 | 37 / 33 | yes / no | no / no |
| Long trousers Seen_3 | 31 / 0 | yes / yes | yes / yes |
| Long trousers Seen_8 | 30 / 35 | yes / yes | no / no |
| Short trousers Seen_3 | 10 / 13 | yes / yes | no / no |
| Short trousers Seen_8 | 9 / 14 | yes / yes | yes / no |

- 11 of 12 folds met the rule before, 4 of 12 after. It moves the cloth more than pressing did (`../pull_1229`),
  but never the full 5 cm.
- Layers hang down over the edge: 13 to 26 cm in five runs, and to the floor in one that still meets the rule (long
  trousers Seen_3 on tall_onepost).
- No fingers in the table, no arms overlapping, nothing refused.

The recordings (.npz) and videos are on hal in `fold_runs/draw_out_seed0`.
