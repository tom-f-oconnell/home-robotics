# The 17 garments that used to be in pieces, folded again as one piece: 28 of 34 pass, 2026-12-30, RTX 3090

At 9bb7fb5, which joins the pieces along their seams (see [loose_pieces_1229](../loose_pieces_1229/README.md)). Usual
friction and settings, both designs, no crashes and no refusals.

| Start | Garment | tall_onepost | before | pitch_onepost | before |
| --- | --- | --- | --- | --- | --- |
| seed 0 | Long tops | 7 of 8 | 6 of 8 | 6 of 8 | 5 of 8 |
| seed 0 | Short tops | 2 of 3 | 2 of 3 | 1 of 3 | 0 of 3 |
| seed 0 | Long trousers | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| seed 0 | Short trousers | 2 of 2 | 2 of 2 | 2 of 2 | 2 of 2 |
| seed 1 | Long trousers | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| seed 1 | Short trousers | 2 of 2 | 2 of 2 | 2 of 2 | not run |

"Before" is the same garments in pieces, from the latest earlier runs of each.

- Seed 0 passes 28 of 34, and passed 25 of 34 before. So on the whole the loose pieces had not flattered the pass counts.
- With the 16 garments that were always one piece (`refuse_*`), all 33 garments at seed 0 pass 31 of 33 on tall_onepost
  and 27 of 33 on pitch_onepost.
- Still failing: long top Seen_2 on both designs, Seen_9 on pitch_onepost; short tops Unseen_0 on both designs, Seen_5
  on pitch_onepost.
- `pieces_apart.py`: one piece in all 46 runs. No fingers in the table and no arms overlapping.
- `stab_check.py`: at seed 0, cloth deep in a finger while held in 7 of 124 grips, 6 of them short tops, and never
  after opening. None in the 24 grips at seed 1.

How far the folded edge ends from where it was planned (`fold_edge.py`, seed 0, `edges_sewn_seed0.csv`; medians of the
absolute values):

| Garment | Folds | Middle of the edge | Worst strip | Turned from the table's edge |
| --- | --- | --- | --- | --- |
| Long tops | 16 | 4.5 mm | 9 mm | 2.8 degrees |
| Long trousers | 8 | 17 mm | 22 mm | 2.9 degrees |
| Short trousers | 4 | 23 mm | 32 mm | 3.9 degrees |
| Short tops | 6 | 29 mm | 36 mm | 13.6 degrees |

`edges_refuse_others_seed0.csv` is the same for 56 earlier folds, some of them of garments in pieces. The recordings
are on hal in `fold_runs/sewn_seed*`.
