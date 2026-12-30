# All 33 garments with grippier cloth and fingertips: 42 of 66 pass, instead of 57, 2026-12-30, RTX 3090

`--friction 0.5 0.4 1.0` (cloth on cloth, cloth on table, fingertips on cloth; guesses) at 9bb7fb5, where every garment
is one piece. One start (seed 0), both designs, 66 runs, no crashes.

The comparison is the usual friction, 0.25 / 0.61 / 0.61: `sewn_seed0` for garments that used to be in pieces, and the
`refuse_*` runs for the rest. Pitch_onepost's comparison for short tops Seen_3, Seen_5 and Unseen_0 is still the one
from before the pieces were joined.

| Garment | tall_onepost | usual friction | pitch_onepost | usual friction |
| --- | --- | --- | --- | --- |
| Long tops | 5 of 11 | 10 of 11 | 4 of 11 | 9 of 11 |
| Short tops | 1 of 5 | 4 of 5 | 2 of 5 | 0 of 5 |
| Long trousers | 11 of 12 | 12 of 12 | 10 of 12 | 12 of 12 |
| Short trousers | 5 of 5 | 5 of 5 | 4 of 5 | 5 of 5 |
| All | 22 of 33 | 31 of 33 | 20 of 33 | 26 of 33 |

- The trousers mostly still pass. The tops mostly don't: 12 of 32, instead of 23.
- The open hand left with cloth still on it in 28 of 66 runs. In the 66 `refuse_*` runs at the usual friction it never
  did. That is the likely reason for many of the failures, though 16 runs passed all the same.
- One refusal: short top Seen_0 on pitch_onepost, out of reach by 18 mm. It is counted as a failure above.
- Neat by our own check as well: 13 of 33 on tall_onepost, 13 of 33 on pitch_onepost.
- No fingers in the table and no arms overlapping.
- `stab_check.py`: cloth deep in a finger in 2 of 212 grips, both short tops on tall_onepost: Seen_3 as the hand
  opened (this one passed), and Seen_8 while held.
- `pieces_apart.py`: one piece in all 66.

The recordings (.npz) and videos are on hal in `fold_runs/grippy2_seed0`.
