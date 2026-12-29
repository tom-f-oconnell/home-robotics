# Folding garments the routines weren't tuned on: `run_garment_types.sh`, 2026-12-29, RTX 3090

All 33 garments LeHome released, one starting position each (seed 0), on both designs with the left arm on a
45 cm post. 66 runs, no crashes. Each design passed 23 of 33: 20 garments passed on both, 7 on neither.

| Garment | tall_onepost | pitch_onepost | Failed on both |
| --- | --- | --- | --- |
| Long tops | 8/11 | 9/11 | Seen_2 |
| Short tops | 2/5 | 0/5 | Seen_0, Seen_5, Unseen_0 |
| Long trousers | 8/12 | 9/12 | Seen_2, Seen_6, Seen_7 |
| Short trousers | 5/5 | 5/5 | |
| All | 23/33 | 23/33 | 7 |

- Long tops and long trousers: each of the 12 failures missed one of LeHome's distances, by 0 to 2.6 cm.
- Short tops: the weak kind. Five of the 8 failures missed more than one distance. The pitch design also failed
  on Seen_8, the garment the routine was tuned on.
- The robot itself went wrong in two runs, both short tops on the pitch design. Seen_0: fingertips 5.3 cm
  inside the table, then the arms overlapping by 9 mm. Seen_5: fingertips 1.6 cm inside the table.
- On tall_onepost, short top Seen_0, a hand ended up 3.4 cm from where it was sent.

One starting position per garment, so a single pass or fail near a limit says little.

`summary.txt` has every run and fold, the two `.csv` files one line per run. The two designs ran side by side
from different commits (`commit.txt`) with the same simulation code. The recordings (.npz) and videos are on
hal in `fold_runs/types_1229_hal*` (tall_onepost) and `fold_runs/types_pitch_seed0*` (pitch_onepost).
