# Long tops and trousers with unsafe folds refused: nothing refused, 2026-12-29, RTX 3090

`KINDS="top_long pant_long pant_short" SEED=0 run_garment_types.sh` at 1488099, both designs, 56 runs, no crashes.
The robot refused none of them, so the check costs nothing on these garments.

| Garment | tall_onepost before | now | pitch_onepost before | now |
| --- | --- | --- | --- | --- |
| Long tops (`../fix_tops_1229`) | 8/11 | 9/11 | 10/11 | 8/11 |
| Long trousers (`../trousers_short_1229`, peak) | 12/12 | 12/12 | 12/12 | 12/12 |
| Short trousers (`../types_1229`) | 5/5 | 5/5 | 5/5 | 5/5 |
| All | 25/28 | 26/28 | 27/28 | 25/28 |

- The five failures are long tops that miss p4-p5 alone, by 0.7 to 2.0 cm: Seen_2 and Seen_9 on both designs, Seen_5
  on pitch_onepost.
- Three long tops changed result, none by a refusal: Seen_5 now passes on tall_onepost and fails on pitch_onepost,
  Seen_9 fails on pitch_onepost.
- No fingers in the table and no arms overlapping in any run; hands within 1 cm of where they were sent.
- `stab_check.py`: no cloth deep in a finger after opening.

The recordings (.npz) and videos are on hal in `fold_runs/refuse_others_seed0`.
