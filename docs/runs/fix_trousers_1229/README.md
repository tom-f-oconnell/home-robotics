# Carrying the trouser leg over in an arc: worse, 2026-12-29, RTX 3090

`KINDS=pant_long run_garment_types.sh` at bd75f17, seed 0, both designs, 24 runs, no crashes. For long
trousers the only change to the folding routine since `../types_1229` is the leg's path, now `--leg-path arc`.

| Design | Low path (types_1229) | Arc |
| --- | --- | --- |
| tall_onepost | 8/12 | 5/12 |
| pitch_onepost | 9/12 | 4/12 |
| Both | 17/24 | 9/24 |

- No garment went from fail to pass. Eight runs went from pass to fail: PL_046, PL_053 and PL_079 on both
  designs, PL_022 and PL_Pants106 on pitch_onepost.
- All the misses are p0-p2 or p1-p3, which have to stay above a limit. The arc left them shorter, not longer:
  by 0.7 and 0.8 cm on average on tall_onepost, 0.9 and 1.3 cm on pitch_onepost.
- The hands went where they were sent (within 0.2 mm), and stayed above the table.
- `stab_check.py`: no cloth more than 2 mm inside a finger, in any of the 48 pinches.

One starting position. The recordings (.npz) and videos are on hal in `fold_runs/fix_trousers_seed0`.
