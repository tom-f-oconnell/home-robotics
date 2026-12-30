# Laying trouser legs 3 cm short of the waistband: 47 of 48 pass, 2026-12-29, RTX 3090

`KINDS=pant_long run_garment_types.sh` at acc07e1 with `--leg-short 0.03`, seed 0, both designs, once with
each leg path. 48 runs, no crashes, the same 12 garments and starting positions as `../types_1229`.

| Leg path | Short of the waistband | tall_onepost | pitch_onepost | Both |
| --- | --- | --- | --- | --- |
| low (`../types_1229`) | 1.2 cm | 8/12 | 9/12 | 17/24 |
| arc (`../fix_trousers_1229`) | 1.2 cm | 5/12 | 4/12 | 9/24 |
| low | 3 cm | 12/12 | 11/12 | 23/24 |
| peak | 3 cm | 12/12 | 12/12 | 24/24 |

- Letting go 3 cm short is what helps. The low path was otherwise unchanged, and went from 17 to 23. The two
  paths are one run apart, too close to choose between.
- p0-p2 and p1-p3, the distances that were too small before, grew by 1.3 to 1.8 cm on average with both
  paths. p0-p4 and p1-p5, which must stay small, grew by 0.8 to 1.5 cm, so there is less room there now.
- That is how the one failure happened: PL_079 on pitch_onepost with the low path, p1-p5 7.9 cm against a
  limit of 7.0.
- Passed and also neat: 18 of 24 with peak, 17 of 24 with low.
- `stab_check.py`: no cloth more than 2 mm inside a finger in any of the 96 pinches.

One starting position. The recordings (.npz) and videos are on hal in `fold_runs/trousers_peak_seed0` and
`fold_runs/trousers_lowshort_seed0`.
