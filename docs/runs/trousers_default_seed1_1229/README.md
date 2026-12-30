# Long trousers from a second starting position: 24 of 24 pass, 2026-12-29, RTX 3090

`KINDS=pant_long SEED=1 run_garment_types.sh` at d0e832c, both designs, no crashes. The defaults are now the
peak path and letting go 3 cm short of the waistband.

| Design | Seed 0 (`../trousers_short_1229`) | Seed 1, before (`../types_tall_seed1_1229`) | Seed 1, now |
| --- | --- | --- | --- |
| tall_onepost | 12/12 | 9/12 | 12/12 |
| pitch_onepost | 12/12 | not run | 12/12 |

- With these settings all 12 garments have passed on both designs from both starting positions, 48 of 48 runs.
- 19 of the 24 are also neat (tall_onepost 9, pitch_onepost 10).
- Hands within 0.2 mm of where they were sent, nothing in the table, arms at least 5 cm apart.
- `stab_check.py`: no cloth more than 2 mm inside a finger in any of the 48 pinches.

The recordings (.npz) and videos are on hal in `fold_runs/trousers_default_seed1`.
