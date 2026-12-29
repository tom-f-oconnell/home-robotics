# The 33 garments from a second starting position: `run_garment_types.sh`, 2026-12-29, RTX 3090

Seed 1 on tall_onepost, at the same commit as pitch_onepost's seed 0 runs. 33 runs, no crashes, 23 passed:
the same total as seed 0 (`../types_1229`). Not run on pitch_onepost.

| Garment | Seed 0 | Seed 1 | Failed both times |
| --- | --- | --- | --- |
| Long tops | 8/11 | 8/11 | TCLC_028, TCLO_027, TNLO_034 |
| Short tops | 2/5 | 1/5 | TCSC_067, TCSO_Baggy_Shirt, TNSC_Top231 |
| Long trousers | 8/12 | 9/12 | PL_030, PL_Pants095, PL_Pants100 |
| Short trousers | 5/5 | 5/5 | |

- 31 of the 33 garments gave the same result from both positions, so most failures belong to the garment, not
  to where it lay. The two that changed: long trousers PL_022 (failed, then passed) and short top
  TNSC_Tshirt3 (passed, then failed).
- The six long tops and trousers that failed each missed one distance. The four short tops missed two or three.
- Two short tops also had a hand end up far from where it was sent: TCSC_067 by 8.8 cm, TCSO_Baggy_Shirt
  by 4.0 cm. In both, the fingertips went just into the table (0.8 and 0.4 mm).
- `stab_check.py`: after opening, no cloth was more than 2 mm inside a finger in any run. While closed, five
  short tops, including the one that passed, had 1 to 4 points at 2.0 to 2.6 mm.

`stab_tall_onepost.csv` has one line per pinch. The recordings (.npz) and videos are on hal in
`fold_runs/types_tall_seed1*`.
