# Short tops hemmed one corner at a time, long tops with less hem stretch, 2026-12-29, RTX 3090

`KINDS="top_long top_short" run_garment_types.sh` at bd75f17, seed 0, both designs, 32 runs, no crashes. The
same garments and starting positions as `../types_1229`. A little better, and no garment got worse.

| Garment | tall_onepost before | now | pitch_onepost before | now |
| --- | --- | --- | --- | --- |
| Long tops | 8/11 | 8/11 | 9/11 | 10/11 |
| Short tops | 2/5 | 4/5 | 0/5 | 0/5 |

- Newly passing: short tops TCSC_067 and TCSO_Baggy_Shirt on tall_onepost, long top TCLC_002 on
  pitch_onepost.
- The fifth short top on tall_onepost, TNSC_Top231, is folded well enough for LeHome's rule. It fails because
  the right arm jumped (57.9 rad/s at 25.8 s) and ended up 36 cm from where it was sent. It didn't before.
- TCSC_067 passes, but with a hand 3.5 cm from where it was sent, as before.
- On pitch_onepost two short tops still go wrong at the robot. TCSC_067: fingertips 5.3 cm inside the table,
  arms overlapping by 4.8 cm (0.9 cm before). TCSO_Baggy_Shirt: fingertips 1.5 cm inside the table.
- `stab_check.py`: a finger was clearly through the cloth in those same two runs only (8.1 and 5.1 mm). No
  cloth was deep in a finger after opening in any run that passed.

One starting position. The recordings (.npz) and videos are on hal in `fold_runs/fix_tops_seed0`.
