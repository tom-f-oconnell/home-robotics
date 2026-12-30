# Choosing how a short top lies, second try: helps on one design, 2026-12-29, RTX 3090

`KINDS=top_short run_garment_types.sh` at 663d613, with `--layout auto` from two starting positions, and with
the fixed layout from the second. 30 runs, no crashes.

| Design | Starting position | Fixed layout | Chosen layout |
| --- | --- | --- | --- |
| tall_onepost | seed 0 | 4/5 (`../fix_tops_1229`) | 4/5 |
| tall_onepost | seed 1 | 1/5 | 4/5 |
| pitch_onepost | seed 0 | 0/5 (`../fix_tops_1229`) | 1/5 |
| pitch_onepost | seed 1 | 1/5 | 0/5 |
| Both | both | 6/20 | 9/20 |

- Better than the first try (`../shorttops_auto_1229`, 3 of 20).
- On tall_onepost the layout changed in 4 of 10 runs, and all 4 passed. Two of those garments (Seen_5 and
  Unseen_0, seed 1) failed with the fixed one.
- The third gain at seed 1, Seen_0, had the same layout both times: p4-p5 was 8.4 cm with one run and above the
  limit of 8.6 with the other. So part of the difference is chance.
- On pitch_onepost no tried layout fitted in 5 of 10 runs, and those kept the fixed one. Where it did change,
  1 of 5 passed.
- pitch_onepost still drives its fingertips into the table, by up to 12 cm, with the arms overlapping: Seen_0 and
  Seen_5 with either layout, and Unseen_0 with the fixed one. Seen_5 at seed 0 did so (2.2 cm) even with a layout
  that was found to fit.
- Seen_0 passes on tall_onepost with a hand 3.5 cm (seed 0) and 8.9 cm (seed 1) from where it was sent.
- None of the 11 passes and only 3 of the 19 failures are neat.
- `stab_check.py`: fingers clearly through the cloth only in the pitch_onepost runs that went into the table.

The recordings (.npz) and videos are on hal in `fold_runs/shorttops_auto2_seed0`, `_auto2_seed1` and
`_fixed_seed1`.
