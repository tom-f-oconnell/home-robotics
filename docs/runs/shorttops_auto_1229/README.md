# Letting the robot choose how a short top lies: worse, 2026-12-29, RTX 3090

`KINDS=top_short EXTRA="--layout auto" run_garment_types.sh` at 4a9fc4f, both designs, two starting positions.
20 runs, no crashes, 3 passed.

| Design, starting position | Fixed layout | Chosen layout |
| --- | --- | --- |
| tall_onepost, seed 0 | 4/5 (`../fix_tops_1229`) | 0/5 |
| pitch_onepost, seed 0 | 0/5 (`../fix_tops_1229`) | 1/5 |
| tall_onepost, seed 1 | 1/5 (`../types_tall_seed1_1229`, before the new hem fold) | 2/5 |
| pitch_onepost, seed 1 | not run | 0/5 |

- The layout is chosen without cloth, by whether the arms fit. That did keep the fingertips out of the table
  on pitch_onepost, where they went in by up to 5.3 cm before.
- The folds got worse instead. 15 of the 17 failures miss one of LeHome's distances. 13 of the 20 runs lay the
  shirt turned by 70 degrees and centred within 3 cm of the same place.
- The other two failures fold well enough, but the arms overlap: Seen_3 on tall_onepost seed 0 (5 mm) and
  Seen_0 on pitch_onepost seed 1 (14 mm). The check without cloth didn't foresee it.
- Two more tall_onepost runs also have a robot fault: Seen_5 seed 0, arms overlapping by 5 mm; Seen_8 seed 1,
  right arm jumped (13.5 rad/s), hand 19 cm from its target.
- Two folds missed completely: Seen_3 seed 0 (77 cm) and Seen_5 seed 1 (24 cm), both on pitch_onepost.
- `stab_check.py`: no cloth deep in a finger after opening, in any run.

The recordings (.npz) and videos are on hal in `fold_runs/shorttops_auto_seed0` and `_seed1`.
