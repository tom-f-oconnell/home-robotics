# Long tops from a second starting position: 20 of 22 pass, 2026-12-30, RTX 3090

`KINDS=top_long ASSETS=all SEED=1 run_garment_types.sh` at d6b079c, usual friction, both designs, 22 runs, no crashes and
no refusals. Every garment is one piece.

| Start | tall_onepost | pitch_onepost |
| --- | --- | --- |
| Seed 1 (this run) | 10 of 11 | 10 of 11 |
| Seed 0 ([sewn_1230](../sewn_1230/README.md) and `refuse_others`) | 10 of 11 | 9 of 11 |

- The one failure on each design is Seen_2, which also failed from the first start on both. It misses only the hem's
  width (p4-p5) each time, at 13.2 to 14.0 cm.
- Neat by our own check as well: 6 on tall_onepost, 7 on pitch_onepost.
- No fingers in the table, no arms overlapping, no cloth deep in a finger (`stab_check.py`, 88 grips).
- An earlier seed 1 run on tall_onepost passed 8 of 11 ([types_tall_seed1_1229](../types_tall_seed1_1229/README.md)),
  with older code and some garments still in pieces. Seen_5 and Seen_9 pass now and didn't then.

The recordings (.npz) and videos are on hal in `fold_runs/toplong_seed1`.
