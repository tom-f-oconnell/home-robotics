# Short tops, hem first, with silicone-like pads on the fingers' inner faces: 7 of 10 pass, then 4 of 10, 2026-12-30, RTX 3090

`KINDS=top_short EXTRA="--hem-first --friction 0.5 0.4 1.0 0.4"` at 51c716c: friction of cloth on cloth, on the table,
on the fingers' inner faces, and on the rest of the fingers (all guesses). One start (seed 0), both designs, 10 runs,
no crashes, no refusals.

| Folding order and friction | tall_onepost | pitch_onepost |
| --- | --- | --- |
| Hem first, pads (this run) | 4 of 5 | 3 of 5 |
| Sides first, whole finger grippy ([grippy2_1230](../grippy2_1230/README.md)) | 1 of 5 | 2 of 5 |
| Sides first, usual friction ([sewn_1230](../sewn_1230/README.md) and `refuse_shorttops`) | 4 of 5 | 1 of 5 |

- No hand left with cloth on it in any run. With the whole finger grippy it did in 28 of 66 runs, over all garments.
- Two things changed at once here, the folding order and the pads. Sides first with the same pads passes 4 of 10
  ([pads_1230](../pads_1230/README.md)), so the order helps too.
- Failing: Seen_5 on both designs, Unseen_0 on pitch_onepost.
- Neat by our own check as well: 2 on tall_onepost, 1 on pitch_onepost.
- No fingers in the table, no arms overlapping, and `stab_check.py` finds no cloth deep in a finger.

## Second starting position: 4 of 10

The same command with `SEED=1`, 10 runs, no crashes, no refusals.

| Folding order and friction, seed 1 | tall_onepost | pitch_onepost |
| --- | --- | --- |
| Hem first, pads | 1 of 5 | 3 of 5 |
| Sides first, usual friction (`refuse_shorttops`, some garments still in pieces) | 5 of 5 | 1 of 5 |

- Over both starts, hem first with pads passes 11 of 20: 5 of 10 on tall_onepost, 6 of 10 on pitch_onepost.
- Seen_0 is the only garment that passes in all four runs. Seen_5 fails in all four.
- Of the 6 failures, 5 miss the distance between the sleeve ends (p2-p3) and 2 the hem's width (p4-p5). Five miss by 0.6
  to 2.7 cm, and one by 7.2 cm (Seen_5 on pitch_onepost).
- Sides first with pads also passes 4 of 10 from this start, so 8 of 20 over both ([pads_1230](../pads_1230/README.md)).
  Hem first is only slightly ahead on passes, but none are refused (6 of 20 are with sides first).
- No hand left with cloth on it. No fingers in the table, no arms overlapping. Cloth deep in a finger while held in 3
  of 40 grips, never after opening.

The recordings (.npz) and videos are on hal in `fold_runs/hemfirst3_pads_seed0` and `_seed1`.
