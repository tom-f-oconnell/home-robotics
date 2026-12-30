# Short tops, hem first, with silicone-like pads on the fingers' inner faces: 7 of 10 pass, 2026-12-30, RTX 3090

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

The recordings (.npz) and videos are on hal in `fold_runs/hemfirst3_pads_seed0`.
