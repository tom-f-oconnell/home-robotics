# Short tops, hem first, with the sleeves carried 1.5 cm further: 8 of 20, and 9 of 20 with pads, 2026-12-30, RTX 3090

`KINDS=top_short EXTRA="--hem-first"` at 2fb224e, both designs, two starts, 20 runs, no crashes. Friction is the usual
0.25 / 0.61 / 0.61 (cloth on cloth, on the table, on the fingers; guesses).

| Folding order, usual friction | Start | tall_onepost | pitch_onepost |
| --- | --- | --- | --- |
| Hem first, sleeves 1.5 cm further (this run) | seed 0 | 1 of 5 | 2 of 5 |
| Hem first, sleeves 1.5 cm further (this run) | seed 1 | 2 of 5 | 3 of 5 |
| Sides first (`refuse_shorttops`, some garments still in pieces) | seed 0 | 4 of 5 | 0 of 5 |
| Sides first (`refuse_shorttops`, some garments still in pieces) | seed 1 | 5 of 5 | 1 of 5 |

- On tall_onepost hem first is worse than sides first here (3 of 10 against 9 of 10), on pitch_onepost better (5 of 10
  against 1 of 10).
- Seen_5 and Unseen_0 fail in all four runs. Seen_0 passes in all four.
- Of the 11 failures that ran to the end, 8 still miss the distance between the sleeve ends (p2-p3), by 0.2 to 6.6 cm.
  Six have the hem too narrow (p4-p5), by 1.8 to 3.7 cm. Four miss the length from shoulder to hem (p0-p4 or p1-p5),
  by 0.2 to 2.8 cm, three of them Seen_3.
- The shoulders (p0-p1) are never too narrow by the rule, but Seen_3 now ends at 2.5 to 4.5 cm there, where it was 10 to
  11 cm with sides first. Its limit is 0, so the rule doesn't notice.
- One refusal: Seen_5 on pitch_onepost, seed 0 (the arms would overlap by 42 mm).
- No hand left with cloth on it, no fingers in the table, no arms overlapping. Cloth deep in a finger while held in 10 of
  76 grips, never after opening.

## With silicone-like pads: 9 of 20, no better than without the extra 1.5 cm

The same with `--friction 0.5 0.4 1.0 0.4`, as in [hemfirst_pads_1230](../hemfirst_pads_1230/README.md), 20 runs, no
crashes. That run differs only in the 1.5 cm, so this shows what it does.

| Hem first, pads | Start | tall_onepost | pitch_onepost |
| --- | --- | --- | --- |
| Sleeves 1.5 cm further (this run) | seed 0 | 2 of 5 | 3 of 5 |
| Sleeves 1.5 cm further (this run) | seed 1 | 1 of 5 | 3 of 5 |
| As before | seed 0 | 4 of 5 | 3 of 5 |
| As before | seed 1 | 1 of 5 | 3 of 5 |

- The sleeve ends (p2-p3) don't come closer together on average. Over the 19 pairs of runs that ran to the end, the
  change is 0.0 cm: closer in 11 (by up to 5.9 cm), further apart in 8 (by up to 7.0 cm).
- That spread is much larger than the 1.5 cm, so where the sleeves end depends mostly on something else.
- p2-p3 is over its limit in 9 of the 10 failures that ran to the end, by 0.1 to 6.3 cm. The hem is too narrow (p4-p5)
  in 3, by 0.1 to 1.4 cm.
- The shirts don't come out too narrow at the shoulders: p0-p1 is 10.5 cm or more in every run.
- Unseen_0 now passes on pitch_onepost from both starts, and Seen_3 no longer passes in any of the four runs (three of
  four before).
- One refusal: Seen_5 on pitch_onepost, seed 0, fold 1 (the arms would overlap by 36 mm). It wasn't refused before.
- 6 pass and are neat, as before. No hand left with cloth on it, no fingers in the table, no arms overlapping. Cloth deep
  in a finger while held in 2 of 76 grips, never after opening.

The recordings (.npz) and videos are on hal in `fold_runs/hemfirst4_usual_seed0`, `_seed1`, `hemfirst4_pads_seed0` and
`_seed1`.
