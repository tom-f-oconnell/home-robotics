# Short tops, hem first, with the sleeves carried 1.5 cm further: 8 of 20 at the usual friction, 2026-12-30, RTX 3090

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

The recordings (.npz) and videos are on hal in `fold_runs/hemfirst4_usual_seed0` and `_seed1`.
