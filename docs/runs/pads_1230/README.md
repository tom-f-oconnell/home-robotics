# Silicone-like pads on the fingers' inner faces only: 27 of 42 pass, 2026-12-30, RTX 3090

`KINDS="top_long top_short pant_short" EXTRA="--friction 0.5 0.4 1.0 0.4"` at 51c716c: friction of cloth on cloth, on the
table, on the fingers' inner faces, and on the rest of the fingers (all guesses). One start (seed 0), both designs, 42
runs, no crashes. Compared, for the same garments, with the whole finger grippy ([grippy2_1230](../grippy2_1230/README.md))
and with the usual friction (0.25 / 0.61 / 0.61, [sewn_1230](../sewn_1230/README.md) and the `refuse_*` runs).

| Garment | Design | Pads | Whole finger grippy | Usual friction |
| --- | --- | --- | --- | --- |
| Long tops | tall_onepost | 7 of 11 | 5 of 11 | 10 of 11 |
| Long tops | pitch_onepost | 7 of 11 | 4 of 11 | 9 of 11 |
| Short tops | tall_onepost | 3 of 5 | 1 of 5 | 4 of 5 |
| Short tops | pitch_onepost | 1 of 5 | 2 of 5 | 1 of 5 |
| Short trousers | tall_onepost | 4 of 5 | 5 of 5 | 5 of 5 |
| Short trousers | pitch_onepost | 5 of 5 | 4 of 5 | 5 of 5 |
| All | both | 27 of 42 | 21 of 42 | 34 of 42 |

- The open hand never left with cloth on it. With the whole finger grippy it did in 25 of 42 runs of these garments.
- It still passes fewer than the usual friction. Cloth on cloth is 0.5 here instead of 0.25, and cloth on table 0.4
  instead of 0.61, so the cloth's own friction is probably what costs the rest.
- Short tops: hem first with the same pads passes 7 of 10 ([hemfirst_pads_1230](../hemfirst_pads_1230/README.md)), sides
  first here 4 of 10. From a second start they pass 4 of 10 each (below).
- Two refusals, both short tops on pitch_onepost: Seen_8 (the arms would overlap by 7 mm) and Seen_0 (out of reach by
  18 mm). They count as failures above.
- Neat by our own check as well: 5 on tall_onepost, 4 on pitch_onepost.
- No fingers in the table and no arms overlapping. `stab_check.py`: cloth deep in a finger while held in 3 of 162
  grips, all short tops on tall_onepost, and never after opening.

## Short tops from a second starting position: 4 of 10

`KINDS=top_short SEED=1` with the same friction, at acc6455, 10 runs, no crashes.

| Folding order, with pads | Start | tall_onepost | pitch_onepost | Pass and neat | Refused |
| --- | --- | --- | --- | --- | --- |
| Sides first | seed 0 | 3 of 5 | 1 of 5 | 0 | 2 |
| Sides first | seed 1 | 2 of 5 | 2 of 5 | 0 | 4 |
| Hem first | seed 0 | 4 of 5 | 3 of 5 | 3 | 0 |
| Hem first | seed 1 | 1 of 5 | 3 of 5 | 3 | 0 |

- Over both starts, sides first passes 8 of 20 and hem first 11 of 20. That is too close to call on passes alone, but
  only sides first gets refused (6 of 20) and only hem first gives ones that pass and are neat (6 of 20).
- Passing here: Seen_8 and Unseen_0 on tall_onepost, Seen_3 and Unseen_0 on pitch_onepost.
- Refused, counted as failures: Seen_0 and Seen_3 on tall_onepost (the arms would overlap by 6 and 7 mm), Seen_0 and
  Seen_5 on pitch_onepost (out of reach by 26 and 17 mm).
- The other two miss by little: Seen_5 on tall_onepost is 1.6 cm too narrow at the hem (p4-p5), and Seen_8 on
  pitch_onepost has its sleeve ends 0.5 cm too far apart (p2-p3).
- No hand left with cloth on it, no fingers in the table, no arms overlapping. Cloth deep in a finger while held in 5 of
  48 grips, never after opening.

## Long trousers: 22 of 24

`KINDS=pant_long SEED=0` with the same friction, at acc6455, 24 runs, no crashes, no refusals.

| Long trousers | tall_onepost | pitch_onepost |
| --- | --- | --- |
| Pads | 11 of 12 | 11 of 12 |
| Whole finger grippy | 11 of 12 | 10 of 12 |
| Usual friction | 12 of 12 | 12 of 12 |

- With these, all 33 garments on both designs from seed 0: 49 of 66 pass with pads, 42 with the whole finger grippy and
  58 with the usual friction.
- Failing: Seen_7 on tall_onepost (p0-p4 18.8 cm, at most 8.9) and Seen_4 on pitch_onepost (p1-p5 11.5 cm, at most 8.5).
- 10 on each design pass and are neat.
- No hand left with cloth on it, no fingers in the table, no arms overlapping, and no cloth deep in a finger in 48 grips.

The recordings (.npz) and videos are on hal in `fold_runs/pads_seed0`, `pads_shorttops_seed1` and `pads_trousers_seed0`.
