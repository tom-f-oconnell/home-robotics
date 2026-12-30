# Long tops with pads and `--hem-width flat`: 12 of 22 pass, no better than 14, 2026-12-30, RTX 3090

`KINDS=top_long EXTRA="--friction 0.5 0.4 1.0 0.4 --hem-width flat"` at acc6455, both designs, 22 runs, no crashes, no
refusals. The comparison is the same friction without `flat`, [pads_1230](../pads_1230/README.md).

| | tall_onepost | pitch_onepost |
| --- | --- | --- |
| Pads, flat hem width | 6 of 11 | 6 of 11 |
| Pads, as before | 7 of 11 | 7 of 11 |

The hem's width at the end (p4-p5, cm), before and with `flat`:

| Garment | At least | tall_onepost | flat | pitch_onepost | flat |
| --- | --- | --- | --- | --- | --- |
| Seen_0 | 9.0 | 15.3, passes | 14.9, passes | 13.8, passes | 9.7, passes |
| Seen_1 | 9.0 | 13.0, passes | 13.3, passes | 12.4, passes | 13.6, passes |
| Seen_2 | 16.2 | 12.1, fails | 9.9, fails | 10.1, fails | 10.6, fails |
| Seen_3 | 11.6 | 11.6, passes | 11.7, passes | 17.3, passes | 12.5, passes |
| Seen_4 | 9.5 | 13.0, passes | 16.1, passes | 12.6, passes | 13.5, passes |
| Seen_5 | 12.6 | 14.2, passes | 12.7, passes | 17.1, passes | 14.7, passes |
| Seen_6 | 10.8 | 12.4, passes | 13.2, fails | 12.2, fails | 13.7, fails |
| Seen_7 | 11.7 | 10.7, fails | 9.8, fails | 10.3, fails | 8.2, fails |
| Seen_8 | 15.3 | 16.6, passes | 13.1, fails | 17.2, passes | 14.0, fails |
| Seen_9 | 15.3 | 13.3, fails | 11.7, fails | 11.5, fails | 11.3, fails |
| Unseen_0 | 12.2 | 11.9, fails | 12.3, passes | 12.6, passes | 13.5, passes |
| Mean | | 13.1 | 12.6 | 13.4 | 12.3 |

- The hem ends narrower on average, not wider: by 0.5 cm on tall_onepost and 1.1 cm on pitch_onepost.
- One garment is gained (Unseen_0 on tall_onepost), and three runs are lost: Seen_8 on both designs, where the hem is
  too narrow, and Seen_6 on tall_onepost, which misses p0-p4 and p1-p5 instead.
- 8 of the 10 failures miss p4-p5. The other two are Seen_6, on both designs.
- No hand left with cloth on it. No fingers in the table, no arms overlapping, no cloth deep in a finger (88 grips).

One start only. The recordings (.npz) and videos are on hal in `fold_runs/hemflat_pads_seed0`.
