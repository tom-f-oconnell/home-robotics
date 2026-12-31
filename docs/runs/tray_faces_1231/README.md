# A folded pile slid off the tray, with the cloth kept out of the fingertips and the tray: a slick tray and holding the fold work, 2026-12-31, RTX 3090

**Provisional:** in these runs contacts were looked for about 1 cm away from the fingertips and the tray, which can push cloth from the
wrong side (fixed at a8bf5b7). Both benches are being run again.

`run_hold_faces.sh` at 6e56aca: `tray_bench.py --faces`, neat piles the size of a large T-shirt (28 x 25 cm), long trousers (28 x 29)
and a sweater (30 x 28), 1.5 cm past the tray. "Hold": the fingertips press on the fold from before the tray tilts. One run per case.
Bold: meets the aim (cover 0.8 or more, spread under 2 cm).

| Pile, cm | Layers' friction | Tray 0.2, hold | Tray 0.4, hold | Tray 0.6, hold | Tray 0.6, no hold |
| --- | --- | --- | --- | --- | --- |
| 28 x 25 | 0.25 | **1.3 cm** | 3.0 cm | 3.2 cm | 6.4 cm |
| 28 x 25 | 0.5 | **1.0 cm** | **1.5 cm** | 2.7 cm | 5.6 cm |
| 28 x 29 | 0.25 | 2.1 cm | | | |
| 30 x 28 | 0.25 | **1.5 cm** | | | |

- With the hold nothing went into the fingertips or the tray (`stab.txt`). Without it the fingertips still cut in 2 mm for a while, so
  those two are rough.
- Few cloth edges pass through cloth: 14 at most, but 32 with tray 0.6, layers 0.25 and the hold, which is doubtful.
- The tray's friction is a guess at what a slick coating gives; nothing was measured on a real tray.
- Earlier tonight the same benches ran without `--faces` (`run_recheck.sh`, `run_hold.sh`). Their fingertips cut 2 to 4 mm into the
  cloth, so those tray scores don't count and aren't kept here.

## Held nearer the middle: at least as good, 12 of 12 meet the aim

`run_hold_inside.sh` at 29efa10, tray 0.2. The pitch arm usually can't reach the tray's far end, so here the fingertips hold the fold
further in. Spread, cm; one run per case.

| Pile, cm | Layers' friction | Far end (above) | 3 cm in | 6 cm in | 9 cm in | 13 cm in |
| --- | --- | --- | --- | --- | --- | --- |
| 28 x 25 | 0.25 | 1.3 | | 1.1 | 0.9 | 0.9 |
| 28 x 25 | 0.5 | 1.0 | | 0.5 | | 0.7 |
| 28 x 29 | 0.25 | 2.1 | 1.8 | 1.3 | 1.6 | 0.9 |
| 30 x 28 | 0.25 | 1.5 | | 1.4 | 1.2 | 0.8 |

Cover is 0.94 or more, nothing went more than 1 mm into the fingertips or the tray (`stab_inside.txt`), and no cloth passed through cloth except in the
sweater at 13 cm (21 edges at worst, 10 at the end).

Files: `with_hold.csv`, `without_hold.csv`, `stab.txt`, `hold_inside.csv`, `stab_inside.txt`. The recordings are on hal in
`carry_runs/hold_faces_1231_0301` and `hold_inside_1231_0319`.
