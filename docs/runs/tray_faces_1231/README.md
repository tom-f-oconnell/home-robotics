# A folded pile slid off the tray, with the cloth kept out of the fingertips and the tray: a slick tray and holding the fold work, 2026-12-31, RTX 3090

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

Files: `with_hold.csv`, `without_hold.csv`, `stab.txt`. The recordings are on hal in `carry_runs/hold_faces_1231_0301`.
