# A folded pile slid off the tray, with the cloth kept out of the fingertips and the tray: a slick tray and holding the fold work, 2026-12-31, RTX 3090

`run_hold_faces.sh` and `run_hold_inside.sh` at 3a381c1, so with the shorter contact range (a8bf5b7) and the corrected friction
threshold (45a4a99). They replace the runs at 6e56aca and 29efa10, which had neither; the spreads differ by 0.5 cm at most.

`tray_bench.py --faces`, neat piles the size of a large T-shirt (28 x 25 cm), long trousers (28 x 29) and a sweater (30 x 28), 1.5 cm
past the tray. "Hold": the fingertips press on the fold, 3 cm in, from before the tray tilts. One run per case, and about 1 cm of
scatter between runs. Bold: meets the aim (cover 0.8 or more, spread under 2 cm).

| Pile, cm | Layers' friction | Tray 0.2, hold | Tray 0.4, hold | Tray 0.6, hold | Tray 0.6, no hold |
| --- | --- | --- | --- | --- | --- |
| 28 x 25 | 0.25 | **1.2 cm** | 3.1 cm | 3.2 cm | 5.9 cm |
| 28 x 25 | 0.5 | **1.1 cm** | **1.6 cm** | 2.6 cm | 5.2 cm |
| 28 x 29 | 0.25 | **1.6 cm** | | | |
| 30 x 28 | 0.25 | **1.5 cm** | | | |

- With the hold nothing went into the fingertips or the tray (`stab.txt`). Without it the fingertips still cut in 2 to 3 mm for a while,
  so those two are rough.
- Few cloth edges pass through cloth: 22 at most (layers 0.5, tray 0.4).
- The tray's friction is a guess at what a slick coating gives; nothing was measured on a real tray.

## Held nearer the middle: at least as good, 12 of 12 meet the aim

`run_hold_inside.sh`, tray 0.2. The pitch arm usually can't reach the tray's far end, so here the fingertips hold the fold further in.
Spread, cm; one run per case, two where the 3 cm was in both benches.

| Pile, cm | Layers' friction | 3 cm in | 6 cm in | 9 cm in | 13 cm in |
| --- | --- | --- | --- | --- | --- |
| 28 x 25 | 0.25 | 1.2 | 1.3 | 1.0 | 1.0 |
| 28 x 25 | 0.5 | 1.1 | 0.5 | | 0.5 |
| 28 x 29 | 0.25 | 1.6, 1.8 | 1.2 | 1.3 | 0.7 |
| 30 x 28 | 0.25 | 1.5 | 1.5 | 1.2 | 1.1 |

Cover is 0.94 or more, nothing went more than 0.2 mm into the fingertips or the tray (`stab_inside.txt`), and cloth passed through
cloth only for a while in one case (28 x 25 at 6 cm, 12 edges, none at the end).

Files: `with_hold.csv`, `without_hold.csv`, `stab.txt`, `hold_inside.csv`, `stab_inside.txt`. The recordings are on hal in
`carry_runs/hold_faces_1231_0831` and `hold_inside_1231_0823`.
