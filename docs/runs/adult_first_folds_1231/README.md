# Clothes in a grown man's size, first folds with the corrected cloth: they don't count, the fingers were in the cloth, 2026-12-31, RTX 3090

`adult_fold.py` at 48f4faf, 10 substeps, 20 iterations, asset Seen_8, one start each, known positions. T-shirt stopped after 2 folds,
trousers after 4 (they got to 2). Here the cloth no longer sinks into the table (0 points in all four), and layers start untangled.

**None of these folds can be trusted.** Newton keeps the cloth's points out of the fingers, not its faces, so the fingers cut into the
cloth as they close. That holds the cloth too well, and it stays on the opened hand.

| Garment | Design | Fold | Off just before the hand left (right / left), mm | Off at the end, mm |
| --- | --- | --- | --- | --- |
| T-shirt | tall_onepost | 1 | 27 / 38 | 84 / 38 |
| T-shirt | tall_onepost | 2 | 47 / 35 | 47 / 44 |
| T-shirt | pitch_onepost | 1 | 29 / 30 | 119 / 31 |
| T-shirt | pitch_onepost | 2 | 39 / 15 | 37 / 79 |
| Long trousers | tall_onepost | 1 | 9 / 2 | 226 / 226 |
| Long trousers | tall_onepost | 2 | 25 / 24 | 33 / 222 |
| Long trousers | pitch_onepost | 1 | 27 / 3 | 224 / 227 |
| Long trousers | pitch_onepost | 2 | 32 / 112 | 108 / 120 |

- The trousers' third fold was refused as out of reach on both designs (115 and 80 mm), after the cloth had been dragged away.
- `stab_*.csv` (from `stab_check.py`): cloth is inside the fingers in all 16 grips. `hook.png` shows it lying over the opened
  fingertip and hanging down on both sides.
- Cloth passing through cloth, edges, when settled at 2 s and after fold 2: T-shirts 31 and 612 to 628, trousers 4 to 13 and 157 to 201.
- 1.4 to 1.8 s per frame with two or three jobs on the GPU.

What came next: grabs with the faces kept out of the fingers, [grab_faces_1231](../grab_faces_1231/README.md).

Files: `fold_results.csv`, `folds.csv` (every fold and hand), `stab_*.csv`, `hook.png`. The recordings are on hal in `fold_runs/adult12_*`.
