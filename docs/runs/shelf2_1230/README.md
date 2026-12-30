# The pull-out shelf again, pushed in a second time if the edge rides in: 8 of 16 stay, 2026-12-30, RTX 3090

`run_shelf.sh` at 76c85d7, with the same eight folds as in [shelf_1230](../shelf_1230/README.md), in the same order.
Two frictions each (cloth on cloth, on the table, on the shelf; all guesses), 16 cases, no crashes.

Each cell has the strips to grip (of 8; 4 or more means enough edge to grip), then how often the shelf was pushed in,
then how far the cloth on the table moved, 95th percentile. Bold: stays (under 1 cm, nothing slides off).

| Design | Fold | 0.25, 0.61, 0.4 | 0.5, 0.4, 0.4 |
| --- | --- | --- | --- |
| tall_onepost | Long top Seen_5 (not neat) | **3, once, 0.3 cm** | 3, twice, 1.0 cm |
| tall_onepost | Long top Seen_8 | **7, once, 0.6 cm** | 1, twice, 7.6 cm |
| tall_onepost | Short trousers Seen_6 | 0, twice, 1.7 cm | 0, twice, 4.9 cm |
| tall_onepost | Long trousers Seen_0 | **8, once, 0.6 cm** | **8, once, 0.7 cm** |
| pitch_onepost | Long top Seen_6 | **8, once, 0.9 cm** | 0, twice, 24.7 cm |
| pitch_onepost | Long top Seen_8 | **8, once, 0.3 cm** | **8, once, 0.6 cm** |
| pitch_onepost | Short trousers Seen_6 | 0, twice, 1.8 cm | 0, twice, 1.6 cm |
| pitch_onepost | Long trousers Seen_0 | **8, once, 0.3 cm** | 5, twice, 1.0 cm |

- 8 of 16 have enough edge to grip, and 7 of those also stay.
- All 8 cases pushed in once stayed. None of the 8 pushed in twice did, though two missed by 0.04 cm or less.
- The short trousers fail on both designs at both frictions, with nothing to grip.
- At 0.25, 0.61, 0.4, 6 of 8 stay; at 0.5, 0.4, 0.4, 2 of 8.

The cloth recordings are on hal in `carry_runs/shelf_1230_0315`.
