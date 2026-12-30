# Drawing a thin tray out from under a finished fold: 12 of 16 arrive as hoped, 2026-12-30, RTX 3090

`run_tray.sh` at 17a94e9 (the sloped tray), with the same eight folds as in [shelf_1230](../shelf_1230/README.md), in
the same order. Two frictions each (cloth on cloth, on the table, on the tray; all guesses), 16 cases, no crashes.

The aim is cover of about 0.8 or more (the area the fold covers at the end, as a share of before) with spread under
about 2 cm (how far its points are from where they'd be if it had stayed as folded, mean). Each cell is cover, spread.
Bold: meets the aim.

| Design | Fold | 0.25, 0.61, 0.6 | 0.5, 0.4, 0.6 |
| --- | --- | --- | --- |
| tall_onepost | Long top Seen_5 (not neat) | **0.98, 0.3 cm** | 0.77, 1.0 cm |
| tall_onepost | Long top Seen_8 | **0.91, 0.3 cm** | 0.73, 1.2 cm |
| tall_onepost | Short trousers Seen_6 | **1.02, 0.5 cm** | **0.85, 1.4 cm** |
| tall_onepost | Long trousers Seen_0 | **0.98, 0.2 cm** | **0.92, 0.2 cm** |
| pitch_onepost | Long top Seen_6 | **0.92, 0.2 cm** | 0.76, 0.9 cm |
| pitch_onepost | Long top Seen_8 | **0.91, 0.3 cm** | 0.71, 1.4 cm |
| pitch_onepost | Short trousers Seen_6 | **1.03, 0.5 cm** | **0.82, 1.1 cm** |
| pitch_onepost | Long trousers Seen_0 | **0.98, 0.3 cm** | **0.91, 0.2 cm** |

- At 0.25, 0.61, 0.6 all eight meet the aim. At 0.5, 0.4, 0.6 the four trousers do and the four long tops don't: they
  cover 0.71 to 0.77, with the worst 5% of points 4 to 6 cm out of place.
- No fold shifted on the tray while carried, and all landed within 2.1 cm of where the tray had them.
- An earlier tray (36927ce, flat, stopped after 10 cases) dragged the folds 3 to 14 cm and met the aim in 4 of 10. Its
  friction on the tray was 0.4, so not only the shape differs.

The cloth recordings are on hal in `carry_runs/tray_1230_0414`, and the earlier tray's in `carry_runs/tray_1230_0358`.
