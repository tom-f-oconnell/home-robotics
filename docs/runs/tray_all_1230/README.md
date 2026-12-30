# The tray with 1.5 cm hanging over: all 16 arrive as hoped, 2026-12-30, RTX 3090

At d1a7b25: the longer tray, 1.5 cm of the fold hanging past it instead of 3.5, and no sweep. Same eight folds and
friction (cloth on cloth, on the table, on the tray; guesses) as in [tray_1230](../tray_1230/README.md), where 12 of 16
met the aim. 16 cases, no crashes.

The aim is cover of 0.8 or more (the area the fold covers at the end, as a share of before) with spread under 2 cm (how
far its points are from where they'd be if it had stayed as folded, mean). Each cell is cover, spread. All meet the aim.

| Design | Fold | 0.25, 0.61, 0.6 | 0.5, 0.4, 0.6 | 0.5, 0.4, 0.6 at 3.5 cm (tray_1230) |
| --- | --- | --- | --- | --- |
| tall_onepost | Long top Seen_5 (not neat) | 1.00, 0.2 cm | 0.86, 0.6 cm | 0.77, 1.0 cm |
| tall_onepost | Long top Seen_8 | 0.98, 0.2 cm | 0.86, 0.5 cm | 0.73, 1.2 cm |
| tall_onepost | Short trousers Seen_6 | 1.07, 0.5 cm | 1.02, 0.4 cm | 0.85, 1.4 cm |
| tall_onepost | Long trousers Seen_0 | 1.00, 0.3 cm | 0.99, 0.2 cm | 0.92, 0.2 cm |
| pitch_onepost | Long top Seen_6 | 1.00, 0.2 cm | 0.91, 0.3 cm | 0.76, 0.9 cm |
| pitch_onepost | Long top Seen_8 | 1.00, 0.2 cm | 0.88, 0.4 cm | 0.71, 1.4 cm |
| pitch_onepost | Short trousers Seen_6 | 1.09, 0.5 cm | 1.02, 0.4 cm | 0.82, 1.1 cm |
| pitch_onepost | Long trousers Seen_0 | 1.01, 0.3 cm | 0.97, 0.2 cm | 0.91, 0.2 cm |

- The worst points (95th percentile) are within 2.0 cm everywhere, and within 0.9 cm in 12 of 16.
- The folds land up to 3.1 cm from where the tray had them (short trousers, usual friction); the rest within 1.8 cm.
- The long tops still lose the most cover with grippy cloth, 0.86 at worst.
- Not tested: whether the robot can put a fold on the tray with only 1.5 cm over. The tray starts under the fold here.

The cloth recordings are on hal in `carry_runs/tray_1230_0933`.
