# Long tops on the tray with grippy cloth: letting less hang over fixes it, 4 of 4, 2026-12-30, RTX 3090

`run_tray_tops.sh` at 8a72a25. The four long tops that folded under in [tray_1230](../tray_1230/README.md), at the same
friction (0.5 cloth on cloth, 0.4 on the table, 0.6 on the tray; guesses). Two remedies: drawing the overhanging part
flat while setting the tray down ("sweep"), and letting 1.5 cm hang past the tray instead of 3.5. 12 cases, no crashes.

Each cell is cover, spread. Bold: meets the aim (cover 0.8 or more, spread under 2 cm).

| Fold | 3.5 cm over (tray_1230) | 3.5 cm, sweep | 1.5 cm, sweep | 1.5 cm |
| --- | --- | --- | --- | --- |
| tall_onepost Seen_5 (not neat) | 0.77, 1.0 cm | 0.63, 2.0 cm | 0.77, 1.0 cm | **0.85, 0.6 cm** |
| tall_onepost Seen_8 | 0.73, 1.2 cm | 0.68, 1.4 cm | **0.80, 0.7 cm** | **0.90, 0.4 cm** |
| pitch_onepost Seen_6 | 0.76, 0.9 cm | **0.80, 1.4 cm** | **0.89, 0.4 cm** | **0.88, 0.3 cm** |
| pitch_onepost Seen_8 | 0.71, 1.4 cm | 0.68, 1.8 cm | **0.85, 0.6 cm** | **0.89, 0.4 cm** |

- With 1.5 cm over the tray and no sweep, all four meet the aim, and three have their worst points within 0.8 cm of
  where they should be (95th percentile; Seen_5 2.1 cm).
- The sweep doesn't help: at 3.5 cm it is worse in three of four, and at 1.5 cm it is never clearly better than none.
- Not tested: whether the robot can put a fold on the tray with only 1.5 cm over, and trousers at 1.5 cm.

The cloth recordings are on hal in `carry_runs/tray_tops_1230_0804`.
