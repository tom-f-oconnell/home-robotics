# Piles the size of a grown man's folded clothes: the tray keeps all 6 neat, one hand none of 6, 2026-12-30, RTX 3090

`run_adult.sh` at 44e5d3a. Neat four-layer piles, not folds made by the robot, and there is no arm in this test. The aim
is cover of 0.8 or more (the area covered at the end, as a share of before) with spread under 2 cm (how far points are from
where they should be, mean). One run each, no crashes.

Drawn off the sloped tray with 1.5 cm hanging over (cover, spread). Friction is cloth on cloth, on the table, on the
tray. All 6 meet the aim.

| Pile | 0.25, 0.61, 0.6 | 0.5, 0.4, 0.6 |
| --- | --- | --- |
| T-shirt, 28 x 25 cm | 1.01, 1.6 cm | 0.92, 1.0 cm |
| Trousers, 28 x 29 cm | 0.96, 1.5 cm | 0.92, 1.1 cm |
| Sweater, 30 x 28 cm | 0.98, 1.5 cm | 0.93, 1.1 cm |

Gripped by the folded edge with one hand, 4 cm in, closed to 6 mm, usual friction. None meet the aim.

| Pile | 12 cm jaws | Stock fingers |
| --- | --- | --- |
| T-shirt, 28 x 25 cm | 0.58, 3.6 cm | fell off the hand |
| T-shirt folded once more, 28 x 12.5 cm | 0.75, 2.5 cm | 0.54, 5.1 cm |
| Sweater folded once more, 30 x 14 cm | 0.71, 3.1 cm | not run |
| Sweater, 30 x 28 cm | 0.55, 4.3 cm | not run |

- The jaws held every pile, but the layers slip apart: in three of the four, two layers keep only 3 to 7 of about 45
  pinched points until the hand opens, and the other two 26 to 32.
- With the 20 x 22 cm fold the same jaws laid down 0.88 to 1.00 with 1.1 to 1.7 cm in 6 of 8 cases
  ([carry_friction_1230](../carry_friction_1230/README.md)). Folding once more helps, but not enough.
- Cloth more than 2 mm into a finger only at the moment of pinching, in 2 of 6 cases; none while hanging or after.

The recordings are on hal in `carry_runs/adult_1230_1417`.
