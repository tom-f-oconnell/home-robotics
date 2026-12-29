# Which grasps lay a flap where it should go? `grasp_sweep.py`, 2026-12-29, RTX 3090

Code at bad64a1: `--robot stock,tall --cell 0.005 --reps 8`. 24 grasps, 8 repeats each, 192 runs in 42 minutes
with other jobs on the GPU. "Good" means the middle of the folded edge landed within 2.5 cm of a clean fold
and no cloth came up with the hand.

| Fingers | Best grasp | Good | Next best |
| --- | --- | --- | --- |
| stock | straight on (yaw 0), 12 mm in, let go 12 mm above the cloth | 8/8 | yaw 45: 5/8, yaw 90: 4/8 |
| tall (wide flat pads) | yaw 90, 12 mm in, let go 12 mm above | 6/8 | yaw 45: 3/8, yaw 0: 2/8 |

- Taking the cloth 25 mm in, as in LeHome's demonstrations, was good in 2 of 96 runs. 12 mm in: 33 of 96.
- Letting go 60 mm up was good in 5 of 96 runs. 12 mm up: 30 of 96.
- Cloth came up with the opened hand in 30 of 96 runs with the wide pads and 4 of 96 with the stock fingers.

`table.txt` is the printed table, `sweep.csv` has every run.

## Recheck: were the fingers through the cloth?

`check.csv` is `grasp_sweep.py --check` at e41c74d on all 192 recordings. The wide pads were through the cloth in
93 of their 96 runs while carrying it and in 39 while leaving, among them all 30 where cloth came up. The stock
fingers were through it in 24 of 96 while carrying and never once they had opened.

So the wide pads' rows can't be trusted: only 2 of their 15 good runs were never through the cloth. For the stock
fingers it is 18 of 20, and 6 of 8 for their best grasp.
