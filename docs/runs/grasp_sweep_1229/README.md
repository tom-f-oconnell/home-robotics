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

Not checked for fingers cutting through the cloth, which can drag it along: in `../carry_front_1229` the wide pads
did that in every fold they held.
