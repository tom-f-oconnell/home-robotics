# Dishes by camera, whole chores on hal, 2026-12-31

Loading (layouts 12 to 14) and unloading (layouts 18 to 20) with tall_onepost and pitch_onepost: `--vision`, realistic dishwasher.
Each run once unless it says otherwise. "Finds itself" is `--localize`; otherwise the simulator tells the robot where it is.

**Correction, 2027-01-01:** all "finds itself" runs here are too good in one respect. By mistake the robot worked out its own position as if it knew exactly how
its camera sits on its head. See `robot/vision/README.md`, "Finding itself". They are to be repeated.

| Loading, pieces in the racks | Told where it is | Finds itself (baf84c8) | Told where it is, OAK-D (708bd1e) |
| --- | --- | --- | --- |
| tall_onepost, layout 12 | 17 of 21 | 19 of 21 | not run |
| tall_onepost, layout 13 | 17 of 17 | stopped, see below | 17 of 17 |
| tall_onepost, layout 14 | 17 of 22 | 13 of 22 | 14 of 22 |
| pitch_onepost, layout 12 | 20 of 21, again 18 | not run | not run |
| pitch_onepost, layout 13 | 14 of 17, again 14 | 11 of 17 | 13 of 17 |
| pitch_onepost, layout 14 | 16 of 22 | 15 of 22 | 15 of 22 |
| On the layouts both ran | | 58 of 82, told 64 | 59 of 78, other camera 64 |

A repeat can differ by two pieces, so the gaps of 5 and 6 pieces may be partly luck.

| Unloading, layouts 18 to 20, both robots | Told where it is | Finds itself (2d3aabf) |
| --- | --- | --- |
| Dishes on the shelf | 60 of 64 | 63 of 64 |
| Cutlery in the right slot | 32 of 50 | 32 of 50 |

- Before baf84c8, finding itself could break down partway: after some pieces were in the racks, no place could be reached any more, with an
  empty list of reasons. At 182214f I stopped three tall_onepost loads for that (13 of 19, 10 of 15 and 3 of 4 pieces tried).
  The two pitch_onepost loads finished: 13 of 21 and 14 of 17. At 5c5e660 it was 19 of 21 (tall_onepost) and 14 of 21 (pitch_onepost) on layout 12.
  At baf84c8 it happened four times in four loads, one piece at a time.
- On layout 14 the same pieces fail whatever the camera or the setting. Out of six runs: glass_2 5, teaspoon_2 5, spoon_4 5,
  chef_knife_1 4. Mugs fail 11 times of 18.
- The chef knife is never held when it fails: the hand is 16 to 17 mm off in height on every try, which looks like one steady error.
- Glasses and mugs are mostly lost while being pulled to the counter's edge: a finger stops 33 mm up, on the rim.

"Told where it is" ran 5c5e660 with a small local fix for a crash; the repeats ran f8de6a9.
Files: `runs.csv` (one line per run), `pieces.csv` (one line per piece). Logs on hal in `fold_runs/localize_1231/`.
