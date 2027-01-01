# Clothes in a grown man's size, folded on simulated cloth: 0 of 6 whole folds pass, 2026-12-30, RTX 3090

**None of this is to be trusted as a measure of the robot.** Three faults in the simulation turned up here: cloth sank into
the table and stuck there (fixed at 22483a4), the cloth was solved too roughly (5 iterations per substep), which makes the
closed fingers lose it, and layers got pushed through each other and stayed tangled. The runs are kept because they show how
these were found.

One start each, asset Seen_8, known positions unless it says camera. A pass fits 32 x 36 cm and fills 80 % of its
rectangle.

| Garment | Design | Commit | Ends, cm | Fills | Off by fold (right / left hand), mm |
| --- | --- | --- | --- | --- | --- |
| T-shirt | tall_onepost | 16c861a | 48.1 x 63.0 | 71 % | 28/148, 170/65, then 85 to 337 |
| T-shirt | pitch_onepost | 16c861a | 45.7 x 64.4 | 77 % | 27/145, 188/61, then 58 to 360 |
| T-shirt | tall_onepost | aa40fdc | 51.6 x 67.9 | 81 % | 40/63, 132/106, then 20 to 332 |
| T-shirt | pitch_onepost | aa40fdc | 57.9 x 65.3 | 74 % | 39/60, 77/58, then 30 to 269 |
| Long trousers | tall_onepost | 9178838 | 26.4 x 105.5 | 75 % | 4/104, 40/29, 83/25, 33/89, then 397, 359 |
| Long trousers | pitch_onepost | 9178838 | 28.3 x 90.0 | 77 % | 15/94, 72/31, 72/52, 51/54, 17, then 405, 801 |
| Long trousers, camera | tall_onepost | 9178838 | 28.9 x 104.8 | 78 % | 11/97, 19/31, 87/64, 24, then 442, 311 |

The camera run is not one of the 6. Its first look was 6 to 26 mm off, and its first four folds landed about as well as with known positions.

## The trousers' ends

Folds 1 to 4 halve the width; then one hand turns each end over, and there the cloth slips out. Each row starts from the
same recorded cloth (known_adult_tall before fold 5) and tries that fold again.

**That cloth was already tangled**, which was only found afterwards: at x 12.7, y 44 cm 576 cloth edges pass through other cloth
in a 6 cm box, and the clump there hardly moves while the hand pulls. Every row pulled against it, so none of them says
much about the grip or the lift.

| Change | Design | Points near the fingers: closed, lifted, at drop | Off, mm |
| --- | --- | --- | --- |
| None (the whole run above) | tall_onepost | 409, 103, 42 | 397 |
| Wider grip, 16 mm | tall_onepost | 249, 0, 0 | 457 |
| Wider grip, 15 mm | pitch_onepost | 298, 35, 0 | 456 |
| Lower lift | tall_onepost | 438, 266, 58 | 386 |
| Lower lift, 6 mm grip | tall_onepost | 469, 312, 112 | 356 |
| Cloth kept out of the table | tall_onepost | 440, 8, 0 | 479 |
| Cloth kept out of the table | pitch_onepost | 434, 97, 97 | 432 |
| **Assumed grip**: held cloth glued to the hand, no limit | tall_onepost | 422, 417, 423 | 49 |

- With the cloth glued to the hand, the pull on it rose from 4 to 23 N (0.9 to 5.2 lbf), although only about 0.2 N (0.045 lbf) of cloth hung from it.
  `stretch.png` shows why: a strip is stretched to several times its length, back to a spot where cloth is 6 to 13 cm
  inside the table.
- In known_adult_tall 38 points were inside the table before fold 5 and 159 after it. The T-shirt at aa40fdc had none on either design.
- With 20 iterations and the table fixed (34dc5bc, tall_onepost) the hand held 425, 298 and 105 points and landed 392 mm off, still
  held back by the tangle.
- `tangle_check.py` on known_adult_tall: 1838 crossings once the cloth had settled at 2 s, 4246 at 31 s, 6087 at 64 s, 12861 at 77 s.
  The clump formed between 30 and 38 s, during fold 3.

## Cloth in the table in the earlier, doll-size runs

`sink_dollsize.csv`: 326 recordings, looked at every 0.5 s, points more than 1 mm inside the table and 1 cm in from its edges.

| Friction of cloth on cloth, on the table | Recordings with 5 or more points inside | With 50 or more |
| --- | --- | --- |
| 0.25, 0.61 (usual): all others | 1 of 118 | 0 of 118 |
| 0.25, 0.61 (usual): short tops | 19 of 46 | 1 of 46 |
| 0.5, 0.4: pads or grippy fingers | 126 of 162 | 56 of 162 |

So the scores with pads or grippy fingers need rerunning. Why that friction makes the cloth sink isn't known.

Files: `fold_results.csv` (all runs above, plus the ones stopped after two folds), `folds.csv` (every fold: how far off,
points near the fingers), `stretch.png`. The recordings are on hal in `fold_runs/`.
