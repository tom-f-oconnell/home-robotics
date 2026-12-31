# Finding garments with the robot's head camera

Optional: without `--eyes`, the fold routines read key points from the simulator.

1. The robot moves both arms out of the picture and looks at the table: one picture for the tall robot, two with the
   head turned for the pitch robot, whose camera is 35 cm lower.
2. The pictures are redrawn as seen from straight above (`garment.from_above`), using the known height of the table.
3. The garment is what differs from an earlier picture of the empty table (`garment.Table.outline`). Shadows darken all
   colours alike, so they are told from cloth by hue.
4. A small network (1.6 million weights, `garment_points.onnx`) marks six points on the outline: shoulders, sleeve ends and
   hem corners, or waistband corners, crotch sides and leg ends. It sees only the outline, no colour or cloth
   texture, so simulated and real pictures look alike to it. It learned from FoldNet's garments (1,080 meshes, CC BY 4.0,
   varied in cut, flat and partly folded, spoiled as a camera would). LeHome's garments weren't used, so they are the test.
5. `sim/laundry_folding/lehome_points.py` shifts the points to where the fold routines expect them.

```bash
python sim/laundry_folding/seeing.py --robot tall_onepost,pitch_onepost --picture see.png      # one look, errors in cm
python sim/laundry_folding/adult_fold.py --robot pitch_onepost --garment pant_long --assets all --paper --eyes
HOMEBOT_EYES_SAVE=looks ...                    # keep every look as a picture: found (red), simulator (green)
sim/laundry_folding/run_train_points.sh cuda:0  # train again (3.8 GB of GPU memory, 25 minutes on a 3090)
```

## Results (2026-12-31, clothes in men's L and 32 x 34)

One look (`seeing.py`, one position each): both robots found all 32 garments. Median error of each point the folds use is 1 to 4 cm;
the worst such point of a garment is 2.5 to 5 cm off in the median. Largest: 34 cm (Seen_8 of the "shorts", a skirt: a waist point),
13 cm (Unseen_0 of the long trousers, joggers whose narrow waistband the network misses).

Folding without cloth (`adult_fold.py --paper --eyes`), on the 76 cm deep table, one starting position each:

| Garment | tall_onepost | pitch_onepost |
| --- | --- | --- |
| Long trousers | 12 of 12 | 12 of 12 |
| Shorts | 5 of 5 | 5 of 5 |
| T-shirts | 4 of 4 | 3 of 4 (Seen_5: no hand can turn the strip's end over) |

This shows that the points are good enough for the arms' plan. It doesn't show that cloth folds: runs with simulated cloth
are under way, and T-shirts don't fold reliably there with exact points either.

The paper cloth was changed on the way: when one half of the upper leg is pulled into place, its far end now stays put. It used
to slide along, which made `--eyes` fail. In the one simulated-cloth recording so far (long trousers Seen_8,
tall_onepost, exact points) it moved 4 to 6 mm, and the pull faded out over about 40 cm beyond the hand. That run failed later: the
strip's end slipped out of the single hand that turns it over, on both ends, so `--eyes` runs may fail there too.

### On simulated cloth

One run so far (hal, long trousers Seen_8, tall_onepost, 9178838, 60 cm table), against one with exact points and the same code.
**Both failed**, at the same step: one hand has to turn each end over, and the cloth slips out of it. Up to there the camera
did about as well. The first look was 6 to 26 mm off, and the outline follows the cloth in all 8 pictures.
Distance of each fold from its place (mm, right and left hand):

| Fold | 1 | 2 | 3 | 4 | 5 (end) | 6 (end) |
| --- | --- | --- | --- | --- | --- | --- |
| Camera | 11, 97 | 19, 31 | 87, 64 | 24, - | -, 442 | 311, - |
| Exact points | 4, 104 | 40, 29 | 83, 25 | 33, 89 | -, 397 | 359, - |

## What is still not real

- The robot is told where the table is and whether it sees a top or trousers, and needs a picture of the empty table
  from each place it stands. The simulation uses one picture for all places, because it moves the cloth, not the robot.
- After a drive, the robot's place is exact.
- Layers can't be told apart. Once one leg lies on the other, its edge is remembered from where the hands let go of it.
  On simulated cloth (one garment, exact points, both robots) that edge really lay 0.4 to 10 cm from there after the first carry,
  and 2.5 to 9 cm after being pulled on. A hand grabs 2 cm in from the remembered edge, so it will sometimes miss the upper leg.
  The no-cloth check doesn't show this.
- The height of the pile where a hand lets go still comes from the simulator (`Episode.top_at`).
- Cloth has one even colour, never close to the table's. Patterned cloth or a patterned tablecloth is untested.
- A garment upside down looks right if its outline does: one of LeHome's "shorts" is a skirt and was read upside down.
