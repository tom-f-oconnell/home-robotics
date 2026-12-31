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

This shows that the points are good enough for the arms' plan. It doesn't show that cloth folds.

The paper cloth was changed on the way: when one half of the upper leg is pulled into place, its far end now stays put. It used
to slide along, and with that `--eyes` failed on several long trousers. The reason for the change was a recording (exact
points) in which the far end moved 4 to 6 mm, but that recording has the fault described below. A later one with the
corrected solver (48f4faf, tall_onepost, exact points) stopped before the pull, but its first two carries agree: the edge moved 21 to 30 cm
at the hand, and less and less beyond it, down to about nothing 50 cm further on (the paper uses 45 cm). **The pull itself, which the long
trousers' 24 of 24 depends on, is still to be confirmed** on corrected cloth.

### On simulated cloth

**No valid result yet.** All runs up to 2026-12-31 07:17 UTC had a fault in the cloth simulation: layers closer than 5 mm at the start
ignored each other and passed through. That includes the one run with `--eyes` (long trousers Seen_8, tall_onepost, 9178838)
and the exact-points run it was compared with. They are to be redone.

## What is still not real

- The robot is told where the table is and whether it sees a top or trousers, and needs a picture of the empty table
  from each place it stands. The simulation uses one picture for all places, because it moves the cloth, not the robot.
- After a drive, the robot's place is exact.
- Layers can't be told apart. Once one leg lies on the other, its edge is remembered from where the hands let go of it.
  On simulated cloth with the fault described above (one garment, exact points, both robots) that edge really lay 0.4 to 10 cm from there after the first carry,
  and 2.5 to 9 cm after being pulled on. A hand grabs 2 cm in from the remembered edge, so it will sometimes miss the upper leg.
  The no-cloth check doesn't show this.
- The height of the pile where a hand lets go still comes from the simulator (`Episode.top_at`).
- Cloth has one even colour, never close to the table's. Patterned cloth or a patterned tablecloth is untested.
- A garment upside down looks right if its outline does: one of LeHome's "shorts" is a skirt and was read upside down.
