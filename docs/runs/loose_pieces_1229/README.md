# Some garment meshes are several unconnected pieces, and folding can pull them apart, 2026-12-29

Found while looking at [grippy_pull_1229](../grippy_pull_1229/README.md): a strip of the short trousers left with the
hand, and the run still passed LeHome's rule. `pieces_apart.py` looks for this in recordings: for each piece of the
mesh with over 50 vertices, how far its farthest vertex is from the largest piece, at the start and at the end.

15 of our 33 garments are more than one piece: 4 of 12 long trousers, 2 of 5 short trousers, 6 of 11 long tops and 3
of 5 short tops. Nothing in the simulation holds the pieces together but contact and friction.

Counting a run when a piece ended over 5 cm farther from the largest one than it started:

| Runs | Came apart |
| --- | --- |
| Folding, ordinary fingertips | 21 of 373 |
| Folds over the edge, drawn out or pulled, ordinary fingertips | 16 of 70 |
| Pulling with grippier fingertips (grippy_pull) | 2 of 6 |

The 21 are all from four garments:

| Garment | Came apart | Size of the piece (vertices) | Ended at (cm) |
| --- | --- | --- | --- |
| Long trousers Seen_4 | 13 of 13 | about 175 | 12 to 31 |
| Short trousers Seen_0 | 5 of 5 | 3842 | 10 to 11 |
| Short top Seen_5 | 2 of 22 | 1251 | 12 and 17 |
| Short top Seen_3 | 1 of 23 | 214 | 78 |

- LeHome's rule only looks at six points, so it can pass a fold whose other piece has gone. Earlier pass counts for
  these garments may include some of that.
- In a real garment these pieces are presumably sewn on, so joining them in the simulation would be fairer.
- Near the table's edge some pieces ended 50 to 80 cm away, which probably means they fell off the table.

`pieces_apart.txt` has one line for each of the 449 runs. Its `<<APART` mark is looser than the count above: it ignores
how far the piece was at the start.

**Update, 2026-12-30:** the seams are now joined when a garment is loaded (`garments.sew`; doubled points at the same
place become one), and all 33 garments are one piece. Counting pieces of any size, 17 were in pieces, not 15. The
corrected pass counts are in `sim/laundry_folding/README.md`, under "Correction".
