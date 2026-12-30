# Pulling a finished fold by pressing, with grippier fingertips: it still doesn't move, 2026-12-29, RTX 3090

`--pull 0.05 0.010 --friction 0.5 0.4 1.0` at a345799: as in [pull_1229](../pull_1229/README.md) (one hand presses
10 mm into the pile and pulls, to leave the fold 5 cm out over the front edge), but with the fingertips' friction on
cloth raised to 1.0. The friction numbers are guesses. Seen_3 on both designs, 6 runs, no crashes.

| Garment | Design | Out over the edge (mm, of 50) | Met LeHome's rule before / after |
| --- | --- | --- | --- |
| Long top | tall_onepost | 0 | no / no |
| Long top | pitch_onepost | 0 | no / no |
| Long trousers | tall_onepost | 0 | yes / yes |
| Long trousers | pitch_onepost | 15 | yes / yes |
| Short trousers | tall_onepost | 0 | yes / yes |
| Short trousers | pitch_onepost | 0 | yes / yes |

- Grippier fingertips didn't make the pull work.
- **The short trousers' passes don't count for much.** On both designs the left hand carried off one of the mesh's two
  unconnected pieces (3842 of 10221 vertices) as it left, and that piece ended 20 cm or more from the rest. The rule's
  points are on the other piece, so it still passed. With the ordinary fingertips (0.5 / 0.4) this didn't happen. See
  [loose_pieces_1229](../loose_pieces_1229/README.md).
- The open fingers kept hold of cloth more: every run had to go back down to free some, and in all but the long
  trousers' runs a hand still left with cloth on it. At 0.5 / 0.4 neither trousers run did.
- Long trousers failed before the pull at 0.5 / 0.4 with ordinary fingertips (the hand had lost the cloth by the
  drop), and meet the rule here on both designs. The long top still fails before the pull. One garment of each kind
  and one start, so only a hint; all 33 garments are being folded with these numbers.
- None of the folds is neat by our own check. No refusals, and no fingers in the table or arms overlapping.
- `stab_check.py`: no cloth deep in a finger, holding or after opening.

The recordings (.npz) and videos are on hal in `fold_runs/grippy_pull`.
