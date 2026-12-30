# Folding so that an edge ends 5 cm over the table's edge: worse, stopped half-way, 2026-12-29, RTX 3090

`--edge-out 0.05` at 1ce3f33, seed 0, both designs. Stopped after 34 of 66 runs to leave room on the shared card:
all long tops and half of the long trousers. No crashes.

| Garment | tall_onepost | pitch_onepost | Without (`../refuse_others_1229`), tall / pitch |
| --- | --- | --- | --- |
| Long tops | 5/11 | 6/11 | 9/11, 8/11 |
| Long trousers | 1/6 | 1/6 | 6/6, 6/6 on the same six |

- Where it worked, the edge stuck out 2.2 to 4.3 cm rather than 5.
- In 13 runs, only one of which passed, part of the garment hung 74 cm or more down, about to the floor.
- Four long tops were refused at fold 3 because the arms would overlap by 11 to 58 mm: Seen_0 and Seen_4 on
  tall_onepost, Seen_3 and Seen_4 on pitch_onepost.
- No fingers in the table and no arms overlapping.

The recordings (.npz) are on hal in `fold_runs/edge_out_seed0`.
