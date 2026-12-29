# Carrying a finished fold with one hand: `run_carry_batch.sh`, 2026-12-29, RTX 3090

**Void:** fingers could go through the cloth in this version. See sim/clothes_storage/README.md.

Code at a8c2065. 21 cases, no crashes, 37 minutes with other jobs on the GPU. One case kept hold of all four
layers.

| Outcome | Cases |
| --- | --- |
| Slipped out when lifted | 7 |
| Lifted, then lost all four layers | 11 |
| Kept only two of the four layers (open edge, straight-down pinch, both designs) | 2 |
| Kept all four layers | 1 |

The one that worked is the tall design with a level hand at the front of the table, one finger under and one
over, taking the spine with 3 cm of overhang. It didn't slip, and landed 1.7 cm from where it was meant to,
with the cloth on average 3.1 cm (worst 5%: 7.4 cm) from a perfect copy of the stack. The same grip with 4 cm
of overhang lost the cloth, as did the pitch design with 3 and 4 cm. So this is one success, not a margin.

`results.txt` has every case, `carry.csv` only the 14 that were lifted. The recordings (.npz) are on hal in
`carry_runs/carry_1229_0953`.
