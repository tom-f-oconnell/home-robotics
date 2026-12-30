# Short tops with the hem folded up first, 2026-12-29, RTX 3090

`KINDS=top_short EXTRA="--hem-first" run_garment_types.sh`, both designs. The second version (cc42533) sets both side
folds before the first side goes in. No crashes. Both were stopped early, the second to leave room on the shared
card.

| Version, starting position | tall_onepost | pitch_onepost |
| --- | --- | --- |
| Sides first (`../refuse_shorttops_1229`), seed 0 | 4/5 | 0/5 |
| Hem first, seed 0 | 2/5 | 2/5 |
| Hem first, seed 1 (stopped) | 0/1 | 0/2 |
| Hem first, second version, seed 0 (stopped) | 0/3 | 0/4 |

- Hem first lets pitch_onepost fold TCSC_067, which it otherwise refuses, and TCSC_Top004.
- It costs tall_onepost two garments. Most failures miss p2-p3.
- The second version was no better: the two garments that passed on both designs with the first (TCSC_067 and
  TCSC_Top004) failed, by 0.1 to 3.9 cm.
- TCSO_Baggy_Shirt is refused on pitch_onepost, as the arms would overlap by about 5 cm.

The recordings (.npz) are on hal in `fold_runs/hemfirst_seed0`, `_seed1` and `hemfirst2_seed0`.
