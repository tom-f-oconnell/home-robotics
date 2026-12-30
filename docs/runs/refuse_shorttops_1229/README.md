# Short tops with unsafe folds refused, 2026-12-29, RTX 3090

`KINDS=top_short EXTRA="--layout auto" run_garment_types.sh` at 1488099, two starting positions, both designs,
20 runs, no crashes. The robot now checks each fold and move first, and stops if a hand would miss by more than
1 cm, the fingers would go into the table, the arms would overlap or an arm would jump.

| Design | Starting position | Passed before (`../shorttops_auto2_1229`) | Passed | Refused | Failed otherwise |
| --- | --- | --- | --- | --- | --- |
| tall_onepost | seed 0 | 4/5 | 4/5 | 0 | 1 |
| tall_onepost | seed 1 | 4/5 | 5/5 | 0 | 0 |
| pitch_onepost | seed 0 | 1/5 | 0/5 | 1 | 4 |
| pitch_onepost | seed 1 | 0/5 | 1/5 | 2 | 2 |

- No run put its fingertips into the table or overlapped its arms. Four of the ten pitch_onepost runs did both
  before.
- Refused, all on pitch_onepost and all at fold 2 as out of reach: Seen_0 (TCSC_067) by 20 mm at seed 0 and 26 mm at
  seed 1, Seen_5 (TCSO_Baggy_Shirt) by 18 mm at seed 1. No run that passed before was refused.
- The other seven failures each miss one or two of LeHome's distances, by 0.1 to 5.6 cm.
- `stab_check.py`: no finger through the cloth after opening in any run.
- Five garments changed result without being refused (three now pass, two now fail), about what chance gives.

The recordings (.npz) and videos are on hal in `fold_runs/refuse_shorttops_seed0` and `_seed1`.
