# One hand or two side by side: `run_two_hands.sh`, 2026-12-29, RTX 3090

A folded garment, four layers, picked up, carried and laid down with the stock fingers closed to 6 mm, on the
5 mm mesh at 47338dc. 11 cases, one run each. Two hands keep the fold much flatter.

| Garment, pick-up | Hands | Arrived | Cloth out of place (cm) | Area covered |
| --- | --- | --- | --- | --- |
| 20x22 cm, 3.5 cm over the edge | one | yes | 3.0 | 0.62 |
| | two, 10 cm apart | yes | 1.1 | 0.93 |
| | two, 14 cm apart | yes | 1.3 | 0.95 |
| 20x22 cm, 4 cm over | one | yes | 4.4 | 0.46 |
| | two, 10 cm apart | yes | 1.4 | 0.93 |
| | two, 14 cm apart | yes | 1.2 | 0.98 |
| 20x22 cm, 4 cm over, tilted 45 degrees | one | yes | 3.7 | 0.55 |
| | two, 10 cm apart | yes | 1.4 | 0.96 |
| | two, 14 cm apart | yes | 1.1 | 0.99 |
| 25x25 cm, 4 cm over | one | dropped | | |
| | two, 14 cm apart | yes | 5.6 | 0.74 |

"Out of place" is `spread_cm`, 0 if still as folded; "area covered" is `cover`, 1 if as before.

- 10 and 14 cm apart do equally well on the 20x22 cm garment.
- The larger garment is still a problem: two hands got it to the table, but it was rumpled.
- `stabbed.csv`: cloth never more than 1.6 mm inside a finger, so every hold counts.
- Let go of, the garment moved 0.4 to 1.8 cm with the leaving fingers.

There are no arms in this test, so it doesn't show that both arms can reach. The recordings (.npz) are on hal
in `carry_runs/two_hands_1229_1511`.
