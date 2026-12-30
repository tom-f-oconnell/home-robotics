# Carrying a folded garment when cloth grips cloth more: `run_carry_friction.sh`, 2026-12-30, RTX 3090

A folded 20x22 cm garment of four layers, picked up by its folded edge, carried and laid down, at faa7ba5. Friction 0.5
between layers instead of 0.25, and 0.4 on the table instead of 0.61, with the fingers as before (0.61) and like silicone
(1.0). All guesses. One stock hand (tall_onepost) and the made-up 12 cm jaws, 16 cases, one run each. There is no arm
in this test.

Each cell is cloth out of place (cm, mean), area covered.

| Hand | Over the edge, closed to | Fingers 0.61 | Fingers 1.0 |
| --- | --- | --- | --- |
| Stock | 3.5 cm, 4 mm | 8.2, 0.45 | 3.4, 0.53 |
| Stock | 3.5 cm, 6 mm | 4.3, 0.44 | 3.8, 0.53 |
| Stock | 4 cm, 4 mm | 3.9, 0.57 | 3.5, 0.56 |
| Stock | 4 cm, 6 mm | slipped out when lifted | 4.1, 0.50 |
| Jaws | 3.5 cm, 4 mm | 1.6, 0.88 | 1.4, 0.90 |
| Jaws | 3.5 cm, 6 mm | 1.6, 0.89 | stuck to the hand |
| Jaws | 4 cm, 4 mm | stuck to the hand | 1.3, 0.89 |
| Jaws | 4 cm, 6 mm | 1.7, 0.89 | 1.1, 1.00 |

- The garment stayed in the hand in 15 of 16 cases. More friction between layers did not make one stock hand lay it
  down neatly: 3.4 to 8.2 cm out of place, where it was 3.0 to 4.4 cm at 0.25 / 0.61 / 0.61.
- The jaws still do about as well as before in 6 of 8 cases (1.1 to 1.7 cm; before, 1.2 to 1.5 cm).
- In the other 2 jaws cases the garment stayed hooked on a finger as the hand rose, and was dragged up with it, once
  with the usual fingers and once with silicone-like ones. The cloth was up to 8 mm into a finger there. That didn't
  happen on this garment at 0.25 / 0.61 / 0.61.
- Silicone-like fingers slip less (0.3 to 0.8 cm of slip, instead of 0.5 to 1.4 cm).
- Closed to 4 mm, the cloth was often over 2 mm into a finger while pinched or hanging, so those cases are less
  trustworthy than the 6 mm ones.

`carry_*.csv` and `stabbed_*.csv` are one pair for each finger friction. The recordings are on hal in
`carry_runs/friction_1230_0434`.
