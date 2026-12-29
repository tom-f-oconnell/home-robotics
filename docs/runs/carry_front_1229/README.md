# Carrying a finished fold by its front edge, repeated: `run_carry_front.sh`, 2026-12-29, RTX 3090

Code at f2ac0fa. 24 cases, no crashes: the grip that worked in `../carry_1229_0953` (level hand, one finger under
and one over, taking the spine), varying the overhang, how far the fingers close, and the speed. Counted as held if
every layer was still between the fingers while the fold hung.

| Fingers close to | tall (wide flat pads) | tall_onepost (stock gripper) |
| --- | --- | --- |
| 6 mm | 3/3 | 3/3 |
| 9 mm | 3/3 | 2/3 |
| 12 mm | 3/3 | 0/3 |
| 12 mm, half speed | 2/3 | 0/3 |
| All | 11/12 | 5/12 |

Each cell is one case each at 2.5, 3 and 3.5 cm of overhang. The stock gripper's failure at 9 mm and
the wide pads' only failure were both at 3.5 cm. Every fold that was held was laid on the table, 0.5 to
3.8 cm from its target, the cloth on average 3.3 to 4.5 cm from a perfect copy of the stack.

The hand moves kinematically, so this can't show whether a real gripper has the force to close to 6 mm on four
layers. pitch_onepost has the same stock gripper.
