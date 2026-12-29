# Carrying a finished fold by its front edge, repeated: `run_carry_front.sh`, 2026-12-29, RTX 3090

**Void as evidence of holding:** in all but one of the holds a finger was through the cloth (stabbed.csv). See sim/clothes_storage/README.md, "Letting go".

**The wide pads' holds can't be trusted:** see the recheck at the bottom.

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

## Recheck: were the fingers through the cloth?

The simulator keeps the cloth's points out of the fingers, not the faces between them, so a finger can cut
through and hold the cloth like a hook. `stabbed.csv` is `carry_check.py` at 0224014 (triangles touching the
finger's inside / more than 2 mm inside / greatest depth in mm).

| | tall (wide flat pads) | tall_onepost (stock gripper) |
| --- | --- | --- |
| Held | 11 | 5 |
| Of those, cloth more than 2 mm inside a finger while hanging | 11 | 1 (6 mm, 2.5 cm) |
| Of those, still so at the end, after letting go | 7 | 0 |

So all 11 holds of the wide pads may be hooks, not grips. Four of the stock gripper's five had no cloth deep
in a finger while the fold hung, though most were cut into at the pinch.
