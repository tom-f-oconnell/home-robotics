# Does cloth come along when the hand lets go? `run_sticks.sh`, 2026-12-29, RTX 3090

**Void:** the test pushed a finger through the four layers down to the table, so it says nothing about letting go. See sim/clothes_storage/README.md, "Letting go".

Code at a6ad357. 12 cases, no crashes. The hand takes the folded edge of a garment lying on the table from
above, opens, and goes straight up 12 cm. The cloth came along in every case.

| | tall (wide flat pads) | tall_onepost (stock gripper) |
| --- | --- | --- |
| Highest point of the cloth rose by | 10.4 to 10.8 cm | 5.5 to 10.1 cm |
| Cloth points still over 3 cm up at the top | 2234 to 3918 | 0 to 1689 |
| How far the cloth ended from where it lay, mean | 4.1 to 6.8 cm | 0.7 to 4.2 cm |

Best case: the stock gripper closed to 9 mm and opened to 6 cm, which left nothing up and moved the cloth
0.7 cm. Opening to 6 cm instead of 3 cm moved the cloth less in all six pairs. One run per case.
