# Robot design study: how high a cupboard can each design use?

`reach_2d.py` is a quick side-view check, not a full simulation. Each design is a
planar arm facing the wall, its links are capsules and the fixtures are rectangles.
The kitchen is the `dish_unloading` scene: counter 0.90 m, cupboard front 30 cm behind
the counter front and 35 cm deep, bays 20.8 cm clear. The gripper must be level within
15 degrees, and the bumper stays 2 cm from the counter. Link lengths and shoulder heights
for products are estimates from their published reach and lift range. The DIY rows are
hypothetical designs.

```
python sim/design_study/reach_2d.py
```

Result (2026-12-28): the highest bottom-shelf floor whose front (8 cm in) / back (25 cm in)
the gripper reaches, by how far the shoulder sits behind the bumper.

| Design | Setback 5 cm | Setback 12 cm | Setback 20 cm | Gripper-down top, 40 cm out |
| --- | --- | --- | --- | --- |
| Nori A3 (est. shoulder 0.59-1.35 m, 55 cm arm) | 1.58 / none | 1.46 / none | none / none | 1.35 |
| Piper arms on YOR lift (shoulder 0.60-1.24 m) | 1.64 / 1.38 | 1.58 / none | 1.48 / none | 1.44 |
| Piper arms, shoulder to 1.60 m | 2.00 / 1.74 | 1.94 / none | 1.84 / none | 1.80 |
| DIY pitch arm 30+28 cm, shoulder to 1.45 m | 1.92 / 1.66 | 1.86 / 1.56 | 1.78 / none | 1.71 |
| DIY pitch arm 30+28 cm, shoulder to 1.60 m | 2.00 / 1.82 | 2.00 / 1.72 | 1.92 / none | 1.86 |
| DIY pitch arm 33+30 cm, shoulder to 1.45 m | 1.96 / 1.74 | 1.92 / 1.66 | 1.86 / 1.42 | 1.78 |
| Telescoping arm, 0.20-1.60 m | 1.58 / 1.54 | 1.58 / 1.54 | 1.58 / 1.54 | 1.45 |

For comparison, the full MuJoCo model of the stock AhaRobot (SCARA arms) reaches no shelf
with a 1.40 m floor, and its gripper-down top is about 1.15 m. With 60 cm more lift it
reaches only the shelf fronts (`sim/dish_unloading/README.md`).

Main lessons: an arm whose shoulder and elbow pitch in the vertical plane can reach into
a shallow bay that a horizontal (SCARA) arm can't fold into. The shoulder's setback behind
the bumper matters about as much as lift height. The scan reports only the highest floor
reached, and doesn't check every lower floor.
