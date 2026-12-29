# Clothes storage: pairing socks and putting folded clothes away

First simulation of two jobs that come after folding: find the socks that belong together,
and put each folded garment where its kind is kept, facing the same way as the others.
MuJoCo, runs on a CPU (`pip install -r requirements.txt`; rendering needs `MUJOCO_GL=egl`).
Only `carry_bench.py` needs the Newton environment from `sim/laundry_folding`.

| File | What |
| --- | --- |
| `socks.py` | Finds socks in one picture from above, pairs them, sets doubtful pairs aside. Works on any photo |
| `sock_scene.py`, `socks_eval.py` | Simulated socks, and the scores below |
| `dresser.py` | A dresser with four drawers, folded clothes in them, a side table, and the robot |
| `storage_map.py` | Learns from the head camera what is kept where and which way it faces, and picks a spot |
| `put_away.py` | The robot opens the drawer, looks in, picks up the garment, lays it down, closes the drawer |
| `carry_bench.py` | Newton cloth: does a finished fold survive being picked up and carried by one hand? |
| `run_carry_batch.sh` | The whole of `carry_bench.py` on a GPU, packed into one file |

## Pairing socks

```bash
python sim/clothes_storage/socks.py photo.jpg --out pairs.jpg
```

Lay the socks flat on a plain surface, not touching, and take the picture from straight
above. Socks that touch are seen as one, and socks cut off by the picture's edge are ignored.

Each sock is turned (and mirrored if needed) onto each other one, and compared by outline,
colour and pattern. A pair is confirmed only if it scores high and no clearly different third
sock fits about as well. The rest is listed as unsure, for a person to decide.

Scores on simulated piles of 12 socks (25 of each kind, not used for fitting; each sock has
its own fading, wear and stretch, up to 3%, and the light is uneven):

| Pile | Pairs in it | Paired right | Paired wrong | Unsure | Missed |
| --- | --- | --- | --- | --- | --- |
| mixed: any designs, one dark pair, two singles | 125 | 97 | 0 | 24 | 4 |
| similar: each design has a near copy (size, leg, stripe or accent colour changed) | 150 | 98 | 2 | 47 | 5 |
| dark: six pairs of plain black, charcoal and navy | 150 | 120 | 0 | 29 | 1 |

"Unsure" counts pairs proposed for a person to check, right or not.

These socks are drawings with a clean outline. Real ones wrinkle, turn inside out and lose
their shape, so expect worse on real photos until the weights are fitted on some. Nothing
here picks a sock out of a pile, lays it flat or folds the pair yet.

## Where clothes go

`storage_map.learn` looks into each open drawer once with the robot's head camera. For every
kind of garment it records the drawer, the column, whether they lie in stacks or stand in a
row ("filed"), and which way the folded edge points. `choose_spot` then finds free space there.

The simulator still says which pixels belong to which garment and what kind it is, standing
in for a trained detector. Everything else comes from the colour and depth pictures. Which
way a garment faces is read from a light band at one end (standing in for a collar or
waistband), so plain garments without one can't be read.

30 new dressers, 150 kinds of garment, no robot motion:

| | `tall` | `pitch` |
| --- | --- | --- |
| right drawer and column | 150 of 150 | 150 of 150 |
| stacked or filed | 150 of 150 | 150 of 150 |
| which way they face (stacked ones) | 98 of 99 | 97 of 99 |
| chosen spot really free | 150 of 150 | 149 of 149 (once: no room) |

## Putting a garment away

```bash
MUJOCO_GL=egl python sim/clothes_storage/put_away.py --robot tall,pitch --homes 10-15
```

A trial counts if the garment ends within 4 cm of the chosen spot, within 15 degrees of the
others' direction (25 for standing ones), flat and below the drawer's rim, nothing else in
the drawer moved more than 3 cm, and the robot closed the drawer.

Six dressers that weren't used while writing it (homes 10 to 15), five garments each:

| | `tall` | `pitch` |
| --- | --- | --- |
| put away | **18 of 30** | **17 of 30** |
| standing in a row | 9 of 12 | 10 of 12 |
| lying in stacks | 9 of 18 | 7 of 18 |

The 25 failures:

- **15 lie too near the front, by 4 to 14 cm**, facing the right way in every case. In the
  four that were traced, the drawer had been pushed partly shut: sliding a garment back
  drags the drawer along, and in one case it had moved before that. Next step: hold the
  drawer open with the other hand.
- **9 had no collision-free way to lay it down.** Mostly the wrist or base would hit the open
  drawer, when the held edge comes close to the drawer's front.
- **1 was laid the wrong way round and pushed others aside**: the direction was misread.

What is assumed: the garment is already folded and lies with one edge over the table's
front edge; the first look into all drawers happens with the drawers slid open by the
simulator (the robot opens the one it needs itself); garments are chains of thin plates
that bend but can't come unfolded, and those already in the drawers are blocks.

Things learned on the way:

- **The hand has to end up at the garment's edge, so the way it must face decides which edge
  to hold.** Clothes facing the back of the drawer have to be held by the end opposite the
  fold. So the folding step should know the drawer before it finishes, and leave the right
  edge accessible.
- **Lay it down along an arc, sideways first.** Going down first makes the garment belly
  out and fold up under the hand (misses of 5 to 15 cm).
- **The hand can't go in under the drawers above.** Garments that belong at the back are laid
  down nearer the front and slid back. Pushed too far, they push the drawer shut.

## Does a real fold survive this?

`put_away.py` can't tell, because its garments can't unfold. `carry_bench.py` tries it on
cloth folded in half twice (4 layers, 20 x 22 cm), with a floating hand.

Not answered yet. Three things showed up on the CPU, on meshes of 1 to 2 cm, which put only
a few cloth vertices between the fingers (the garment folding runs have 100 or more):

- An overhang of 4 to 5 cm doesn't stick out, it hangs straight down over the table's edge, so
  a level hand did not get hold of it. `put_away.py` picks up exactly that way, with garments that
  are stiffer than this cloth. Real folded clothes will be somewhere in between.
- Pinching the folded edge from above gets hold of all four layers when the fingers reach
  3 cm in, but the cloth slips out while it is being carried (meshes of 1 and 2 cm).
- With the fingers 1 to 2 cm in, it was not picked up (one setting each).

A fair test needs a finer mesh and so a GPU:

```bash
sim/clothes_storage/run_carry_batch.sh cuda:0     # writes carry_runs/carry_<date>.tar.gz
```
