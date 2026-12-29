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
MUJOCO_GL=egl python sim/clothes_storage/put_away.py --robot tall_onepost,pitch_onepost --homes 30-35
```

A trial counts if the garment ends within 4 cm of the chosen spot, within 15 degrees of the
others' direction (25 for standing ones), flat and below the drawer's rim, nothing else in
the drawer moved more than 3 cm, and the robot closed the drawer.

The right arm lays the garment. The left hand (on its 45 cm post) pinches the top edge of the
drawer's front so that the drawer can't slide. Six dressers that weren't used while writing it
(homes 30 to 35), five garments each, 2026-12-29:

| put away | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| **holding the drawer** | **22 of 30** | **21 of 30** |
| same code with one hand (`--one-hand`) | 17 of 30 | 19 of 30 |

Nine garments made it only with the drawer held, one only without. Every standing garment that was
tried made it (8 of 8 per robot, with or without holding); lying in stacks is the harder half.

The 17 failures with holding:

- **6 had no collision-free way to lay the garment down** (3 per robot, the same garments:
  underwear in homes 31 and 32, socks in 32).
- **1 planned for over 590 s** and was stopped (`tall_onepost`, home 31, socks). Looking for a
  place for the second hand is slow; most trials take well under a minute, a few take 5.
- **5 ended 4 to 9 cm too near the front** although the drawer stayed put.
- **1 ended 7 cm too near the front because the drawer slid**: no place was found for the second hand.
- **4 were laid askew** (5 to 9 cm sideways, or turned by 55 to 89 degrees). Not traced yet.

An earlier version scored 18 of 30 (`tall`) and 17 of 30 (`pitch`) on homes 10 to 15. Those are other
robots and other dressers, so the difference isn't a clean measure of the changes.

Between drags the simulator tells the robot where the garment lies, with an error of about 0.7 cm
added. A camera would have to do that.

### Wide flat finger pads against the stock fingers

Same dressers (homes 30 to 35), same code (a6ad357), drawer held, `--gripper stock` or `--gripper wide_flat_pads`:

| put away | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| stock fingers | 22 of 30 | 23 of 30 |
| wide flat pads | 19 of 30 | 20 of 30 |

Garment by garment, 8 made it only with the stock fingers and 2 only with the pads. That leans towards the
stock fingers but could be chance (sign test p = 0.11), and the motions were tuned with them; for the
pads only the 6 mm longer reach was corrected. Garments shifted as little when let go with either (median 0.8 to 0.9 cm).
These garments can't unfold; for how real cloth lets go, see below.
(`tall_onepost`, home 31, socks ran out of time at 590 s with both and counts as a failure.)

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
  down nearer the front and moved back.
- **Drag, don't push.** Pushed by its near edge, a garment buckles and its far edge stays where it is.
  That, more than the drawer moving, was why many landed too near the front: holding the drawer alone
  changed none of 22 matched trials (homes 20 to 22). Pressing closed fingertips on top and dragging works, but it drags
  the drawer along too, by 4 to 9 cm in some trials, and that is where the second hand helps.
- **One drag isn't enough**, so the robot checks and repeats, up to 6 times.
- **Choose the edge and the hand's tilt before picking up.** Tilting the hand by 12 to 20 degrees keeps
  the wrist off the drawer's front for garments standing near it.

## Does a real fold survive this?

`put_away.py` can't tell, because its garments can't unfold. `carry_bench.py` tries it on
cloth folded in half twice (4 layers, 20 x 22 cm), with a floating hand.

**With one hand, only with the right grip.** First comparison, on the 3090 with a 5 mm mesh (21 cases, 2026-12-29, code a8c2065, fingers
of `tall` and `pitch`, hand pointing straight down while carrying):

| | cases |
| --- | --- |
| slipped out when lifted | 7 |
| lifted, then all four layers lost | 11 |
| kept two of the four layers | 2 |
| kept all four and laid them down | **1** |

- The one that held: `tall`, a level hand on the folded edge, which sticks out 3 cm over the table's
  edge, fingers closed to 12 mm. The laid-down cloth was 3.1 cm from its folded shape on average (worst 5%: 7.4 cm).
  With 4 cm sticking out it was lost, and `pitch` lost it both ways, at 12 mm.
  `tall` has the wide flat finger pads; both current designs (`tall_onepost`, `pitch_onepost`) have the
  stock gripper, like `pitch`, which never kept all four.
- Pinching from above with the fingers leaning in by 30 degrees never kept a layer (13 cases).
- Pointing straight down at the loose edges kept only two layers, on both robots.

**Follow-up. This result is void, see "Letting go" below: fingers were cutting through the cloth.** A level hand on the
folded edge, 24 cases (`docs/runs/carry_front_1229`, code f2ac0fa). Cases in which all four layers were
still held after the carry, out of one each at 2.5, 3 and 3.5 cm sticking out over the table's edge:

| fingers closed to | wide flat pads (`tall`) | stock (`tall_onepost`; `pitch_onepost` has the same hand) |
| --- | --- | --- |
| 6 mm | 3 of 3 | 3 of 3 |
| 9 mm | 3 of 3 | 2 of 3 |
| 12 mm | 3 of 3 | 0 of 3 |
| 12 mm, half speed | 2 of 3 | 0 of 3 |

- So the grip matters more than the fingers: level, on the folded edge, closed well. The pads seemed to forgive a looser grip.
- Laid down at 6 mm, the stock fingers were 0.5 to 1.0 cm off target and the pads 2.3 to 2.7 cm. The cloth was 3 to 4.5 cm
  from its folded shape on average with either, so the fold survives but isn't neat.
- Let less stick out: the weakest holds were at 3.5 cm.

**Can the real gripper close to 6 mm on four layers? Probably, for T-shirt fabric (estimate, not measured).**
The STS3215 servo is rated for 10 kg cm and stalls at 30 kg cm at 12 V ([Waveshare](https://docs.waveshare.com/ST3215_Servo)).
With a pinion of 10 to 15 mm radius (a guess; not published) shared by two fingers that is about 33 to 49 N per finger
continuously, in line with the 40 N assumed in the model. Over 3 to 5 cm2 of fingertip (also a guess) that presses with about 70 to 160 kPa.
At 100 kPa a 163 g/m2 cotton jersey was reported 0.19 mm thick
([Assefa 2020](https://journals.sagepub.com/doi/10.1177/1558925020928532)); allowing 0.7 mm a layer, four layers are at most 3 mm
and the eight of a T-shirt folded twice (front and back) at most 6 mm. A folded sweatshirt or jeans won't
squeeze to 6 mm. They don't have to: what counts is that the fingers press, which this bench doesn't model.

The cloth doesn't push back on the hand here, so grip force isn't tested.

To run it (needs a GPU):

```bash
sim/clothes_storage/run_carry_batch.sh cuda:0     # writes carry_runs/carry_<date>.tar.gz
```

The follow-up:

```bash
sim/clothes_storage/run_carry_front.sh cuda:0     # writes carry_runs/front_<date>/carry.csv and log.txt
```

### Letting go

Being tested (`run_release.sh`; the hand picks the garment up level, lays it down, opens and leaves along its own axis).

**Fingers can cut through the simulated cloth.** Newton keeps cloth *vertices* out of the fingers, not the
faces between them, so a thin finger can slip through the mesh. Cloth then hangs on the finger, which looks like a good
grip and a bad release. On a 1 cm mesh one wide pad had 13 to 39 triangles through it for the whole run and
lifted the garment again after opening. The stock fingers cut some at the pinch, but were clear when they left, and
the cloth stayed put (it rose 0.3 to 0.6 cm and shifted 0.2 to 0.3 cm; hand straight down or tilted by 60 degrees, one run each). So:

- **The carrying table above (pads 11 of 12, stock 5 of 12) doesn't stand.** All 11 pad holds had a pad through the cloth, and
  4 of the 5 stock holds were cut at the pinch (`docs/runs/carry_front_1229/stabbed.csv`). Cause: with 2.5 to 3.5 cm of cloth
  over the edge, the lower fingertip reached under the table's edge and closed up *into the table*, crushing the
  cloth. Only the stock fingers at 3.5 cm just cleared it. `carry_bench.py` now keeps the tips in front of the table. Pick-up
  on a 1 cm mesh with 4 cm sticking out then got all four layers with either hand, with nothing cut after the lift; at 5 cm
  the cloth hung down too far (stock lost it, pads got two layers);
- the pads' release isn't known yet;
- `docs/runs/sticks_1229` is void: that test also pushed a finger through all four layers down to the table.

How deep matters: a firm grip presses cloth 1 to 3 mm into the soft contact. While hanging, the stock fingers above had
cloth at most 1.0 mm inside; the pad had it 3.8 to 4.0 mm inside, which is through (it is 4 mm thick), and still after opening.
The garment folds, with stock fingers on a 4.5 mm mesh, never had it in a run that passed (`sim/laundry_folding/stab_check.py`).

`carry_check.py` gives that depth for recordings. `carry_bench.py` only counts these triangles (`stabbed_held`, `stabbed_laid`), so judge by `carry_check.py`.

```bash
python sim/clothes_storage/carry_check.py carry_runs/front_<date>   # existing recordings, no GPU
sim/clothes_storage/run_release.sh cuda:0                           # carry_runs/release_<date>/carry.csv
```
