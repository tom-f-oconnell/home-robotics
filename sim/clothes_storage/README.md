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
| `two_hands_reach.py` | Which drawers both hands can reach while holding a garment together |
| `run_release.sh`, `run_two_hands.sh`, `carry_check.py` | `carry_bench.py` on a GPU, and the check that no finger went through the cloth |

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
cloth folded in half twice (4 layers, 20 x 22 cm), with a floating hand: level grip on the folded edge,
which sticks out over the table, then lift, carry, lay down, let go. 24 cases on the 3090, 5 mm mesh, one run each
(`docs/runs/release_1229`, 2026-12-29). Garments that arrived on the table:

| fingers closed to | stock (`tall_onepost`; `pitch_onepost` has the same hand) | wide flat pads (`tall`) |
| --- | --- | --- |
| 6 mm | 5 of 6 | 6 of 6 |
| 9 mm | 0 of 3 | 1 of 3 |
| 12 mm | 0 of 3 | 0 of 3 |

- **It stays folded while carried, if the fingers close to 6 mm.** 5 against 7 of 12 doesn't separate the two kinds of fingers.
- **Some holds were close to failing.** With the hand pointing straight down, 4 of the 7 holds closed to 6 mm had 0 to 2 cloth
  points of the weakest layer left between the fingers, after at least 28 at the pinch. Tilted by 45 degrees while carrying, all 4
  kept at least 14 in every layer, but those cases skipped the sideways swing, which makes them easier.
- **Letting go is clean** with both: cloth rose 0.3 to 0.8 cm with the leaving hand and nothing stayed up.
- **It arrives crumpled.** It covers about half (0.44 to 0.57) of the area it had before. Held at one point in the middle, a 20 cm wide garment
  hangs only 10 to 13 cm wide (1 cm mesh) and lands bunched up. Laying it down sideways first, as `put_away.py` does,
  hardly changed that (0.55 to 0.67 on the 1 cm mesh, against 0.61 and 0.62). Holding it at two points helps, see below.

So the put-away scores above are optimistic: the garment would get there, but not neatly.

**Two hands, 10 to 16 cm apart on the same edge, fix the crumpling, on a rough 1 cm mesh** (stock fingers, one run each;
the fine mesh is `run_two_hands.sh`, not back yet):

| | from its folded shape, average | area covered, against before |
| --- | --- | --- |
| one hand (2 runs) | 3.4 and 3.5 cm | 0.55 and 0.56 |
| two hands (4 runs) | 0.4 to 1.0 cm | 0.97 to 1.08 |

In one of the four (14 cm apart, tilted by 45 degrees) cloth was 4.5 mm inside a finger while hanging, so that one doesn't count yet.

**Can the robots do that?** `two_hands_reach.py` looks for arm positions only: no physics, a 20 x 22 cm garment into an otherwise
empty drawer, hands 14 cm apart, up to 900 tries each. Both designs can take the garment off the side table with both hands. Drawers,
from the top (1) down, by the way the garment's folded edge has to face:

| | front | back | left | right |
| --- | --- | --- | --- | --- |
| `tall_onepost` | 1, 2, 3 | 1, 2 | 1, 2 | 1, 2, 3 |
| `pitch_onepost` | 1, 2, 3, 4 | 1, 2, 3, 4 | none | none |

"None" means none found. The pitch arm has no joint that turns the hand sideways, which is probably why. With both hands on the
garment, neither can hold the drawer. `put_away.py` doesn't use two hands yet.

**Can the real gripper close to 6 mm on four layers? Probably, for T-shirt fabric (estimate, not measured).**
The STS3215 servo is rated for 10 kg cm and stalls at 30 kg cm at 12 V ([Waveshare](https://docs.waveshare.com/ST3215_Servo)).
With a pinion of 10 to 15 mm radius (a guess; not published) shared by two fingers that is about 33 to 49 N per finger
continuously, in line with the 40 N assumed in the model. Over 3 to 5 cm2 of fingertip (also a guess) that presses with about 70 to 160 kPa.
At 100 kPa a 163 g/m2 cotton jersey was reported 0.19 mm thick
([Assefa 2020](https://journals.sagepub.com/doi/10.1177/1558925020928532)); allowing 0.7 mm a layer, four layers are at most 3 mm
and the eight of a T-shirt folded twice (front and back) at most 6 mm. A folded sweatshirt or jeans won't
squeeze to 6 mm. They don't have to: what counts is that the fingers press, which this bench doesn't model.

The cloth doesn't push back on the hand here, so grip force isn't tested.

**Earlier results are void** (`docs/runs/carry_1229_0953`, `carry_front_1229`, `sticks_1229`). Newton keeps cloth *points* out of the
fingers, not the faces between them, so a finger can go through the cloth, which then hangs on it: a fake
grip and a fake bad release. It happened when a lower fingertip closed up into the table's edge, when a finger was pushed
through the layers onto the table, and most easily with the thin pads. Now the tips stay in front of the table, the
pads are backed by 8 mm, and `carry_check.py` measures how deep cloth is inside a finger (a firm grip: up to about 2 mm).
In the table above it was at most 2.2 mm while hanging (stock) and 1.0 mm (pads).

```bash
sim/clothes_storage/run_release.sh cuda:0                # about 1.5 h; carry_runs/release_<date>/carry.csv, stabbed.csv
python sim/clothes_storage/carry_check.py carry_runs/... # the check on any recordings, no GPU
```
