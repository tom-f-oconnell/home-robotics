# Ways to grip a bowl, and how each one fails

Clips of the simulated robot (`tall_onepost`) taking bowls from the counter to the dishwasher's lower rack and from there to a 1.55 m (61 in) shelf,
with the **stock hand** (opens 12 cm, 4.7 in), with cheap changes to it, and with the **wider hand** (18 cm, 7.1 in, on 250 mm rails). Updated 2027-01-01.

Why bowls are hard: they are 15 to 17 cm wide, so the stock hand can't close across one. It can pinch the rim, or hold the small foot underneath.

**Each score is bowls that made the whole trip, of 40**: 4 kinds of bowl, 5 layouts, 2 bowls each. Friction is between finger and bowl: 1.5 is clean rubber on dry glaze,
0.5 a slippery wet bowl. The real value hasn't been measured. "Washed" counts only bowls that also lay with their opening at least 10 degrees below level in the rack, at friction 1.5.

| Way | Hands | Friction 1.5 | 0.8 | 0.5 | Washed | What goes wrong most |
| --- | --- | --- | --- | --- | --- | --- |
| [Across the bowl, both hands wider](#across-the-bowl-with-the-wider-hand) | two wider | 37 | 35 | 16 | 37 | slips up out of the pads when slippery |
| [Across the bowl, one hand wider](#one-wider-hand-and-one-stock-hand) | low one wider, high one stock | 29 | 28 | 6 | 29 | the stock hand's last step, onto the shelf |
| [Rim, in a printed stand](#a-printed-stand-in-the-rack) | two stock, larger pads | 30 | 30 | 15 | 23 | knocked as the hand leaves |
| [Fingers bent outwards](#fingers-bent-outwards-on-the-stock-rails) | two stock, other fingers | 34 | 20 | 15 | 34 | can't pull the bowl to the counter's edge |
| [Rim, on edge between the tines](#by-the-rim-on-edge-between-the-tines) | two stock, larger pads | 15 | 20 | 13 | 5 | rolls open side up when let go |
| [Rim, on edge between the tines](#by-the-rim-on-edge-between-the-tines) | two stock | 13 | 17 | 7 | 7 | the same, and slips |

The third row was run later than the others, on the same layouts. The second used layouts 3 to 7 and the rest 1 to 5, so compare those two only roughly:
on the three layouts they share, two wider hands got 21, 20 and 8 of 24, one wider hand 18, 15 and 5.

**These scores are being redone.** In these runs the simulated fingers pressed on a thin rim with only 2 to 8 N (0.5 to 1.8 lbf) each, not the 20 N (4.5 lbf) the hand's motor can give, so every way
that holds a bowl by its rim looks worse than it should: both kinds of stock hand, and the last step of the mix. Gripping across a whole bowl wasn't affected.

**A full rack is harder.** These runs have only the two bowls and at most a plate in the lower rack. In whole mixed loads the wider hand got 5 of 10 bowls in: the other five had no free way
past the mugs, glasses and plates already there, and none was dropped. Bowls will need their own spots, or to go in first. That hasn't been tried yet, nor has the stand in a full rack.

All runs use exact positions from the simulator, not the camera. Each clip is one run, sped up 2 to 6 times.

## By the rim, on edge between the tines

The stock hand pinches the rim, turns the bowl on edge and sets it between the tines, so that the rim stays free to be pinched again.

| Let go, and the bowl moves with the hand | The finger behind the rim catches the bowl and carries it off |
| --- | --- |
| <img src="../../docs/clips/bowls/stock_rim_tips.webp" width="420"> | <img src="../../docs/clips/bowls/stock_rim_caught.webp" width="420"> |

- **The rack doesn't hold a bowl on edge.** The tines are too far apart, so the bowl rolls to one side or the other. If it ends open side up, it isn't washed.
- **The finger inside the bowl has little room.** On the way out it catches the curved wall or the foot, and the bowl comes along.
- **Larger pads** (3 x 5 cm) hold better, but don't help with either of these.

## By the foot, upside down

The bowl lies upside down, which is best for washing, and only its foot is in reach.

<img src="../../docs/clips/bowls/stock_foot_slips.webp" width="420">

- **The foot is low and smooth.** The fingertips hold a few millimetres of it and slide off when the hand closes or lifts. Taking bowls out of the rack this way worked for 13 of 32.
- **Some feet are too wide.** One of the four bowls has a 12.6 cm foot, more than the hand opens.
- **The rim is out of reach:** among the tines no part of it sticks out far enough for a finger on each side.

## A printed stand in the rack

Two printed cradles (orange) clip onto the lower rack and hold each bowl on edge with the rim free, opening 32 degrees below level.

With the stand as it is now, and fingers that press as hard as the motor can:

| Works, with larger pads | Works even when slippery (friction 0.5) | Slippery: the push further onto the shelf slides over the rim |
| --- | --- | --- |
| <img src="../../docs/clips/bowls/stand_works.webp" width="300"> | <img src="../../docs/clips/bowls/stand_slippery_works.webp" width="300"> | <img src="../../docs/clips/bowls/stand_push_slips.webp" width="300"> |

Failures of the first version. It stood so close to a plate that bowls hit it, the forearm rested on the rack's side, the hand opened too far, and the fingers pressed too weakly:

| Knocked over as the hand leaves | Slippery: dropped while driving | Slides off the fingers while lifting |
| --- | --- | --- |
| <img src="../../docs/clips/bowls/stand_caught.webp" width="300"> | <img src="../../docs/clips/bowls/stand_slippery.webp" width="300"> | <img src="../../docs/clips/bowls/stand_carry_drop.webp" width="300"> |

- **The best way found for two stock hands**, and it needs the larger pads: with plain stock fingers 21, 14 and 4 of 40.
- **The widest bowl fails most**: 8 of 20 at friction 1.5 and 0.8, against 52 of 60 for the other three.
- **Bowls that turn in the stand** end up open side up and don't get washed: 7 of the 30 at friction 1.5.
- **It takes rack space** that plates could use: the two bowls stand 17 cm (7 in) apart.

## Fingers bent outwards on the stock rails

Printed fingers that stand 3 cm further out on each side make the stock hand open 18 cm without new rails, but it then can't close below 6 cm.

| Works | Can't pull the bowl to the edge |
| --- | --- |
| <img src="../../docs/clips/bowls/bent_works.webp" width="420"> | <img src="../../docs/clips/bowls/bent_no_pull.webp" width="420"> |

- **It can't pinch.** To take a bowl from the side, the robot first pulls it over the counter's edge by the rim. These fingers only push at it: 43 of the 51 misses.
- **Plates and cutlery are out** for the same reason, so the fingers would have to be changed between dishes.

## Both stock hands squeezing from outside

Two flat pads, one in each hand, press on opposite sides of the bowl, like one very wide hand.

<img src="../../docs/clips/bowls/two_arms_squeeze.webp" width="420">

- **The grip itself works:** 10 N (2.2 lbf) a side lifts, shakes and turns over all four bowls at friction 0.8, and about 20 N (4.5 lbf) does at 0.4.
- **The arms can't get there.** They reach such a grip at the counter and the shelf, but the high arm doesn't come down to the lower rack: none of 6,347 random poses worked there, and 2 of
  5,816 in the upper rack. This clip therefore shows the pads alone, without the robot.

## Tipping the bowl up with a hook

A small hook on one finger reaches under an upside-down bowl's rim and tips it up, and the other hand takes the rim. ([Picture](../../docs/img/bowl_placement.jpg), no clip.)

- **Alone in the rack it works**: 18 or 19 of 24 with the hand on its own, and 1 of 24 with a bare finger, which is too thick to fit between the tines.
- **With a second bowl beside it there is no room**: the whole robot got 5 of 32 bowls out, against 14 of 32 without the hook.

## Across the bowl with the wider hand

The hand closes across the whole bowl, which lies upside down in the rack.

<img src="../../docs/clips/bowls/wider_slippery.webp" width="420">

- **With friction 0.8 or more it rarely fails**, and every bowl it loads lies the right way to be washed.
- **When slippery (0.5), as in the clip, the bowl squeezes out upwards**, because its walls slope. Softer or grooved pads matter more there than the width.

## One wider hand and one stock hand

The low arm gets the wider hand and does everything at the rack. It then sets the bowl down on the counter the right way up, and the high arm, with the stock hand, takes it by the rim and puts it
on the shelf.

| Works: counter, rack, counter, shelf | The stock hand lets go at the shelf, and the bowl tips out with it |
| --- | --- |
| <img src="../../docs/clips/bowls/one_wider_works.webp" width="420"> | <img src="../../docs/clips/bowls/stock_shelf_fall.webp" width="420"> |

- **The rack is no problem:** 107 of 120 bowls went in and 93 came out again, against 108 and 95 with two wider hands.
- **The shelf is**: most other misses are bowls held by the rim that find no way onto the shelf (13) or fall as the hand lets go (12). This step is being reworked, and it is the same
  for two stock hands.

## Making the clips

```
python sim/bowl_placement/clips.py record run.npz --hand wide_low --place down --bowl bowl_white --seed 3 --load
python sim/bowl_placement/clips.py draw run.npz --list
python sim/bowl_placement/clips.py draw run.npz clip.webp --item bowl_0 --cut 40-52 70-84@150 --speed 4
```

Ways of placing bowls, scores by camera and the other chores are in the [main write-up](README.md).
