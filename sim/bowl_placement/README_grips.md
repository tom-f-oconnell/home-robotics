# Ways to grip a bowl, and how each one fails

Clips of the simulated robot (`tall_onepost`) taking bowls from the counter to the dishwasher's lower rack and from there to a 1.55 m (61 in) shelf,
with the **stock hand** (opens 12 cm, 4.7 in), with cheap changes to it, and with the **wider hand** (18 cm, 7.1 in, on 250 mm rails). Updated 2027-01-01.

Why bowls are hard: they are 15 to 17 cm wide, so the stock hand can't close across one. It can pinch the rim, or hold the small foot underneath.

**Recommended: two stock hands with larger printed pads, and a printed stand in the rack.** That did as well as two wider hands or better, and needs no new rails.

**Newest test, with stricter rules:** any two parts of the robot touching fails the run, the finished three-bowl stand, lower friction (0.35 to 0.8), two layouts not used before, at 0a8c6cd on 2027-01-02.

| Two stock hands, bowls in the stand | Friction 0.8 | 0.5 | 0.35 | All |
| --- | --- | --- | --- | --- |
| Larger flat pads | **22 of 24** | **21 of 24** | 21 of 24 | **64 of 72** |
| Plain stock fingers | 18 of 24 | 19 of 24 | **23 of 24** | 60 of 72 |

- With larger pads 71 of 72 went into the rack, none slipped and none was dropped. All eight misses are the white, roundest bowl (10 of 18, the same as with plain fingers): seven times the arm or hand
  had no room to take it out again past the rack or a plate, and once it found no way in. The other three kinds got 54 of 54, against 50 of 54 with plain fingers.
- **Changed since, in the program only:** the fingers open further before they go round a rim (the white bowl's wall curves in, and the inner finger met it), a bowl comes down 8 mm further from the stand's V
  until the last 3 cm, and on a second try the robot lets go up to 26 mm short, from where bowls slide into the stand by themselves.
  The four white runs of this test that failed (6, 10, 18, 22) then got 12 of 12 bowls all the way.
- Plain fingers mostly push the bowl away as they close and run out of tries. Two of their 24 runs had the robot touch itself.
- The wider hand has no fair score here yet. The simulated base now stands firm, as a real one would, and the hand wasn't centring itself on the bowl. That is being fixed.

**With those changes, on two layouts not used for them** (20 and 21, 24 runs of three bowls for each kind of finger, at 39afa25):

| Two stock hands, bowls in the stand | Friction 0.8 | 0.5 | 0.35 | All |
| --- | --- | --- | --- | --- |
| Larger flat pads | **24 of 24** | **23 of 24** | **23 of 24** | **70 of 72** |
| The same with a groove across for a dishwasher's handle | 23 of 24 | 22 of 24 | 19 of 24 | 64 of 72 |
| Plain stock fingers | **24 of 24** | 21 of 24 | 19 of 24 | 64 of 72 |

So print the flat ones. Two layouts are too few to prove the groove harmful, but it doesn't help bowls, not even slippery ones. Five of its eight misses are the white bowl, four of them on the way into the stand.
Plain stock fingers do as well as the pads at friction 0.8 and fall behind on slippery bowls and on the white one (12 of 18, against 17 with flat pads). In one of their 24 runs the robot touched itself, with the pads in none.

**The first test, all ways on the same layouts (8 to 12).** It didn't check whether the robot touched itself.

**Each score is bowls that made the whole trip, of 40**: 4 kinds of bowl, 5 layouts, 2 bowls each. Friction is between finger and bowl: 1.5 is clean rubber on dry glaze,
0.5 a slippery wet bowl. The real value hasn't been measured.

| Way | Hands | Friction 1.5 | 0.8 | 0.5 | All, of 120 | What goes wrong most |
| --- | --- | --- | --- | --- | --- | --- |
| [Rim, in a printed stand](#a-printed-stand-in-the-rack) | two stock, larger pads | 35 | 33 | **31** | **99** | set down too near the shelf's edge, since fixed |
| [Across the bowl](#across-the-bowl-with-the-wider-hand) | two wider | **40** | **35** | 17 | 92 | slips up out of the pads when slippery |
| [Across the bowl, one hand wider](#one-wider-hand-and-one-stock-hand) | low one wider, high one stock | **40** | 33 | 17 | 90 | the same |
| [Rim, in a printed stand](#a-printed-stand-in-the-rack) | two stock, plain fingers | 32 | 27 | 29 | 88 | the roundest bowl slips out of the pinch while loading |
| [Rim, on edge between the tines](#by-the-rim-on-edge-between-the-tines) | two stock, larger pads | 17 | 23 | 21 | 61 | no way to put the bowl in; most lie open side up |
| [Rim, on edge between the tines](#by-the-rim-on-edge-between-the-tines) | two stock, plain fingers | 24 | 17 | 15 | 56 | the same |

With the stand or the wider hand, all but one of the bowls that made the trip also lay right to be washed, with the opening at least 10 degrees below level. Without them only 12 of the 61 and 22 of the 56 did. Same layouts (8 to 12) for all, run at 8cf8b8a.

[Fingers bent outwards](#fingers-bent-outwards-on-the-stock-rails) got 34, 20 and 15 of 40 in an earlier run on other layouts, and weren't run again.

**A full rack is harder.** The runs above have only the bowls and at most a plate in the lower rack. In whole mixed loads the wider hand, with bowls last and in the upper rack, got 5 of 10 bowls in: the other five had no free way
past the mugs and glasses already there, and none was dropped. With [the stand](#a-printed-stand-in-the-rack) bowls go into the lower rack before the cups. Two stock hands with larger pads, at friction 1.5:

| The same three whole loads (layouts 23, 25, 26) | Bowls in | All pieces in |
| --- | --- | --- |
| Before 2027-01-02: pads counted 5 mm too short, so the fingers were planned into the counter | 1 of 7 | 41 of 57 |
| With their real length | 6 of 7 | 54 of 57 |

One bowl rolled over after the hand let go, and two side plates missed. A fourth load (layout 24) doesn't count: a cup started inside a bowl, and the simulator pushed dishes across the counter and onto the floor. That fault in the starting layout
was in 2 of 40 layouts and is fixed.
Then 18 whole loads (layouts 22 to 30, friction 0.8 and 0.5, at be99f8a): all 34 bowls in, and 285 of 354 pieces. Nearly all the misses were plates.
Two changes for plates came after those loads. Plates go in from left to right, dinner and side plates in turn: each settles leaning left, and a dinner plate that went in first
closed a side plate's slot. And when slippery fingers skid over a plate, the robot pulls it by its far edge. With both, plates and bowls alone: 60 of 60 in the rack, one run each on
eight layouts (22 to 26 and 28 to 30), friction 0.8 and 0.5. The whole loads are being run again with them.
The price is room for plates: beside the bowl stands there are slots for three or four dinner plates and three side plates.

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

A printed stand on the tines of the lower rack holds each bowl on edge with the rim free, its opening 35 degrees below level ([how to print it](../../robot/cad/handheld/bowl_test.md#the-stand-for-the-dishwasher-rack)).
It now holds three bowls, one behind the other at the rack's right. The scores above and the clips (orange cradles) are from the version before, with two bowls side by side.

With fingers that press as hard as the motor can:

| Works, with larger pads | Works even when slippery (friction 0.5) | Slippery: the push further onto the shelf slides over the rim |
| --- | --- | --- |
| <img src="../../docs/clips/bowls/stand_works.webp" width="300"> | <img src="../../docs/clips/bowls/stand_slippery_works.webp" width="300"> | <img src="../../docs/clips/bowls/stand_push_slips.webp" width="300"> |

Failures of the first version. It stood so close to a plate that bowls hit it, the forearm rested on the rack's side, the hand opened too far, and the fingers pressed too weakly:

| Knocked over as the hand leaves | Slippery: dropped while driving | Slides off the fingers while lifting |
| --- | --- | --- |
| <img src="../../docs/clips/bowls/stand_caught.webp" width="300"> | <img src="../../docs/clips/bowls/stand_slippery.webp" width="300"> | <img src="../../docs/clips/bowls/stand_carry_drop.webp" width="300"> |

- **119 of 120 bowls went into the rack and 113 came out again.** Friction hardly matters, because the fingers reach around the rim instead of pressing on a sloping wall.
- **Most misses were at the shelf**: 14 of 21. Eight were the widest bowl at friction 0.5, where the fingers slid over the rim instead of pushing it further back. They now push lower:
  in tests of that step alone at friction 0.5, 38 of 42 bowls ended up well on the shelf.
- **The larger pads help, the stand helps more**: with the stand, plain stock fingers got 88 of 120, and 61 or fewer made it without the stand. Plain fingers lose the roundest bowl most (15 of 30).
- **It takes rack space**: three bowls leave room for 7 of the 10 plates that the simulated rack holds otherwise (4 dinner, 3 side).
- **A bowl must be lowered right to where it rests.** Let go 1 to 3 cm too high, or more upright than it rests, it rolls out of the stand. The robot now works out the resting place for each shape,
  picks only grips that can reach it, and tries again if the bowl stopped short.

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

- **With friction 0.8 or more it rarely fails** (75 of 80), and every bowl it loads lies the right way to be washed.
- **When slippery (0.5), as in the clip, the bowl squeezes out upwards**, because its walls slope. Softer or grooved pads matter more there than the width.

## One wider hand and one stock hand

The low arm gets the wider hand and does everything at the rack. It then sets the bowl down on the counter the right way up, and the high arm, with the stock hand, takes it by the rim and puts it
on the shelf.

| Works: counter, rack, counter, shelf | The stock hand lets go at the shelf, and the bowl tips out with it |
| --- | --- |
| <img src="../../docs/clips/bowls/one_wider_works.webp" width="420"> | <img src="../../docs/clips/bowls/stock_shelf_fall.webp" width="420"> |

- **As good as two wider hands**: 111 of 120 bowls went into the rack and 99 came out, against 111 and 98.
- **The shelf was the weak step**, as in the clip on the right, until the fingers pressed harder and let go more gently. Now 90 of 96 bowls make it from the counter to the shelf.

## Making the clips

```
python sim/bowl_placement/clips.py record run.npz --hand wide_low --place down --bowl bowl_white --seed 3 --load
python sim/bowl_placement/clips.py draw run.npz --list
python sim/bowl_placement/clips.py draw run.npz clip.webp --item bowl_0 --cut 40-52 70-84@150 --speed 4
```

Ways of placing bowls, scores by camera and the other chores are in the [main write-up](README.md).
