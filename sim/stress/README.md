# Which guesses matter

The chores are simulated with guessed friction, forces, weights and camera errors. This runs the same chores with one guess at a time made worse, until they fail. The chores' own code isn't changed. Robot: `tall_onepost`.

**Mostly one to six runs per setting, so these are limits to aim for and not success rates.** Some batches are still running.

## What matters, worst first

| Guess | Assumed | Fails from | What fails first |
| --- | --- | --- | --- |
| **How exactly the arm's joints are known** | Exactly | 0.25 to 0.5 degrees a joint | Washing the fingers, then putting on finger covers. That is 5 to 7 mm at the hand |
| **Finger friction** | 1.5 | 1.2 | The dishwasher's door. At 0.7 also a bowl held by its foot and opening a can of pet food. At 0.35 dinner plates |
| **Finger force** | 20 N (4.5 lbf) each | 10 N (2.2 lbf) | The dishwasher's door and filling a pet's water. At 5 N (1.1 lbf) dinner plates |
| Camera mounting error | 1x | 6x | Finger covers (0 of 3). 3x is fine |
| Camera noise | 1x | Perhaps 3x | Washing (2 of 3), only just |
| Weight | 1x | 2x | Only dinner plates, and only with the weak pinch [below](#a-fault-this-found) |
| Friction of everything else | 1x | 2x | Pouring dry pet food and turning out wet food, which then stick. Half is fine |
| Wheel slip, clutter, evening light | | Nothing yet | 3x, 8 things on the counter, and lamps only |

Carrying detergent and putting on covers (given exact positions) worked at every friction, force and weight tried, down to friction 0.35 and 0.25.

## What to measure first

1. **Friction of the finger pads on glazed ceramic and on smooth metal,** dry, wet and soapy. The [tilt test](../../robot/cad/handheld/bowl_test.md#before-the-bowls) does it. Below 0.75 bowls can't be lifted by the foot, whatever the force; 1.0 or more leaves room everywhere but at the door.
2. **Force of each finger,** with a luggage scale: 20 N (4.5 lbf) is needed all the time and 40 N (9 lbf) for a few seconds.
3. **Play and repeatability of one servo** ([how](#measuring-one-servo)).

## Getting the arm's accuracy back

`arm_accuracy.py` works out, from the arm's real geometry, how far the hand is from where the robot takes it to be. Zeros off by 0.5 degrees, 0.5 degrees of play in each gearbox:

| | Half of the time within | 9 times out of 10 within |
| --- | --- | --- |
| Nothing done about it | 7 mm | 15 mm |
| Joints always come from the same side | 7 mm | 15 mm |
| Zeros calibrated: the head camera looks at marks on the hand in 10 poses | 1.5 mm | 2.6 mm |
| Calibrated, and from the same side | 0.5 mm | 0.9 mm |
| No calibration, but a look and a correction just before each grasp | 1.8 mm | 3.6 mm |
| That, and from the same side | 0.5 mm | 1.2 mm |

- **Calibrate first.** It costs nothing but marks on the hand, and how badly the arm was put together then no longer matters: the result is the same for zeros off by 0.25 or 2 degrees. Ten poses are nearly as good as thirty.
- **Then take up the play.** Shoulder and elbow have two servos each. Set slightly against each other they have no play to speak of, which [Robonine did with budget servos](https://dev.to/robonine/development-of-a-budget-6dof-manipulator-3nhg), at the price of more gear wear. The three wrist joints have one servo each and have to come from the same side.
- **Looking before the grasp** also covers what this leaves out: bending arms, and wear. It needs the hand and the spot in the same picture.
- **Play alone isn't minor.** The [data sheet](https://akizukidenshi.com/goodsaffix/ST-3215-C046%20SEPC.pdf) allows 0.5 degrees, and Robonine measured about 0.8 on budget servos. With 0.8, calibrated only, it is 2.3 and 3.8 mm.
- Left out: bending, play in the printed parts, and a lift that isn't straight. That 0.1 degrees stay uncertain when always coming from one side is a guess.

By camera, with the joints' zeros off and nothing done about it (runs that worked):

| Degrees a joint | 0 | 0.13 | 0.25 | 0.5 | 1.0 |
| --- | --- | --- | --- | --- | --- |
| Putting on finger covers | 6 of 6 | 6 of 6 | 5 of 6 | 1 of 3 | 0 of 3 |
| Washing the fingers | 6 of 6 | 6 of 6 | 3 of 6 | 1 of 3 | 0 of 3 |

Washing fails narrowly at 0.25, with the fingers not quite dried or scrubbed all over.

**The robot can calibrate its arms by itself now,** in about 2.5 minutes: [how, and what it needs](../../robot/vision/README_arms.md). With zeros 1 degree off, 0.5 degrees of play, a mount that gives 2.5 mm and the camera slightly off, covers and washing together worked in 0 of 12 runs without it, 11 of 12 with it, and 12 of 12 with the paired servos set against each other as well. Always coming from the same side, and looking just before each grasp, aren't in the code.

### Measuring one servo

About 15 minutes extra in the [safety plan's bench test](../../docs/safety.md), with the same clamped servo and 30 cm stick, and paper under the stick's tip. 1 degree is 5.2 mm there.

1. **Play:** let the servo hold still. Push the tip lightly to one side with about 1 N (0.2 lbf), let go, mark where it rests, and do the same from the other side. 2.6 mm between the marks is 0.5 degrees. Write down the position the servo reports at both marks: if it changes too, its sensor sees the play and software can correct for it.
2. **Repeatability:** send it to the same position 10 times from the left and 10 times from the right, and mark each. The spread within each group is what remains when always coming from one side; the gap between the groups is what that saves.
3. Do both again with 0.5 kg (1.1 lb) at the tip.

**Good:** marks within 0.5 mm (0.1 degrees) in each group. **Worrying:** more than 4 mm (0.8 degrees) between the groups, or a servo that reports the same position at both marks of step 1.

## The dishwasher's door

The model's door takes 45 N (10 lbf) at the handle, which is a guess. No published figure for a dishwasher's door turned up. Its bar is round and smooth, so two fingers can pull with at most 2 x force x friction:

| | Friction 1.5 | 1.0 | 0.7 | 0.5 |
| --- | --- | --- | --- | --- |
| 20 N (4.5 lbf) a finger | Opens | Slips | Slips | Slips |
| 40 N (9 lbf) a finger | Opens, also twice as stiff | Opens, also 1.5 times as stiff | Opens, but not 1.5 times as stiff | Slips |
| 20 N (4.5 lbf), flat pads with a groove across | | | Opens | Slips |
| 40 N (9 lbf) and the groove | | | Opens, also 1.5 times as stiff | Opens |

- **Squeeze with 40 N (9 lbf) for the few seconds of the pull.** The servo can do that, and the fingers' carriages are [close to their rated limit](../../robot/cad/handheld/bowl_test.md) there, so not for longer.
- **A groove helps if the pads turn out slippery.** 2 to 3 mm deep with sides 45 degrees steep, for a 14 mm bar. With sides of 30 degrees it also held at 0.7 and slipped at 0.5.
- The wheels do the pulling already. Two hands at 20 N (4.5 lbf) should hold like one at 40 N (9 lbf); that wasn't run.
- One layout, one run each, on the plain model dishwasher.

## A fault this found

The gripper's 40 N (9 lbf) is the motor's, shared by both fingers, so each presses with 20 N (4.5 lbf). And scripts that only tell the gripper to shut press by a spring: 2.4 N (0.5 lbf) a finger on a 5 mm rim. Loading and unloading dishes did that, so their older results with thin rims are too pessimistic. The bowl scripts are corrected. With the full force, the two stock hands loaded 20 of 20 pieces even at friction 0.35 (one layout).

## Longer chores and whole loads

**These rows are from an older robot and older code** (1 January 2027, `0b3e3b6` and `d029456`): arms in the position they had before the touch sensor mounts, coarser arm shapes, no marker holders. The wet food chore has been fixed for today's robot since and hasn't been rerun here. Exact positions. Runs that worked:

| | Unchanged | Friction 1.0 | 0.7 | 0.5 | 0.35 | 10 N (2.2 lbf) a finger | Everything else 2x as rough | Weight 2x |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Measure and carry detergent | all | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| A pet's water and dry food | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 | 0 of 4 | 0 of 4 | 4 of 4 |
| Start the dishwasher and open it again | 5 of 5 | 0 of 5 | 0 of 4 | 0 of 4 | 0 of 4 | 0 of 4 | 4 of 4 | 4 of 4 |
| A pet's wet food | 3 of 4 | 4 of 4 | 0 of 4 | 0 of 4 | 0 of 4 | 2 of 4 | 0 of 4 | 4 of 4 |

A run now counts as failed if any step failed, even where the final checks pass. The table above was recounted that way from all 149 logs and nothing changed. Covers and washing were recounted where the logs were left, without a change either.

**With 40 N (9 lbf) a finger, friction 0.7 is enough** for the dishwasher (2 of 2) and the wet food (2 of 2).

Whole loads, pieces in place, layouts 2 to 5:

| Hand | Unchanged | 20 N (4.5 lbf) a finger | And friction 0.5 | And 0.35 |
| --- | --- | --- | --- | --- |
| 18 cm wider, flat pads, without its bowls | 74 of 74 | 69 of 74 | 73 of 74 | 57 of 74 |
| The same hand's bowls | 2 of 6 | 4 of 6 | 1 of 6 | 0 of 6 |
| Two stock | 72 of 74 | 66 of 74 | 73 of 74 | 54 of 54 (three layouts) |

- **At friction 0.35 the flat pads can't pull the upper rack out.** They failed in all four layouts, and 16 of the 17 lost pieces were meant for that rack. Two fingers at 20 N (4.5 lbf) and friction 0.35 hold 14 N (3.1 lbf) at most; the simulated rack takes 15 N (3.4 lbf) to roll.
- **The stock fingers are at the same limit** and got by on their shape: one presses on the rim's wire at a slant and so partly hooks it, where the pad lies flat on it. With an empty dishwasher and other ways to hold the rack, they failed at 0.35 too. Every layout here pulls the rack the same way, so these four layouts are one test and not four.
- **Flat pads on the stock width fail the same way** (one layout). It is the pads, not the width. Don't read anything else from that run: the loading code took those pads' tips to be 5 mm shorter than they are, which spoils picking up cutlery and plates. The rack pull doesn't use that number, and the 18 cm hand in the table was counted right.
- **With 40 N (9 lbf) a finger the padded hand got the rack out** at 0.35, on the second try (one run). Hooking a finger behind the rack's front instead of pinching it should need hardly any friction; that isn't built.
- **Bowls slip by themselves:** at 0.5 five of six were dropped while driving, and at 0.35 five of six slipped while being picked up.
- **A knife leaning out of the cutlery basket can stop the lower rack.** It sticks out past the rack's side and catches on the dishwasher's front edge; pushing on only wedges it. This cost the stock hand layout 3 twice: 8 of 20 pieces lost at full force and normal friction, and a run at 0.35 that hit its 3 hour limit (not in the table). The upper rack never came out. The padded hand had one such stop on layout 2 and got past it on the second try. Layout 3 replayed, always with the same load in the rack: 3 of 74 pushes stopped, each time on the same table knife. Empty racks always went in (28 pushes). Since then the robot lets cutlery go so that it falls towards the rack's middle. In layouts 2 to 4 at normal friction (one run each, `--handed`) every piece then leaned inwards and both racks went in first time; without the change layout 3's knife still stopped the rack twice. As many dishes ended in place with and without it (54 of 58).
- **The other misses are nearly all "no free way to put it there".**

## Running it

```
python sim/stress/sweep.py run --out out.jsonl --chores door unload --faults grip=1.0,0.7 press=40+grip=0.7 --seeds 1 2 --jobs 4
python sim/stress/sweep.py table out.jsonl
python sim/stress/arm_accuracy.py
```

Results of the runs above: `docs/runs/stress_0101/`.

It picks up where it stopped. The settings are listed at the top of `faults.py`, which runs any single script with them. Chores ending in `_cam` go by camera; `joints` only affects those.

Unloading gives every layout the same grasp, so six layouts there are one test and not six.
