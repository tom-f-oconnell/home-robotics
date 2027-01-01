# One dose of detergent, from a jug with a push-button tap

Instead of carrying a full jug, the robot presses the tap of a jug that stays put, carries one measuring cup to the washer,
pours, and puts the cup back under the tap. Simulated on both candidate designs, 2026-12-30.

**It works on both designs.** `dose.py` goes from the button to the cup back in its place:

| | `tall_onepost_tray` | `pitch_onepost_tray` |
| --- | --- | --- |
| Front loader, detergent drawer 12 x 18 cm inside, shelf at 60, 80, 100, 120 cm | 4 of 4 | 4 of 4 |
| Top loader, shelf at 100 cm | 1 of 1 | 1 of 1 |
| Cup rides in the tray's holder, front and top loader | 1 of 2 (all 40 balls in for the top loader, 37 for the small drawer) | 2 of 2 |
| Force on the button's arm, share of its limit | 62% | 32% |
| Time, washer 1.2 m away | about 2 min | about 2 min |

In the first two rows all 40 balls landed every time. In the third the full cup rode without a spill on both designs; the miss is 3 balls that fell beside the front loader's drawer. A shelf at 140 cm worked too, once each, before the last change to how high it pours.

- **How full:** the worst liquid tilt was 24 degrees, so leave the top 1.5 cm of the cup empty.
- **Where:** the surface the cup stands on can be 60 to 140 cm (24 to 55 in) high, the range tried. The tap has to be at the shelf's front
  edge with the jug behind it, and about 25 cm (10 in) clear to the left of the jug if the cup is to ride on the tray.
- **In the hand or on the tray?** In the hand is shorter and simpler, and enough for a washer in the same home. The holder is for longer
  trips: it leaves the hand free for doors or lift buttons, neither of which is simulated.
- **The stock arm needs its full wrist range.** Its own controller allows 157.5 degrees each way, its drawing says 90. Pouring takes about 120.

## Found by camera (`--eyes`, 2027-01-01)

**12 of 12 whole chores on new layouts, both designs, with the finished code** (`docs/runs/detergent_eyes_0101.jsonl`): front and top loader, the cup's shelf at 60, 100 and
120 cm, and the cup carried in the hand (8) or in the tray (4). Nothing was spilled on the way; 479 of 480 balls landed in the washer. One layout each, so a small sample.
Before the last fixes, other new layouts gave 15 of 18 in the hand and 6 of 6 in the tray; the three misses (all with the new arms) passed after the fixes.
A run takes about 3 minutes, up to 5 when it has to put the cup back twice.

With `--eyes` the simulator no longer tells the robot where things are. Without it, positions are exact, as in the table above.

**What is shifted without telling the robot:** the jug with its tap by up to 2.5 cm along the shelf, 1 cm across it and 6 degrees of turn; the cup by
up to 8 mm each way from the middle of its spot; the washer by up to 2 cm, 1.5 cm and 1.5 degrees. The wheels slip a little, and the head camera
sits 3 mm and 0.3 degrees off (1 sigma each way) from where the robot thinks.

**How it finds them**, all with the one head camera:

| | How | How far off |
| --- | --- | --- |
| Its own place | edges of shelf, wall, cabinet, jug and washer | 2 mm, 7 mm at worst |
| Jug with its tap | its edges | 2 mm, 10 mm at worst |
| Washer | its edges | 2 to 4 mm, 8 mm at worst |
| Cup | its rim, sides and bottom | 1 to 2 mm, 5 mm at worst |

Median and worst of the looks it was sure of, in those 12 runs. **Not with the jug on a 120 cm shelf and the new arms:** that robot's camera is only 142 cm up and sees the shelf nearly edge-on, so there
it's 6 to 9 mm, 12 at worst. Those runs worked, but 100 cm or lower is the better place.

- **Itself, jug, washer:** the edges on the robot's map are matched to the edges in the picture (`robot/vision/landmarks.py`). Once found, the jug and the washer count as
  furniture to go by.
- **The cup:** the outline of a plain round cup, standing on a surface of known height, is matched to the picture (`eyes.py`).
- **The button:** the lift lowers the fingers until it needs 18 N (4 lbf) more force than it does in the air. That is the button at its stop.
- **The grip:** how far apart the fingers stop tells whether the cup is between them. A missed or slipped cup is looked for and gripped again.
- **When it isn't sure** where it stands at the start, it looks again from up to three other places before it places anything else.
- **Putting the cup back:** it looks at the jug before, and at jug and cup after. More than 7 mm off, and it does it again.

**A fault found on the way:** the shared code drew every outline on the map 2 px too small, so things read as too near: the jug by 6 mm on the taller robot and 10 mm on the one
with new arms. Fixed for all chores in eed9173.

**Still given:** the shapes and colours of jug, cup and washer, and about where they stand; the shelf, wall and cabinet on the map; exact joint angles of the arms;
how full the cup is. Nobody has moved the jug to another shelf or put something in front of it. The cap in the drum (`cap.py`, not recommended) and lifting a whole jug
([sim/carrying_tray](../carrying_tray/README.md)) still use exact positions.

## The full cap in the drum

`cap.py`. **Not recommended:**

- Whirlpool's brand manager [advises against it](https://www.aol.com/put-laundry-detergent-cap-washer-072300676.html): a hard cap can
  crack or tear clothes.
- Putting it in works: both designs set the full cap upright on the clothes in a front loader, one run each.
- Getting it out of the emptied drum mostly doesn't: 2 of 8 random spots (front loader, one try each design), and none of the
  8 made it back under the tap. The misses are mixed (no way in for the arm, a missed grip, a cap lost at the door), and the script got little work, so this isn't the
  arms' limit. In a top loader neither design found a way to the tub's floor, 63 cm below the rim (one spot each).
- A cap that comes out hidden in wet clothes isn't covered at all.

If it has to go in the drum, a soft silicone dosing ball is the thing to look for.

## Assumed or left out

- Liquid is 40 slippery balls, already in the cup when the button is pressed: nothing flows from the tap. They show spills and where a
  pour lands, not how thick detergent clings to the cup. The tilt is worked out for real liquid from the cup's motion.
- The button takes 15 N (3.4 lbf) and 8 mm and stays pressed 5 s. That's a guess: measure the real one.
- Washer and drum sizes are estimates. The drawer is already pulled out, or the lid or door open.
- Without `--eyes` the simulator says where everything is.

```bash
MUJOCO_GL=egl python sim/detergent/dose.py --mp4 /tmp/out    # about 10 min on 4 cores with video, both designs, both washers
python sim/detergent/dose.py --holder
MUJOCO_GL=egl python sim/detergent/dose.py --eyes --seeds 20,21    # by camera, things shifted; about 5 min per 4 runs on 4 cores
python sim/detergent/cap.py --put
python sim/detergent/cap.py --drops 4 --washer drum
```
