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
- The button takes 15 N and 8 mm and stays pressed 5 s. That's a guess: measure the real one.
- Washer and drum sizes are estimates. The drawer is already pulled out, or the lid or door open.
- The simulator says where everything is. No cameras.

```bash
MUJOCO_GL=egl python sim/detergent/dose.py --mp4 /tmp/out    # about 10 min on 4 cores with video, both designs, both washers
python sim/detergent/dose.py --holder
python sim/detergent/cap.py --put
python sim/detergent/cap.py --drops 4 --washer drum
```
