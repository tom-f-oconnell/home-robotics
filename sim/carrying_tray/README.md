# A carrying tray on the base, and detergent for the laundry

A tray for either candidate design, and what the arms can put on it. Simulated 2026-12-30, second version; the jug runs were redone on 2027-01-02.

![Both designs with the tray and two cups of detergent](../../docs/img/robot_tray.png)

**Recommended for detergent: don't carry the jug.** Leave a jug with a push-button tap on a shelf and carry one measuring cup:
[sim/detergent](../detergent/README.md). The jug results are further down.

## The tray

`tall_onepost_tray` and `pitch_onepost_tray` in `variants.py`; parts and drawing in `robot/cad/tray.py`.

![Drawing of the tray](../../docs/img/tray_drawing.png)

- **Shape:** a U-shaped deck. Behind the lift column it's 55 cm wide with 29 cm of clear depth (47 cm beside the column's brace). A wing goes forward on each side of the column,
  because that's where the arms reach (`reach_map.py`); behind the column `tall_onepost` reaches only the edges.
- **Right wing:** a block with two 70 mm holes for measuring cups. **Left wing:** open at the side, so a jug fits too.
- **No wider or longer than the robot** (55 x 65 cm). The first version stuck out 6 cm on the left, which made `pitch_onepost` stand elsewhere at the
  counter and pull bowls off the shelf. That's gone.
- **Height:** 33 cm above the floor, with 2.4 cm of air over the electronics box.
- **Mounting:** four posts of the frame's own 30 x 30 mm profile stand on the frame, each with two corner brackets. The deck slides in from behind around
  the brace and is held by four M6 screws, so four screws take it off. Not built or load-tested.

| Part | Size (mm) | Price |
| --- | --- | --- |
| Deck, cup block | 652 x 552 x 9, 219 x 117 x 12 (two or three layers of offcut) | [$34](https://www.zoro.com/prowood-38x24x48-birch-plywood-316409/i/G621878955/), 2 x 4 ft of 3/8 in birch plywood |
| Edges | 40 x 6 strip, 2.9 m in all; `python -m robot.cad.tray` lists the lengths | about $10 (est.) |
| Posts | 4 x 144 of 3030 profile, one end tapped M6 | about $12 (est.), 600 mm |
| Corner brackets | 8, with M6 screws and nuts | [$13](https://www.harfington.com/products/p-1363452), check the nuts fit the frame's slot |
| Screws, glue | 4 countersunk M6 x 25 | about $5 (est.) |
| **Total** | **3.0 kg (6.6 lb)** | **about $75 before shipping and tax** (the first version's $35 was too low) |

**In the way of other work?** No, tested with the tray empty:

| | `tall_onepost`, without / with tray | `pitch_onepost`, without / with tray |
| --- | --- | --- |
| Into the simple dishwasher, 10 kinds of dishes, 3 layouts, planner on | 27 / 27 of 30 | 26 / 26 of 30 |
| Out of it onto a 1.55 m shelf, one layout, 5 kinds of dishes | not rerun / 5 of 5 | not rerun / 5 of 5 |
| The bowl alone, 4 more layouts | not rerun / 4 of 4 | 8 of 8 (other layouts too) / 4 of 4 |

**Tipping** (`tipping.py`, static, 30 kg / 66 lb of battery and computer low in the base): a full jug in the wing hardly changes
anything: braking up to 4.4 m/s² instead of 4.6 to 5.0. Even 20 kg (44 lb) there leaves 15 cm to spare sideways. With only 10 kg (22 lb) in
the base it's still 3.0 m/s². Holding the full jug far out ahead is what brings it close: 2.1 to 2.4 m/s² with 30 kg (66 lb) in the
base, 0.5 to 0.7 with 10 kg (22 lb). So a jug belongs on the tray, not in the hand, while driving.

## Lifting the jug

A full 154 fl oz Tide jug is [5.1 kg (11.3 lb), 23 x 15.5 x 28 cm](https://www.ontimesupplies.com/pgc82561ea-liquid-laundry-detergent-original-154-oz-bottle.html).
AhaRobot's published payload is 1.5 kg (3.3 lb) per arm. That limit comes mostly from the wrist holding things out level: with
the hand pointing down and the jug hanging under it, the wrist hardly works.

`carry_jug.py` does the whole trip with one hand: off a surface, back off, into the wing, drive 1.5 m with two quarter turns, out
again, onto a 90 cm high surface (about a washer).

| Handle | Jug | `tall_onepost_tray` | `pitch_onepost_tray` |
| --- | --- | --- | --- |
| Centred over the jug, from 0.15, 0.45, 0.75, 1.10, 1.55 m | 5.1 kg (11 lb), full | 5 of 5, and 4 of 4 heights in between | 5 of 5 |
| | 2.5 kg (5.5 lb) | 5 of 5, and 4 of 4 in between | 5 of 5 |
| Weight 3 cm towards one end of the handle, same five heights | 5.1 kg (11 lb) | 5 of 5 | not rerun |
| | 2.5 kg (5.5 lb) | 5 of 5 | not rerun |
| 3 cm towards the other end, from 0.45, 0.75, 1.10 m | 5.1 kg (11 lb) | 2 of 3 | not rerun |
| | 2.5 kg (5.5 lb) | 3 of 3 | not rerun |

One run each, and nothing varies but what the table says: the jug always starts in the same place, and many heights use the same arm pose.
So this shows that the heights work, not how often. The miss: from 1.10 m the jug stood 5 cm too far forward in the wing,
and the left forearm touched the shoulder (8.4 N / 1.9 lbf) when the hand took it out again. A centred handle is still the safer choice.

**What changed on 2027-01-02.** With more exact arm shapes and the rule that no two parts of the robot may touch, `tall_onepost_tray` failed: with the jug
close to the column, the left forearm met the shoulder (14 to 15 N / 3.1 to 3.4 lbf). No check was loosened. Instead:

- The jug stands 2 cm further out and forward. It now sticks out 5.5 cm (2.2 in) past the robot's left side, so with a jug on board the robot needs that much more room.
- The arm pose over the tray is picked for the room it leaves between the robot's own parts, on the whole straight way down.
- The jug comes in from beside the wing. Straight in, it brushed the post under the arm and turned in the hand.
- The hand corrects for how far off the jug hangs before it lowers it. That uses the jug's exact position from the simulator; the real robot would need its camera for it.
- The arm moves the jug more slowly, and lifts it before the base drives off.

**A full jug is close to what the gripper can hold:** 51 N (11.5 lbf) of at most 60 N (13 lbf), with a friction of 1.5 between finger and handle.
By calculation it slips out below a friction of about 1.3, so a smooth, wet or soapy handle would be too much. Half full there is twice that to spare.

**So is a full jug too optimistic? On paper no, on the real robot perhaps.** The simulation has bearings, brackets and
printed parts that can't bend or break. Compare the bending moment at the shoulder with the one the published payload makes
with the arm stretched out, 11 N·m (if that is how it was rated):

| | Full jug, 5.1 kg (11 lb) | Half full, 2.5 kg (5.5 lb) |
| --- | --- | --- |
| Taking it from a surface up to about 100 cm (39 in) high (hand 28 to 31 cm from the lift) | 14 to 16 N·m | 7 to 8 N·m |
| From higher up, or with a worse grip (up to 51 cm, first version's runs) | 18 to 26 N·m | 9 to 13 N·m |
| Over the tray (about 15 cm) | 8 N·m | 4 N·m |
| Force on the lift, the arm's own weight included | 82 to 90 N (18 to 20 lbf) | 56 to 64 N (13 to 14 lbf) |

The lift's 150 N (34 lbf) is my estimate, not a published number, and so are the gripper's 40 N (9 lbf), shared by its two fingers, and the friction of 1.5 on the handle.
Before trusting a full jug to it, hang 5 kg (11 lb) from the real hand close to the column and look for flex.

## Where the detergent can be stored

Height of the surface the jug stands on, near its front edge. `carry_jug.py --heights` tries every 5 cm, with the left hand,
the one that loads the tray:

| | `tall_onepost_tray` | `pitch_onepost_tray` |
| --- | --- | --- |
| **Works from / to** | **15 to 155 cm (6 to 61 in)** | **0 to 165 cm (floor to 65 in)** |
| Easiest on the arm | 15 to 100 cm (6 to 39 in) | up to about 110 cm (43 in) |
| Free height needed above the surface (28 cm jug included) | 70 cm (28 in) | 65 cm (26 in) |

- The hand comes from above, so a normal cupboard shelf with another one 30 to 40 cm over it doesn't work. The top of
  something does, or the front edge of a shelf with nothing over it.
- The lowest shelf for the taller design is set by the post under the left arm. Its right hand reaches the floor, but can't
  set the jug in the wing. A 15 cm high crate solves it.
- `pitch_onepost` found poses up to 175 cm too, but dropped the full jug at 170 cm in the first version's runs.

## Easier ways

- **A person puts the jug on the tray**, and it can stay there between washes: nothing to lift, any weight up to about 20 kg (44 lb).
- **A smaller bottle.** 46 fl oz is about 1.5 kg (3.3 lb, est.), the published payload.
- **A carrier with a handle over the middle** (a small tool caddy) for jugs with a handle to one side.
- **One cup at a time** from a jug with a tap: [sim/detergent](../detergent/README.md). Tipping a 5 kg (11 lb) jug to pour is far beyond the wrist (3.4 N·m).

## Left out

The jug is a rigid box: no sloshing. The simulator says where it is. The base slides on a plane, so thresholds and ramps with a loaded tray
aren't tested, and neither are doors or lifts on the way to a laundry room.

```bash
python sim/carrying_tray/reach_map.py              # 2 to 3 min
python sim/carrying_tray/carry_jug.py --heights    # 1 min
python sim/carrying_tray/carry_jug.py --robot tall_onepost_tray --kg 5.14,2.5 --from-h 0.45,0.75,1.1 --offset 0.03   # or -0.03
python sim/carrying_tray/tipping.py
MUJOCO_GL=egl python sim/carrying_tray/picture.py    # the picture above
python -m robot.cad.tray                              # cut list and drawing; needs robot/cad/requirements.txt
```
