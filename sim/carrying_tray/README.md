# A carrying tray on the base, and detergent to the laundry room

Can the robot carry things on its base, and can it lift a big full detergent jug onto it? Simulated on both
candidate designs, 2026-12-30.

![Both designs with the tray and a 5.1 kg jug](../../docs/img/robot_tray.png)

## The tray

`tall_onepost_tray` and `pitch_onepost_tray` in `variants.py` are the two designs with it. It's an idea, not a
drawing for building: the size is worked out, the mounting isn't.

- **Shape:** a deck behind the lift column (54 x 46 cm inside, about the size of an IKEA bag's bottom) that wraps
  forward along the column's left side as a wing, 18 cm wide inside. The edge is 4 cm high.
- **The column's brace** (a diagonal strut) goes through the front middle of the deck, so the deck needs a slot there and has 30 cm of
  clear depth behind it. A soft bag can straddle it, a rigid basket can't be deeper than that. The model leaves this out.
- **Height:** 33 cm above the floor, just over the electronics box, so battery and computer fit underneath.
- **Why the wing:** `reach_map.py` puts a jug at spots all round the robot. Behind the column `tall_onepost` can reach
  only the edges. Beside the column both designs reach easily, with the jug 15 cm from the lift, which is also where it
  pulls least on the arm.
- **Why on the left:** the left arm is the one on the post, and its shoulder never comes down that far. The right arm does, for the dishwasher.
- **Why not in front:** it would keep the robot away from counters, drawers and the dishwasher.
- **Size of the robot:** the wing sticks out 6 cm past the frame on one side (61 cm wide instead of 55), but not at the back, so the
  circle for turning on the spot stays 1.23 m.
- **Cost (est.):** about $35 and 3 kg: 9 mm plywood, four legs of 3030 profile and brackets. Not in the parts lists.

**In the way of other work?** Hardly, tested with the tray empty (a jug left in the wing wasn't tried):

| | `tall_onepost`, without / with tray | `pitch_onepost`, without / with tray |
| --- | --- | --- |
| Into the simple dishwasher, 10 kinds of dishes, 3 layouts, planner on | 27 / 27 of 30 | 26 / 26 of 30 |
| Out of it onto a 1.55 m shelf, one layout, 5 kinds of dishes | not rerun / 5 of 5 | not rerun / 4 of 5 |

The miss is the bowl, and it repeats: with `pitch_onepost_tray` it fell off the shelf in all 6 layouts that finished, and without the tray in
none of 8. The tray never touches anything. But the wing sticks out 6 cm, so the robot can't stand in the same place at the
counter; it picks the bowl up from another spot, and when it lets go the bowl catches on a finger and is pulled off.
That's for the unloading script to fix (its grip, or how it lets go). A second wing on the right makes no difference to loading
(27 and 26 of 30).

**Tipping** (`tipping.py`, static, 30 kg of battery and computer low in the base): a full jug in the wing hardly changes
anything: braking up to 4.4 m/s² instead of 4.6 to 5.0. Even 20 kg there leaves 15 cm to spare sideways. With only 10 kg in
the base it's still 3.0 m/s². Holding the full jug far out ahead is what brings it close: 2.1 to 2.4 m/s² with 30 kg in the
base, 0.5 to 0.7 with 10 kg. So the jug belongs on the tray, not in the hand, while driving.

## Lifting the jug

A full 154 fl oz Tide jug is [5.1 kg (11.3 lb), 23 x 15.5 x 28 cm](https://www.ontimesupplies.com/pgc82561ea-liquid-laundry-detergent-original-154-oz-bottle.html).
AhaRobot's published payload is 1.5 kg per arm. That limit comes mostly from the wrist holding things out level: with
the hand pointing down and the jug hanging under it, the wrist hardly works.

`carry_jug.py` does the whole trip with one hand: off a surface, back off, into the wing, drive 1.5 m with two quarter turns, out
again, onto a 90 cm high surface (about a washer).

| Handle | Jug | `tall_onepost_tray` | `pitch_onepost_tray` |
| --- | --- | --- | --- |
| Centred over the jug | 5.1 kg, full | 6 of 6 storage heights (0.15 to 1.55 m) | 8 of 10 (0 to 1.70 m) |
| | 2.5 kg | 6 of 6 | 9 of 10 |
| 3 cm to one side | 5.1 kg | 3 of 3 (0.45, 0.75, 1.10 m) | 3 of 3 |
| | 2.5 kg | 3 of 3 | 3 of 3 |
| 5 cm to one side | 5.1 kg | 0 of 3 | 1 of 3 |
| | 2.5 kg | 3 of 3 | 3 of 3 |

One run each. The two centred misses at 1.40 m dropped the jug at the goal, from a grip with the arm stretched far out; the other, at 1.70 m, never got the full jug off.
With the weight 5 cm off to the side the full jug hangs about 20 degrees tilted, and then doesn't come to stand in the tray.

**So is a full jug too optimistic? On paper no, on the real robot perhaps.** The simulation has bearings, brackets and
printed parts that can't bend or break. Compare the bending moment at the shoulder with the one the published payload makes
with the arm stretched out, 11 N·m (if that is how it was rated):

| | Full jug, 5.1 kg | Half full, 2.5 kg |
| --- | --- | --- |
| Taking it from a surface up to about 75 cm high (hand 28 to 31 cm from the lift) | 14 to 16 N·m | 7 to 8 N·m |
| From higher up, or with a worse grip (up to 51 cm) | 20 to 26 N·m | 10 to 13 N·m |
| Over the tray (about 15 cm) | 8 N·m | 4 N·m |
| Force on the lift, the arm's own weight included | 82 to 90 N | 56 to 64 N |

The lift's 150 N is my estimate, not a published number, and so are the 40 N per finger and the friction of 1.0 on the handle.
Before trusting a full jug to it, hang 5 kg from the real hand close to the column and look for flex.

## Where the detergent can be stored

Height of the surface the jug stands on, near its front edge. `carry_jug.py --heights` tries every 5 cm, with the left hand,
the one that loads the tray:

| | `tall_onepost_tray` | `pitch_onepost_tray` |
| --- | --- | --- |
| **Works from / to** | **15 to 155 cm (6 to 61 in)** | **0 to 165 cm (floor to 65 in)** |
| Easiest on the arm | 15 to 75 cm (6 to 30 in) | up to about 110 cm (43 in) |
| Free height needed above the surface (28 cm jug included) | 70 cm (28 in) | 65 cm (26 in) |

- The hand comes from above, so a normal cupboard shelf with another one 30 to 40 cm over it doesn't work. The top of
  something does, or the front edge of a shelf with nothing over it.
- The lowest shelf for the taller design is set by the post under the left arm. Its right hand reaches the floor, but can't
  set the jug in the wing. A 15 cm high crate solves it.
- `pitch_onepost` found a pose at 170 cm too, but dropped the full jug there.

## Easier ways

- **Tom puts the jug on the tray**, and it can stay there between washes: nothing to lift, any weight up to about 20 kg.
- **A smaller bottle.** 46 fl oz is about 1.5 kg (est.), the published payload.
- **A carrier with a handle over the middle** (a small tool caddy) for jugs with a handle to one side.
- **Dosing** isn't looked at: tipping a 5 kg jug to pour is far beyond the wrist (3.4 N·m). Pods, or a jug with a tap that
  stays on the tray, would avoid it.

## Left out

The jug is a rigid box: no sloshing. The simulator says where it is. The base slides on a plane, so thresholds and ramps with a loaded tray
aren't tested, and neither are doors or lifts on the way to a laundry room.

```bash
python sim/carrying_tray/reach_map.py              # 2 to 3 min
python sim/carrying_tray/carry_jug.py --heights    # 1 min
python sim/carrying_tray/carry_jug.py --kg 5.14,2.5 --from-h 0.45,0.75 --offset 0.03
python sim/carrying_tray/tipping.py
MUJOCO_GL=egl python sim/carrying_tray/picture.py    # the picture above
```
