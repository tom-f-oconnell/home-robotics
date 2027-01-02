# What is in the base, and how it is held

**This is the earlier base, with AhaRobot's frame, which the simulated robot still has.** [Our own base](../robot/cad/mast/README.md) replaces it: battery, weight plates and electronics sit differently there.

Where the battery, weight plates and electronics go in `tall_onepost`, with the [pivoting rear axle](../robot/cad/rear_axle/README.md).
Designed on 2027-01-01. Nothing has been built, and every weight but the battery's is an estimate.

![The base without its cover](img/robot_base.png)

With the [cover, switches and sensors](safety.md):

![The base with its cover drawn see-through](img/robot_base_covered.png)

- **Battery** (24 V 50 Ah, 9.6 kg / 21 lb): upright in the open bay left of the centre rail, as far forward and as low as it fits.
  Its underside is 62 mm above the floor and its middle 25.5 cm behind the front wheels' axle.
- **Weight plates**, one set of four 5 lb plates (9 kg / 20 lb): in the right bay, opposite the battery. There is room for a second set behind them.
- **Electronics**: on three plywood boards on top of the frame, where they can be reached by lifting the roof. The axle's bearings
  take the place of AhaRobot's electronics box.

## Does it stand?

The slope, in degrees, at which the robot tips over. Braking counts the same: 9 degrees is braking at 1.5 m/s², 13 is 2.2.
Both arms are stretched as far as they go in one direction, at the top of the lifts, with 1.5 kg (3.3 lb) in each hand.

| Setup | Weight | Reaching forwards | Left | Right | Backwards | Worst while driving, arms folded |
| --- | --- | --- | --- | --- | --- | --- |
| Axle, no plates | 54 kg (119 lb) | 14 | 9 | 12 | 25 | 22 |
| **Axle, one set (chosen)** | **63 kg (139 lb)** | **16** | **13** | **13** | **28** | **28** |
| Axle, two sets | 72 kg (159 lb) | 21 | 17 | 13 | 30 | 27 |
| Stock casters, no plates | 50 kg (110 lb) | 10 | 12 | 15 | 18 | 24 |
| Stock casters, one set | 59 kg (130 lb) | 13 | 17 | 16 | 20 | 28 |
| Stock casters, two sets | 68 kg (150 lb) | 18 | 21 | 17 | 21 | 30 |

- **One set of plates is enough to start with.** It raises the worst case from 9 to 13 degrees. A second set adds less than 1, because the
  worst direction is then sideways, towards the plates.
- **The pivoting axle helps here.** Its casters are 10 cm further back, which adds 3 to 4 degrees forwards, the weakest direction with
  stock casters. It costs 3 to 4 sideways, partly because
  its casters are also 3.6 cm further in on each side, so that the cover fits through narrower doors. Left where they were, the worst case would be 14 degrees.
- **With the axle, a front wheel lifts a little before the robot tips**: by less than 1 degree in the worst case with one set. The body then
  rocks onto the axle's stop, at most 4 degrees.
- Moving the battery or the plates elsewhere in the two bays made the worst case 0 to 1 degree worse.

This is a static calculation on a rigid robot. It leaves out soft tyres, the lifts flexing and a push from a person. So the robot should still
drive slowly, or lower its arms first. Weigh the real robot before trusting it.

The axle makes the base longer: 74 cm instead of 65 with the casters trailing, and it turns in a 1.4 m circle instead of 1.23 m.

## The mount

![The base from below](img/robot_base_under.png)

Four equal U-shaped hangers, screwed to the inside of the frame's rails, carry a plywood floor in each bay.

1. Cut four 427 mm pieces of 1/8 x 1-1/2 in steel bar. Drill two 6.6 mm holes at each end, 20 mm apart across the bar and 13 mm from its end.
2. Bend each cold in a vise to a U, 190 mm wide and 125 mm high on the outside. Bend one first and try it: the length depends on how tight the bend is.
3. Screw them to the rails with M6 x 10 button heads and T-nuts, two per leg so they can't swing.
   Their middles go 165 and 345 mm (battery) and 165 and 400 mm (plates) behind the front axle.
4. Screw the plywood floors down onto the hangers. The battery's floor has a cleat at each end and two slots for a strap.
5. Lower the battery in from above, put the strap under the floor and over the battery, and tighten it. The plates go over a 10 mm bolt with a wide washer on top.

| Part | Qty | Subtotal | Price |
| --- | --- | --- | --- |
| [Plain steel flat bar, 1/8 x 1-1/2 in, 3 ft](https://www.homedepot.com/p/332734034) | 2 | $16 | Est. |
| Plywood, 9 mm (3/8 in), 2 x 2 ft | 1 | $10 | Est. |
| [Battery strap, 54 in, steel buckle](https://www.walmart.com/ip/T-H-Marine-Supplies-BS-1-54SS-DP-54-in-Battery-Strap-with-Stainless-Steel-Buckle/981348472) | 1 | $19 | Shop |
| M6 x 10 button head screws (16), M10 x 110 bolt with washers, wood screws | 1 each | $10 | Est. |
| **Total** | | **$55** | |

Also 16 of the 30-series M6 T-nuts, from the pack already in the [buying guide](../BUYING_GUIDE.md).

Checks in `python -m robot.cad.base_layout`: nothing touches the frame, wheels, lift motors or axle, with the axle rocked either way and the casters
turned to every 45 degrees. A test checks the same for the cover, also with a skirt pushed in. The hangers bend at 2.5 times the load of two sets of plates with a jolt of 3 times their weight.
The lowest point is 50 mm above the floor, 2 mm above the front wheels' brackets.

- **It needs the pivoting axle.** With the stock casters, a wheel turned inwards would hit the battery's rear corner by about 1 cm.
- **Not confirmed:** the sizes of the computer, motor board, converter and fuse block (guesses), and that the battery may sit under a closed cover: it needs some air gaps.

`python -m robot.cad.balance` prints the table, and `--search` tries other places.
