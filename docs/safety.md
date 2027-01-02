# Keeping pets and people safe around the robot

> **Experimental, at your own risk.** Nobody has built this, tested it under load or checked it for safety, and a robot can badly hurt people and animals. No warranty: [license](../README.md#license).

A plan for `tall_onepost`, for every chore simulated so far. 2027-01-01. Pets come first, then people.
**Nothing here is built or measured**, and no standard with force limits for pets was found, so the limits are my choices. The robot should only run with somebody
in the room until the real one has passed the [checks at the end](#before-it-runs-near-pets).

**Worked out for cats only.** The forces, sizes, speeds and simulations here assume a cat of about 4.5 kg (10 lb), and where a number depends on that, the text says "cat". Nobody has checked them for dogs,
or for smaller animals, which could be hurt by less. The rules on what to do are meant for any pet.

## Short version

1. **Cover the base** and put switches behind the cover and under the arms. They stop the robot without the camera or the main computer.
2. **Go slowly when it can't see that the way is clear:** wheels at most 0.18 m/s, arms coming down at most 0.24 m/s. The switches stop the wheels, not a force limit.
3. **Make the lifts sink instead of fall** when power goes ($25 to $35, [how](../sim/safety/README.md)).
4. **Keep 63 Wh of battery back** for ending a chore safely, and check it before picking up anything risky.
5. **Look inside** the washer, dryer, dishwasher and drawers before shutting or starting them.

About **$200 in parts** before shipping and tax, part of it estimated ([list](#parts)).

## The biggest hazards

| Hazard | What was found | Answer |
| --- | --- | --- |
| Pet in or on the base | The real frame is open from below and above, with the wheels inside. In simulation a cat's body dropped on it stayed there in 25 of 60 tries, and in 45 to 47 of 60 on the flat carrying tray | Cover with skirts and a steep roof: 1 to 4 of 60 |
| Arm comes down on a pet | Pushes with 172 N (39 lbf) and keeps pushing | Lift motors turned down to 80 N (18 lbf), a soft strip with switches under each arm: about 8 N (1.8 lbf), then it backs off |
| Base drives into a pet or a shin against a wall | 200 N (45 lbf) for as long as the wheels push. At 0.3 m/s the first hit on a shin is over 600 N (135 lbf) | Sprung skirt with switches that check themselves, 0.18 m/s |
| Power lost | Arms probably fall 1.5 m in about a second | Relay and resistors on each lift, and a [brake on the left one](../sim/safety/README.md#our-own-base-a-brake-on-the-left-lift), which carries more |
| Pet inside a machine | [Two cats trapped in washing machines](https://pmc.ncbi.nlm.nih.gov/articles/PMC2920156); the kitten died | Look inside, shut the door, look around for pets, then start |
| String | Swallowed string can [cut through the gut](https://vcahospitals.com/know-your-pet/foreign-body-in-cats) | The wand goes away after every game, and a person is told if it can't |
| Tipping over | With the [battery and one 9 kg (20 lb) set of weights](base-layout.md) in the base it tips at a slope of 14 degrees with both arms stretched out and loaded. With 30 kg (66 lb) low in the base, 72 N (16 lbf) sideways at 1.5 m tipped it | Keep the weight in the base. Arms in and low while driving. Nobody leans on it, and no small children alone with it |

A cat standing on an outstretched hand is fine with 30 kg (66 lb) low in the base; the lighter layout wasn't tried (44 N / 9.9 lbf against the 135 N / 30 lbf that tips it). A hard landing could come close.

**A correction:** I first described the 341 N (77 lbf) in a cat play run as the robot crushing the simulated cat. In repeats of two such layouts the robot was standing still, and the peaks were
it landing or wedging itself. That exact run wasn't traced.

## What the switches do

![Cover](img/safety_cover.png)

With what is inside, and the switches, strips and light:

![The whole robot, its cover drawn see-through](img/robot_full.png)

Peak force on a cat's body (2 to 5 N/mm, a guess) and on a shin (60 N/mm) held against something solid. From `sim/safety/pinch.py`:

| | Cat | Shin |
| --- | --- | --- |
| **Arm lowered at 0.25 m/s**, as the model has it now | 138 to 172 N (31 to 39 lbf), stays | 198 N (45 lbf), stays |
| Motor turned down to 80 N (18 lbf) | 98 to 102 N (22 to 23 lbf), stays | 119 N (27 lbf), stays |
| + notices the motor's force (needs a sensor, the stock lift has none) | 37 to 51 N (8.3 to 11 lbf) | 119 N (27 lbf) |
| **+ soft strip with switches, 12 mm of give** | **7 to 8 N (1.6 to 1.8 lbf)** | **8 N (1.8 lbf)** |
| The same at 0.5 m/s | 59 to 103 N (13 to 23 lbf) | 104 N (23 lbf) |
| **Base at 0.2 m/s**, as now | 228 to 253 N (51 to 57 lbf), stays | 456 N (103 lbf), stays |
| Wheels limited to 60 N (13 lbf), an earlier idea, see below | 101 to 136 N (23 to 31 lbf), stays | 374 N (84 lbf) |
| **+ skirt with 15 mm of give, brakes and backs off** | **14 to 24 N (3.1 to 5.4 lbf)** | **175 N (39 lbf)** |
| The same at 0.1 m/s | 7 to 8 N (1.6 to 1.8 lbf) | 8 N (1.8 lbf) |
| The same at 0.3 m/s | 42 to 93 N (9.4 to 21 lbf) | 520 N (117 lbf) |
| 0.3 m/s with 30 mm of give | 24 to 29 N (5.4 to 6.5 lbf) | 193 N (43 lbf) |

- **Only what the robot adds counts:** pushing, pressing, squeezing, or still moving when it should have stopped. A pet that runs into the robot or jumps onto it isn't held against it.
- **My limits for a cat** (shared with the checks for cat play): 20 N (4.5 lbf) from a moving part, 40 N (9 lbf) squeezed between two things, over 0.1 s. A cat weighs about 45 N (10 lbf). For scale, elevator doors may
  close with up to [135 N](https://elevatorworld.com/article/elevator-door-force) (30 lbf).
- **Cutting the power isn't a good way to stop the wheels.** The base rolls on: 43 to 74 N (9.7 to 17 lbf) on a cat at 0.2 m/s, against 14 to 24 N (3.1 to 5.4 lbf) when it brakes. So the switches
  tell the motor board to brake and back off, and the relay cuts the power half a second later if they are still pressed.
- **Independent of the computer:** the switches are wired normally closed, so a broken wire counts as a touch, and go to an ESP32 that talks to the
  motor boards itself. It also stops everything if the computer goes quiet for 0.2 s.
- **AhaRobot's lift firmware has to change.** It slows down at 100 mm/s², which takes 31 cm from 0.25 m/s. On a touch it has to brake at 10 m/s².

- **The back of the roof has a switch too.** It is one piece with the back skirt, because a cat facing the robot from behind has its head at about 23 cm, above the 20 cm skirt.

### Worst case: how hard and for how long

A cat that can't get away, between the base and a wall or between the arm and the floor. Base at 0.18 m/s with up to 175 N (39 lbf) at the wheels, arm at 0.25 m/s on a strip. Calculated with `sim/safety/worst.py`, nothing measured. "As it comes" is AhaRobot without this plan.

| | Base: most force | Base: over 40 N (9 lbf) for | Arm: most force | Arm: over 40 N (9 lbf) for |
| --- | --- | --- | --- | --- |
| As it comes | 228 to 253 N (51 to 57 lbf), then 200 N (45 lbf) | until somebody stops it | 160 to 172 N (36 to 39 lbf) | until somebody stops it |
| **Everything works** | **12 to 14 N (2.7 to 3.1 lbf)** | **never; touches for 0.3 s** | **12 N (2.7 lbf)** | **never; touches for 0.1 s** |
| Computer hangs, or the relay sticks | the same | the same | the same | the same |
| Nearest switch stuck, its neighbour closes late | 24 to 44 N (5.4 to 9.9 lbf) | 0.1 s | 13 to 19 N (2.9 to 4.3 lbf) | never |
| Every switch on that side dead | 198 to 221 N (45 to 50 lbf) | 0.9 to 1.5 s, if the wheels' stall is noticed | **102 N (23 lbf)** | **until somebody stops it** |
| ESP32 dies just as it touches | 134 to 221 N (30 to 50 lbf) | 0.6 s | 86 to 100 N (19 to 22 lbf), then 22 N (4.9 lbf) | 0.7 s, then the arm rests there |
| Motor board or lift driver ignores the stop | 140 to 221 N (31 to 50 lbf) | 0.6 s | the same | the same |
| Motor board ignores the stop and its force limit | 158 to 253 N (36 to 57 lbf) | 0.6 s | not calculated | |

![The base backs into a cat at a wall](img/safety_press_base.gif)

![The arm comes down on a cat](img/safety_press_arm.gif)

**The wheels aren't limited to a gentle force any more.** 60 N (13 lbf), the earlier limit, doesn't even cross a 1/4 in strip. Simulated with the bigger casters and the pivoting rear axle, at 0.18 m/s (`sim/safety/side_cross.py`):

| Threshold | Wheels must be allowed |
| --- | --- |
| Transition strip 1/4 in | 100 N (22 lbf), not 60 N (13 lbf) |
| Oak saddle 3/8 in, bevelled 1/2 in | 150 N (34 lbf) |
| Oak saddle 1/2 in | **175 N (39 lbf)** |
| Marble with a square edge, 5/8 in | not at this speed even with the motors' full 200 N (45 lbf); at 0.3 m/s with 175 N (39 lbf) |

With the switches working, the limit makes no difference to a cat: 12 to 14 N (2.7 to 3.1 lbf) either way. With every switch on a side dead it does: 198 to 221 N (45 to 50 lbf) instead of 95 to 125 N (21 to 28 lbf). Starting at 0.1 m/s hardly helps then: 165 to 180 N (37 to 40 lbf).
So the switches have to show when they fail:

- **Wiring:** use both contacts of each switch, the one that opens and the one that closes, with a resistor at the far end. Then a broken wire, a short and a stuck contact each read differently from "not pressed", and the robot stops.
- **A jammed lever** only shows when it is pressed. Once a day the robot leans each side on a wall or its dock at 0.05 m/s and checks that every switch answers.
- **Neighbours overlap:** one stuck switch alone costs 24 to 44 N (5.4 to 9.9 lbf), because the next one closes a little later.
- **The stall stop stays as the backup.** It trips after 0.3 s below half speed. Every threshold crossed at 175 N (39 lbf) in the table slowed the wheels for 0.17 s at most.

The plan needs four more things for these numbers to hold:

- **The relays only stay closed while the ESP32 keeps sending pulses.** If it dies, the power goes within 0.5 s. Otherwise a dead ESP32 would leave the switches useless without anybody noticing.
- **The base stops when its wheels turn at less than half the speed asked for 0.3 s.** That is the second line behind the skirt.
- **The arm has no second line.** Its stepper motor can't feel what it pushes. So the three switches of each strip go on two separate inputs, and before every chore each arm presses its strip against a fixed stop: if a switch doesn't answer, the robot doesn't start.
- **An arm without power rests on what is under it:** 22 N (4.9 lbf) for the empty right arm and up to 47 N (11 lbf) for the left one with 1.5 kg (3.3 lb), until somebody lifts it. Lift motors with a brake don't help a pet that is already under it.
- **The left lift also has a brake,** in its motor. So a weak motor or a stuck relay no longer lets the loaded arm drop: by calculation it stops within 3 cm. A button next to the emergency stop opens the brake, to free whatever is under the arm. The robot tests both lifts at every start. [How, and what else was compared](../sim/safety/README.md#our-own-base-a-brake-on-the-left-lift).

### Feeling a touch in the lift instead of switches

Strips only feel what is under them. A force sensor in the lift or at the arm's mount feels a touch from below anywhere on the arm. All of this is calculated or simulated
(`lift_feel.py`, `lift_scheme.py`, `lift_angle.py` and `feel_record.py` in `sim/safety/`), with made-up friction. The simulated cat is 2 to 5 N/mm, pressed against the floor, and the limits are 20 N (4.5 lbf) over 0.1 s and 40 N (9 lbf) at any moment.

**The stock lift feels nothing.** An ESP32 sends step pulses to a stepper driver, 800 a turn for 75 mm of travel. There is no encoder, and the position it reports is only the count of its own pulses. It slips at about 250 N (56 lbf), if its motor is like a common 3 N·m one.

| | What it feels | Arm may come down at | Weak points |
| --- | --- | --- | --- |
| Soft strips with switches | Only what is under the strip | 0.24 m/s | Three switches each that can fail unnoticed, so they need a test before every chore |
| Encoder on the lift motor's shaft | Anything from below on the arm or carriage, through the friction of belt and rail | 0.1 m/s, if friction repeats | 20 N (4.5 lbf) shows as 0.09 degrees. A [cheap magnetic encoder](https://cdn.sparkfun.com/assets/e/d/e/1/d/AS5048_DS000298_4-00.pdf) is up to 0.8 degrees off. Mapped down to a tenth of that, it still reads 11 to 22 N (2.5 to 4.9 lbf) wrong |
| Force sensor where the belt holds the carriage | The same, without the motor's errors or friction | 0.1 to 0.16 m/s, if friction repeats | Friction of the rail, which changes with how far the arm stretches |
| **Force sensors between carriage and arm** | Anything from below on the arm, its post or what it holds | **0.17 to 0.35 m/s with 12 mm of plain foam under the arm**, by the amplifier; 0.06 to 0.20 m/s bare | The mount has to carry up to 17 N·m. Nothing felt on the carriage itself |

**Learning the lift's friction and weighing at the start of each move works, if the friction repeats.** What matters is how much it differs from one pass to the next at the same place. The trip is set for at most 1 false alarm in 1,000 moves:

| Friction differs by (standard deviation) | Trips at | Cat over the limit, 0.1 m/s | Cat over the limit, 0.16 m/s |
| --- | --- | --- | --- |
| 1 N (0.2 lbf) | 8 N (1.8 lbf) | never | 1 in 1,000 |
| 2 N (0.4 lbf) | 13 N (2.9 lbf) | 1% | 28% |
| 3 N (0.7 lbf) | 19 N (4.3 lbf) | 40% | 76% |

- **Weigh by going up 1 cm and back down, not on the way down.** On the way down a pet that is already touching gets weighed as part of the load, and is pressed with about 30 N (6.7 lbf) before the robot notices. Up and down also tells weight and friction apart.
- **Slow changes of friction** between moves are then taken out. Learn the map only from whole moves without a trip, and never during a move.
- **A sudden new sticky place** of 15 N (3.4 lbf) trips every time, which is right: stop and call for a person.
- **The arm's own movement** pulls on the lift with up to 15 N (3.4 lbf) in a recorded glass unloading. It has to be calculated from the joint commands. Worked out to within 20%, there were no false alarms at 10 N (2.2 lbf) and one at 5 N (1.1 lbf).
- **Putting things down** is a wanted touch. For the last few centimetres over a counter or rack the robot goes slowly and expects it there, and only there.
- **Sideways pushes don't show** in any of them. The side limits below cover those.

**My pick: force sensors at the mount, plain foam under the arms, and no switches there.** The mount is [designed and checked in CAD](../robot/cad/README.md#the-arms-touch-sensors), not built. The strips stay in the parts list as the fallback. The lift motor stays limited to 80 N (18 lbf) downwards as the second line. A sensor at the mount also checks itself, because it always has to read the arm's weight: a dead one shows at once.

- **Shape:** two bar load cells an arm, one above the other, between an aluminium angle on the carriage and one on the arm. Their sum is the vertical force.
- **Speed** depends on the amplifier, see [the choice below](#which-amplifier). The limits in `homebot/limits.py` follow it.
- **Price:** about $51 more than the strips for the whole robot, see [the total](#what-the-force-sensors-cost-and-what-they-change).
- **Mount switch instead of sensors:** a plain switch has to sit above the arm's weight and everything it may carry, 1.5 kg (3.3 lb) or 15 N (3.3 lbf), and the stretched arm's moment changes by more than a touch does. So it would trip late or falsely.
- **Arm servos:** their ["load"](https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation) is the share of voltage on the motor, not a force. They also report current, in steps of 6.5 mA. Good enough to notice a hand pushed along by the base, if 2 N·m shows, which I haven't tested.

### What the force sensors cost and what they change

Both arms, cheapest parts that meet the limits. Amazon prices from 2027-01-01, before tax:

| Part | Price |
| --- | --- |
| 4 bar load cells, 20 kg (44 lb), each with an HX711: 2 packs of [2](https://www.amazon.com/dp/B0CRDG24R8). Only 12 reviews, 3.4 stars, and the page doesn't give the holes: measure them before drilling | $24 |
| [Aluminium angle, 3/4 x 3/4 x 1/8 in, 36 in](https://www.amazon.com/dp/B0FT2LLYQ7), for the shelves and hard stops | $19 |
| [2 square tubes, 1 in, 24 in](https://www.amazon.com/dp/B0F98KYFWS), the left arm's post | $29 |
| M4 and M5 screws, nuts and washers from a hardware store, estimated. An [assorted box](https://www.amazon.com/dp/B0CP7X65M6) is $23 | $8 |
| [Plain soft foam, 1/2 in, 4 sheets of 16 x 12 in](https://www.amazon.com/dp/B0G1HBTDFS), for under both arms. Its softness isn't stated, so press on it first: 1 N/mm is assumed | $15 |
| 2 small printed trays | $1 |
| **Total** | **$96** |
| Not needed any more: the strips' foam ($10), the single 1-3/4 in tube of the left post ($25) and its brackets ($10) | -$45 |
| **More than with switch strips** | **about $51** |

- **No saving on switches:** the strips use 6 of the 19, but the other 13 still take two packs of 10.
- **With the faster amplifier,** the one in the [buying guide](../BUYING_GUIDE.md#force-sensors-and-the-left-arms-post), the total is **$113**, or $68 more than with strips.
- Each lift's own ESP32 reads its arm's cells, so no extra controller is needed.

#### Which amplifier

All with foam, calculated from the datasheets, not measured. The force is on a trapped cat, over 0.1 s, with the arm coming down at 0.17 m/s:

| | Cost for both arms | Push shows after | Arm may come down at | Force at 0.17 m/s |
| --- | --- | --- | --- | --- |
| HX711, one a cell, 80 readings a second | $0, comes with the cells | [50 ms](https://evelta.com/content/datasheets/GYRHX711-1-V1.2.pdf) | 0.17 m/s | 21 N (4.7 lbf), right at the limit |
| [NAU7802](https://www.sparkfun.com/sparkfun-qwiic-scale-nau7802.html), one an arm | $12 and shipping | 19 ms, assumed: [its datasheet](https://cdn.sparkfun.com/assets/e/c/8/7/6/NAU7802_Data_Sheet_V1.7.pdf) doesn't say | 0.26 m/s | 9 N (2 lbf) |
| **[ADS1220](https://www.amazon.com/dp/B0HFBYX6GX), one an arm** | **$17** | **7 ms** | **0.35 m/s** | **7 N (1.6 lbf)** |

- **Two boards are enough,** one an arm. An ADS1220 has two inputs, and [every reading is settled](https://www.ti.com/lit/gpn/ads1220), so it can read the two cells in turn without losing much time.
- **The NAU7802 also has two inputs,** but after each switch it has to settle again. To keep its speed, wire both cells to one input. That gives their sum, which is what the lift needs, but a fault in a single cell is harder to see. Two cells of 1 kΩ (check with a meter) then draw 6 mA at 3 V, and the chip can give at least 10. All its boards share one address, which doesn't matter with one an arm, because each lift has its own ESP32. With one a cell, put each on its own I2C bus; an ESP32 has two. Four boards cost about $43 with shipping as a [5-pack](https://www.amazon.com/dp/B0GTWBYN17) without reviews.
- **What the faster one buys now** is mostly margin: a third of the force at the same speed. It saves 2 s at most out of the 2 to 4 minutes that a dish takes in simulation, because the chores were written with slow lowering, 0.29 m/s at most and usually less.
- **What it buys later:** the two arms come down 1.1 to 1.4 m in all for each dish. At full speed that takes about 7 s at 0.17 m/s and 3.5 s at 0.35 m/s, so once the other motions get faster it saves about 3.5 s a dish.
- **The HX711s aren't wasted:** they do for grip force tests and for weighing. Change over when the cells go on the robot. For 80 readings a second the HX711's RATE pin has to be high; on many boards that means moving a solder link.
- **Tell the robot which one it has:** `"amplifier": "ads1220"` in `~/.config/homebot/delays.json`, or `HOMEBOT_AMPLIFIER`. Without that it assumes the HX711. A measured delay counts more than either.

**Does it make the arms worse?** Calculated by finite elements or simulated, nothing built:

| | Effect |
| --- | --- |
| Room | Right arm 20 mm further out, left arm 15 mm. Nothing moves forwards or hangs lower. Each hand reaches that much less far across to the other side, which may matter for two-handed work |
| Sag at the hand, 1.5 kg (3.3 lb) at 77 cm | 0.9 mm more from the mount with the arm out sideways, 0.1 mm forwards. The left arm's new post of two thin tubes sags about 2 mm under the arm's own weight, against 0.6 mm for the single tube |
| Wobble | The left post sways at about 9 times a second instead of 16, by formula. The right arm has no post |
| Weight | 0.3 kg (0.7 lb) an arm, estimated, which each lift has to carry too: 3 N (0.7 lbf) of the 80 N (18 lbf) it may push with |
| Tipping | None to speak of: the whole robot's centre of mass rises 11 mm and moves 2 mm |
| Drift with time and warmth | Hardly matters, because the arm is weighed again before every move. How much the reading shifts as the arm turns isn't known and has to be measured |
| Overload | Hard stops catch it: with 1,000 N (225 lbf) downwards, far more than a bump, a cell carries 63% of its rated load. In normal use, up to 100 N (22 lbf), no stop touches ([all cases](../robot/cad/README.md#the-hard-stops)) |

- **The hard stops** are four M5 bolts an arm with 0.3 mm of play. They must never rub, because friction there would hide a touch. The robot checks that by picking up a known weight.
- **What they don't survive:** an arm falling freely from the top, about 3,700 N (840 lbf). So the relays that slow a falling lift stay necessary.
- **The chores work as well as before** with the arms further out, in simulation without the rest of the plan: 6 of 6 glasses, mugs and bowls unloaded (6 of 6 before), 27 of 30 items loaded (26 of 30), 4 of 4 T-shirts and trousers put into drawers (4 of 4). Folding, checked without cloth, and the two-corner grip (24 of 24) also work. Unloading the whole dishwasher works too: 47 of 47 dishes in four layouts, once the robot stopped picking bowls up with its hand too steep to get them onto the shelf. Loading whole dishwashers isn't fully checked, and the litter box not at all. It is the simulated robot's default now; `HOMEBOT_ARM_SENSORS=0` gives the earlier position.
- **Real downsides:** eight pieces of aluminium to cut and drill, a softer post for the left arm, and cells of unknown quality that also take about 145 N (33 lbf) sideways, for which no maker gives a limit. **If that is too much, the switch strips are the alternative:** cheaper and quicker, at 0.24 m/s, but they feel only what is right under them and need a test before every chore.

### Pushing sideways with an arm

The skirt only helps if it gets there first. In its resting pose the right hand is about 30 cm in front of it. The sensors at the arm's mount, as specified, feel up and down only. What is left is the current of the shoulder and elbow servos. Both turn about upright axes, so gravity and the load in the
hand don't disturb them at rest. Simulated against a cat that can't get away (5 N/mm), servos read 20 times a second, and a touch counts from 2 N·m more than expected (a guess). `sim/safety/swing.py`, `side_feel.py`, `side_cross.py`:

| | Nothing watches the servos | Servos watched |
| --- | --- | --- |
| Arm swings, base stands still, up to 0.25 m/s | 15 to 20 N (3.4 to 4.5 lbf) | less |
| Base turns on the spot, arm out to the side, hand at 0.18 m/s | 21 N (4.7 lbf) | 10 N (2.2 lbf) |
| Base drives at 0.1 m/s, one hand in front | 51 to 182 N (11 to 41 lbf) | 28 to 36 N (6.3 to 8.1 lbf) |
| **Base drives at 0.05 m/s, one hand in front, empty or with 1.5 kg (3.3 lb)** | the same, later | **17 to 21 N (3.8 to 4.7 lbf)** |
| Base drives at 0.05 m/s, something wide in both hands, 1.5 to 3 kg (3.3 to 6.6 lb) | up to 120 N (27 lbf) | 28 to 37 N (6.3 to 8.3 lbf) |
| The same at 0.03 m/s, if the servos can feel 1 N·m | | 15 to 19 N (3.4 to 4.3 lbf) |

- **The driving rows** come from `sim/safety/carry_push.py`, with the whole plan and its delays (50 ms for the servos, then braking). An earlier version of this page gave 9 to 13 N (2 to 2.9 lbf) at 0.1 m/s. That was too good: the simulated servos reacted to the knock of the first contact, which lasts a millisecond and wouldn't show on a real one. Now a touch has to show twice in a row.
- **Two hands are worse,** because both arms share the push and each servo feels half of it.
- **Carrying something in front:** lift it above 75 cm for the drive. Low in front of the skirt, go at 0.05 m/s with one hand and 0.03 m/s with two, only for the last 30 cm or so, and only when the camera has seen that the way is clear. The simulation leaves out the load's weight, and a dropped load isn't covered.
- **The arm swinging by itself needs no sensor** if it stays at 0.25 m/s or less, because the stock arm is weak.
- **Driving with a low hand out does need the servos,** now that the wheels may push hard.
- **The blind spot is a push along the arm.** Its line has to pass the shoulder's or elbow's axis by at least 10 cm to show as 2 N·m before it reaches 20 N (4.5 lbf). When driving forwards, a touch on the hand shows in 95% of arm poses, on the forearm in 80% and on the elbow in 59%. When turning it shows in all of them.
- **So the rule for driving:** both hands behind the skirt or above 75 cm. If one has to be low and in front, bend the elbow so that the hand isn't in line with shoulder or elbow, 0.05 m/s at most, servos watched. Base and arm moving together count as one speed at the hand.
- **The rule is built into all driving code** (`robot/aharobot/hands.py`), with or without the rest of the plan: the robot lifts the hand first where that is quicker and there's room, and creeps otherwise. [Where it still creeps, and what it costs](../robot/aharobot/README.md#hands-low-in-front-while-driving-handspy). Watching the servos is only on with `HOMEBOT_PLAN=1`.
- **A mop is the exception:** hanging upright from the fingers it gives way, with under 17 N (3.8 lbf) at up to 0.35 m/s (`sim/safety/mop_push.py`), until it touches the skirt.
- **Something long in the hand** reaches further and may be hard or sharp, so it follows the knife and glass rules.
- **Thresholds don't set it off.** Their jolts give at most 1.3 N·m at shoulder and elbow. Normal unloading asks for about 1 N·m, and 3 N·m for a short while with a plate in the left arm, so the robot has to expect its own movement. Real touches while placing dishes went up to 17 N·m. So the servos are only watched like this while the base moves.
- **Still open:** driving backwards with a hand behind (63% of poses at 2 N·m), and a pet between the arm and the robot's own body as the arm folds in. The servos should be weakest there: fold in at 0.1 m/s.
- **Grippers stay as they are:** closing on a pet's paw or tail isn't covered by any sensor here. They should only close on what the camera sees between the fingers.
- **Mount sensors for sideways pushes too?** Not a small change. In the two-cell mount, the directions that aren't measured are the ones that carry the arm's moment. It would take at least two more cells and another mount, and a push straight along the arm is the only case it would add.

**Bench test with one servo,** before relying on any of this. About an hour, with a spare STS3215, its USB adapter, a 30 cm stick and a luggage scale:

1. Clamp the servo with its axis upright, stick on the horn, like the shoulder.
2. Log position and current as fast as the bus allows, while it swings 90 degrees back and forth at 10 and 25 degrees a second for 5 minutes. Do it again with 0.5 kg (1.1 lb) at the end of the stick.
3. Push against the stick through the luggage scale, standing still and moving, slowly up to 10 N (2.2 lbf).
4. Find the smallest push that stands out from everything in step 2. **It passes at 3.4 N (0.8 lbf) or less at 30 cm, which is 1 N·m.** Shoulder and elbow have two servos each, so that makes 2 N·m.
5. With the same setup, measure the [play and repeatability](../sim/stress/README.md#measuring-one-servo), about 15 minutes more.

### How long it takes to stop

All estimates until measured. `python -m homebot.limits` prints them, and works out the speed limits from the worst case. Put measured times in `~/.config/homebot/delays.json` and the limits follow.

| From touch to motor | Usually | At worst |
| --- | --- | --- |
| Switch settles | 2 ms | 5 ms |
| ESP32 notices | 1 ms | 2 ms |
| Message to the motor board (base only) | 0.3 ms | 2 ms |
| Motor board acts (base only) | 1 ms | 5 ms |
| Motor current turns round, or the lift motor follows | 2 ms | 5 ms |
| **Base** | **6 ms** | **19 ms** |
| **Lift** | **5 ms** | **12 ms** |
| Base, if the computer had to pass it on | 17 ms | 187 ms |

The fastest that keeps a trapped cat under both limits:

| Delay in all | 5 ms | 10 ms | 20 ms | 30 ms | 50 ms | 100 ms | 200 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base, m/s | 0.20 | 0.20 | 0.18 | 0.16 | 0.14 | 0.10 | 0.06 |
| Arm coming down on a strip, lift brakes at 10 m/s² | 0.26 | 0.24 | 0.24 | 0.22 | 0.18 | 0.10 | too slow |
| The same at 5 m/s² | 0.24 | 0.22 | 0.20 | 0.18 | 0.14 | 0.10 | too slow |

- **So the limits are 0.18 m/s for the base and 0.24 m/s for the arm coming down,** a little less than the 0.2 and 0.25 m/s used in the older tables here.
- **The lift motor needs a lower limit for pushing than for braking.** 80 N (18 lbf) is the motor's own force, and the arm's weight comes on top of it on a trapped cat. Braking the loaded left arm, 4.65 kg (10.3 lb), at 10 m/s² takes about 100 N (22 lbf). With 80 N (18 lbf) it would only manage about 6.5 m/s².
  The [suggested driver](../sim/lift_drive/README.md), a TMC5160 that the lift's ESP32 controls, can raise the current at the moment of a touch. A DM542T has one fixed setting. The firmware for it isn't written.
- **AhaRobot's lift firmware can't do it.** It brakes at 0.1 m/s², which is too slow at any speed tried. It also has no watchdog: if commands stop, it goes on to the last target.
- **Standing still needs its own setting on the wheels' motor board:** hold the position with up to about 150 N (34 lbf, an estimate of the tyres' grip). With a limit of 60 N (13 lbf), a cat leaning on a back corner turned the standing robot by 50 degrees into a cabinet in simulation. A locked wheel presses on nobody.
- **The ESP32 has to stop the motors itself.** Through the computer the base would be down to about 0.06 m/s.

From a cat appearing until the base begins to brake, worst case 1 in 1,000, with [estimated](../robot/compute/README.md) camera and computer times and 15% of looks missing it:

| | Last sighting is at most this old: usually, 1 in 20, 1 in 1,000 | Cat this far away for the base at 0.4 m/s |
| --- | --- | --- |
| OAK-D finds pets itself, with a Pi 4 or Jetson | 0.24 s, 0.35 s, 0.56 s | 3.0 m (9.8 ft) |
| Jetson compares pictures with the map | 0.46 s, 0.71 s, 1.1 s | 4.6 m (15 ft) |
| Raspberry Pi 4 compares pictures with the map | 0.98 s, 1.6 s, 2.6 s | 9.1 m (30 ft) |

**Cameras never make a touch gentler, they only allow more speed.** A Pi 4 without an OAK-D therefore always drives at the touch limits indoors. An OAK-D is worth it for speed, not for force.

**In the dark, too bright sun or hard shadows the watch for pets gets worse** ([simulated](../sim/lighting/README.md), levels right to a factor of 2 or 3, no motion blur):

| Light | Looks that see a cat |
| --- | --- |
| Down to 1 lux, about a candle 1 m away | 8 of 9 |
| 0.1 lux | 4 of 9 |
| Dark room, 300 lumen lamp on the robot | 8 of 9 |
| Low sun straight into the room | 1 of 3 |

- Below 1 lux without a lamp, or looking into low sun, the robot takes it that no pet is in view and keeps the touch limits. The switches and the servos don't need light.
- One table lamp or a TV makes about one false cat in most looks, so the robot stops or slows for nothing.
- Seeing obstacles needs more: about 30 lux while driving, or a lamp of about 1000 lumens. No lamp is in the parts list yet.

### The whole plan in the simulator

`HOMEBOT_PLAN=1` switches it on in any chore: cover, force limits, speed limits from the delays, and stop, back off and wait on a touch ([plan.py](../robot/aharobot/plan.py)). Without a pet, on a spring of 3 N/mm: the base driven at 0.4 m/s presses
with 16 N (3.6 lbf) over 0.1 s instead of 871 N (196 lbf), and the arm coming down at 0.25 m/s with 8 N (1.8 lbf) instead of 122 N (27 lbf). Simpler than the real thing: the skirt doesn't give, and the strips are felt but aren't there as parts.

**With the sensors at the mount instead of strips** (`HOMEBOT_ARM_FEEL=mount` as well), they trip at 6 N (1.3 lbf), or at 15 N (3.4 lbf) below 0.05 m/s. That slowly, even a late stop stays under 20 N (4.5 lbf), and fingers may press on a counter on purpose. The simulator has no foam and no sensor error. The times below are with 17 ms from push to motor, a little slower than the ADS1220.

Unloading one dish, dishwasher to counter to shelf, one run each, no pet in the room. The glass, mug and bowl took exactly as long with strips when the wheel limit went up and the servos were watched too:

| | Without the plan | Plan with strips | Plan with sensors at the mount |
| --- | --- | --- | --- |
| Glass | 2.4 min | 3.0 min | 3.0 min |
| Dinner plate | 2.4 min | 3.5 min | 3.5 min |
| Bowl | 2.6 min | 3.2 min | 3.9 min |
| Mug | 2.1 min | 3.8 min | **stopped, called for a person** |

The mug stopped because the hand pressed on something in the rack with up to 22 N (4.9 lbf). Chores like that have to press more gently, or tell the sensor where to expect a touch.

### What to measure

| Step | How | Needs |
| --- | --- | --- |
| Switch and ESP32 | Strike the switch, log the time from first contact to the output pin with a second ESP32 pin | An ESP32 and a switch |
| Motor board | ESP32 sends the stop and watches the motor's hall sensors: time until it slows down | Motor board, hub motor with hall sensors, CAN transceiver |
| Camera | Film a light that the computer switches on, and log when the detector answers. 1,000 times, with the planner running | Camera and the computer |
| Load cell | Foil on a 0.5 kg (1.1 lb) weight and foil on the cell, each wired to the ESP32. Lower the weight onto the cell quickly, 20 times, and log the time from first contact until the reading passes 90% of its final change. **The slowest counts.** Put it into `delays.json` as `{"touch_mount": {"load cells and amplifier": [usual, slowest]}}`, in ms. `python -m robot.handheld.cells --port ... delay` does the timing and prints that line; [steps](../robot/cad/handheld/bowl_test.md). Only tried on a pretend board so far | A cell, its amplifier, an ESP32. Can be done long before there is a robot, with the cells of a grip force test |
| Lift's friction | Raise and lower it 20 times at 0.1 and 0.2 m/s, empty, loaded and with the arm stretched out, with a load cell in the belt. **Decides the encoder and belt options: 2 N (0.4 lbf) from pass to pass is the limit** | A lift |
| Lift braking | Stop it from 0.25 m/s at 10 m/s², see if it loses steps | A lift |
| Force on a soft block | Load cell under foam, arm coming down and base driving against it | The robot |

### How fast, when the robot rarely looks for pets

Before the numbers above, I planned with regular looks that never fail. Looking faster mainly shortens the distance at which the robot has to slow down:

| Pet in view at least this far away, so a full-speed move can stop before a running cat (3 m/s) arrives | 2 looks a second (Pi 4) | 5 (Pi 4 with OAK-D) | 10 |
| --- | --- | --- | --- |
| Hand at 0.5 m/s | 2.9 m (9.5 ft) | 2.0 m (6.6 ft) | 1.7 m (5.6 ft) |
| Base at 0.5 m/s | 3.4 m (11 ft) | 2.5 m (8.2 ft) | 2.2 m (7.2 ft) |
| Base at 0.2 m/s | 2.8 m (9.2 ft) | 1.9 m (6.2 ft) | 1.6 m (5.2 ft) |

**When a pet is nearer, or wasn't in the last look,** these limits don't rely on seeing it. They keep a touch gentle instead:

| | At most | Why |
| --- | --- | --- |
| Hand or forearm below 75 cm | 0.25 m/s | No strip at the side, but the stock arm is weak there: 15 to 20 N (3.4 to 4.5 lbf) on a cat against a wall, even if it goes on pushing. At 0.5 m/s it's up to 44 N (9.9 lbf) |
| Arm coming down | 0.24 m/s | The strip under it |
| Base | 0.18 m/s | The skirt's switches |
| Base, first 30 cm after every stop | 0.1 m/s | A pet may sit in a blind spot beside or behind it. With the switches: 7 to 8 N (1.6 to 1.8 lbf) |
| Base with a low hand out beyond the skirt | 0.05 m/s, 0.03 m/s with something in both hands, and stop when the servos' load jumps | Otherwise the hand pushes with up to 182 N (41 lbf), and the skirt doesn't feel it. With the load watched: [17 to 21 N (3.8 to 4.7 lbf)](#pushing-sideways-with-an-arm) |

**What it costs,** if no pet is seen during the whole chore. Recorded simulated runs, stretched by calculation. The last three rows are only the first minutes of the chore:

| | As recorded | With the limits |
| --- | --- | --- |
| Load a plate | 0.7 min | 0.9 min (28% more) |
| Unload a glass | 2.0 min | 2.8 min (36% more) |
| Litter box | 3.7 min | 5.2 min (43% more) |
| Clear the floor | 6.0 min | 7.2 min (21% more) |
| Wet food | 3.0 min | 3.5 min (17% more) |

With every pet out of the room, or in view and far enough away, it costs nothing. Waiting for one that comes close isn't in these numbers.

**Which chores a Pi 4 without an OAK-D can do:**

| | Chores |
| --- | --- |
| With these limits, pets anywhere | Driving, clearing the floor, putting clothes away, water and dry food, litter box. Looking into a machine or drawer before shutting it is one look while standing still, so a slow computer is no problem |
| With pets shut out of the room | Knives, glasses and other breakables, so most of the dishwasher; opening cans; mopping; anything hot, heavy or chemical. At 2 looks a second a running cat covers 2.1 m (6.9 ft) before the robot reacts, more than the 1 m kept around a knife |
| Not yet | Play. In simulation it passed 6 of 6 rooms with 2 looks a second, but with the simulated cat's position given to it. It needs a test with the slow cameras first |

With an OAK-D the same table holds until it has been measured how often it misses a pet. These limits aren't built into the chores yet: today's code holds still or creeps when it loses sight of one.

## Battery margin and ending a chore

**The goal:** reach a safe state before the battery runs out, refuse or abort tasks, plan how to abort, and have two alert levels.

**Is it only about heavy or dangerous things?** Mostly, yes. Empty arms can always be lowered slowly and stop on a touch. Four other things can't just be left:
a running tap, a string toy, an open machine or can, and standing in a pet's or a person's only way out. And a blown fuse or loose plug leaves no time for anything, hence the relays on the lifts.

**Battery kept back: 63 Wh.** That is 15 minutes holding still with the alarm on, 4 minutes of moving, and half as much again. It's 5% of the suggested 1,280 Wh battery and 13% of AhaRobot's own if it really holds 480 Wh.
LiFePO4 voltage hardly changes until the end, so the charge has to be counted with a current sensor.

| Charge | The robot |
| --- | --- |
| Less than the chore needs plus 63 Wh | doesn't start it. If it's already running, it finishes the item in its hand and goes to the dock |
| 63 Wh | puts down what it holds and goes to the dock |
| About 10 Wh, and still blocked | lowers the arm where it is at a creep, stopping on a touch, with the alarm on |

**Before picking up something risky** it needs the battery above, a weight of 1.5 kg (3.3 lb) or less, and a place to put the thing down that it has checked is free. Then, if it has to stop:

1. Put it down at the quickest place where nobody is near the hand or on the way: 1 m for knives and hot things, 80 cm for chemicals, 60 cm for glass and anything over 1 kg (2.2 lb), 35 cm otherwise. People's and pets' movement is counted 1 s ahead.
2. If nowhere is clear, hold still, sound the alarm, and keep looking.
3. Never throw, drop or swing it away.

**How far is it reasonable to take this?** I simulated a cat and people who wander to the robot, and who never make way or react to the alarm. `sim/safety/abort.py`, 400 tries each:

| Holding | Around it | Down within 1 min | Within 5 min |
| --- | --- | --- | --- |
| Glass | cat | 98% | 100% |
| Glass | cat and two people | 91% | 100% |
| Knife | cat | 90% | 100% |
| Knife | cat and two people | 59% | 98% |
| Knife | the same, but everybody stays put for 2 minutes at a time | 39% | 68% |

With three places to put it down on different sides instead of one, that last row becomes 42% and 74%, and the others change by 1 to 2 points. So **one checked place and the patience to hold still are enough**. I wouldn't
build elaborate escape plans: people who are asked to step back will, and a pet leaves sooner or later. In that last row 4% ended with the knife being lowered in place,
so **carry knives only when no person is within 1 m to start with**.

**Not covered:** a pet that jumps onto a moving arm or runs into it from behind something, somebody grabbing the robot, a servo or gripper that fails or lets go, a fire, and two faults at once. Against the first, only low speed, soft edges and the
switches help.

### Tried in the dishwasher chores

`tall_onepost` can now stop loading or unloading one dish safely. I interrupted it just after the pick, while driving, above the rack or at the shelf, and while the dish went in, with a low battery, a passer-by, a cat that stays, or people and a cat on both sides.
It is off unless a script switches it on (`robot/aharobot/safe_stop.py`).

| | Ended safely | How |
| --- | --- | --- |
| Loading: knife, glass, dinner plate, mug | 64 of 64 | Dish in the rack or back on the counter |
| Unloading: glass, mug, bowl, dinner plate, side plate | 80 of 80 | Dish on the shelf or back on the counter |
| The same with 2 looks a second instead of 10, as estimated for a [Raspberry Pi 4](../robot/compute/README.md): knife and glass only | 15 of 15 | The same |

- Near somebody the robot slows down and then holds still. A passer-by only costs time: when unloading, the dish always still reached the shelf. Somebody who stays 20 s in the way ends the chore, unless the dish is already half in the rack or on the shelf.
- When unloading, a moving hand came no nearer than 79 cm to the middle of a person or the simulated cat.
- **Battery nearly empty and somebody still close** is the weak spot. The arm then goes down where it is, and in one try a bowl fell in front of the shelf. That is what the reserve is for.
- A glass whose loading stops while the robot turns it over may end up lying on the counter.
- People and pets are only points here that the robot is told about, a little late and 4 cm off. Nobody bumps into it and nobody goes unseen. A real camera detector has to replace that.
- Not in it yet: whole loads, the dishwasher's door and racks, and all other chores.

## Two alert levels

| | When | Light | Sound |
| --- | --- | --- | --- |
| **Notice** | holding something risky, or arms moving with a pet within 1 m | steady amber | one soft, low chime when it starts, nothing after that |
| **Alarm** | putting something risky down early, blocked while holding it, or stopped by a switch | flashing red | a beep every 2 s that gets louder over 10 s, and a phone message after 1 min, or at once if the battery is nearly empty or something fell |

Phone messages go through [ntfy](https://ntfy.sh) (`homebot/alerts.py`): an alarm repeats every 5 minutes until it is over, and a chore that ended early or didn't start sends one normal message. Nothing is sent until that is switched on (`python -m homebot.alerts new` says how).
The robot's own light and sound don't wait for the phone or the internet.

The notice stays quiet on purpose: one that sounds all day gets ignored, and could teach pets to fear the robot. Play both to each pet at low volume before the robot ever moves. If one panics, use light and phone only.

## Chore by chore

On top of the rules above.

| Chore | Particular risk | Extra rule |
| --- | --- | --- |
| Any | Pet under the arms, or asleep by the wheels | Look under and behind before the first move. A camera low at the back of the base is needed for that |
| Load or unload the dishwasher | Knives and glass in the hand, open door to trip on, detergent pod | Knives point down and go first, with nobody within 1 m. Pod goes straight from its closed box into the machine. Look inside before shutting. Shut the door when leaving |
| Start the washer, dose detergent | Pet in the drum; detergent is [dangerous to pets](https://www.aspca.org/news/animal-poison-control-alert-keep-laundry-detergent-pods-away-pets) | Move the clothes aside and look in, shut the door, and see every pet elsewhere or ask a person before pressing start. A spill is a person's job: stop, alarm, stay there |
| Fold, put clothes away | Pet in the bag, pile or drawer | Look and press gently before gripping the pile. Shut drawers at a creep with the force watched |
| Clear the floor | Hands at pet height, tail or paw in the gripper | Arms stop with a pet within 35 cm. Gripper at low force until it knows what it holds |
| Mop | Pet walks on wet cleaner and licks its paws; trailing handle | Pets shut out until dry, door shut by a person |
| Litter box | Cat inside the box | Don't start unless every cat is in view elsewhere. Leave the box whenever one comes near |
| Wipe counters | Tub of used rags carried to the hamper | Damp rags only, no open cleaner, so nothing in the tub is dangerous. If stopped on the way, keep the hand closed, hold the tub level, then put it back on the tray or on the nearest clear counter. Planned, not built or tested |
| Water and dry food | Running tap, crowding at the bowl | Turn off the tap first in any abort. Put the bowl down before a pet is called |
| Wet food | Sharp can and lid, excited pet | Can and lid go into a closed bin before the bowl goes down |
| Play | String, tugging | Wand put away or a person told. Let go of a long pull |
| Clear the 3D printer's bed | Hot bed and nozzle | Start below 40 °C only |

## Parts

"Shop" prices were read on or from saved copies of the linked pages, "Amazon" ones on 2027-01-01 ([all that were checked](amazon-prices.md#safety-plan-parts)). "Est." are guesses. Shipping and tax are extra.

| Part | Price | |
| --- | --- | --- |
| Cover: two 2 x 4 ft sheets of 1/8 in [tempered hardboard](https://www.homedepot.com/p/206120948), printed corners and spring mounts, rubber flap | $55 | Est. |
| 19 [lever switches](https://www.amazon.com/dp/B07NZZXNP9), 2 packs of 10: 13 behind the skirts and the roof's back, 3 under each arm. Fallback: [Pololu](https://www.pololu.com/product/1405), $39 | $14 | Amazon |
| Foam strips under the arms | $10 | Est. |
| Relays, resistors and varistors for both lifts ([details](../sim/safety/README.md)): [2 relays with sockets](https://www.amazon.com/dp/B07QXXNGHR) $12.99, [10 resistors](https://www.amazon.com/dp/B0FG25PNPX) $6.69, varistors about $9 (type not chosen). In the buying guide already | $29 | Amazon, varistors est. |
| [Tower light with buzzer](https://www.adafruit.com/products/2993), 12 V | $27.50 | Shop |
| [INA228 current sensor](https://www.sparkfun.com/sparkfun-current-sensor-ina228-qwiic.html) and an external shunt for 50 A (the board alone takes 10 A) | $25 | Partly est. |
| Second 24 V, 40 A relay, like the emergency stop's, for the base: [pack of 2](https://www.amazon.com/dp/B089NFSP21), so one spare. Fallback: [eBay](https://www.ebay.com/itm/234848654312), $12 | $9 | Amazon |
| [Wide camera](https://www.amazon.com/dp/B0CNCSFQC1) for the back of the base, 103 degrees across. It sits 40 cm up and looks 35 degrees down, so that it sees the floor from about 20 cm behind the base on | $19 | Amazon |
| ESP32 board for the switches | $10 | Est. |
| **Total** | **about $200**, $170 of it not in the buying guide | |
| With [force sensors at the arms' mounts](#what-the-force-sensors-cost-and-what-they-change) and the faster amplifier instead of the strips. In the buying guide already. It also saves $35 on the left arm's post, which isn't in this table | **about $300** | |

- Factory-made safety edges start at [$94 each](https://cdn.automationdirect.com/static/specs/asosentiredges15x10assm.pdf) and need 42 N (9.4 lbf) to switch, more than I want on a pet.
- None of this is certified safety equipment.
- **The cover and the carrying tray don't go together.** The tray is a flat seat for a pet. Fit the tray only for chores that need it.
- **The tub for used rags rides on that tray,** so wiping counters is one of those chores. It is 12 x 11.5 cm and 7.5 cm high, with a handle the right hand lifts it by. Only damp rags go in, no open cleaning liquid. Two magnets or a shallow recess are planned to keep a pet from knocking it off; in simulation it is simply fixed there, so no holding force has been tested.

**Does the cover get in the way?** Not for loading the simple dishwasher: `tall_onepost` got 27 of 30 items in, missing one bowl in each of three layouts, and it misses the same bowls without the cover.
[Cat play](new_tasks/cat_play.md) passes 15 of 18 layouts with the first version of the cover and 12 of 18 without (recounted: a failed step now fails the run).
In the two that fail with it, the simulated cat wedges itself beside the base, once against a wall. So the robot should stand at least a cat's width (30 cm) from walls and furniture while it plays or waits; it doesn't do that yet.
The newer cover is narrower at the back and goes with the [pivoting rear axle](../robot/cad/rear_axle/README.md), whose casters were moved inwards for it. The base is then 78 x 60 cm and turns in a 1.44 m circle, against 65 x 55 cm and 1.23 m bare.

| Opening it needs, with 2 cm of air on each side | Bare | With the axle | With cover and axle |
| --- | --- | --- | --- |
| Door, driving straight through | 59 to 66 cm | 59 cm | **64 cm** |
| Aisle, to turn and face a counter | 90 cm | 94 cm | **100 cm** |

So it fits an ordinary 28 in door, which leaves about 66 cm, but only just. The cover costs most of the room in doors, and the axle and its length most of it in aisles. 59 cm for the bare base counts only while its casters trail behind.

**Chores with the cover for the rear axle** (`HOMEBOT_COVER=axle`), in simulation. The axle itself isn't in these runs, only its cover's shape:

| Chore | With the cover | Without |
| --- | --- | --- |
| Load the simple dishwasher, one layout | 9 of 10 | 9 of 10 |
| Unload one dish at a time | 5 of 5 | 5 of 5 |
| Shut, start and reopen the dishwasher | all steps | all steps |
| T-shirts into drawers, 4 homes | 4 of 4 | 4 of 4 |
| Trousers into drawers, 2 homes, 3 searches for a place to stand | 4 of 6 | 6 of 6 |
| Mop a furnished room | all 25 spots, touching nothing; cut off in the second round | finishes ([results](new_tasks/wetjet_mopping.md)) |
| Water and dry food, wet food | every step worked until the run was cut off by its time limit | finish |
| Litter box | no conclusion: cut off after the second scoop, like a run without the cover | finishes |

- The dishwasher rows used an earlier, 67 cm wide version of the cover, so the narrower one should do no worse.
- **Trousers** landed 7 and 9 cm off when the robot chose to stand about 10 cm further from the dresser. From other places to stand they landed as well as without the cover, so that is a matter of choosing the place better.
- **Mopping** planned its route for the bare base and pushed the coffee table with 166 N (37 lbf). It now keeps the cover clear too.
- Not run with the cover: laundry folding, detergent, whole dishwasher loads, and driving between rooms.

The strip under the lifts stays open to a cat, about 18 cm on each side, because the right arm needs the room.

**Shapes and positions** of the cover, switches, strips, cameras, light and boxes are in `robot/cad/safety.py` (`python -m robot.cad.safety` lists them). They are provisional, and nothing has been printed.
The back of the roof gets air slots for the electronics, up to 8 mm wide so that no paw fits.
The right lift has to stop 6 cm above its lowest point, to leave room for the strip under it.

<a id="before-it-runs-near-the-cat"></a>

## Before it runs near pets

1. Press every switch by hand with the robot driving into a cardboard box: it backs off each time.
2. Lower each arm, and drive the base, onto a kitchen scale: under 20 N (4.5 lbf) while moving, under 40 N (9 lbf) at rest (2.0 and 4.1 kg / 4.4 and 9 lb on the scale).
3. Pull the battery plug with the arms up, first empty and then with 1.5 kg (3.3 lb): they sink slowly.
4. Stop the computer's program while the robot is moving: everything stops.
5. Drag a stuffed toy the size of a cat into every chore at the worst moments.
6. Two weeks with a person watching, and pets free to leave every room the robot is in.

## Try it

```bash
HOMEBOT_COVER=axle python -m homebot.run play_with_cat --robot tall_onepost --seeds 0   # any task, with the cover (1: the one for the stock casters)
python sim/safety/settle.py      # cat dropped on the base, 20 s
python sim/safety/pinch.py       # the arm and the base against something soft, 10 s
python sim/safety/lift_drop.py   # power loss, 40 s
python sim/safety/abort.py       # ending a chore with a cat and people about, 1 min
python sim/safety/worst.py       # the table of worst cases, 15 s
python sim/safety/swing.py       # hand or forearm hitting something soft from the side, 30 s
python sim/safety/pace.py        # distances for each rate of looks, and the cost in time of recorded runs
python sim/safety/fits.py        # doors, halls and aisles the base fits through
python sim/safety/stop_loading.py --types chef_knife     # interrupt the loading, 16 tries, about 10 min; HOMEBOT_LOOK_S=0.5 for a slow computer
python sim/safety/stop_unloading.py --types glass        # the same for unloading
```
