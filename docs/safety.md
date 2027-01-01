# Keeping the cat and people safe around the robot

A plan for `tall_onepost`, for every chore simulated so far. 2027-01-01. The cat comes first, then people.
**Nothing here is built or measured**, and no standard for cats was found, so the limits are my choices. The robot should only run with somebody
in the room until the real one has passed the [checks at the end](#before-it-runs-near-the-cat).

## Short version

1. **Cover the base** and put switches behind the cover and under the arms. They stop the robot without the camera or the main computer.
2. **Go slowly when it can't see that the way is clear:** wheels at most 0.2 m/s, arms coming down at most 0.25 m/s, wheels limited to 60 N (13 lbf).
3. **Make the lifts sink instead of fall** when power goes ($25 to $35, [how](../sim/safety/README.md)).
4. **Keep 63 Wh of battery back** for ending a chore safely, and check it before picking up anything risky.
5. **Look inside** the washer, dryer, dishwasher and drawers before shutting or starting them.

About **$190 in parts** before shipping and tax, part of it estimated ([list](#parts)).

## The biggest hazards

| Hazard | What was found | Answer |
| --- | --- | --- |
| Cat in or on the base | The real frame is open from below and above, with the wheels inside. In simulation a cat's body dropped on it stayed there in 25 of 60 tries, and in 45 to 47 of 60 on the flat carrying tray | Cover with skirts and a steep roof: 1 to 4 of 60 |
| Arm comes down on the cat | Pushes with 172 N (39 lbf) and keeps pushing | Lift motors turned down to 80 N (18 lbf), a soft strip with switches under each arm: about 8 N (1.8 lbf), then it backs off |
| Base drives into the cat or a shin against a wall | 200 N (45 lbf) for as long as the wheels push. At 0.3 m/s the first hit on a shin is over 600 N (135 lbf) | Sprung skirt with switches, wheels limited to 60 N (13 lbf), 0.2 m/s |
| Power lost | Arms probably fall 1.5 m in about a second | Relay and resistors on each lift |
| Cat inside a machine | [Two cats trapped in washing machines](https://pmc.ncbi.nlm.nih.gov/articles/PMC2920156); the kitten died | Look inside, shut the door, look around for the cat, then start |
| String | Swallowed string can [cut through the gut](https://vcahospitals.com/know-your-pet/foreign-body-in-cats) | The wand goes away after every game, and a person is told if it can't |
| Tipping over | With the [battery and one 9 kg (20 lb) set of weights](base-layout.md) in the base it tips at a slope of 14 degrees with both arms stretched out and loaded. With 30 kg (66 lb) low in the base, 72 N (16 lbf) sideways at 1.5 m tipped it | Keep the weight in the base. Arms in and low while driving. Nobody leans on it, and no small children alone with it |

A cat standing on an outstretched hand is fine with 30 kg (66 lb) low in the base; the lighter layout wasn't tried (44 N / 9.9 lbf against the 135 N / 30 lbf that tips it). A hard landing could come close.

**A correction:** I first described the 341 N (77 lbf) in a cat play run as the robot crushing the cat. In repeats of two such layouts the robot was standing still, and the peaks were
the cat landing or wedging itself. That exact run wasn't traced.

## What the switches do

![Cover](img/safety_cover.png)

With what is inside, and the switches, strips and light:

![The whole robot, its cover drawn see-through](img/robot_full.png)

Peak force on a cat's body (2 to 5 N/mm, a guess) and on a shin (60 N/mm) held against something solid. From `sim/safety/pinch.py`:

| | Cat | Shin |
| --- | --- | --- |
| **Arm lowered at 0.25 m/s**, as the model has it now | 138 to 172 N (31 to 39 lbf), stays | 198 N (45 lbf), stays |
| Motor turned down to 80 N (18 lbf) | 98 to 102 N (22 to 23 lbf), stays | 119 N (27 lbf), stays |
| + notices the motor's force | 37 to 51 N (8.3 to 11 lbf) | 119 N (27 lbf) |
| **+ soft strip with switches, 12 mm of give** | **7 to 8 N (1.6 to 1.8 lbf)** | **8 N (1.8 lbf)** |
| The same at 0.5 m/s | 59 to 103 N (13 to 23 lbf) | 104 N (23 lbf) |
| **Base at 0.2 m/s**, as now | 228 to 253 N (51 to 57 lbf), stays | 456 N (103 lbf), stays |
| Wheels limited to 60 N (13 lbf) | 101 to 136 N (23 to 31 lbf), stays | 374 N (84 lbf) |
| **+ skirt with 15 mm of give, brakes and backs off** | **14 to 24 N (3.1 to 5.4 lbf)** | **175 N (39 lbf)** |
| The same at 0.1 m/s | 7 to 8 N (1.6 to 1.8 lbf) | 8 N (1.8 lbf) |
| The same at 0.3 m/s | 42 to 93 N (9.4 to 21 lbf) | 520 N (117 lbf) |
| 0.3 m/s with 30 mm of give | 24 to 29 N (5.4 to 6.5 lbf) | 193 N (43 lbf) |

- **My limits for the cat** (shared with the cat play checks): 20 N (4.5 lbf) from a moving part, 40 N (9 lbf) squeezed between two things, over 0.1 s. A cat weighs about 45 N (10 lbf). For scale, elevator doors may
  close with up to [135 N](https://elevatorworld.com/article/elevator-door-force) (30 lbf).
- **Cutting the power isn't a good way to stop the wheels.** The base rolls on: 43 to 74 N (9.7 to 17 lbf) on the cat at 0.2 m/s, against 14 to 24 N (3.1 to 5.4 lbf) when it brakes. So the switches
  tell the motor board to brake and back off, and the relay cuts the power half a second later if they are still pressed.
- **Independent of the computer:** the switches are wired normally closed, so a broken wire counts as a touch, and go to an ESP32 that talks to the
  motor boards itself. It also stops everything if the computer goes quiet for 0.2 s.
- **AhaRobot's lift firmware has to change.** It slows down at 100 mm/s², which takes 31 cm from 0.25 m/s. On a touch it has to stop at once.

## Battery margin and ending a chore

**What Tom asked:** reach a safe state before the battery runs out, refuse or abort tasks, plan how to abort, and have two alert levels.

**Is it only about heavy or dangerous things?** Mostly, yes. Empty arms can always be lowered slowly and stop on a touch. Four other things can't just be left:
a running tap, a string toy, an open machine or can, and standing in the cat's or a person's only way out. And a blown fuse or loose plug leaves no time for anything, hence the relays on the lifts.

**Battery kept back: 63 Wh.** That is 15 minutes holding still with the alarm on, 4 minutes of moving, and half as much again. It's 5% of the suggested 1,280 Wh battery and 13% of AhaRobot's own if it really holds 480 Wh.
LiFePO4 voltage hardly changes until the end, so the charge has to be counted with a current sensor.

| Charge | The robot |
| --- | --- |
| Less than the chore needs plus 63 Wh | doesn't start it. If it's already running, it finishes the item in its hand and goes to the dock |
| 63 Wh | puts down what it holds and goes to the dock |
| About 10 Wh, and still blocked | lowers the arm where it is at a creep, stopping on a touch, with the alarm on |

**Before picking up something risky** it needs the battery above, a weight of 1.5 kg (3.3 lb) or less, and a place to put the thing down that it has checked is free. Then, if it has to stop:

1. Put it down at the quickest place where nobody is near the hand or on the way: 1 m for knives and hot things, 80 cm for chemicals, 60 cm for glass and anything over 1 kg (2.2 lb), 35 cm otherwise. People's and the cat's movement is counted 1 s ahead.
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
build elaborate escape plans: people who are asked to step back will, and the cat leaves sooner or later. In that last row 4% ended with the knife being lowered in place,
so **carry knives only when no person is within 1 m to start with**.

**Not covered:** a cat that jumps onto a moving arm or runs into it from behind something, somebody grabbing the robot, a servo or gripper that fails or lets go, a fire, and two faults at once. Against the first, only low speed, soft edges and the
switches help.

The deciding part is written and tested (`homebot/safe_state.py`), but no chore uses it yet.

## Two alert levels

| | When | Light | Sound |
| --- | --- | --- | --- |
| **Notice** | holding something risky, or arms moving with the cat within 1 m | steady amber | one soft, low chime when it starts, nothing after that |
| **Alarm** | putting something risky down early, blocked while holding it, or stopped by a switch | flashing red | a beep every 2 s that gets louder over 10 s, and a phone message after 1 min |

The notice stays quiet on purpose: one that sounds all day gets ignored, and could teach the cat to fear the robot. Play both to the cat at low volume before the robot ever moves. If the cat panics, use light and phone only.

## Chore by chore

On top of the rules above.

| Chore | Particular risk | Extra rule |
| --- | --- | --- |
| Any | Cat under the arms, or asleep by the wheels | Look under and behind before the first move. A camera low at the back of the base is needed for that |
| Load or unload the dishwasher | Knives and glass in the hand, open door to trip on, detergent pod | Knives point down and go first, with nobody within 1 m. Pod goes straight from its closed box into the machine. Look inside before shutting. Shut the door when leaving |
| Start the washer, dose detergent | Cat in the drum; detergent is [dangerous to cats](https://www.aspca.org/news/animal-poison-control-alert-keep-laundry-detergent-pods-away-pets) | Move the clothes aside and look in, shut the door, and see the cat elsewhere or ask a person before pressing start. A spill is a person's job: stop, alarm, stay there |
| Fold, put clothes away | Cat in the bag, pile or drawer | Look and press gently before gripping the pile. Shut drawers at a creep with the force watched |
| Clear the floor | Hands at cat height, tail or paw in the gripper | Arms stop with the cat within 35 cm. Gripper at low force until it knows what it holds |
| Mop | Cat walks on wet cleaner and licks its paws; trailing handle | Cat shut out until dry, door shut by a person |
| Litter box | Cat inside the box | Don't start unless the cat is in view elsewhere. Leave the box whenever it comes near |
| Water and dry food | Running tap, crowding at the bowl | Turn off the tap first in any abort. Put the bowl down before the cat is called |
| Wet food | Sharp can and lid, excited cat | Can and lid go into a closed bin before the bowl goes down |
| Play | String, tugging | Wand put away or a person told. Let go of a long pull |
| Clear the 3D printer's bed | Hot bed and nozzle | Start below 40 °C only |

## Parts

"Shop" prices were read on or from saved copies of the linked pages, "Amazon" ones on 2027-01-01 ([all that were checked](amazon-prices.md#safety-plan-parts)). "Est." are guesses. Shipping and tax are extra.

| Part | Price | |
| --- | --- | --- |
| Cover: two 2 x 4 ft sheets of 1/8 in [tempered hardboard](https://www.homedepot.com/p/206120948), printed corners and spring mounts, rubber flap | $55 | Est. |
| 18 [lever switches](https://www.amazon.com/dp/B07NZZXNP9), 2 packs of 10: 12 behind the skirts, 3 under each arm. Fallback: [Pololu](https://www.pololu.com/product/1405), $39 | $14 | Amazon |
| Foam strips under the arms | $10 | Est. |
| Relays, resistors and varistors for both lifts ([details](../sim/safety/README.md)): [2 relays with sockets](https://www.amazon.com/dp/B07QXXNGHR) $12.99, [10 resistors](https://www.amazon.com/dp/B0FG25PNPX) $6.69, varistors about $9 (type not chosen) | $29 | Amazon, varistors est. |
| [Tower light with buzzer](https://www.adafruit.com/products/2993), 12 V | $27.50 | Shop |
| [INA228 current sensor](https://www.sparkfun.com/sparkfun-current-sensor-ina228-qwiic.html) and an external shunt for 50 A (the board alone takes 10 A) | $25 | Partly est. |
| Second 24 V, 40 A relay, like the emergency stop's, for the base: [pack of 2](https://www.amazon.com/dp/B089NFSP21), so one spare. Fallback: [eBay](https://www.ebay.com/itm/234848654312), $12 | $9 | Amazon |
| [Wide camera](https://www.amazon.com/dp/B0CNCSFQC1) for the back of the base, 103 degrees across. One of Tom's may do | $19 | Amazon |
| ESP32 for the switches | $0 | Tom's third one |
| **Total** | **about $190** | |

- Factory-made safety edges start at [$94 each](https://cdn.automationdirect.com/static/specs/asosentiredges15x10assm.pdf) and need 42 N (9.4 lbf) to switch, more than I want on the cat.
- None of this is certified safety equipment.
- **The cover and the carrying tray don't go together.** The tray is a flat seat for a cat. Fit the tray only for chores that need it.

**Does the cover get in the way?** Not for loading the simple dishwasher: `tall_onepost` got 27 of 30 items in, missing one bowl in each of three layouts, and it misses the same bowls without the cover.
[Cat play](new_tasks/cat_play.md) passes 16 of 18 layouts with the first version of the cover and 16 of 18 without.
In the two that fail with it, the cat wedges itself beside the base, once against a wall. So the robot should stand at least a cat's width (30 cm) from walls and furniture while it plays or waits; it doesn't do that yet.
The other chores haven't been run with it. The base becomes 67 cm wide at the back, because casters turned sideways reach 31 cm out, and needs an estimated 1.5 m to turn round with the
[pivoting rear axle](../robot/cad/rear_axle/README.md) the base layout is designed for (1.4 m without the cover). The simulations above used the stock casters and the shorter cover that goes with them. The route planner doesn't know either number yet. The strip under the lifts stays open to a cat, about 18 cm on each side, because the right arm needs the room.

**Shapes and positions** of the cover, switches, strips, cameras, light and boxes are in `robot/cad/safety.py` (`python -m robot.cad.safety` lists them). They are provisional, and nothing has been printed.
The back of the roof gets air slots for the electronics, up to 8 mm wide so that no paw fits.
The right lift has to stop 6 cm above its lowest point, to leave room for the strip under it.

## Before it runs near the cat

1. Press every switch by hand with the robot driving into a cardboard box: it backs off each time.
2. Lower each arm, and drive the base, onto a kitchen scale: under 20 N (4.5 lbf) while moving, under 40 N (9 lbf) at rest (2.0 and 4.1 kg / 4.4 and 9 lb on the scale).
3. Pull the battery plug with the arms up, first empty and then with 1.5 kg (3.3 lb): they sink slowly.
4. Stop the computer's program while the robot is moving: everything stops.
5. Drag a stuffed toy the size of a cat into every chore at the worst moments.
6. Two weeks with a person watching, and the cat free to leave every room the robot is in.

## Try it

```bash
HOMEBOT_COVER=1 python -m homebot.run play_with_cat --robot tall_onepost --seeds 0   # any task, with the cover
python sim/safety/settle.py      # cat dropped on the base, 20 s
python sim/safety/pinch.py       # the arm and the base against something soft, 10 s
python sim/safety/lift_drop.py   # power loss, 40 s
python sim/safety/abort.py       # ending a chore with a cat and people about, 1 min
```
