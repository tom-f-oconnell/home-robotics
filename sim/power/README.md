# Battery, power parts and charging dock

Nothing here is measured on hardware or decided. Prices were seen on 2026-12-30, some from saved copies of the pages.

## What AhaRobot specifies

From its [parts list](https://aharobot.readthedocs.io/en/latest/get_parts.html) and [paper](https://arxiv.org/abs/2503.10070):

| Part | In the $990? |
| --- | --- |
| 24 V, 20 Ah battery with a 3 A charger, 384 RMB ($53), for all motors. The paper gives it as 294 Wh, but 24 V x 20 Ah is 480 Wh | yes |
| 24 V to 12 V, 30 A converter for the servos; emergency stop switch with two normally closed contacts; 14 AWG wire, XT30 plugs, terminal blocks | yes |
| Jackery 600 Plus power station, 2,099 RMB ($292), only for the PC (RTX 5060). The paper used a 1 kWh one | no, in a separate $1,124 list with the PC |

I found no wiring diagram, fuse, battery chemistry, battery current limit, battery gauge or dock. The paper claims 4 to 5 hours.

## Energy per chore

`energy.py` runs a chore and turns each joint's simulated torque and speed into power at the battery.

    MUJOCO_GL=egl python sim/power/energy.py --robot tall_onepost --chore unload --seed 3
    python sim/power/budget.py

Realistic dishwasher, wide fingers for loading:

| Run | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| Load, layout 3 | 45 min, 49 W average, 342 W peak | 37 min, 51 W, 390 W |
| Load, layout 4 | 37 min, 48 W, 254 W | 29 min, 51 W, 583 W |
| Start the machine, layout 7 | 7 min, 58 W, 207 W | 7 min, 57 W, 282 W |
| Unload from shut, with cutlery, layout 3 | 56 min, 53 W, 310 W | 52 min, 55 W, 712 W |

Motors only; the peak is over 0.1 s. Loading and starting takes up to 57 minutes (45 + 11.5, the longest start in
`sim/dishwasher_cycle`), and unloading up to 57, so both count as a 57-minute chore.

About 40 W of the average is the two lift steppers, whose drivers hold full current even at rest. The DM542's
[half-current switch](https://forum.linuxcnc.org/media/kunena/attachments/25011/dm542_2019-12-07.pdf) would save about 20 W, if half the torque still holds an arm (untested).

`budget.py` adds what the simulator doesn't know (all estimated): electronics 27 W (37 W with the new arms), and either
a small computer (28 W, Jetson or mini PC, heavy models on a desktop over Wi-Fi) or a PC with an RTX 5060 (235 W).
Battery sizes allow 30% for error, 20% left in the battery and 20% ageing.

| | Average | One chore | Battery for 1.5 / 2 chores | Run time, 294 / 480 / 1,280 Wh, new |
| --- | --- | --- | --- | --- |
| `tall_onepost`, small computer | 113 W | 107 Wh | 330 / 440 Wh | 2.1 / 3.4 / 9.1 h |
| `pitch_onepost`, small computer | 123 W | 117 Wh | 360 / 475 Wh | 1.9 / 3.1 / 8.3 h |
| `tall_onepost`, RTX 5060 PC | 320 W | 304 Wh | 930 / 1,235 Wh | 0.7 / 1.2 / 3.2 h |
| `pitch_onepost`, RTX 5060 PC | 330 W | 314 Wh | 955 / 1,275 Wh | 0.7 / 1.2 / 3.1 h |

The last two columns assume everything runs from the one battery. AhaRobot itself gives the PC its own.

**Peak power.** Worst simulated 0.1 s plus electronics and a small computer: about 780 W, or 30 A. Adding up limits
instead (12 V converter at its full 360 W, both base motors at their 20 A limit, lifts, computer) gives about 820 W, 32 A.
A battery that gives 50 A continuously covers that by half again. An RTX 5060 PC at full load would use most of that margin. The new
arm motors can draw [16 A each](https://aifitlab.com/products/damiao-dm-j4340-2ec-servo-motor) at peak torque, so their torque limits must be set in software.

## Suggested parts

| Part | Price | Why |
| --- | --- | --- |
| [Power Queen 24 V 50 Ah LiFePO4](https://ipowerqueen.com/products/power-queen-24v-50ah-smart-lifepo4-battery), 1,280 Wh, 50 A continuous, 9.6 kg (21 lb) | $268 | Replaces the stock battery and any power station. Its weight counts towards the 30 kg (66 lb) wanted low in the base |
| [Victron IP22 24 V, 8 A charger](https://nvnmarine.com/products/110881-victron-blue-smart-ip22-24vdc-8a-1), in the dock | $146 | 28.8 V and then a lower float voltage, for a robot that stays docked. A plain [10 A one](https://us.sokbattery.com/product-page/sk24v10a-sok-battery-charger-for-24v-lifepo4-battery) is $89, but its 29.2 V is this battery's upper limit |
| A smaller fuse per branch, switch, battery current and voltage sensor | $15 est. | None are in AhaRobot's list |
| Dock contacts (sprung, 10 A or more), relay, printed frame, printed AprilTag | $30 est. | |

About $460, or about $405 more than the totals in the main README, which include the stock battery. The 56 V ODrive copy and main fuse this battery
needs are already in those totals, under [base drive](../../README.md#base-drive-for-either-robot-about-66). Keep the 12 V converter if its input range goes to 29 V (not stated; many go to 32 or 36 V).

- **A 24 V ODrive can't be used with this battery.** Its firmware [trips at 1.07 x 24 = 25.7 V](https://github.com/odriverobotics/ODrive/blob/fw-v0.5.6/Firmware/MotorControl/odrive_main.h), and its
  capacitors are [said to be 25 V parts](https://discourse.odriverobotics.com/t/overvoltage-error-with-24v-lithium-ion-batteries/5969). This battery rests near 26.5 V and charges at 28.8 V. A 7-cell lithium-ion pack (29.4 V full) has the same problem.
- **Arms may fall when power is cut.** I found no brake on the belt lifts, and an unpowered stepper holds little (not tested). So the emergency stop
  should cut the base and arm motors but leave the lifts holding, and the robot should go home well before the battery
  shuts itself off. A brake or counterweight would be safer.
- **Charging:** at 8 A, about 200 W, one chore (about 110 Wh) comes back in 35 to 45 minutes, so it could recharge while the dishwasher runs.
  From nearly empty takes 6 to 8 hours. The stock 3 A charger (about 75 W) would barely keep up with a robot left switched on.
- **Dock:** two flat metal strips on the back of the base press on sprung contacts. The robot lines up with an AprilTag;
  Nav2 has a [docking server](https://docs.nav2.org/tutorials/docs/using_docking.html) for this. The strips on the robot sit behind a relay, and the dock's
  contacts are live only once the robot is there, so a person or cat can't touch live metal.
  Servos and arms go to a resting pose and switch off while docked.

## Battery life

`battery_life.py` estimates the years until the battery is down to 80%: about 4 to 7 with a small computer and 2 to 6 h of chores a day.
The table and its assumptions are in the [buying guide](../../BUYING_GUIDE.md#battery-life).

## Not known

The real motor losses (the hub motors' constants, rolling resistance and servo standby are assumed), the
stock battery's true capacity and current limit, and laundry's energy.
The computer will be a Raspberry Pi 4 (about 8 W) or a Jetson (at most 25 W), so the 28 W above is enough for either.
Measure the battery current on the first real chore before trusting any of this.
