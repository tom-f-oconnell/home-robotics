# Keeping the lift from dropping when power is lost

For `tall_onepost`'s two lifts. Simulated and calculated, nothing measured. 2027-01-01.

**Suggestion: a relay per lift that shorts the motor's windings through resistors when power goes. About $25 to $35 for the robot.** The arm
then sinks slowly instead of falling. Speed while working is unchanged and the two relay coils take about 2 W together.

**Would it drop without?** Probably. The moving parts weigh 2.3 kg (5.1 lb, right) and 3.2 kg (7.1 lb, left, with its post) in our model, so 22 and 31 N (4.9 and 7 lbf) pull down.
A belt lift turns its motor once per 75 mm ([AhaRobot's lift firmware](https://raw.githubusercontent.com/hilookas/AstraLiftController/24f9b73723adef00dea114c141014fd968ea1413/src/main.cpp), which also
limits it to 300 mm/s), with no gearing that would hold it. Friction isn't known. With 5 to 15 N (1.1 to 3.4 lbf) the arm falls 1.5 m in about a second and arrives at
2.8 to 4.8 m/s. It would take more than about 25 N (5.6 lbf) to hold the right arm, 35 N (7.9 lbf) the left one and 50 N (11 lbf) the left one with 1.5 kg (3.3 lb) in the hand.
**Free test once a slide is here:** hang 3.2 kg (7.1 lb) and then 4.7 kg (10 lb) on the carriage with the motor unplugged.

| Way | Delivered, both lifts | Empty arms | With 1.5 kg (3.3 lb) in the hand | Speed and power |
| --- | --- | --- | --- | --- |
| Nothing | $0 | falls, 2.8 to 4.6 m/s | falls, 3.9 to 4.8 m/s | |
| **Relay and 4.7 ohm** | **$25 to $35** | **sinks at 2 to 10 cm/s** | **sinks at 7 to 17 cm/s** | no loss of speed, about 2 W |
| Relay, windings shorted directly | $20 to $30 | 1 to 2 cm/s, but runs away if it was being lowered at 0.3 m/s | the same | the same |
| Motor with a [spring brake built in](https://www.omc-stepperonline.com/nema-23-stepper-motor-4-2nm-594-77oz-in-with-24v-4-5w-electromagnetic-brake-23hs45-4204d-b280), 2.8 N·m | $103 plus shipping, less about $20 if the slides come without their bigger motors | stops within about 3 cm | stops within about 4 cm | 4.5 W each while moving. The motors could switch off while the lifts stand still, which would save most of their 40 W |
| Separate [brake](https://www.omc-stepperonline.com/dc-electromagnetic-brake-24v-2-0nm-283oz-in-for-nema-23-24-stepper-motor-swb-03) (in the buying guide until 2027-01-02) | $65 plus shipping, if the motors have a shaft at the back | the same | the same | 11.5 W each while moving, the same saving |
| Counterweight as heavy as the arm | about $30 (est.) | stays put | may still fall, 2 m/s | 5 to 6 kg (11 to 13 lb) more, most of it high up |
| More friction | about $5 (est.) | stays put | needs 50 N (11 lbf), which wears and varies | the motor has to overcome it both ways |
| Screw or worm gear | not priced | stays put | stays put | too slow, or a new slide |

**Why resistors.** A stepper with shorted windings holds back best at about 6 cm/s (63 N / 14 lbf here). Faster than that it gets weaker, so an arm that is already
coming down when the power goes can outrun it. With 4.7 ohm added to each winding the best speed is about 40 cm/s. Even with 15% less motor strength and no friction
at all it caught both arms with 1.5 kg (3.3 lb) in the hand, started from 0.3 m/s, at 30 cm/s at worst. The table has the motor at full strength.

**Limits**
- It slows, it doesn't hold. And it's good for the arm's published payload of 1.5 kg (3.3 lb). With 2.4 kg (5.3 lb) in the left hand a 15% weaker motor let it fall, so a 5 kg (11 lb) detergent jug needs a brake.
  On [our own base](../../robot/cad/mast/README.md) the carriages are heavier, and that already happens with 1.5 kg (3.3 lb) unless the lift has about 9 N (2.0 lbf) of friction. So its left lift gets [a brake as well](#our-own-base-a-brake-on-the-left-lift).
- An arm that has sunk onto something rests there with its own weight (22 to 47 N / 4.9 to 11 lbf), and can be lifted off by hand. One held by a brake can't easily.
- The motor data are those of [a common motor of the same size](https://www.omc-stepperonline.com/nema-23-bipolar-3nm-425oz-in-4-2a-57x57x114mm-4-wires-stepper-motor-cnc.html), not AhaRobot's.

- The brakes are assumed to bite after 50 ms. Their shop pages don't say.

## Our own base: a brake on the left lift

[Our own base](../../robot/cad/mast/README.md) has heavier carriages than the table above: 3.65 kg (8.0 lb) right and 4.55 kg (10.0 lb) left, with its post, since [our own arms](../../robot/cad/arm/README.md) are drawn. So neither has anything to spare, and a motor or relay can also go bad later, after any test.
**Chosen: a [motor with a spring brake built in](https://www.omc-stepperonline.com/nema-23-stepper-motor-4-2nm-594-77oz-in-with-24v-4-5w-electromagnetic-brake-23hs45-4204d-b280) for the left lift, and the relay and resistors stay as the second line.** $24 more than the plain motor, plus duty and freight from China. Calculated 2027-01-02 with `lift_own.py`: 1.5 kg (3.3 lb) in the hand, being lowered at 0.3 m/s, and only 3 N (0.7 lbf) of friction.

| Way, left arm | More money and weight | All good | Motor 30% weak | Relay stuck |
| --- | --- | --- | --- | --- |
| Relay and 4.7 ohm only | | sinks, 0.2 m/s | falls, 4 m/s (from 15% weak on) | falls, 5 m/s |
| Another resistor, 2.2 or 10 ohm | $0 | falls / sinks, 0.5 m/s | falls | falls |
| Smaller pulley, 12 teeth | about $0, but too small for a 10 mm shaft | sinks, 0.1 m/s | falls (from 15% on) | falls |
| Post 0.4 kg (0.9 lb) lighter | not designed | sinks, 0.2 m/s | falls (from 15% on) | falls |
| Counterweight, 2 kg (4.4 lb), in the tube | about $15 (est.) | sinks, 0.1 m/s | falls, 2.3 m/s (holds at 15%) | falls, 3.6 m/s |
| Spring that carries 26 N (5.8 lbf) | about $20 (est.) and a drum on the mast's top. Those [long enough](https://www.mcmaster.com/products/constant-force-springs) start at 39 N (8.7 lbf), and would throw an empty carriage upwards | sinks, 0.1 m/s | sinks, 0.3 m/s | falls, 3.7 m/s |
| Separate 2 N·m brake on the lift's shaft | $33 and a bracket, 0.4 kg (0.9 lb) | stops in 3 cm | stops in 3 cm | stops in 4 cm |
| **Motor with a 2.8 N·m brake** | **$24, about 0.5 kg (1.1 lb) low in the base** | **stops in 2 cm** | **stops in 3 cm** | **stops in 4 cm** |
| The same, its brake worn out | | sinks, 0.1 m/s | sinks, 0.3 m/s | falls, 5 m/s |

- **Margin:** the brake holds 234 N (53 lbf) at the belt by its page, 4 times the loaded arm's 59 N (13 lbf). It takes two faults at once for the arm to fall: a worn brake and a stuck relay. **Nothing here catches a torn belt.**
- **The motor is stronger too,** 4.2 N·m by its page. With shorted windings it then holds back 116 N (26 lbf) instead of 63 N (14 lbf). It is slower at the top, 0.4 m/s loaded instead of 0.5, still above the 0.3 m/s used. Its driver needs a lower current for the same push.
- **The right arm has the plain motor, and that is no longer enough.** Before our own arm was drawn it was 0.5 kg (1.1 lb) lighter and sank with a motor 15% weak. Now it falls then, with 1.5 kg (3.3 lb) in the hand and only 3 N (0.7 lbf) of friction; with 10 N (2.2 lbf) of friction, or with 1 kg (2.2 lb) in the hand, it sinks.
  **Advised: the same brake motor there too,** $24 more. Until then, no more than 1 kg (2.2 lb) in the right hand.
- **Lifting the left arm off something:** the brake holds it where it stopped, so it doesn't sink further onto a pet, but it can't be pushed up by hand either. So a push button next to the emergency stop opens the brake while it's held, straight from the battery's side of the stop. The arm then sinks slowly on its relay, or can be lifted. With an empty battery this doesn't work.
- **Test at every start, by the robot itself (software not written):** with an empty hand, let each lift go 3 cm above its home switch and time it, the left one with its brake held open. Less than 0.2 s on the right or 0.25 s on the left means a stuck relay or a weak motor: don't run. All good takes 0.26 to 0.5 s. Then let the left one go on its brake alone: it has to stay. So the relay and the brake each need an output of their own on the ESP32.

**Has anyone done this?** Yes, LulzBot sells a [3D printer board](https://download.lulzbot.com/Mini/2.0.5/production_parts/electronics/dolores/KiCad_Files/Z_Brake.pdf) that does it.
Its relays are too small for these motors. Others found it [slows rather than stops](https://forum.duet3d.com/topic/19206/duet-2-using-z-brake), and one
[broke a motor driver](https://forum.v1e.com/t/orobs-z-brakes-board-for-the-belted-z-bed/43374?page=2) until they added a resistor and coil. So: the relay must lose power together with the motor driver, not before; varistors across the windings; and
the driver may only be switched on once the relay has pulled in.

**Parts, per lift:** a 24 V DC DPDT relay with socket, rated 10 A at 28 V DC ([2 for $12.99](https://www.amazon.com/dp/B07QXXNGHR) on Amazon, enough for both lifts; or [$6.91 plus $4.58 shipping](https://www.walmart.com/ip/13082357623), choose 24 V; or [Omron's](https://www.zoro.com/omron-plug-in-general-purpose-relay-square-10-a-8-quick-connect-ly2-dc24/i/G3313362/), $10.69 without socket),
two 4.7 ohm, 10 W resistors ([10 for $6.69](https://www.amazon.com/dp/B0FG25PNPX)) and two varistors. Their type isn't chosen: a common [47 V one](https://www.amazon.com/dp/B0GWCXNKJS) only limits a spike to 93 V, above the DM542T driver's 50 V supply limit, so settle that first. One wire of each winding goes through the relay.

```bash
python sim/safety/lift_drop.py    # about 40 s
python sim/safety/lift_own.py     # our own base, 15 s
```
