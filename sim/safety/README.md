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
  On [our own base](../../robot/cad/mast/README.md) the carriages are heavier, and that already happens with 1.5 kg (3.3 lb) unless the lift has about 9 N (2.0 lbf) of friction.
- An arm that has sunk onto something rests there with its own weight (22 to 47 N / 4.9 to 11 lbf), and can be lifted off by hand. One held by a brake can't easily.
- The motor data are those of [a common motor of the same size](https://www.omc-stepperonline.com/nema-23-bipolar-3nm-425oz-in-4-2a-57x57x114mm-4-wires-stepper-motor-cnc.html), not AhaRobot's.

- The brakes are assumed to bite after 50 ms. Their shop pages don't say.

**Has anyone done this?** Yes, LulzBot sells a [3D printer board](https://download.lulzbot.com/Mini/2.0.5/production_parts/electronics/dolores/KiCad_Files/Z_Brake.pdf) that does it.
Its relays are too small for these motors. Others found it [slows rather than stops](https://forum.duet3d.com/topic/19206/duet-2-using-z-brake), and one
[broke a motor driver](https://forum.v1e.com/t/orobs-z-brakes-board-for-the-belted-z-bed/43374?page=2) until they added a resistor and coil. So: the relay must lose power together with the motor driver, not before; varistors across the windings; and
the driver may only be switched on once the relay has pulled in.

**Parts, per lift:** a 24 V DC DPDT relay with socket, rated 10 A at 28 V DC ([2 for $12.99](https://www.amazon.com/dp/B07QXXNGHR) on Amazon, enough for both lifts; or [$6.91 plus $4.58 shipping](https://www.walmart.com/ip/13082357623), choose 24 V; or [Omron's](https://www.zoro.com/omron-plug-in-general-purpose-relay-square-10-a-8-quick-connect-ly2-dc24/i/G3313362/), $10.69 without socket),
two 4.7 ohm, 10 W resistors ([10 for $6.69](https://www.amazon.com/dp/B0FG25PNPX)) and two varistors. Their type isn't chosen: a common [47 V one](https://www.amazon.com/dp/B0GWCXNKJS) only limits a spike to 93 V, above the DM542T driver's 50 V supply limit, so settle that first. One wire of each winding goes through the relay.

```bash
python sim/safety/lift_drop.py    # about 40 s
```
