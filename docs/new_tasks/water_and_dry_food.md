# Refilling a pet's water and dry food

<img src="../clips/cat_water_food.webp" width="640" alt="The robot refills a pet's water and dry food">

*`tall_onepost` refills both bowls. Left: the whole kitchen. Right: close up. **By camera:** it finds the pitcher, tap, dispenser and bowls itself. 21x speed.*

Simulation only, December 2026. Task: `homebot/tasks/refill_cat_water_and_food.json`. The robot takes a
1 litre decanter from the counter, fills it at the tap (one hand holds it, the other works the lever), pours it
into the water bowl on the floor and puts it back. Then it turns the knob of a dry food dispenser, carries the
cup under it to the food bowl, tips it in and puts it back. No language model was called: Claude wrote the
task and the skills by hand.

```bash
python sim/cat_feeding/film.py tall_onepost 0 out_dir     # or pitch_onepost; checks and a 10x video
python sim/cat_feeding/film.py tall_onepost 7             # another layout, checks only
```

## Time and input

| | |
| --- | --- |
| Asked | 2026-12-30 02:01 UTC |
| Questions put to the user | none |
| Input from the user | the one-line request |
| Water, and dry food, each worked in separate runs | about 03:20 UTC (1 h 20 min), `tall_onepost`, nominal kitchen |
| Everything in one run, every check passed | 03:50 UTC (1 h 50 min), both robots, a layout not used before |

A large part of the time went on simulator faults (see below), not on the task itself.

## Result

Six layouts per robot from start to finish, with everything moved about, the lever on the left or right, and up to 250 ml already in the bowl:

| | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| Layouts 0, 3, 4, 5, 6, 7 | 6 of 6 | 6 of 6 |

Every run passed all nine checks: bowl 68 to 95% full, 50 to 65 g of dry food in the bowl, under 10 ml and at most 2 pieces
spilled, tap shut, bowls not moved, decanter and cup back in place, and the robot touched neither itself nor the furniture.
Layouts 0 to 4 were used while fixing the skills; 5, 6 and 7 were new. Layouts 1 and 2 passed too, but water and dry food were run separately. Layouts 0 and 7 ran again
(7 for the first time) after merging the other tasks' changes to the shared robot code; 3 to 6 are from just before.

One refill takes about 4.5 to 5.5 minutes of robot time, and the water takes about 60% of it.

## By camera

On 2027-01-01 at 03:39 UTC the user asked for the bowls to be found by camera, "any other similar gaps in other tasks" too. Until then everything came from the
simulator. With `HOMEBOT_EYES=1` the robot goes by its head camera:

```bash
HOMEBOT_EYES=1 python sim/cat_feeding/film.py tall_onepost 5 out_dir
```

- The camera sits a few mm and tenths of a degree off where the robot thinks, and the robot's own place is up to 5 cm off. It corrects both by what it sees of its own arms and the furniture.
- Decanter, cup and bowls start about 3 cm (1 sigma) from where its map has them, the dispenser about 1.5 cm. It finds them by their known shapes, without a learned model, and looks again from close by before it grips or pours.
- The bowl's level is the water line on its far wall, read before and after pouring. The decanter's level is the line that climbs while the tap runs.
- While it pours it goes by the decanter's tilt, then reads the bowl and pours once more if that is too low.
- The lever's and knob's angles follow the hand that moves them.

| | Error, as found, before the last look corrects it |
| --- | --- |
| Decanter, cup, bowls and dispenser, 284 times found in the runs below | half within 1.5 to 3 mm, nine in ten within 5 mm, a few 2 to 4 cm off |
| Decanter from across the kitchen at a low angle | up to 26 mm |
| Water level, bowl and decanter | within 3 mm, or about 50 ml in the bowl |

| Whole task by camera, all nine checks | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| First round, layouts 0, 5, 6, 7 | 4 of 4 | 0 of 4 |
| Fixed, layouts 0, 5, 6, 7 | layout 6 run again: passed | 4 of 4 |
| Layouts 8, 9 and 10, never used before | 3 of 3 | 2 of 3 |
| Layout 8 again after the fix it led to | | passed |

Before these, a trial on layouts 0 and 3 passed 2 of 4: one cup wasn't seen under the spout and one was put back 5 cm off.

So each robot has passed all seven layouts, though not all with the very last version. Each layout was run once. A refill takes 6 to 8 minutes of robot time by camera,
against 4.5 to 5.5 when told where things are. With exact positions the final code was checked on layout 5, both robots.
No question was put to the user. Time from the request to the last of these runs: about 3 hours.

What went wrong on `pitch_onepost`, and the fixes:

- It looked for the dispenser while unsure of its own place and wrote it down 6 cm off. It now trusts where furniture was seen before and looks again on arrival.
- When it noticed it stood a little too near a cabinet, every route was refused. It may now leave.
- It carried the decanter with a joint at its end, and found no place to stand at the sink. It now picks an arm shape with room.
- It stopped pouring 60 ml early. It now reads the bowl and pours once more.
- A correction of a few mm at the end of a hand move made the arm fold over and push the full decanter into the counter. The shared arm code now leaves such a correction out.

Choices made instead of asking: the drawn water is nearly colourless, since coloured water would be easy to read; the size of the errors above;
the shapes of things are known, as they would be after measuring them once.

## Which containers

**Dry food: a dispenser with a knob, over a cup.** The robot turns the knob a full turn and carries the cup, so it
never lifts a heavy container or judges an amount. Suggested: Honey-Can-Do / Zevro "Original Indispensable",
single, [$23.27 at Home Depot](https://www.homedepot.com/p/Honey-Can-Do-The-Original-Indispensable-Single-Dry-Food-Dispenser-in-White-KCH-06118/206131167)
(price from a copy of the page of 2026-11-19). It holds 17.5 oz (about 500 g) and lets out about 1 oz (28 g) per twist. The listing includes pet
food. Things to check on a real one: how hard the knob is with your kibble, and whether large pieces jam it.

- A person still has to refill it, about every 9 days at 57 g a day.
- A Van Ness 4 lb pour container ($8.48 at Chewy) is cheaper but needs its lid opened and the amount judged while pouring.
- If the aim is only a fed pet, an automatic feeder does this better: PETLIBRO Granary, listed at $69.99, measures 20 ml portions
  on a timer. The robot, or a person, then only refills it every few weeks.

**Water: a narrow decanter without a handle.** The fingers go round the waist near its centre of mass, so turning the wrist
pours it and takes little force. A jug held by its handle hangs to one side. Modelled on the
[Cambro WW1000](https://www.webstaurantstore.com/cambro-ww1000-camview-camliter-34-oz-tritan-plastic-beverage-decanter-with-lid/214WW1000CW.html),
1 L, 24.8 cm tall, $6.19 each but sold by 12. Any light plastic bottle with a 7 cm mouth and a waist under 9 cm should do.

## How full the pitcher can be

| Water | Weight with decanter | Simulated trip, both robots |
| --- | --- | --- |
| 600 ml (what the task uses) | 0.79 kg (1.7 lb) | nothing spilled |
| 800 ml (`tall_onepost` only) | 0.99 kg (2.2 lb) | nothing spilled |
| 950 ml, 3 cm below the rim | 1.14 kg (2.51 lb) | nothing spilled |
| brim, 1057 ml | 1.25 kg (2.76 lb) | not tried |

So the 1.5 kg (3.3 lb) payload isn't the limit for a 1 litre decanter. Use 600 ml: it fills a 3 cup (700 ml in the model) bowl to four fifths
from nearly empty, which is two or three days of water for one cat, and leaves room for bumps and slips the simulation doesn't have.
On `tall_onepost` the elbow and shoulder motors briefly reach their limit at 600 ml as well as at 950, so the water isn't the cause; on `pitch_onepost`
no arm motor passes 66% at 950 ml. The lift motor's readings are at the limit in every run.
Spilling when tipped starts at about 72 degrees with 600 ml.

## What was learned

- The tap needs a lever. The robot tips it 25 to 30 degrees, waits about 10 to 15 s, and shuts it. A round knob or a sensor tap would need another skill.
- The hand that fills isn't always the one that pours: only the right hand reaches the floor (the left arm stands on a post). When the lever is on
  the right, the robot sets the decanter down and takes it with the other hand, which costs 50 s.
- AhaRobot's own wrist turns about a line 7 cm beside the fingers, so a pouring container swings sideways. The pour has to be planned with that. The new arms don't have this.
- Water and kibble land about 4 cm past the rim from 10 to 15 cm up, so the rim stops 4 cm short of the bowl's middle.
- Simulator faults that looked like robot faults: changing a body's weight without its `body_subtreemass` made a held decanter spin out
  of the hand; kibble sank through thin floors until its contacts were made stiffer; and MuJoCo's default stopping rule left 0.8 g pieces stuck in an upside-down cup.
- New robot calls open to other tasks: `roll_steadily`, `roll_axis`, `swing_to`, `way_in_clear`, and `reachable_from(smooth=True)`, which refuses poses at a joint's end.

## What is faked

- Water is not a simulated fluid. It is a flat surface that sloshes and runs over the rim by a formula. No splashing, no drips.
- Kibble is 0.8 g balls that appear at the spout as the knob turns. Real pieces are irregular and can jam or bounce differently.
- The lever's force (4 N / 0.9 lbf), the knob's shape and torque, the decanter's waist and the friction of kibble are assumed.
- Without `HOMEBOT_EYES=1`, positions, water levels and piece counts come from the simulator.
- With it, simulated water and plastic still don't bend light, so reading a level through a real decanter will be harder. The shapes of things and furniture are known exactly,
  the arms' joints and finger contact are exact, and the robot doesn't look for kibble left in the cup or beside the bowl: it always shakes three times.
- The bowls are only topped up. Old water isn't emptied and bowls aren't washed.
- Wet hands or a wet decanter, a sink full of dishes and a pet in the way aren't simulated. The guard for pets (`homebot/animals.py`) can be switched on but wasn't tested here.
- The base moves sideways in simulation; the real one can't.

## Choices made instead of asking

| Choice | Why |
| --- | --- |
| Top the bowl up to 80% | full enough for days, low enough not to slop over |
| Two twists, about 57 g of dry food | a usual day's amount for one cat, so other pets need their own; change `deg` in the task |
| Pitcher and dispenser live on the counter by the sink, bowls on a mat on the floor beside it | shortest route, nothing to open |
| Ordinary counter, sink and tap sizes | the kitchen isn't known yet |
| Decanter without a handle, dispenser over a cup | see above |
