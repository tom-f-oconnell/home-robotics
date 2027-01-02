# Wiping down the kitchen counters

<img src="../clips/wipe_counters.webp" width="480" alt="The robot wipes one side of a kitchen counter with two damp rags">

*`tall_onepost` with its carrying tray clears the right side of the counter, wipes it with a soapy rag (blue), then with one dampened with plain water (green), and puts the things
back. **Exact positions:** the simulator told it where things stood. 60x speed.*

Simulation only, January 2027. Task: `homebot/tasks/wipe_counters.json`. Files and commands: [sim/counter_wiping](../../sim/counter_wiping/README.md).

## What the robot does

One side of the sink at a time:

1. **Clear:** small things that do move about (mug, oil bottle, salt, pepper, spice tin) go to the other side.
2. **Soapy pass:** take a fresh rag, draw it through a trickle from the tap, give it one press of the soap pump, wipe.
3. **Plain pass:** the same with a second rag and no soap.
4. **Used rags** go into an open tub on the robot's tray, which holds two. When it is full, they go into the laundry hamper. The robot lifts the tub by a handle, carries it level over the hamper, tips it well past upside down, shakes it and puts it back. Reaching in for each rag failed too often: rags lay flat or leaned on a wall where the fingers couldn't get at them.
5. **Put back** what was moved.

What is too heavy, hot or plugged in stays. The robot wipes around it and flags it on the household map with its place, size and the reason, so that somebody can say whether it may be moved.

## Results

**Exact positions, whole chore** (both sides of the sink, two passes, four rags, everything back, rags in the hamper):

| Runs | Passed every check |
| --- | --- |
| **Layouts that nobody had looked at** | **3 of 3** |
| Layouts used while building it | 4 of 4. One of them only after a fix: a loose end of the rag had jammed between the countertop and the cabinet, as the simulated cloth is made of stiff plates. The edge is now one solid block to it |
| Two of those, with everything 3 mm (0.1 in) away from where the robot is told | 2 of 2 |
| One of those with a third less grip, of the finger pads and on the rag | 1 of 1 |

| | Measured in the runs that passed |
| --- | --- |
| Free counter wiped, soapy and plain | 75 to 78% each. The rest is mostly the last 8 cm (3 in) at the wall and the strip behind the sink, which the arm can't reach |
| Pressure | about 3 N (0.7 lbf) on the rag |
| Things put back | within 4 mm (0.2 in) with exact positions, 6 mm (0.2 in) when told 3 mm off. All upright |
| Water outside the sink | none |
| Time | 41 minutes of the robot's time |

## Which wipe, and in what order

| Pass | When | Why |
| --- | --- | --- |
| Damp microfiber rag with a little dish soap | every time | USDA says to [wash with hot, soapy water first](https://www.fsis.usda.gov/es/node/3297), and sanitize after that. In one study microfiber [cleaned better with detergent than with water alone](https://orca.cardiff.ac.uk/id/eprint/123553/) |
| Fresh rag with plain water | every time | takes the soap off |
| Sanitizing wipe, then plain water again | only after raw meat, poultry, fish or eggs; not built yet | the surface has to be clean first and then stay wet for the time on the label: [for one common wipe](https://www3.epa.gov/pesticides/chem_search/ppls/005813-00079-20240521.pdf) 10 seconds to sanitize and 4 minutes to disinfect. Its label asks for a rinse with drinking water where food goes |

- **Fresh rags instead of wringing.** Wringing takes two strong hands over the sink. Four rags do a kitchen: two per side of the sink. Count one or two more after raw meat. They need a hot wash after each use.
- **One rag per pass and side** also matters for germs: in tests, wipes [carried a little from dirty spots to clean ones](https://pmc.ncbi.nlm.nih.gov/articles/PMC7446058).
- **Damp without wringing:** the tap opens to a trickle and the rag passes through it at a speed that gives about 27 ml, its own weight. Nothing dripped outside the sink in any run.
- **Pressure** is about 3 N (0.7 lbf) on a fingertip's width, roughly 10 kPa. [Wiping tests](https://eprints.whiterose.ac.uk/125493/3/TRJ%20Paper%20-%20no%20track%20changes.pdf) use 0.7 to 14 kPa.

## Stage and final checks

Stage 4 (`camera`) of [the five](developing_a_new_task.md). These checks were written down on 2 January 2027. One was loosened since: the right hand's fingers may touch the rag tub, as it is now lifted by its handle.

A run passes only if all of these hold, computed from the simulator's state:

- At least 75% of the counter that nothing fixed stands on was pressed by the soapy rag with 2 N (0.4 lbf) or more, and again by the plain one.
- Everything that was moved stands upright within 2 cm (0.8 in) of where it was.
- No water outside the sink, and the tap is shut.
- Every used rag is in the hamper.
- No two parts of the robot touched. The rag tub counts as part of the robot, with one exception: the right hand's fingers may touch it, because they lift it by its handle.

## Shortcuts and guesses

| What the simulator does for the robot | Why it is still there |
| --- | --- |
| Positions are exact in the runs marked so; in camera runs the robot is told what each thing looks like and roughly where it was | a thing it has never heard of would be missed |
| The counter is flat and its height known to about 1 mm | a real one has to be felt with the arm's touch sensor first |
| Dirt and germs are not simulated: pressed once counts as wiped | dried-on spills need scrubbing, which the robot doesn't do |
| The rag is a stiff fold between the fingers with two loose ends. It can't crease or stretch | a full cloth simulation is far slower |
| Water is counted, not simulated as a fluid. How much a rag holds before it drips (4 times its weight) and leaves behind (about 5 g per m²) are guesses | see the real test below |
| The soap pump gives 1 ml a press | |
| The tub is fixed in place while it stands on the tray, and let go when the hand has the handle. It always stands at exactly the same place | the real one needs magnets or a recess that center it and keep a cat from knocking it off |
| A damp rag slides out of the tub when tipped and shaken. Sticking to the plastic is not simulated | needs a real try; a few ribs on the walls would help |
| The box of rags doesn't slide, and stands on a narrow stand beside the counter | it is taken to be weighted. On the counter it would keep about 6% of it from being wiped |

**Not done:** the backsplash, the sink, the stove, and the strip along the wall.

**One cheap real test:** weigh a few rags dry, after a pass through a trickle, and after wiping a square meter. A kitchen scale is enough, and it settles whether rags are damp enough without wringing.

## Time and input

| | |
| --- | --- |
| Asked | 2027-01-01 19:28 UTC |
| Questions put to the user | none |
| Input from the user | the request, and four short remarks: several rags instead of wringing, used ones on the robot's tray and then into the hamper, no need to wipe the tray, talk to the thread that works on hand washing |
| One side passing every check | 23:25 UTC (about 4 h), exact positions |
TIMES

Computing time and tokens are in `dev_time/counters`. That log starts at 23:42 UTC, so the first four hours are missing.
