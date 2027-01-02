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
4. **Used rags** go into an open tub on the robot's tray, which holds two. When it is full, they go into the laundry hamper.
5. **Put back** what was moved.

What is too heavy, hot or plugged in stays. The robot wipes around it and flags it on the household map with its place, size and the reason, so that somebody can say whether it may be moved.

## Results

RESULTS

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

## What is assumed

- **Dirt and germs are not simulated.** A spot counts as wiped once a rag was pressed on it with at least 2 N (0.4 lbf). Dried-on spills would need scrubbing, which the robot doesn't do.
- **The rag** is a stiff fold between the fingers with two loose ends. It can't crease, slip or stretch.
- **Water** is counted, not simulated as a fluid. How much a rag holds before it drips (4 times its weight), and how much it leaves behind (about 5 g per m²), are guesses. Weighing a few real rags dry, damp and after wiping would settle both.
- **The soap pump** gives 1 ml a press.
- **The counter** is flat and its height known to about 1 mm. By camera, the robot is told what each thing looks like and roughly where it was. A thing it has never heard of would be missed.
- **Not done:** the backsplash, the sink, the stove, and the strip along the wall.

## Time and input

| | |
| --- | --- |
| Asked | 2027-01-01 19:28 UTC |
| Questions put to the user | none |
| Input from the user | the request, and four short remarks: several rags instead of wringing, used ones on the robot's tray and then into the hamper, no need to wipe the tray, talk to the thread that works on hand washing |
| One side passing every check | 23:25 UTC (about 4 h), exact positions |
TIMES

Computing time and tokens are in `dev_time/counters`. That log starts at 23:42 UTC, so the first four hours are missing.
