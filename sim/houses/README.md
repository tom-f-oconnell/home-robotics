# Whole houses for mapping and finding things

Furnished houses of several rooms, with the things the chores need and junk on the floor, for
[robot/mapping](../../robot/mapping/README.md).

RoboCasa has kitchens only, no whole homes. These houses are from [MolmoSpaces](https://github.com/allenai/molmospaces) (Allen
Institute for AI): 1000 ProcTHOR houses ready for MuJoCo, of which we have used a few with four rooms. Doors inside stand open.

Added to each house (`catalogue.py`): dishwasher, knife block on the counter, litter box, pet bowls, laundry basket, folding table.
Dresser, bed, sink, toilet and fridge come with the houses. On the floor: 12 of 16 loose things, such as socks, jeans, towels, toy mice,
forks, a pet food can, cords, a slipper. They are realistic models from Objaverse, scaled to real size. Everything is fixed in place.

## Use

```
pip install zstandard pyarrow requests huggingface_hub
bash robot/mapping/slam/build.sh                       # RTAB-Map, 6 GB
python sim/houses/fetch.py                             # houses and objects, 5 GB, kept outside the repository
export MUJOCO_GL=egl HOMEBOT_HEAD=oakd
python sim/houses/map_house.py --house 5 --robot tall_onepost      # map it: about 25 minutes on a CPU, 3 GB of memory
python sim/houses/straighten.py outputs/houses/5_tall_onepost_0    # map_house.py already does this; for maps made before it did
python sim/houses/find_things.py outputs/houses/5_tall_onepost_0   # name what is in it: 12 s a picture on one CPU core
python sim/houses/look_again.py outputs/houses/5_tall_onepost_0    # switched on in the mapped house: drive up to what it isn't sure of
python sim/houses/score_home.py --house 5                          # all of that in one go, with the final checks
python sim/houses/relocate.py outputs/houses/5_tall_onepost_0      # switched on anywhere: does it know where it is?
python sim/houses/go_to.py outputs/houses/5_tall_onepost_0         # and drive to each thing by name
python sim/houses/start_chore.py tall_onepost 3                     # the whole litter chore, started from where the camera finds the box
python sim/houses/start_loading.py tall_onepost 15                 # the whole dishwasher loaded, started from where the camera finds it
python sim/houses/line_up.py --house 5 [--loose]                   # before the litter box: exactly where is it, which way does it face?
```

## Results, 2027-01-01

Nine houses, fourteen runs, both robots, 12 loose things on the floor of each. Nothing was tuned on houses 53, 60, 63 and 65; 63 and 65 are the
freshest test, first used after the last change to how things are named. From here on only tall_onepost, the cheaper robot, is tested. House 57 was new when it was
first mapped; its bent map then led to the straightening step, so its rows are no longer a fresh test. The items found in it were 8 and 8 before that step.

| House, robot | Floor it can reach, mapped | Own place while mapping, median / worst | Junk it saw that is on the map | Bumps / ran over | Items it found | Drove to the right item |
|---|---|---|---|---|---|---|
| 5, tall_onepost | 99.4% of 36.6 m² | 1.6 / 7.0 cm | 11 of 12 | 1 / paper | 10 of 10 | 8 of 10 * |
| 43, pitch_onepost | 99.8% of 27.1 m² | 0.8 / 2.1 cm | 9 of 9 | 0 / 0 | 6 of 10 | 1 of 10 * |
| 45, tall_onepost | 99.4% of 20.6 m² | 3.2 / 7.6 cm | 7 of 11 | 4 / slipper | 5 of 9 | 4 of 9 * |
| 45, pitch_onepost | 99.6% of 20.6 m² | 0.8 / 1.4 cm | 10 of 11 | 0 / 0 | 6 of 9 | 4 of 9 * |
| 46, tall_onepost | 100% of 47.6 m² | 1.0 / 3.9 cm | 11 of 12 | 2 / 0 | 9 of 10 | 6 of 10 * |
| 46, pitch_onepost | 99.7% of 47.6 m² | 0.9 / 3.5 cm | 11 of 12 | 1 / 0 | 10 of 10 | 7 of 10 * |
| 53, tall_onepost | 100% of 21.2 m² | 0.5 / 1.7 cm | 10 of 11 | 0 / 0 | 6 of 10 | 3 of 10 |
| 53, pitch_onepost | 100% of 21.2 m² | 0.6 / 1.9 cm | 11 of 11 | 0 / 0 | 10 of 10 | 6 of 10 |
| 57, tall_onepost | 99.7% of 108.3 m² | 1.9 / 5.3 cm | 9 of 12 | 0 / toy mouse | 7 of 10 | 7 of 10 |
| 57, pitch_onepost | 99.8% of 108.3 m² | 1.9 / 11.9 cm | 10 of 12 | 1 / 0 | 9 of 10 | 8 of 10 |
| 60, tall_onepost | 99.9% of 94.3 m² | 1.0 / 5.0 cm | 12 of 12 | 1 / 0 | 7 of 10 | 7 of 10 |
| 60, pitch_onepost | 99.9% of 94.3 m² | 4.5 / 15.6 cm | 10 of 12 | 0 / 0 | 9 of 10 | 8 of 10 |
| 63, pitch_onepost | 100.0% of 41.1 m² | 1.1 / 3.0 cm | 11 of 11 | 0 / 0 | 9 of 10 | 7 of 10 |
| 65, tall_onepost, before it cleared its way | 62.5% of 100.4 m² | 1.1 / 3.4 cm | 8 of 9 | 9 (one baseball bat) / 0 | 5 of 10 | 4 of 10 |
| 65, tall_onepost | 99.3% of 100.4 m² | 1.9 / 4.3 cm | 11 of 12 | 5 (bat 3) / 0 | 7 of 10 | 6 of 10 |
| 67, tall_onepost, three things in doorways | 99.9% of 62.6 m² | 1.7 / 4.8 cm | 13 of 15 | 0 / ball of cords | 8 of 10 | not run |
| 77, tall_onepost, three things in doorways | 99.7% of 62.6 m² † | 3.0 / 4.6 cm | 13 of 15 | 15 (one armchair) / ball of cords | 9 of 10 | not run |
| 77, tall_onepost, three things in doorways, newest code | 100% of 48.8 m² † | 3.1 / 21.7 cm | 11 of 13 | 3 / grey sock | 9 of 10 | not run |
| 86, tall_onepost, three things in doorways | 66.9% of 61.1 m² † | 3.6 / 13.1 cm | 12 of 13 | 0 / 0 | 5 of 10 | not run |
| 89, tall_onepost, three things in doorways, first run | 27.1% of 84.4 m² † | 0.8 / 3.3 cm ‡ | not counted | 0 / 0 | 3 of 10 | not run |
| 91, tall_onepost, three things in doorways, first run | 99.9% of 57.8 m² † | 0.5 / 3.1 cm ‡ | 14 of 15 | 0 / towel | 9 of 10 | not run |
| 100, tall_onepost, three things in doorways, first run | 78.7% of 84.2 m² † | 1.2 / 4.3 cm ‡ | not counted | 0 / 0 | 6 of 9 | not run |
| 102, tall_onepost, three things in doorways, first run | 31.4% of 60.5 m² † | 2.4 / 4.2 cm ‡ | not counted | 0 / 0 | 3 of 10 | not run |
| 102, the same with the fix for the teddy bear | 98.3% of 60.5 m² † | 1.0 / 5.6 cm ‡ | not counted | 0 / 0 | 9 of 10 | not run |
| 107, tall_onepost, three things in doorways, first run | 100% of 80.1 m² † | 1.7 / 7.2 cm ‡ | not counted | 1 / red sock | 9 of 10 | not run |
| 110, tall_onepost, three things in doorways, first run | 100% of 65.6 m² † | 1.0 / 6.5 cm ‡ | not counted | 0 / 0 | 10 of 10 | not run |
| 101, tall_onepost, three things in doorways, first run | 99.8% of 90.5 m² † | 1.4 / 5.4 cm ‡ | not counted | 0 / jeans | 9 of 10 | not run |
| 85, tall_onepost, three things in doorways | 97.2% of 66.2 m² † | 1.2 / 4.4 cm | 13 of 15 | 0 / 0 | 8 of 10 | not run |

Houses 89, 91, 100, 101, 102 and 107 were scored by the final checks, and none passed at the first run (102 did after a fix). House 110, run last with all fixes, passed every check at once: [home mapping](../../docs/new_tasks/home_mapping.md) has why, and what was changed.

‡ With the whole map laid on the house as well as it goes.

† Of what could be reached with nothing on the floor; the first try saw 67.9%, see below.

\* Driven before the change to how items are named, so with the older, less certain answers.

- **Own place** in house 57 is measured after laying the whole map on the house as well as it goes, as straightening also turns its first pictures.
- Mapping a house and looking at its furniture takes the robot 15 to 26 minutes and 32 to 67 m.
- **Found** means its first answer for that name is the real thing. The column has the answers as they were when the house was searched: 94 of 118 in the first
  twelve, then 14 of 20 in houses 63 and 65, 8 of 10 in 67, 9 of 10 in 77 and 8 of 10 in 85, each new at that time. With today's naming on the same stored pictures: 138 of 168
  in seventeen searches. It may also say "not found". The drives are older.
- **The litter box** was missed most, found in 7 of 16: the detector would rather call it a box, and its handle or a plunger behind it counted as more looks at the same
  thing. Now each name takes its best box from each picture, and the size counts (a closed box is about 0.5 m long): 12 of 17. These searches were used to find that out;
  in house 85, a fresh test, it was found too. Then the height was counted as well, as a low laundry basket was often the better "litter box": over 21 newer searches
  (207 items) the litter box went from 12 to 16, the laundry basket from 14 to 20, the folding table from 17 to 18, and all items from 165 to 176. Two of the
  baskets were the house's own hamper in 57 and 89, which the truth had left out, so that a right answer counted as wrong. Three of the five litter boxes still
  missed never came into view. These searches were used to find this out.
- **A second opinion** from CLIP on close crops, tried on 15 of them, told baskets from bins well (9 of 11 by itself) but took the litter box for a cardboard box and the
  dishwasher for a fridge. Mixed into the score it changed 122 right answers of 148 to between 112 and 123, so it isn't used.
- **The dishwasher** was found in 5 of 12 runs until its size was counted as evidence: it is a plain grey box that the detector calls a trash can or a
  fridge, but its top is at 0.86 m and it is 0.6 m wide. Now it is found in 10 of 12, scoring 0.15 to 0.46. With the real one's sightings taken out, the
  best wrong answer scores 0.09, under the 0.12 that it takes to be believed. These runs were used to find that out, so they are no fresh test. In the other
  two it had only been seen once, from 3 m. In houses 63 and 65, new to it, it was found both times (0.13 and 0.40).
- **Not sure? Go and look.** `go_to.py` now drives up to the best guess for a thing it hasn't found and names it again by three pictures from there.
  In house 60 (tall_onepost) that found the dishwasher, which it had missed, and took the trips from 7 to 8 of 10.
- **A second look** (`look_again.py`): switched on again in the mapped house, it drives up to what it isn't sure of and looks from about 1.5 m. House 85 went from 8 to 9 of 10
  (dishwasher and folding table found, but it gave up a right sink for a worse one; now an answer it couldn't get near is kept unless it finds a better one). Houses 67 and 77 stayed at 9 and
  house 86 at 5, as what it missed there was wrong from close by too or out of reach. These drives were 12 to 49 m, without a bump and running over nothing.
- **A thing on the floor can shut off half a home**, and the robot now sets it aside: it finds which loose thing bars the way, picks it up by camera
  with the floor-clearing chore's code, and lays it on bare floor nearby. All on tall_onepost:
  - House 65, a baseball bat just inside the bedroom door: bumped into it twice, then moved it 42 cm. It saw 99.0% of 100.4 m², up from
    62.5%. Mapped once more with the newest code: bumped three times, moved it 52 cm, 99.3%.
  - House 5, two things put in doorways: 20.1 of 40.8 m² could be reached as they lay. It took a toy mouse away (and lost it on the way, out of the
    doorway) and saw 99.9%. It ran over a ball of cords and a plush mouse.
  - House 73, new, three things in doorways: a ball of paper and a slipper set aside. In the first try the slipper stayed, as it found nowhere to
    stand. It then got into the bedroom, but the bathroom behind has no way in for this robot even with a bare floor.
  - House 67, never used before, three things in doorways: 25.9 of 72.6 m² could be reached as they lay. It set aside a ball of paper and, at the second
    try, a teddy bear, and saw all four rooms. But it laid the bear where it was in the way again. It now lays a thing only where it shuts nothing off,
    also behind the robot. Mapped twice more, it set aside the paper and a ball of cords each time and saw all four rooms (99.9%), once back at
    its start with 9 of 10 items found. The drives got long, 109 m in 33 minutes and 94 m in 43: first it kept changing its mind between two things in the way,
    which is fixed, then it tried to lift jeans, a cord and the bear, which slipped or had no grasp, though it had seen nearly everything.
  - House 77, never used before, three things in doorways: 12.9 of 62.6 m² could be reached. First try: a toy mouse set aside, but it stood slanting against
    the post of the kitchen door, with no room for its arms to pick up a ball of cords behind it, so it saw two of four rooms. Now it looks for a place in
    front of the gap, about a metre off. Second try: all four rooms, but it got by the cords by running over their edge, and it turned into the
    same armchair 15 times. It now remembers, also on the next trip, which turns ran into something.
  - House 85, never used before, three things in doorways: 15.4 of 66.2 m² could be reached. It set aside one sock, saw 97.2% and bumped into nothing. Mapped
    once more, with longer trips allowed: two socks and a ball of cords set aside, 97.9%, no bumps, one sock run over. In both, a towel in the
    doorway kept it out of the bathroom, which it saw from the door only (86% and 88%): it slipped from the hand, and then no grasp fitted it.
  - Since then it goes round cords, socks and the like with some room to spare. Before, once it saw no more floor to explore, it took every thin thing for a mark on the
    floor and drove over it. It also clears a thing only if at least 1 m² of floor or a wide unseen stretch lies behind it. House 77 with that: cords and a toy mouse set aside, all four
    rooms and all the floor seen in 25 minutes and 56 m. It ran over a dark grey sock on a dark grey floor that it had never seen from nearer than 1.9 m.
  - House 86, never used before, with the same code: shut in by an extension cord, which it set aside. Nothing bumped or run over. A wooden-handled fork just behind a narrow doorway
    (0.8 m) had no place to stand for picking it up, so the bathroom and half the bedroom stayed unseen, and with them five of the ten items.
  - Of nine kinds tried one by one, a teddy bear slipped from the hand; a can, sock, paper, two toy mice, fork, slipper and the bat went well. A crumpled
    garment has its real shape now, but is stiff: jeans went well, a towel (house 85) slips, as the arm stops 7 cm too high on it.
- In house 43 the robot can't get near six of the ten items, and in house 45 it hardly gets into the bathroom. A house without a
  knife block on the counter isn't scored on it.
- **Drove to** means it ended within 1 m, facing it. It starts at an unknown place and does all items one after another. Misses are items
  it didn't find or took for another, no way through a tight spot, or stopping 1.2 to 1.5 m away. On these trips it also touches furniture now and then and
  ran over paper, a towel, a slipper, jeans and a pet food can.
- **Which floor is soft** (`robot/mapping/rugs.py`, with the mopping chore's finder): the map is split into rooms at the doorways, right in house 77, and each is judged from the pictures
  taken while mapping. The houses have no rugs, and their floors look like no real floor (one is bright orange), so photographed marble, tiles and rugs of 1.0 x 1.5 m were painted into the
  stored pictures of house 77. All four rugs were found. Of the hard floor that was judged, 8% was called soft, 6 to 7% away from the rugs' edges, which a mop would then leave dry. Of the floor, 19 to 84% by room was seen from near enough to judge.
  Only one house and two kinds of floor were tried, with lighting copied from the simulator.
- **Switched on somewhere in a mapped house**, it found its place to within 12 cm in all 24 starts in the first four houses, and within 5 cm in all 8 in house
  53. In houses 57 and 60 it was 15 of 16, within 12 cm; the other time it said it didn't know. It looks round and, if need be, drives to another spot.
- **Large homes bend.** In house 57 small turning errors added up to a map bent by 18 cm (tall_onepost) and 35 cm (pitch_onepost) at worst.
  Straightened after the drive (`straighten.py`), 5 and 12 cm are left. The newest code also drives back to
  the start, looks round there, and straightens the map before it gives up on openings, since a bend blurs doorways. Mapped once more with it, pitch_onepost
  is off by 1.2 cm typically and 5.6 cm at worst, and saw 98.2% of the floor, when it ran out of pictures (500). One run before that, without the last step,
  skipped the living room; one with tall_onepost believed a wrong match for its last three pictures and was 1 m off, which is now checked for.
- **Before the litter box** (`go_to.py <folder> litter box`), it lines up the box's known shape with what it sees. 7 of 8 finished trips, in houses 5, 46 and 53 from
  different starts, ended with the box's place known within 2 cm and 4 degrees; one took too long on the way. In house 53 it got this right but wasn't sure of it, and
  once, unsure, it had front and back the wrong way round. So a chore must not start unless it says it is sure: all its sure answers so far were right.
  On the litter chore's own box, whose hood is see-through, it was sure in 12 of 14 looks and right in all 12.
- **The whole litter chore from such a start** (`start_chore.py`; in the chore's own room, as the houses have no litter to sift): the box was handed over within
  2 cm and 2.5 degrees in all 8 layouts tried, four per robot. One whole run each: tall_onepost (layout 3) did every step and passed 7 of 8 checks, with 2 of 4
  clumps in the trash. pitch_onepost (layout 2) did every step and passed 4 of 8, with 3 of 4 clumps in the trash; the bag wasn't pulled quite shut and its arm
  touched the base and the scoop. What is left there is the sifting and the arms, not the start.
- **Dishwasher loading from such a start** (`start_loading.py`; in the chore's own kitchen, where the machine stands open): believing at first a kitchen that
  is 4 to 23 cm off, the robot fits the open dishwasher's shape to two depth pictures (0.2 to 2.4 cm, up to 3 degrees off), then the chore's own check of the
  furniture's edges takes over: 1 to 4 mm in 12 of 12 starts, six kitchens per robot. With a map 45 cm wrong it doesn't start (2 of 2).
  Whole load, tall_onepost, layout 15: first 23 cm and 3 degrees off, then 1.3 mm, and all 18 of 18 dishes in place with both racks pushed in, in 58 simulated
  minutes. Same layout with pitch_onepost: stopped by us after 12 of 12 pieces. Layout 16: 19 of 20 with each
  robot, both racks in, from 9.6 cm off to 0.3 mm (tall_onepost) and 2.0 mm (pitch_onepost). The same side plate was left out both times, as no place to stand
  reaches its slot, so that isn't down to the map. Layout 18, tall_onepost: 20 of 21, from 11.1 cm off to 0.9 mm; a spoon found no way into the rack. Layout 17, tall_onepost: 15 of 16, from
  1.4 cm off to 0.7 mm; a spoon's place couldn't be reached. Layouts 16 to 18 together: 73 of 77, and every piece left out was a place the arm couldn't reach. It doesn't open the machine itself here, and what
  full_load.py takes from the simulator (how far the racks are out, finger contacts) it still does.
- With wheels three times worse than assumed, its place was 14 cm off typically and 65 cm at worst (house 43, earlier version).
- The maps of 5, 43 and 45 were made before the last changes to how it gets out of tight spots.

## What is not real here

- The base is moved along its path without the physics of driving. Its wheels are wrong by guessed amounts (`belief.Wheels`), and
  it feels what it bumps into.
- The pictures are rendered, with faults like an OAK-D's whose sizes are guesses. Real rooms have reflections, sunlight and bare walls.
- Nobody walks about, nothing moves, and all the doors inside are open.
- Loose things stand right in doorways only with `--in-doors N`, so most rows of the table had none there.
- The robot doesn't know its height map of the kitchen, so it can find a knife block but not yet work at it: the chores still use
  exact furniture models. For the litter box the two are being joined.

## Licences

Nothing downloaded is in this repository. Houses and AI2-THOR's objects are under Ai2's terms, each Objaverse object under its
maker's Creative Commons licence (see `fetch.py`).
