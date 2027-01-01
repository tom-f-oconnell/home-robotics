# Whole houses for mapping and finding things

Furnished houses of several rooms, with the things the chores need and junk on the floor, for
[robot/mapping](../../robot/mapping/README.md).

RoboCasa has kitchens only, no whole homes. These houses are from [MolmoSpaces](https://github.com/allenai/molmospaces) (Allen
Institute for AI): 1000 ProcTHOR houses ready for MuJoCo, of which we have used a few with four rooms. Doors inside stand open.

Added to each house (`catalogue.py`): dishwasher, knife block on the counter, litter box, cat bowls, laundry basket, folding table.
Dresser, bed, sink, toilet and fridge come with the houses. On the floor: 12 of 16 loose things, such as socks, jeans, towels, toy mice,
forks, a cat food can, cords, a slipper. They are realistic models from Objaverse, scaled to real size. Everything is fixed in place.

## Use

```
pip install zstandard pyarrow requests huggingface_hub
bash robot/mapping/slam/build.sh                       # RTAB-Map, 6 GB
python sim/houses/fetch.py                             # houses and objects, 5 GB, kept outside the repository
export MUJOCO_GL=egl HOMEBOT_HEAD=oakd
python sim/houses/map_house.py --house 5 --robot tall_onepost      # map it: about 10 minutes on a CPU, 3 GB of memory
python sim/houses/find_things.py outputs/houses/5_tall_onepost_0   # name what is in it: 12 s a picture on one CPU core
python sim/houses/relocate.py outputs/houses/5_tall_onepost_0      # switched on anywhere: does it know where it is?
python sim/houses/go_to.py outputs/houses/5_tall_onepost_0         # and drive to each thing by name
```

Results: being measured.

## What is not real here

- The base is moved along its path without the physics of driving. Its wheels are wrong by guessed amounts (`belief.Wheels`), and
  it feels what it bumps into.
- The pictures are rendered, with faults like an OAK-D's whose sizes are guesses. Real rooms have reflections, sunlight and bare walls.
- Nobody walks about, nothing moves, and all the doors inside are open.
- Loose things are not put right in doorways. A robot this wide can't get past them, and it doesn't clear its own way yet.
- The robot doesn't know its height map of the kitchen, so it can find a knife block but not yet work at it: the chores still use
  exact furniture models. Joining the two is the next step.

## Licences

Nothing downloaded is in this repository. Houses and AI2-THOR's objects are under Ai2's terms, each Objaverse object under its
maker's Creative Commons licence (see `fetch.py`).
