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
python sim/houses/map_house.py --house 5 --robot tall_onepost      # map it: about 25 minutes on a CPU, 3 GB of memory
python sim/houses/straighten.py outputs/houses/5_tall_onepost_0    # map_house.py already does this; for maps made before it did
python sim/houses/find_things.py outputs/houses/5_tall_onepost_0   # name what is in it: 12 s a picture on one CPU core
python sim/houses/relocate.py outputs/houses/5_tall_onepost_0      # switched on anywhere: does it know where it is?
python sim/houses/go_to.py outputs/houses/5_tall_onepost_0         # and drive to each thing by name
python sim/houses/line_up.py --house 5 [--loose]                   # before the litter box: exactly where is it, which way does it face?
```

## Results, 2027-01-01

Four houses, six runs, 12 loose things on the floor of each. Houses 5 and 43 were used all along to develop this, 45 and 46 only for the
later fixes. Nothing was tried on a house that no fix had seen.

| House, robot | Floor it can reach, mapped | Own place while mapping, median / worst | Junk it saw that is on the map | Bumps / ran over | Items it found | Drove to the right item |
|---|---|---|---|---|---|---|
| 5, tall_onepost | 99.4% of 36.6 m² | 1.6 / 7.0 cm | 11 of 12 | 1 / paper | 10 of 10 | 8 of 10 |
| 43, pitch_onepost | 99.8% of 27.1 m² | 0.8 / 2.1 cm | 9 of 9 | 0 / 0 | 5 of 10 | 1 of 10 |
| 45, tall_onepost | 99.4% of 20.6 m² | 3.2 / 7.6 cm | 7 of 11 | 4 / slipper | 5 of 9 | 4 of 9 |
| 45, pitch_onepost | 99.6% of 20.6 m² | 0.8 / 1.4 cm | 10 of 11 | 0 / 0 | 4 of 9 | 4 of 9 |
| 46, tall_onepost | 100% of 47.6 m² | 1.0 / 3.9 cm | 11 of 12 | 2 / 0 | 8 of 10 | 6 of 10 |
| 46, pitch_onepost | 99.7% of 47.6 m² | 0.9 / 3.5 cm | 11 of 12 | 1 / 0 | 8 of 10 | 7 of 10 |

- Mapping a house and looking at its furniture takes the robot 16 to 26 minutes and 38 to 67 m.
- **Found** means its first answer for that name is the real thing. In house 43 the robot can't get near six of the ten items, and
  in house 45 it hardly gets into the bathroom. A house without a knife block on the counter isn't scored on it.
- **Drove to** means it ended within 1 m, facing it. It starts at an unknown place and does all items one after another. Misses are items
  it had taken for another (litter box, dishwasher), no way through a tight spot, or stopping 1.2 to 1.5 m away.
  On these trips it also touches furniture now and then and ran over paper, a towel, a slipper and a cat food can.
- **Switched on somewhere in a mapped house**, it found its place in all 24 starts, 12 cm off at worst. It looks round and, if need be, drives to
  another spot. Two earlier versions were sure of a place 1 m off, because of a marble counter and a wallpaper that repeat; both starts are right now.
- With wheels three times worse than assumed, its place was 14 cm off typically and 65 cm at worst (house 43, earlier version).
- The maps of all but 46 with tall_onepost were made before the last changes to how it gets out of tight spots.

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
