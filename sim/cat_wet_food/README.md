# Serving wet cat food

One corner of a kitchen: cans, a dish, a can holder, an opener and a spoon in a stand, a feeding mat
on the floor, and a pedal trash can. The task is `homebot/tasks/serve_wet_food.json` (16 steps), its
skills are in `homebot/skills/candidates/cans.py` and `pouring.py`. Results, answers to the user's
questions and what is faked: [docs/new_tasks/wet_food.md](../../docs/new_tasks/wet_food.md).

```bash
export HOMEBOT_ROBOT=tall_onepost     # or pitch_onepost
python -m homebot.run serve_wet_food --candidates --robot $HOMEBOT_ROBOT --seeds 0   # with report and four cameras, about an hour
python sim/cat_wet_food/try_runs.py --seeds 0 1                                       # no film, about 7 min a run
python sim/cat_wet_food/try_runs.py --seeds 0 --track /tmp/track                      # saves the motion, for a film:
python sim/cat_wet_food/film.py /tmp/track/tall_onepost_0.npz film.mp4                # 8x speed, a few minutes
HOMEBOT_EYES=1 python sim/cat_wet_food/try_runs.py --seeds 1                           # the robot finds everything with its cameras
CAN_SIZE=5.5oz python sim/cat_wet_food/try_runs.py --seeds 0                          # the larger can
```

Seed 0 is the nominal kitchen. Other seeds move the things about, turn the cans and change where the robot starts.

## By camera

With `HOMEBOT_EYES=1` the robot starts with a map that is centimetres out (`_eyes` in `scene.py`), cans turned any way, and cameras that sit
a little differently than it believes (`homebot/eyes.py`). What the skills do then:

| Part | File |
| --- | --- |
| When a skill looks: before it sets off, on arrival (and plans again if things are not where it thought), with the arms folded if one is in the way | `homebot/looking.py` |
| How a wrist camera sits on its hand, from a look at the robot's own fingers | `homebot/wrist_eyes.py` |
| Things found by a few lines of their outline: dish, mat, can rim, a tool's flange in the hand | `homebot/outlines.py` |
| The can: place, which way the tab points, which food | `sim/household/see_can.py` |

`HOMEBOT_LOOKS=folder` saves every picture, with the thing looked for and whether it was found in the file's name. `LOOKS_OUT=folder` with `try_runs.py` saves how far off
each look was.

Parts for other scenes, all in `sim/household/`:

| File | What it gives |
| --- | --- |
| `food_can.py` | Can whose tab pops and whose lid tears off in six strips above a set pull, with eight pieces of food that a spoon loosens |
| `can_tools.py` | Can holder, opener hook, spoon, and the stand they hang in |
| `pedal_can.py` | Trash can with a foot pedal and a lid that falls shut, and `add_nose`, the wedge on the robot's front |
| `cat_dish.py` | 17 cm dish with a low wall that two fingers can pinch |
