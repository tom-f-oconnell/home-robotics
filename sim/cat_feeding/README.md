# Pet feeding corner

Counter with a sink and tap, a dry food dispenser with its cup, a decanter, and two bowls on a mat. Results, containers and
what is faked: [docs/new_tasks/water_and_dry_food.md](../../docs/new_tasks/water_and_dry_food.md).

`scene.py` only places things and adds the final checks. The things are in `sim/household/` and can be put in any scene:
`sink.py`, `pitcher.py`, `water.py` (water in a carried container), `dry_food.py`, `cat_bowls.py`. Seed 0 is the nominal
kitchen; other seeds move everything, change the water left in the bowl and put the tap's lever on the left or right.

With `HOMEBOT_EYES=1` the robot finds everything, water levels included, with its head camera (`homebot/eyes.py`, `homebot/amounts.py`,
`robot/vision/levels.py`); without it, it is told. A whole run then takes about 15 minutes of computing instead of 5.

```bash
python sim/cat_feeding/film.py pitch_onepost 0 out_dir                                  # checks and a video, about 9 minutes
python -m homebot.run refill_cat_water_and_food --candidates --robot pitch_onepost     # with the recorder; very slow without a graphics card
```

The pouring skills are candidates (`homebot/skills/candidates/pouring.py`): a person decides whether they move to the tested ones.
