# Counter wiping

The simulated counter for [wiping down the kitchen counters](../../docs/new_tasks/wipe_counters.md): results, choices and what is assumed are on that page.

| File | What it is |
|---|---|
| `scene.py` | Counter with a sink in the middle, seven things standing about, a box of fresh rags, a soap pump, a hamper. Scores what was really wiped |
| `film.py` | Films one side, with the wiped surface tinted |
| `lanes.py` | Works out which strokes the arm can make, for `homebot/data/wipe_lanes.json`. **It currently finds no strokes**; the table in use is from an earlier version and is checked again before every stroke |
| `../household/cloth.py` | The rags, the water in them, and the open tub for used ones on the robot's tray |
| `tipping.py` | Works out once how the arm lifts the tub and tips it out, and writes `homebot/data/tip_tub.json`. Run it again if the tub, its place, the arm or the hand changes |
| `../../homebot/skills/candidates/rags.py` | The skills: take a rag, dampen, soap, wipe, drop it in the tub, empty the tub, and the whole chore |

```bash
export HOMEBOT_ROBOT=tall_onepost_tray HOMEBOT_VIDEO=0      # video makes it about 18 times slower without a graphics card
python -m homebot.run wipe_counters --seeds 0 --candidates --robot tall_onepost_tray
HOMEBOT_EYES=1 python -m homebot.run wipe_counters --seeds 0 --candidates --robot tall_onepost_tray      # by camera
python sim/counter_wiping/film.py --side right --seed 2 --out wipe.webp
```
