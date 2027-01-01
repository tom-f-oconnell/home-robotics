# Clear the floor for a robot vacuum

A furnished room (`sim/rooms`) with nine loose things on the floor. Six have a home (laundry hamper,
toy basket, shoe mat, coffee table) and three have none. The robot waits outside the doorway, tidies,
leaves, "starts" the vacuum, then puts the things without a home back where they lay.

```
python -m homebot.run clear_floor --robot tall_onepost --seeds 0 1
python -m homebot.run clear_floor --robot pitch_onepost --seeds 0 1
```

Add `HOMEBOT_EYES=1` in front to have the robot find the things, and its own place in the room, with its head camera
instead of reading them from the simulator. `HOMEBOT_LOOSE_PICTURES=folder` saves what it saw.

| Part | Where |
| --- | --- |
| Room, things, where the vacuum can go | `scene.py`, `../rooms/room.py`, `../rooms/items.py` |
| The task: steps with loops over whatever is found | `homebot/tasks/clear_floor.json` |
| Skills: `survey_loose`, `pick_up`, `put_away`, `put_in`, `put_on`, `put_back_where_found`, `restore` | `homebot/skills/tidy.py` |
| Where to stand to reach straight down | `homebot/reach.py` |
| Routes the base can really drive (turn, straight, turn) | `homebot/nav.py` |
| Finding loose things by camera and telling them apart | `robot/vision/floor.py`, `homebot/loose.py`, `homebot/eyes.py` |
| Stand-in for the vacuum | `homebot/devices/vacuum.py` |

Nothing in the skills names an object or a place in this scene. Grasps come from the thing's shape, and
homes from the house tool list, so a new thing needs one entry there.

Final checks: the vacuum hits nothing and can cover 95% of its floor, every thing with a home is in it,
the rest are within 10 cm of where they were, the robot never presses on itself, and nothing but
fingers touches anything.

Things are only placed where the robot can get to. `scene.served_share` gives the share of the
vacuum's floor for which that holds; the rest (behind a dining set, under tables) is for a person.

Results, assumptions and what is faked: [docs/new_tasks/clear_floor.md](../../docs/new_tasks/clear_floor.md).
