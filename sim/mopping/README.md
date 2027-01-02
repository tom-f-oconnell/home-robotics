# Mopping a room with a Swiffer WetJet

The robot takes the mop out of an open fork on the hall wall, starts at the far end of the
room and works back to the doorway. At each spot the base stands still: it sprays, pushes the
mop out and back in a fan of strokes, then backs away, so its wheels never cross wet floor.
At the end it leans the mop back in the fork.

| Part | Where |
| --- | --- |
| Room with furniture (shared with the floor clearing and cat tasks) | `sim/rooms/` |
| The mop and its wall fork | `sim/household/wetjet.py` |
| Scene, what the floor remembers, final checks | `scene.py` here |
| Where to stand and in which order | `homebot/coverage.py` |
| `mop_floor`, `hang_up_tool` (candidate skills) | `homebot/skills/candidates/mopping.py` |
| `move_furniture` (candidate skill): drags a chair by its back with both hands | `homebot/skills/candidates/move_furniture.py` |
| The task | `homebot/tasks/mop_room.json` |

```
python sim/mopping/film.py tall_onepost 0 /tmp/film       # whole room, video and checks
python sim/mopping/film.py pitch_onepost 0 /tmp/film 1    # one spot, about a minute
python sim/mopping/film.py tall_onepost 0 /tmp/film 80 mop_room_chairs   # with the chair moved out first
python sim/mopping/film.py tall_onepost 0 /tmp/film 80 mop_room_rugs     # with rugs on the floor that must stay dry
python tools/batch.py --seeds 20-22 --jobs 3 --out /tmp/batch -- python -W ignore sim/mopping/film.py tall_onepost {seed} {out} 80 mop_room_rugs
python sim/mopping/film.py draw /tmp/film/FILE.npz        # the video of a run that was made without one (HOMEBOT_VIDEO=0)
python -m pytest tests/test_mopping.py tests/test_floor_kind.py
```

**Moving a chair first is optional.** The task `mop_room` mops around the chairs. `mop_room_chairs`
(scene in `scene_chairs.py`) first drags one chair into the hall, and puts it back once the floor
is dry. If the robot cannot get to the chair, it mops around it.

**Keeping off rugs.** In `mop_room_rugs` the room has a large rug, a bath mat and a runner, which the robot isn't told about. With
`HOMEBOT_EYES=1` it drives round once to look at the floor (`look_over_floor`), and keeps the pad and the spray off everything that
isn't clearly hard ([robot/vision/floor_kind.py](../../robot/vision/floor_kind.py)). Without it, it is told where the rugs are.

**By camera.** `HOMEBOT_EYES=1` in front of any of these makes the robot go by its head camera, which is
mounted 3 mm and 0.3 degrees off. Its wheels drift, the mop is not quite where its map says, and the furniture has been
shifted by up to 4 cm. It first looks over the room (`look_over_room`) and corrects its map, looks at the
chair before gripping it, and looks for the mop about every 0.4 s while it steers it. The mop is found by
`robot/vision/held_tool.py`, which fits the mop's shape to the picture, starting from where the hand holds it.
It is off by default.

A whole room takes 8 to 13 minutes of computing with exact positions, and 30 minutes to 2 hours and 3.4 GB of memory by camera.

What made it work:

- **Two rounds.** One round has to leave the floor the robot needs to drive out on. After 10 minutes of drying it goes back for that.
- **Strokes end by eye.** The handle gives in the fingers, so the head stops a few cm short of the hand's aim. The robot leans on until the head is there.
- **The same check for every spray.** Where the button is out of reach the robot tries from a little further round, and asks again whether a rug is there.
- **One arm folded for doorways.** With both elbows out the robot is 98 cm wide. The left arm folds in front for the drives (75 cm), and opens for pictures of the floor.
- **Noticing trouble.** Before each drive the way is checked against the floor that really got wet.
  Between strokes the base goes back to its spot, since pushing the mop pushes it back. A stroke stops
  when the arm's joints trail their commands by more than 0.2 rad: the mop is caught on something.
- **Lean.** A pushed mop jams if the handle leans less than the friction angle of the pad (24
  degrees at the assumed 0.45). The robot steps in 23 cm, sets the head down, and backs up so
  that the handle tips to 36 degrees before the first push.
- **Steering.** The handle twists in the fingers, so the head trails the hand by 15 to 25
  degrees. The hand goes past the wanted angle until the head has arrived, then comes back.
  This needs the robot to see the mop head.
- **Button.** The other hand presses it while the mop hand holds still near the body.
- **Re-gripping.** The hand slides along the handle by a few centimetres per spot, so between
  spots the robot stands the mop on the floor, loosens its fingers and moves the hand back.
- **Wet floor counts for the wheels** wherever the spray lands and where the last strokes may
  overshoot, not only where the plan wants the pad.
- **Dragging a chair.** The robot looks for a place to stand from which it can also pull the
  chair out past the furniture and slide it in at the other end. It lifts the chair's back by
  1.5 cm, which takes weight off the floor: without that the arms gave way sideways in turns.
- **Hanging up.** The handle slips a little in the fingers, so the robot looks where the foot
  of the mop is, brings it over its place and puts weight on it before tipping the handle.

Results, assumptions and how much input it took: [docs/new_tasks/wetjet_mopping.md](../../docs/new_tasks/wetjet_mopping.md).
