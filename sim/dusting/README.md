# Dusting shelves and furniture

The robot takes a short fluffy duster (Swiffer Duster kind) from a stand on the wall, and strokes it over shelves, a
dresser, a TV stand and a coffee table. Where a small thing is in the way, the other hand sets it aside on the
same top, the robot dusts where it stood, and puts it back. What it can't or mustn't move is dusted around and
flagged in the home's list of objects for the person to look at.

| Part | Where |
| --- | --- |
| Which strokes cover a top with things on it (also free for other wiping chores) | `homebot/surfaces.py` |
| `dust_tops`, `dust_and_tidy` (candidate skills) | `homebot/skills/candidates/dusting.py` |
| `set_aside`, `set_back` (candidate skills), and what may be moved | `homebot/skills/candidates/set_aside.py` |
| The duster and its stand | `sim/household/duster.py` |
| The living room, the things in it, what the dust remembers, final checks | `scene.py`, `decor.py` here |
| The tasks | `homebot/tasks/dust_room.json`, `homebot/tasks/dust_damp.json` |
| `dust_damp`: one slightly damp rag per top, over the shared wiping skills in `rags.py` | `homebot/skills/candidates/dusting.py` |
| The dresser in the kitchen scene, for the damp rag | `damp.py` here, on `../counter_wiping/scene.py` |
| Flags for the person | `homebot/home_objects.py` |

```
python sim/dusting/run.py 0 /tmp/dust                       # whole room, layout 0: checks and numbers
python sim/dusting/run.py 2 /tmp/dust --tops dresser        # one piece of furniture
HOMEBOT_EYES=1 python sim/dusting/run.py 2 /tmp/dust --tops dresser    # finding things by camera
python sim/dusting/film.py --help                           # video
python -m homebot.run dust_damp --candidates --robot tall_onepost_tray --seeds 0                             # the damp rag: kitchen sink, rags, hamper and a dresser
python -m pytest tests/test_dusting.py tests/test_surfaces.py
```

## What is in reach

| | Left arm | Right arm |
| --- | --- | --- |
| Height of the top | 0.36 to 1.90 m (14 to 75 in) | floor to 1.45 m (57 in) |
| Depth from the front edge, open top | 53 cm (21 in) | 53 cm (21 in) |
| Depth, shelf with another 30 cm (12 in) above it | 29 cm (11 in) | 29 cm (11 in) |

The depths are for reaching straight in with the base right in front of closed furniture, worked out from the
arm's reach and not driven one by one. A deeper table has to be reached from two sides. Dusting is done with the left arm;
the right one, which also reaches the floor, moves things.

## What it moves, and what it leaves

It moves things up to 0.8 kg (1.8 lb) and 8 cm (3 in) wide or so that stand free: here a candle, a photo frame, a small
box, a clock, a remote. It leaves what is plugged in, fragile or too heavy or wide: TV, lamp, console, router, vase, plants,
rows of books. For now that comes from a list for the house. An answer given in the home's list of objects
("this may be moved", "leave it") goes first, except where a thing is too heavy or too wide.

## Dry duster or damp rag

- The dry duster is for everything, shelves between boards included.
- A slightly damp rag is only for open tops that are sealed or painted: table, dresser, TV stand. Not for screens, anything
  plugged in, bare or waxed wood, paper or books. One [article on the duster](https://www.aol.com/articles/10-things-never-clean-swiffer-113500499.html)
  likewise keeps wet pads off screens, unsealed wood and stone, and finds a fresh dry duster fine for a screen.
- The robot doesn't dust the screen itself, or anything else that stands on a top, only the tops.

Results are in [docs/new_tasks/dusting.md](../../docs/new_tasks/dusting.md).

## What is assumed

- The fluff: four soft pieces on springs, 18 cm (7 in) long and 8 cm (3 in) thick. Only the overall length of 15 in comes from a
  [shop listing](https://www.lowes.com/pd/Swiffer-Microfiber-Dusting-Wand/50426782); stiffness and weight are guesses. Dust counts as gone where
  the fluff was pressed against the surface once. How much dust a pass really picks up isn't simulated.
- The handle stands in an open stand on the wall, so that the robot can grip it. The covers are changed by a person.
- Where furniture stands and which things are on it is known. By camera, things stand about 3 cm (1 in) and 8 degrees off from where
  the robot thinks they are, and it has to find them.
- Things on the tops are simple shapes: boxes and cylinders.
