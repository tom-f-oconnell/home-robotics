# Dusting shelves and furniture

<img src="../clips/dust.webp" width="560" alt="The robot dusts a dresser with a duster and moves small things aside">

*`tall_onepost` dusts a dresser, moves three small things aside with its other hand, dusts where they stood and puts them back. Grey dots are dust that is left. **Exact positions:** the
simulator told it where things stood. 24x speed.*

Simulation only, January 2027. Task: `homebot/tasks/dust_room.json`. The robot takes a short fluffy duster (the Swiffer kind) from its stand
on the wall, dusts bookshelves, a dresser, a TV stand and a coffee table from the top down, and puts the duster back. Its other hand
moves small things aside, so that it can dust where they stood, and then puts them back.

```bash
python sim/dusting/run.py 0 out_dir --tops dresser      # leave out --tops for the whole room
python sim/dusting/film.py out_dir/dust_seed0.npz out.mp4 --speed 12
```

## Results so far

**This is still being worked on.** With exact positions, on `tall_onepost`:

- **Dresser in the clip:** 87% of the top dusted in about 10 simulated minutes, with three things moved and put back. Nothing fell over, and the duster pressed with about 1.4 N (0.3 lbf).
- **Other furniture:** tables and shelves mostly come out at 75 to 95%. The worst shelf got 65%, because of what stands on it.
- **By camera:** being tested, one piece of furniture at a time. The coffee table and one dresser pass every check so far; the TV stand doesn't yet.
