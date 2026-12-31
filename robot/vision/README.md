# Finding dishes with the robot's head camera

Optional: without `--vision`, every task still reads positions from the simulator.
Clothes: see [README_garments.md](README_garments.md).


![What the head camera sees, with what it found, next to the simulated depth](../../docs/img/vision_dishes.png)

*Left: the tall robot's head camera with the outlines it fitted, on the simple shapes (top) and
the scanned dishes (bottom). Right: the depth worked out from the two cameras; black is no reading.*

## How it works

1. `camera.py` makes the colour and depth image. By default it stands for **two ordinary cameras
   12 cm apart** (`depth="pair"`): it renders both pictures, adds what the simulator leaves out (fine
   surface texture, reflections of the room, sensor noise, a slightly wrong calibration), and
   lets OpenCV's stereo matcher work out the depth. Plates and the counter then read well; glasses
   and cutlery mostly give no depth or a wrong one. `HOMEBOT_DEPTH=active` imitates a depth camera with its own
   infrared pattern instead. The robot is also slightly wrong about where its camera is.
2. `detector.py` finds dishes in the colour image with two pretrained networks that weren't
   trained on our dishes: OWLv2 (finds things by name) and SlimSAM (outlines them). They run in
   onnxruntime, on a CPU or an NVIDIA GPU, without PyTorch. About 700 MB is downloaded on first use.
3. `locate.py` fits the known shape of each kind of dish to the outline, standing on the counter
   seen in the depth image. The outline gives the position, so glasses and cutlery work without
   depth on them. Depth tells how high things stand, and finds plain dishes the detector misses.

`sim/dishwasher_loading/dishwasher_loading/seeing.py` uses this to load the dishwasher: the robot
backs off, looks, drives back and grasps. It looks again after pushing a cup over.

**Cutlery leaning in the dishwasher's basket** is the one case `locate.py` can't do, because nothing there lies on a
flat surface, and OWLv2 finds none of it. `leaning.py` works from three pictures by the camera on the wrist instead:

1. Straight edges matched between pictures give straight lines in space. Each may be the edge of a handle.
2. Every kind of piece is tried there, either end up. The basket limits this: a piece stands on its floor and
   comes out through the top of the same compartment.
3. The pose is adjusted until the shape's edges fall on edges in all three pictures. SlimSAM then outlines the
   same spot, and the agreement of the two gives how sure the find is. The robot takes the surest piece and looks again.

**Second look.** Pieces slide 1 to 3 cm when a neighbour is taken out or a grip misses. So the hand stops 10 cm short,
takes three more pictures and fits the same piece again nearby (`LeaningFinder.again`). In recorded pictures, pieces that
slid 7 to 24 mm were found within about 4 mm. It corrects where the piece is, rarely what it is called.

**Slotted basket.** Pieces that stand upright in narrow wells show no long lines to start from. If the kind in each well is known, `LeaningFinder.standing`
tries every way it can stand there instead. An empty well can still look full.

**In the hand.** (`fingers.py`) After lifting, the wrist camera takes three pictures from different places. Edges that stay put in all of them belong
to the fingers and the piece. Every kind is tried in both directions, and how far the fingers are apart counts too. At 7 cm the usual 3 mm
of mounting error would spoil this, so the camera is first lined up on the fingers' own known shape (from 15 to 80 px off to under 1 px).
On 28 saved grips it named 19 right, and all 15 where it was clearly sure. The robot adds this up with the look before the grip. In full runs
that has not put more pieces in the right slot so far.

The same fit reads the drawer: which kind of cutlery lies in each slot, and which way it faces.
When two kinds are a close call it looks once more from nearer.
`sim/design_study/see_cutlery.py` takes the pictures. Set `HOMEBOT_LOOKS` to a folder to keep them.

**Dishes in a dishwasher rack** (`racks.py`) stand on edge, half hidden by each other and among wires, which `locate.py`
can't do either. The robot stands in front of the open door and takes three pictures with the head camera, 15 cm apart:

1. The rack's own wires, known from the kitchen's map, are matched to the pictures. That corrects the camera's mounting
   error and the drive between the pictures. Without it every dish was off by the same 3 to 11 mm. Wires repeat every
   25 mm, so it starts from many angles and keeps the best; one start alone sometimes settled one wire off.
   One of the three pictures could still settle 6 mm off, which hid three dishes, so it also starts from what each picture says alone.
2. A rack leaves few ways to stand: plates on their rim facing sideways, cups and bowls upside down, the chef knife flat.
   Each known shape is slid over the rack and kept where its outline falls on edges in all three pictures.
3. Wires can look like a dish. A find counts only if enough of its outline is not explained by the wires, or depth
   sees something solid there. A gap between two plates is ruled out because both its sides belong to the plates.

On the 80 sets of pictures used to develop it (layouts 0 to 4, both robots and dishwashers), it finds all 156 bowls, mugs and glasses
and 180 of 184 plates, with 2 false plates. Errors are usually within 3 mm sideways and 5 mm along the plate. Missed plates
are mostly side plates half hidden by others, and show up once those are gone. A look takes 10 to 30 s on one CPU core.
In whole loads a few false plates and glasses did appear among the realistic rack's wires; they cost time, not dishes.

Limits: plates must face sideways, as in every layout here. After a missed grip it also looks for plates tipped onto another tine
(up to about 0.25 rad), but one that is also turned about the vertical is not found. A mug's handle can come out
on the wrong side (7 times in those pictures). It needs the rack's position and the dishes' shapes beforehand.

`sim/design_study/see_racks.py` drives and takes the pictures, `unload_full.py --vision` uses it, and
`tests/test_racks.py` tests it without downloads.

## Commands

```
pip install onnxruntime tokenizers huggingface_hub opencv-python-headless ompl
export MUJOCO_GL=egl
# scattered dishes, one look; pictures go to outputs/vision_check
python sim/dishwasher_loading/scripts/vision_check.py --seeds 0 1 2 3 [--scanned] [--perfect-camera]
# loading from the camera
python sim/dishwasher_loading/scripts/aharobot_trials.py --robot tall_stock_gripper --planner \
    --item-jitter 0.06 --types fork mug glass --seeds 0 1 2 --vision
python sim/dishwasher_loading/scripts/aharobot_trials.py --robot tall_onepost --planner --types bowl \
    --bowl-mode roll_over --hand wide_flat_pads --controller-wrist --bowl-jitter 0.06 --seeds 0 1 2 --vision
python sim/dishwasher_loading/scripts/aharobot_trials.py --robot pitch_onepost --planner --controller-wrist \
    --cup-mode roll_over --types mug glass --item-jitter 0.06 --turn-mugs --seeds 0 1 2 --vision
python -m pytest tests/test_vision.py -q      # no download needed
bash tools/vision_gpu_run.sh                  # speed and many more starts, on an NVIDIA GPU
```

## Results (simulation, 2026-12-29)

One look at 8 or 9 scattered dishes per picture:

| | Found | Named right | Found but not there | Position error, median / worst |
| --- | --- | --- | --- | --- |
| Tall, simple shapes | 32 of 34 | 31 | 0 | 12 / 27 mm |
| Pitch, simple shapes | 28 of 34 | 25 | 2 | 11 / 26 mm |
| Tall, scanned dishes | 22 of 22 | 20 | 1 | 10 / 28 mm |
| Pitch, scanned dishes | 22 of 22 | 19 | 2 | 13 / 28 mm |

These are with two ordinary cameras. The imitated depth camera did slightly better: 108 found and
103 named right in total, against 104 and 95 of 112 here. Most wrong names are a table knife taken
for a fork, or a dinner plate for a side plate.

With a perfect camera the median error is about 3 mm, so most of the error is the robot being
slightly wrong about where its camera is. **Calibrating the camera well matters most.**

Loading one item from a varied start, with the motion planner and two cameras:

| Dishwasher loading, two cameras | `tall_onepost` | `pitch_onepost` |
| --- | --- | --- |
| Glasses, rolled over in the hand | 12 of 12 | 11 of 12 |
| Mugs, handle pointing anywhere, rolled over in the hand | **12 of 12** | **12 of 12** |
| Bowls, with `wide_flat_pads` fingers | 8 of 8 | 7 of 8 |

Mugs used to be pushed over and picked up lying down (10 of 12 and 8 of 12, on `tall_stock_gripper` and
`pitch`). They often turned about 35 degrees in the fingers as they were picked up, and the robot
didn't notice. Now they are gripped upright and never picked up lying (`--cup-mode roll_over`, which needs the
one-post robots). What made that work from the camera:

- **Seeing the handle.** Outlines often stop at the mug's wall, so the handle was seen up to 137 degrees off. The
  outline is now also redrawn by colour (GrabCut), which takes in the handle.
- **Turning the mug.** If the handle is where the hand has to come in, the robot pinches the rim, turns the mug on the
  spot and looks again. The pitch arm needs the handle to the robot's right or behind.
- **Feeling the rim.** If a finger comes down on the rim because the mug isn't quite where it was seen, the hand stops
  high. It then tries 14 mm further out, then further in.

A plain mug's inside gives two cameras little to match, so they can't tell upright from upside down.
A mug that the robot was told to pick up is taken to be upright.

Whole loads found on a full counter are in [the loading README](../../sim/dishwasher_loading/README.md#from-a-full-counter-with-the-robot-sliding-the-racks-itself).

A larger run on a 3090, with the older push-over way, loaded 100 of 108 items on `tall_stock_gripper` and 91 of 108 on
`pitch`, against 103 and 97 with exact positions ([docs/runs/vision_1229](../../docs/runs/vision_1229)). Spoons and teaspoons were
missed as often with exact positions.

Bowls need better than the camera's centimetre, so the robot also uses touch: it pinches the
rim from the front and from one side, and the arm's own joints then say where the bowl is.

Two things learned from the tall robot's glasses: a lying glass must not be gripped below its
middle (1.5 mm too low dropped 6 of 6, so the hand now aims 5 mm high), and it must be picked up from the spot
where the robot stood when it pushed the glass over.

A look takes 25 to 40 s on a busy 4-core CPU.
On a 3090 with nothing else running: 0.14 s to find items in one tile, 0.18 s to outline ten, and at most
2.95 GB of GPU memory seen with `HOMEBOT_VISION_GPU_GB=3`. That setting limits each of the three models, not their
sum. They give working memory back after each use. Before they did, it took 0.11 s, 0.13 s and 4.3 GB.

## Finding itself, the dishwasher and the knife block (`--localize`)

![Four RoboCasa kitchens from the robot's head camera, with the furniture edges it expects drawn in red](../../docs/img/localize_kitchens.jpg)

*What the head camera sees in four kitchens. Red: the furniture edges the robot expects from its map, after it has corrected its position.*

Without this, the simulator tells the robot where it is. With `--localize` (off by default, in `sim/design_study/unload_full.py`
and `sim/dishwasher_loading/scripts/full_load.py`):

- The robot plans on its own copy of the scene ([belief.py](../aharobot/belief.py)), and its wheels are a little wrong: about 1% of
  the way and of the turn, plus slip. After each drive it takes a picture, moves its map until the furniture's edges
  lie on the edges in the picture ([landmarks.py](landmarks.py)), and drives the last bit again if it is over 4 mm off.
- The dishwasher, the knife block and the cutlery organiser are shifted and turned before each run (the block by up to
  5 cm and 20 degrees, the dishwasher by a few mm). The robot looks for the block and the organiser before using them, and for the dishwasher before and after it opens the door. It tilts its head if the block doesn't fit in the picture.
- If the picture fits two places equally well, shows too few edges, or cuts a small thing off, the robot doesn't trust it.

Tried in eight [RoboCasa](https://robocasa.ai) kitchens it wasn't built around, both robots, exact map ([kitchen_check.py](kitchen_check.py)).
The first six were used while fixing the code; the last two were only tried at the end:

| Kitchens | Looks it trusted | Off before, typical | Off after, typical (worst) | Knife block found (worst) |
|---|---|---|---|---|
| 1 to 6 | 72 of 72 | 20 mm | 1.3 mm (8 mm) | 12 of 12 (6 mm, 3.5 degrees) |
| 7 and 8 | 20 of 20 | 21 mm | 2.6 mm (9 mm) | 2 of 2 (2 mm, 1.9 degrees); kitchen 7 has none |
| 7 and 8, each cupboard about 5 mm off the map | 14 of 20 | 20 mm | 6.3 mm (11 mm) | 2 of 2 (2 mm, 0.6 degrees) |

In whole unloading and loading runs in our own kitchen it is less exact: typically 3 to 8 mm off after a look, up to about 16 mm
in the looks I went through one by one, and more after a look it didn't trust. It goes mostly by the dishwasher, the
largest thing in view. A few mm and 0.3 degrees of error in where it has the dishwasher become about 10 mm in where it has itself. The two are
still right relative to each other, which is what counts at the racks. Leaving the dishwasher out helped the pitch robot (6.1 to
4.4 mm and 4.8 to 2.2 mm typical, layouts 18 and 19) and hurt the tall one (9.4 to 10.1 and 5.9 to 8.9 mm, layouts 18 and 20), so it stays in.

Not realistic yet: the map has every piece of furniture in its exact shape, the camera has no lens distortion, the
size of the wheel errors is a guess, and in these kitchens the robot was put in place, not driven. The simulator still says how far the door, racks
and drawer are open.

## What is still not real

- The camera's placement error (3 mm and 0.3 degrees per axis, 1 sigma), how far the two cameras turn
  against each other (0.02 degrees), and the strength of texture and reflections are my estimates,
  not measurements. The sizes are in `CameraPair` and `DepthFaults` in `camera.py`.
- The robot still gets these from the simulator: where the counter and racks are and where it is in the
  kitchen (unless `--localize` is on), whether its fingers touch the dish, whether a cup fell over, and what the planner avoids, whether it holds the cup and it still stands,
  and how the held cup sits in the hand just before it's let go.
- It knows the size of each kind of dish. A new dish needs its shape added.
- It also has a map of the counter's height, 2 mm off (1 sigma, a guess).
- It is told which item it is loading, so a wrong name matters less in the loading trials than it
  would in a real kitchen. One item is on the counter at a time, except in full loads.
- Glasses are drawn as see-through but don't bend light. 
