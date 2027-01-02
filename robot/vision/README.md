# Finding dishes with the robot's head camera

Optional: without `--vision`, every task still reads positions from the simulator.
Clothes: see [README_garments.md](README_garments.md). Arms: [README_arms.md](README_arms.md).


![What the head camera sees, with what it found, next to the simulated depth](../../docs/img/vision_dishes.png)

*Left: the tall robot's head camera with the outlines it fitted, on the simple shapes (top) and
the scanned dishes (bottom). Right: the depth worked out from the two cameras; black is no reading.*

## How it works

1. `camera.py` makes the colour and depth image. By default it stands for **two ordinary cameras
   12 cm apart** (`depth="pair"`): it renders both pictures, adds what the simulator leaves out (fine
   surface texture, reflections of the room, sensor noise, a slightly wrong calibration), and
   lets OpenCV's stereo matcher work out the depth. Plates and the counter then read well; glasses
   and cutlery mostly give no depth or a wrong one. `HOMEBOT_DEPTH=active` imitates a depth camera with its own
   infrared pattern instead. `HOMEBOT_HEAD=oakd` puts a Luxonis OAK-D on the head (see [below](#with-the-oak-d)). The robot is also slightly wrong about where its camera is.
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

**Bowls lying any way round in a rack** (`bowls.py`) have no few ways to stand that could be slid over the rack. From the same three pictures:

1. They are lined up on the rack's wires as above, and the depth is put right by what it says about the furniture on the map
   (the two cameras may have turned a little against each other; at worst that cost 19 mm on the taller robot, now 15).
2. The bowl's shape, a turned solid, is fitted to the depth points that aren't wires, starting from some 120 attitudes round the densest spot.
3. The best few are fitted again to depth and to the outline, the rim or the foot in all three pictures. One counts as found if its outline
   lies on edges, depth sees it there, and the view doesn't go past it. Then the next bowl.

On 25 pairs of bowls (upside down, careless, on edge; four kinds, both robots; the method was adjusted on these, so this is not an unseen test) it finds 50 of 50
with no false finds. Off by, typically and at worst: `pitch_onepost` 4.5 and 10 mm, `tall_onepost`, whose camera is further away, 10 and 20 mm; 3 and 20 degrees.
Mostly that is along the line of sight. In whole runs on other layouts, where the robot has first worked out how its camera sits, it was 3 to 5 mm on both, with one bad miss of 36 mm and 55 degrees in 98 sightings. 10 to 50 s a look on one CPU core. Now and then a plain bowl is seen turned by 50 degrees or so. After a failed
grip the robot therefore goes for another reading if one is about as good (`BowlFinder.doubted`). That a bowl must rest on the rack didn't help to place it:
it mostly touches a tine beside it. `BowlFinder.again` refits a bowl that is roughly known, for example in the hand.

On a counter a bowl can only stand or lie level, so `BowlFinder.level` slides both ways up over the surface and goes by the outline alone. Depth on
an open bowl's dark wall is often too poor: going by depth too, it missed the turquoise bowl half the time. Two pictures, 2 to 3 s. Centred in view,
all four kinds are found 3 to 11 mm off on both robots, either way up (1 to 11 mm in whole runs). Tilt the head so that the whole bowl is in the picture (`aim.py`).
`sim/bowl_placement/bowl_eyes.py` uses it, `tests/test_bowl_eyes.py` tests it.

## Using it in another chore

One head camera per run, so that there is one mounting error, and score with the simulator only.

| To | Use |
| --- | --- |
| Take a picture | `Camera(m, "head_cam", seed=seed).see(d)` in `camera.py`. The `Frame` it gives says where the robot *believes* its camera is |
| Take out most of the mounting error, robot told where it stands | `Landmarks(m, geoms=fixed_furniture(m)).line_up(d, frame, base)` in `landmarks.py`, for every picture with furniture in it |
| Let the robot find its own place too | `Belief(m, d, seed)` in `robot/aharobot/belief.py`, then `b.eyes = landmarks.Eyes(b, seed)`. Plan on `b.bm` and `b.bd`. Import it as `belief`, never `aharobot.belief` |
| Correct a thing that is within about 3 cm of where the map has it | `Landmarks.find_thing` and `Belief.believe`, for furniture and for loose things. It needs all of a small thing in the picture: `aim.py` tilts the head |
| Find a dish of known shape on a surface, anywhere | `detector.detect`, then `Locator(catalogue, surface_z).locate` or `locate_all` in `locate.py`; `seeing.py` in `sim/dishwasher_loading` shows both |
| Find dishes in a rack | `RackFinder` in `racks.py`; `sim/design_study/see_racks.py` shows how |
| Find bowls that may lie any way round, in a rack or on a counter | `BowlFinder` in `bowls.py`; `sim/bowl_placement/bowl_eyes.py` shows how |
| Find loose things of unknown shape on a floor or a flat top, and tell them apart | `FloorFinder(m, hide=loose_bodies).look(d, frame)`, `merge`, `tell_apart` in `floor.py`; `homebot/loose.py` drives about, looks, and gives what it finds a place and a shape in the robot's copy of the room |
| Find small boxes of known size in a pile (detergent pods), or one in a hollow, and the hollow's rim | `PodFinder(half).find`, `find_lying`, `find_rim` in `pods.py`, with two pictures by the wrist camera; `sim/dishwasher_cycle/sight.py` shows how |
| Find a garment | [README_garments.md](README_garments.md) |
| Follow a long tool in the hand, such as a mop, while its head slides over the floor | `HeldTool(m, tool).find(frame, d, guess, hand=, floor=)` in `held_tool.py`; `sim/mopping/scene.py` shows how |

Trust a `Fix` only if it is `sure`. A part narrower than about 2 cm is under 15 pixels at 1 m: go closer, with the wrist camera. Stereo depth smears the
robot's own arm over what is beside it, and see-through or shiny things barely show in depth, so find those by their outline in the colour picture.
Try every finder on scenes without the thing too: one for cats looked perfect until it also saw a cat at furniture edges in nearly every empty
picture. `joint_head_pan` is positive to the robot's right, `joint_head_tilt` is negative upwards.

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

Since 2027-01-01 the robot first lines each picture up on the furniture's known edges, which takes most of that error out. Six layouts per
robot (0 to 5, 100 dishes in all, 12 cm pair), the same pictures with and without it (`vision_check.py --as-mounted`):

| | Found | Named right | Found but not there | Position error, median: tall_onepost | pitch_onepost |
| --- | --- | --- | --- | --- | --- |
| Camera as mounted | 84 of 100 | 82 | 8 | 12.0 and 9.1 mm | 11.7 and 9.5 mm |
| Lined up on the counter | 86 of 100 | 84 | 7 | 2.6 and 2.7 mm | 2.4 and 2.7 mm |

(The two medians are for layouts 0 to 2 and 3 to 5.) This relies on the map of the counter being exact; whatever it is off by adds to this.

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
- Before its first look it works out how its camera sits on its head, from its own arms: it knows where its hands are, so if they show up
  elsewhere in the picture, the camera points elsewhere (`Landmarks.find_camera`). Checked with 8 camera errors on each robot with each head
  camera, what it sees about 1 m away goes from 5 to 22 mm off to at most 4.2 mm, 32 times out of 32. In this simulation the robot knows its arms' angles exactly; a real arm's errors would add to this.
- Newer than most numbers in this section (2027-01-01): the detergent work found that expected outlines lay 0.5 to 1.5 px inside the things
  they belong to, so things came out a little too near. Corrected, the camera's place is at most 1.6 mm off (16 pictures, both robots;
  3.9 mm without the correction on the same ones). In four of the eight kitchens below the robot's own place is 0.5 to 1.7 mm off (median per
  kitchen, 2.3 mm at worst; 0.7 to 4.1 and 9.0 before): kitchens 3 and 4 with the pitch robot, 7 and 8 with the tall one. The rest hasn't been
  rerun.
- If the picture fits two places equally well, shows too few edges, or cuts a small thing off, the robot doesn't trust it.

When one picture doesn't tell clearly where the robot stands (fit under 0.6, or another place fits nearly as well), it now turns its
head left, right and up and uses all four pictures. In 78 stops close to the counter, with the robot put typically 5 cm and up to 11 cm
off and its arms anywhere, one picture left it 39 to 107 mm off at 6 stops (unsure, or once sure and 39 mm off) and 14 mm at one. With
four pictures it came within 2 mm at the six that took them, and within 11 mm at the seventh, where a second single picture was clear
enough. Before this it drove on after an unsure picture, which probably made it pull a bowl off the counter once (pitch_onepost,
layout 12, fff5f88: one unsure look, up to 34 mm off).

The chef's knife can only be put away if the knife block's middle stands within about 43 cm of the counter's front edge. Further back
is out of both robots' reach.

Tried in eight [RoboCasa](https://robocasa.ai) kitchens it wasn't built around, both robots, exact map ([kitchen_check.py](kitchen_check.py)).
The first six were used while fixing the code; the last two were only tried at the end:

| Kitchens | Looks it trusted | Off before, typical | Off after, typical (worst) | Knife block found (worst) |
|---|---|---|---|---|
| 1 to 6 | 72 of 72 | 19 mm | 1.6 mm (8 mm) | 12 of 12 (8 mm, 2.6 degrees) |
| 7 and 8 | 20 of 20 | 19 mm | 1.6 mm (9 mm) | 2 of 2 (2 mm, 0.8 degrees); kitchen 7 has none |
| 7 and 8, each cupboard about 5 mm off the map | 17 of 20 | 19 mm | 9.5 mm (19 mm) | 2 of 2 (2 mm, 0.9 degrees) |

Run again on 2027-01-01 with the camera's own error in (see the correction below). Where the cupboards aren't quite where the map has them, it is clearly
worse, so a map measured to a few mm matters.

In our own kitchen, driving 19 m around the open dishwasher (13 looks, layouts 18 and 20, all looks trusted):

| Own position after a look, median (worst) | tall_onepost | pitch_onepost |
|---|---|---|
| 12 cm pair | 5.1 (12) and 3.9 (6) mm | 6.2 (10) and 4.9 (11) mm |
| OAK-D | 1.7 (5) and 2.5 (7) mm | 5.6 (11) and 2.6 (5) mm |
| 12 cm pair, camera not worked out first (layout 18) | 27 (60) mm, 1 look not trusted | 15 (46) mm, 3 looks not trusted |

**Correction, 2027-01-01.** Numbers given here before that date were too good. By mistake the robot's own position was worked out as if it knew
exactly how its camera sits, while dishes were seen with that error (3 mm and 0.3 degrees per axis). With the error put in, the dishwasher was found
13 to 22 mm off. Looking at its own arms first brings that to 1 to 11 mm.

A dish it has let go of in a rack is passed on from the simulator, relative to
the rack. With only the hand's word for it, dishes stood some mm inside the wires on the robot's map, and it then found no room for the next ones.

**Whole chores with it**, camera for the dishes too, realistic dishwasher, both robots, each run once on hal (2027-01-01,
[all runs](../../docs/runs/camera_dishes_1231/README.md)), all after the correction above:

| | Finds itself | Told where it and the furniture are |
|---|---|---|
| Unloading, layouts 18 to 20: dishes on the shelf | 63 of 64 | 60 of 64 (older code) |
| The same: cutlery in the right place | 32 of 50 | 32 of 50 (older code) |
| Loading, same code for both (ee83ce8), five loads | 96 of 103 | 92 of 103 |
| Loading, five loads after fixing how bowls and plates are handled (fff5f88) | 99 of 103 | 91 of 103 (ee83ce8, before those fixes) |

The five loads are layouts 12 and 14 with both robots, and 13 with one: tall_onepost at ee83ce8, pitch_onepost at fff5f88. So the
99 isn't on exactly the same loads as the 96. Finding itself no longer seems to cost pieces. A load run twice can differ by two pieces by luck alone.
In these loads and unloads its own position was typically 1 to 6 mm off after a look, and at worst 34 mm, at a look it wasn't sure of. It now looks round
in that case (997d6b1, see above), which these runs didn't have yet. Three more loads with it: 52 of 55, no unsure look, at most 10 mm off.

Not realistic yet: the map has every piece of furniture in its exact shape, the camera has no lens distortion, the
size of the wheel errors is a guess, and in these kitchens the robot was put in place, not driven. The simulator still says how far the door, racks
and drawer are open.

## Round things and water levels

`levels.py` works on one picture with the camera's pose, for things whose shape is known. It uses no learned model and no depth, so see-through things are fine.

- `find_round(frame, profile, guess, z)`: a round thing standing upright (decanter, cup, bowl), up to 10 cm from the guess. Typically 3 to 6 mm off
  from 1 m; from 1.7 m and a low angle it can be 2 cm off along the line of sight, so look again from close by.
- `find_flat(frame, corners, thick, guess)`: a flat plate lying level, such as a machine's foot on a counter. 3 to 5 mm off, once 11.
- `water_level(frame, pos, inside, floor, top)`: the water line on the far wall of an open bowl, measured from the rim in the same picture. Within 3 mm.
- `rise(before, frame, ...)`: water climbing in a clear container held still, from what has changed since the first picture. Within 3 mm.

Simulated water and plastic don't bend light. Reading a level through a real decanter will be harder than these figures suggest. `homebot/amounts.py`
turns levels into millilitres, and follows a pour by the container's tilt. The feeding chores for pets use all of it.

## With the OAK-D

`HOMEBOT_HEAD=oakd` puts a Luxonis OAK-D on the head of either robot, in every script; the default is still the assumed
12 cm pair. From its [data sheet](https://docs.luxonis.com/hardware/products/OAK-D): two grey cameras 7.5 cm apart (1280 x 800, 72 x 49 degrees) with
a colour camera between them (69 x 55 degrees). `camera.py` draws all three pictures, matches the grey ones and carries the depth over to the
colour one. The wrist cameras are unchanged.

**Does it see close enough?** Yes, for all three, but only with a setting. In its normal full-size mode it measures from 80 cm. With
"extended disparity" it measures from 40 cm, which is what is simulated here.

| Looking at | Nearest point, tall / pitch robot | Whole of it in view |
|---|---|---|
| The counter | 84 cm / 55 cm | tall yes; pitch only 55% until it nods 17 degrees up, which it now does |
| The dishwasher's racks | 110 cm / 81 cm | yes |
| A table with clothes | 102 cm / 67 cm straight above it | takes two pictures, with the head turned in between |

So the pitch robot needs extended disparity to see the counter. For the tall one the normal mode would only just do. Clothes are found in the colour
picture alone, so how near depth works doesn't matter there.

| Compared with the 12 cm pair, both robots together | OAK-D | 12 cm pair |
|---|---|---|
| Dishes scattered on the counter, found (named right) | 73 of 78 (66) | 74 of 78 (69) |
| Things seen there that aren't | 11 | 9 |
| Dishes in the racks, simple and realistic dishwasher | 80 of 84 | 84 of 84 |
| Adult garments found on a table | 64 of 64 | 64 of 64 |

The same scenes for both cameras, each tried once; a difference of one or two dishes means nothing. Median errors are about the same too.
The four dishes it missed in the racks (a bowl twice, a side plate twice) were all found with the 12 cm pair.

For its own position the pitch robot sees too little furniture at once with this camera: 2 to 5 looks of 13 or 14 weren't sure. It now takes a second picture with the head 23 degrees further up, which costs about two seconds.

Whole loads with the OAK-D, told where it is: 59 of 78 pieces, against 64 of 78 with the 12 cm pair (17 and 17 of 17, 14 and 17 of 22 on
tall_onepost; 13 and 14 of 17, 15 and 16 of 22 on pitch_onepost). Part of that can be luck. Both were given the same calibration error between the two cameras
(0.02 degrees), which a home-made pair would find hard to reach. These loads and the table above are from before pictures were lined up on the counter.

Not tried: unloading with the OAK-D. Not imitated: its rolling shutter and autofocus on the colour camera, lens distortion, and the depth
its own chip works out, which may differ from OpenCV's matcher used here. The noise and calibration errors are the same guesses as for the 12 cm pair.
Those can be measured on the real camera now, without a robot.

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
- Everything above was run in even light that is always enough, with clean lenses. Real lamps, darkness, camera noise and dirt are an option: [sim/lighting](../../sim/lighting/README.md).
- Glasses are drawn as see-through but don't bend light. 
