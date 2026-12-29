# Finding dishes with the robot's head camera

Optional: without `--vision`, every task still reads positions from the simulator.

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

| | Tall, from the camera | Pitch, from the camera |
| --- | --- | --- |
| Glasses | 12 of 12 | 10 of 12 |
| Mugs | 10 of 12 | 8 of 12 |
| Bowls, with `wide_flat_pads` fingers, on `tall_onepost` and `pitch_onepost` | 8 of 8 | 7 of 8 |

With exact positions, the same starts gave 24 of 24 glasses and mugs on the tall robot and 23 of 24 on pitch.
Plates and cutlery haven't been rerun with two cameras yet. With the imitated depth camera
they loaded 41 of 42 on the tall robot, and on pitch 24 of the 25 starts it manages with exact positions.

The pitch robot's glasses used to fall over in the rack (5 of 12), and most of that went away when
the simulator stopped held things creeping in the fingers.

Four of the mug misses are the same one: the mug turns about 35 degrees in the fingers as it is picked
up lying down, and the robot, which looked before gripping, doesn't notice. A look at the
mug in the hand, or rolling cups over like bowls (`--cup-mode roll_over`), are the next things to try.

Bowls need better than the camera's centimetre, so the robot also uses touch: it pinches the
rim from the front and from one side, and the arm's own joints then say where the bowl is.

Two things learned from the tall robot's glasses: a lying glass must not be gripped below its
middle (1.5 mm too low dropped 6 of 6, so the hand now aims 5 mm high), and it must be picked up from the spot
where the robot stood when it pushed the glass over.

A look takes 25 to 40 s on a busy 4-core CPU.

## What is still not real

- The camera's placement error (3 mm and 0.3 degrees per axis, 1 sigma), how far the two cameras turn
  against each other (0.02 degrees), and the strength of texture and reflections are my estimates,
  not measurements. The sizes are in `CameraPair` and `DepthFaults` in `camera.py`.
- The robot still gets these from the simulator: where the counter and racks are, where it is in the
  kitchen, whether its fingers touch the dish, whether a cup fell over, and what the planner avoids.
- It knows the size of each kind of dish. A new dish needs its shape added.
- It also has a map of the counter's height, 2 mm off (1 sigma, a guess).
- It is told which item it is loading, so a wrong name matters less in the loading trials than it
  would in a real kitchen. One item is on the counter at a time.
- Glasses are drawn as see-through but don't bend light. 
