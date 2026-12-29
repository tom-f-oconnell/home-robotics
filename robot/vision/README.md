# Finding dishes with the robot's head camera

Optional: without `--vision`, every task still reads positions from the simulator.

![What the head camera sees, with what it found, next to the simulated depth](../../docs/img/vision_dishes.png)

*Left: the tall robot's head camera with the outlines it fitted, on the simple shapes (top) and
the scanned dishes (bottom). Right: the simulated depth; black is no reading. The glass and the
cutlery mostly have none. In each picture one "spoon" isn't there (the mug's handle, the plate's rim).*

## How it works

1. `camera.py` renders the colour and depth image and spoils the depth the way a stereo depth
   camera does: noise, drift, holes at edges, no reading on shiny or dark surfaces, and glasses
   that read what is behind them. The robot is also slightly wrong about where its camera is.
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
python -m pytest tests/test_vision.py -q      # no download needed
bash tools/vision_gpu_run.sh                  # speed and many more starts, on an NVIDIA GPU
```

## Results (simulation, 2026-12-29)

One look at 8 or 9 scattered dishes per picture:

| | Found | Named right | Found but not there | Position error, median / worst |
| --- | --- | --- | --- | --- |
| Tall, simple shapes | 34 of 34 | 34 | 1 | 8 / 27 mm |
| Pitch, simple shapes | 30 of 34 | 30 | 3 | 12 / 24 mm |
| Tall, scanned dishes | 22 of 22 | 20 | 1 | 12 / 29 mm |
| Pitch, scanned dishes | 22 of 22 | 19 | 0 | 11 / 32 mm |

With a perfect camera the median error is about 3 mm, so most of the error is the robot being
slightly wrong about where its camera is. **Calibrating the camera well matters most.**

Loading one item from a varied start, with the motion planner (12 starts each for mugs and glasses, 6
each for the rest):

| | Tall, exact positions | Tall, from the camera | Pitch, exact positions | Pitch, from the camera |
| --- | --- | --- | --- | --- |
| Plates (2 kinds) | 12 of 12 | 12 of 12 | 11 of 12 | 11 of 11 |
| Cutlery (5 kinds) | 28 of 30 | 29 of 30 | 14 of 30 | 13 of 14 |
| Mugs | 12 of 12 | 12 of 12 | 11 of 12 | 10 of 12 |
| Glasses | 12 of 12 | 12 of 12 | 12 of 12 | **5 of 12** |

For plates and cutlery, the pitch robot was only run from the camera on the starts it manages with
exact positions. Those two rows are from just before the last change (heights taken from the map);
since then the tall robot was rechecked on 3 starts of each (21 of 21).

**Open: the pitch robot's glasses.** Most misses fall over in the rack after it lets go. Adding
the camera's typical errors one at a time to exact positions (how the glass sits in the hand, its
tilt and spin, where it lies) doesn't bring the failure back, and neither does letting go 3 mm
lower fix it, so the cause isn't known yet.

Two things learned from the tall robot's glasses: a lying glass must not be gripped below its
middle (1.5 mm too low dropped 6 of 6, so the hand now aims 5 mm high), and it must be picked up from the spot
where the robot stood when it pushed the glass over.

A look takes 25 to 40 s on a busy 4-core CPU.

## What is still not real

- The depth faults and the camera's placement error (3 mm and 0.3 degrees per axis, 1 sigma) are my
  estimates for a camera like the RealSense D435, not measurements.
- The robot still gets these from the simulator: where the counter and racks are, where it is in the
  kitchen, whether its fingers touch the dish, whether a cup fell over, and what the planner avoids.
- It knows the size of each kind of dish. A new dish needs its shape added.
- It also has a map of the counter's height, 2 mm off (1 sigma, a guess).
- It is told which item it is loading, so a wrong name matters less in the loading trials than it
  would in a real kitchen. One item is on the counter at a time.
- Glasses are drawn as see-through but don't bend light. Bowls can't be loaded from the camera yet.
