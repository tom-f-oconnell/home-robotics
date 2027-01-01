# Starting and reopening the dishwasher

The robot starts a loaded dishwasher and later opens it again for unloading, with real finger contact:

- **Start:** push both racks in, take a detergent pod out of an open bucket on the counter, lay it in the
  detergent cup, slide the cup's lid shut until it clicks, lift the door and push it shut until it latches,
  press the start button twice, 0.6 s apart.
- **Reopen:** pull the door open by its handle, press it down flat, pull the lower rack out, push it back, pull
  the upper rack out. The detergent lid is already open, as after a normal run.

```bash
export MUJOCO_GL=egl
python sim/dishwasher_cycle/run_cycle.py --robot tall_onepost pitch_onepost --seeds 0 1 2
python sim/dishwasher_cycle/run_cycle.py --dishwasher real --video outputs/cycle     # 10 times real speed
python sim/dishwasher_cycle/run_cycle.py --only pod --empty       # racks, pod, lid, door, press, open or pull
python sim/dishwasher_cycle/run_cycle.py --camera --seeds 61       # nothing told: the robot finds it all by camera
python sim/dishwasher_cycle/load_then_start.py --robot tall_onepost --type dinner_plate   # after another task
python -m pytest sim/dishwasher_cycle/tests
```

## Results

Whole routine (start, then reopen and pull out both racks in turn) with loaded racks, on layouts not used
while working on it:

| | simple dishwasher | realistic dishwasher |
| --- | --- | --- |
| button on the front, layouts 7 to 9, `tall_onepost` | 3 of 3 | 3 of 3 |
| button on the front, layouts 7 to 9, `pitch_onepost` | 3 of 3 | 3 of 3 |
| button on the door's top edge, layout 10, `tall_onepost` | 1 of 1 | 1 of 1 |
| button on the door's top edge, layout 10, `pitch_onepost` | 1 of 1 | 1 of 1 |

- **Pod into the cup:** on its own, 19 of 20 on the first try and 1 on the second (10 layouts, both robots). In the
  16 whole runs, 10 needed one try and the others 2. An earlier version needed up to 7 and sometimes gave up.
- **Stray pods:** a pod dropped on the door is noticed and put back in the bucket before the lid is shut (8 of 8).
- **Top-edge button:** the door latched 2.7 to 2.9 s after the second press; the machine allows 4 s.
- No dish fell over; in two runs a piece of cutlery shifted in the basket.
- A whole routine takes 7 to 10 minutes of simulated time.
- **Sleeping objects:** for speed, MuJoCo doesn't simulate things that are nearly still, which can also freeze a dish that
  has only just begun to tip. So everything runs freely for half a second after each step and 2 s before scoring
  (`cycle.run_awake`). The 16 runs above were scored that way, and layout 7 also passed 4 of 4 with everything simulated
  throughout (`--no-sleep`, up to 13 times slower). The separate pod tests were done before this change.
- After the loading task (one dinner plate), both robots started the machine in the same simulation (one run each,
  with earlier code).

## By camera

With `--camera` (`sight.by_camera` from code) the robot isn't told where anything is. The dishwasher stands a few mm and up to
0.4 degrees off the map, the bucket up to 5 cm, the button up to 2 cm; the wheels drift, and both cameras sit 3 mm and
0.3 degrees per axis (1 sigma, one error per run) from where the robot thinks.

Whole routine (start, then reopen) on layouts not used before, `run_cycle.py --camera`:

| Layout | Robot | Dishwasher | Button | Result | Tries for the pod | Simulated time |
| --- | --- | --- | --- | --- | --- | --- |
| 91 | `pitch_onepost` | realistic | top | passed | 2 | 17 min |
| 92 | `tall_onepost` | realistic | front | passed | 1 | 12 min |
| 93 | `pitch_onepost` | simple | front | passed | 2 | 22 min |
| 94 | `tall_onepost` | simple | top | passed | 1 | 12 min |
| 95 | `pitch_onepost` | simple | top | passed | 1 | 14 min |

So 5 of 5, no dish fell, one run each. Earlier versions passed 8 of the 10 runs that finished (layouts 61 to 83; an eleventh ran out of
memory). Both failures were the detergent lid: once the robot pushed beside it, once a pod leaned in the cup. Both were fixed before the runs
in the table. With exact positions the same routine takes about 8 minutes (layout 12, both robots, simple dishwasher: 2 of 2 with this code);
most of the extra time goes to finding a pod that can be gripped.

| What | How it is found |
| --- | --- |
| its own place | the head camera, by the edges of the furniture (`robot/vision/landmarks.py`) |
| dishwasher, door angle, racks | roughly by stereo depth, then by their known edges; a rack that is out holds the door flat |
| bucket, button, lid | by colour and size, within a few cm of the map |
| pods in the bucket | two pictures by the wrist camera; corners give places a pod could be, the edges in both pictures decide (`robot/vision/pods.py`) |
| the detergent cup | its rim and the open lid's edges, by the wrist camera from 30 cm, to about 1 mm. Looked at again with the pod over it, and before pushing the lid, because the wheels can be a few cm off after a drive |
| pod in the cup | by its colour. A white one hardly shows in the white cup: there it counts that it was let go over the cup and none lies beside it |
| pod in the hand | the gripper stays open by a pod's width |
| where the hand has moved a rack, the door or the lid | the arm's joints on the way, then another look |
| button pressed | the arm's motors push 9 N (2 lbf) more than it takes to move |

The dishwasher doesn't move, so once the cup has told where it stands, later differences correct the robot's own place.

If a pod leans or stands in the cup, or the lid won't shut, the robot pushes the pod over and presses it down with closed fingers; only a pod
that lies flat lets them go all the way down. Tried with a pod set on its edge in the cup.

Still taken as known: the shapes and colours of the dishwasher, bucket and pods, the arms' joint angles, where the dishes stand in the racks
(the robot has loaded them), and when the wash is over. The sizes of the camera and wheel errors are guesses. `run_cycle.py` scores by how things
really are, not by what the robot thinks.

Lessons:

- The hand has to come off the lid's ridge before it goes up, or it lifts the door with it.
- Two pods can't be in one place: of two finds that overlap the surer one stays. That removed most false finds.
- Pods often lie too close together for the fingers, also with exact positions. The hand may push neighbours up to 7 mm aside, or stirs.

## Using it from another task

```python
scene.WORKING = True                       # before the scene is built; the default keeps the fixed open door
... build the scene and `ctrl` as before; it starts with the door flat open and the detergent lid open ...
c = cycle.for_robot(ctrl, "tall_onepost")
c.start()                                  # racks in ... button twice; c.steps and c.machine.log say how it went
c.machine.finish_wash()                    # jump to the end of the run
c.reopen(("lower",))                       # door open, lower rack out; then unload it
c.step("push lower rack in", c.push_rack, "lower"); c.step("pull upper rack out", c.pull_rack, "upper")
```

By camera: `c, s = sight.by_camera(m, d, "tall_onepost", seed)` instead of `for_robot`, then `s.look()`. `c.machine` is then what the robot
believes and `c.machine.real` what is so; `s.b` is its `Belief`, so a task that already has one needs the two joined (not done yet).

With `scene.WORKING` the racks roll at 15 N (3.4 lbf) instead of 25 N (5.6 lbf). `scene.BUCKET = False` leaves the pods out.

## How it works

- Each step is written as what the *thing* does (door angle, rack position), which gives the hand's path.
  `motions.Mover.find` looks for a base position and arm poses that follow it without hitting anything and
  within the joints' torque (up to 92% for racks and door), and OMPL plans the arm's way there.
- Racks and the door need more force than the arms give comfortably, so where possible the arm holds still
  and the **base** pushes or pulls, facing the counter and driving straight.
- The realistic door is too long to reach over. There the robot stands **beside** the open door, uses the
  rack's side end, and lifts the door by its corner, in stages: the door's springs hold it in between.
- A pod is only picked where the fingers have room to go down *and* to close: a neighbour in the way of one finger
  was the main cause of misses. If no pod lies like that, it stirs the bucket with closed fingers and looks again.
  If the fingers meet something on the way down, it backs off instead of squeezing.

## What is assumed

Without `--camera` positions come from the simulator. None of these were measured on a real machine
(all are constants in `sim/dish_unloading/dish_unloading/working_dishwasher.py`):

- racks 15 N (3.4 lbf) to roll; door 6 kg (13 lb), springs carry 75% of it, friction holds the rest
- latch: a 22 to 26 N (4.9 to 5.8 lbf) push near the top closes it, 44 to 50 N (9.9 to 11 lbf) at the handle opens it
- detergent lid of the sliding kind (many machines have a flap), 15 N (3.4 lbf) to click
- where the start button is: `scene.BUTTON = "front"` (default) or `"top"` (`--button top`). Machines with hidden
  controls on the door's top edge are started with the door ajar, and the door then has to be shut within 4 s
  ([Bosch](https://www.manualslib.fr/manual/35140/Bosch-Shx89Pw75N.html?page=36),
  [Whirlpool](https://www.whirlpool.com/content/dam/global/documents/202609/cycle-guide-w11800027-reva.pdf)), so the robot
  presses twice and shuts the door in one motion
- pods are rigid blocks of 42 x 38 x 19 mm, 18 g
- the gripper can be commanded past closed, so that it presses with its full 40 N (9 lbf), 20 N (4.5 lbf) a finger, on thin wires and handles. The door needs friction above about 1.2 then, or [twice the force](../stress/README.md#the-dishwashers-door)

## Later

- Real pods: soft, slippery when wet, and they burst. The fingers here press with about 2.5 N (0.56 lbf); what a real pod
  takes isn't known yet.
- Snapping open the lid of the pods' container (probably one hand holding, one opening).
- A detergent lid that is still stuck shut after a run.
- Other machines: flap lids, third racks.
