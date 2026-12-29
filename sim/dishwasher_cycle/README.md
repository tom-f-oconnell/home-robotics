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
python sim/dishwasher_cycle/load_then_start.py --robot tall_onepost --type dinner_plate   # after another task
python -m pytest sim/dishwasher_cycle/tests
```

## Results

Whole routine (start, then reopen and pull out both racks in turn), racks loaded with 18 to 21 dishes and
pieces of cutlery, final code, layouts 4 to 6:

| | simple dishwasher | realistic dishwasher |
| --- | --- | --- |
| `tall_onepost` | 2 of 3 | 3 of 3 |
| `pitch_onepost` | 2 of 3 | 3 of 3 |

- The two misses: no pod picked in 8 tries, and the detergent lid blocked by a stray pod lying in
  the fingers' way, which the robot doesn't clear up yet.
- Racks, door and button worked in all runs, sometimes on the second or third try.
- **Picking the pod is the weak step.** It took 1 to 7 tries. A finger that lands on a neighbouring pod or on the
  bucket's wall is what spoils it; grasps that go down without touching anything nearly always work.
- No dish fell over. In one layout a spoon shifted in the basket. In earlier runs plates rolled up to 17 cm
  along their slot in the simple rack, still upright.
- A whole routine takes 7 to 11 minutes of simulated time.
- After the loading task (one dinner plate), both robots started the machine in the same simulation (one run each,
  with slightly earlier code).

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

With `scene.WORKING` the racks roll at 15 N instead of 25 N. `scene.BUCKET = False` leaves the pods out.

## How it works

- Each step is written as what the *thing* does (door angle, rack position), which gives the hand's path.
  `motions.Mover.find` looks for a base position and arm poses that follow it without hitting anything and
  within the joints' torque (up to 92% for racks and door), and OMPL plans the arm's way there.
- Racks and the door need more force than the arms give comfortably, so where possible the arm holds still
  and the **base** pushes or pulls, facing the counter and driving straight.
- The realistic door is too long to reach over. There the robot stands **beside** the open door, uses the
  rack's side end, and lifts the door by its corner, in stages: the door's springs hold it in between.
- After a miss in the bucket it stirs the pods with closed fingers, then tries another.

## What is assumed

Positions come from the simulator, not cameras. None of these were measured on a real machine
(all are constants in `sim/dish_unloading/dish_unloading/working_dishwasher.py`):

- racks 15 N to roll; door 6 kg, springs carry 75% of it, friction holds the rest
- latch: a 22 to 26 N push near the top closes it, 44 to 50 N at the handle opens it
- detergent lid of the sliding kind (many machines have a flap), 15 N to click
- start button on the **front**. The machine the realistic model is drawn from has hidden controls on the
  door's top edge, which can't be reached with the door shut; such a machine would need the button pressed
  first and the door shut within a few seconds.
- pods are rigid blocks of 42 x 38 x 19 mm, 18 g
- the gripper can be commanded past closed, so that it presses with its full 40 N on thin wires and handles

## Later

- Picking up a pod that was dropped on the door.
- Real pods: soft, slippery when wet, and they burst. The fingers here press with about 2.5 N; what a real pod
  takes isn't known yet.
- Snapping open the lid of the pods' container (probably one hand holding, one opening).
- A detergent lid that is still stuck shut after a run.
- Other machines: flap lids, controls on the top edge, third racks.
