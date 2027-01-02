# The robot calibrates its own arms

Small errors in how the arms are put together put the hand 9 to 16 mm beside where the robot takes it to be. Chores by camera fail then ([stress test](../../sim/stress/README.md)). `arm_calibration.py` lets the robot find these errors by itself. Simulation only.

**Result,** finger covers and finger washing by camera, six layouts each, with every joint's zero 1 degree off (1 sigma), 0.5 degrees of play in each gearbox, a mount that lets the hand hang 2.5 mm with the arm stretched sideways, and the camera 3 mm and 0.3 degrees off:

| | Covers | Washing | Hand off by, middle | 9 in 10 within |
| --- | --- | --- | --- | --- |
| A perfect arm | 6 of 6 | 6 of 6 | | |
| Not calibrated | 0 of 6 | 0 of 6 | 9 to 16 mm | 15 to 24 mm |
| Calibrated | 5 of 6 | 6 of 6 | 1.6 mm | 3.2 mm |
| Calibrated, and the two servos of each shoulder and elbow set against each other | 6 of 6 | 6 of 6 | 1.0 mm | 1.7 mm |

The one failure: a cover came off 15 mm beside its place in the rack.

## What it does

1. Each hand carries five printed AprilTags, 24 mm wide.
2. The robot moves each arm to about 18 poses, past its own body, and takes a picture with the head camera at each. It picks the poses that tell it the most.
3. It works out everything at once: the zeros of ten joints, how far each mount gives, and where the camera sits.
4. It goes to up to 4 more poses per arm and compares. If the hand is over 5 mm off there, it keeps nothing.

The chores already learned the camera's place from the robot's own arms. With a wrong arm that came out wrong too, so this now replaces it.

## How long and how often

- **Calibrating: about 2.5 minutes** of robot time, plus the computing. In the open, with nothing within the arms' reach.
- **Checking: 50 seconds** (`still_good`), three to four poses per arm. On two simulated robots it gave 1.4 to 1.8 mm as calibrated, 1.8 and 3.1 mm with the elbow a further 0.5 degrees off, 4.7 and 4.9 mm at 1 degree, and about 10 mm at 2 degrees.
- **My suggestion:** calibrate after building the arm, after replacing a servo or horn, and after a hard knock. Check once a day before the first chore, and calibrate again above 4 mm. Nothing here tells how fast a real arm drifts, so start with daily checks and stretch them if the numbers stay put.

## What it needs on the real robot

- **The tags' holders** are [drawn, with print files](../cad/README.md#markers-on-the-hands), two a hand. `FACES` is where they put the tags. They may be up to about 0.5 mm and 0.5 degrees off.
  The table above is from before the holders were drawn, with the tags further out. Since then, without the paired servos set against each other:

  | | Covers | Washing | Hand off by, middle |
  | --- | --- | --- | --- |
  | Tags where the holders put them | 3 of 3 | 5 of 6 | 1.3 to 2.2 mm |
  | Holders in the robot model too, layouts 1 to 4 | 3 of 4 | 4 of 4 | 1.6 to 2.2 mm |

  The two failures: a hand not dried all over after a finger touched the wash station, and a cover that came off 10 cm beside its place in the rack, on the robot with the largest error left (2.2 mm). So about 1 run in 10 still fails after calibrating (26 of 29 in all worked), and both chores have little room beyond 2 mm. Setting the paired servos against each other is worth doing; it hasn't been rerun with the holders.
- **The servo driver** has to send the lift a little higher when the arm reaches out, as `Belief` does here.
- **Setting the paired servos against each other** isn't in the robot's code. In simulation it is assumed to leave 0.05 degrees of play. It costs gear wear ([Robonine's experience](https://dev.to/robonine/development-of-a-budget-6dof-manipulator-3nhg)).

## What is left out

Bending of the arm's own links, a lift that isn't straight, lens distortion, errors in the head's two joints, and play that changes side when something pushes on the hand. The mount is simulated the way the routine assumes it gives (in proportion to the arm's weight and reach), so a real one will leave somewhat more.

## Running it

```
python robot/vision/arm_calibration.py --out arm.json
HOMEBOT_ARM=arm.json HOMEBOT_EYES=1 python ...        # a chore by camera that uses it
python sim/stress/faults.py '{"joints": 1, "play": 0.5, "sag": 2.5}' robot/vision/arm_calibration.py --seed 1 --knocks 1 2
python sim/stress/sweep.py run --out out.jsonl --chores covers_cam wash_cam --faults joints=1+play=0.5+sag=2.5+calibrated=1 --seeds 1 2 --jobs 2
```
