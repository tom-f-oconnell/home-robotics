# For agents working here

Simulated household chores for a low-cost robot with two arms on a lift. Everything here has run only in simulation.

**Developing a new task?** Follow [developing_a_new_task.md](docs/new_tasks/developing_a_new_task.md), and look in [reusable_parts.md](docs/new_tasks/reusable_parts.md) before writing anything new.
Work that was already going keeps its own way; only the rules below apply to it.

## Where things are

| Folder | What |
| --- | --- |
| `robot/aharobot` | The robot, its control, planning and checks. `variants.py` has every version by name |
| `robot/own` | Sizes that the parts of our own robot share, to replace AhaRobot's. Design its parts without opening AhaRobot's CAD, meshes or pictures |
| `robot/vision` | Cameras, and finding things in pictures |
| `homebot` | Skills, tasks as lists of skills, scenes, checks. The usual place for a new chore |
| `homebot/app`, `app` | The phone app's hub, and the app itself (Flutter). `homebot/control.py` is the link to a running chore |
| `sim/CHORE` | Older chores as scripts, and the scenes of homebot tasks. Each README has the results and what is assumed |
| `sim/household`, `sim/rooms` | Things and rooms for any scene |
| `docs/new_tasks` | One page per newer chore: results, lessons, what is faked |

## Rules

- Work on `tall_onepost`. Other robots only where the user asks.
- Commit to `main`, no pull requests. Fetch first: others push there too.
- Two parts of the robot touching fails a run. Never loosen a check to make a run pass: say what was changed and why.
- Report what was measured, on how many layouts, and what the simulator did for the robot.
- **Docs are for any reader:** write "the user", no names, nothing about what somebody owns. Give lb after kg and lbf after N (`python tools/us_units.py --fix`). Link new pages from `docs/README.md`.
- **Pets in docs:** write "pet", not "cat", except in the litter box and wand play, and where a figure was only worked out for a cat (then say so). Never "the cat" or "the pet", since not every reader
  has one: "a pet", "pets", or "the simulated cat" for the one in the simulator. Names of files, folders and code stay.
- The repository is public: no keys, addresses or transcripts.
- **Borrowed files, models or training data** go into [NOTICES.md](NOTICES.md) with their license, read at the source. Take nothing that forbids commercial use.

## Running

- `pip install -r requirements.txt`, and on a computer without a screen `apt-get install libegl1 libgl1-mesa-dri` and `export MUJOCO_GL=egl`.
- While working, run only the tests of what changed: `python -m pytest -q tests/test_X.py`. Before pushing, run all of them once.
- A homebot task: `python -m homebot.run TASK --robot tall_onepost --candidates --seeds 0`. Many layouts: `tools/batch.py`. `HOMEBOT_VIDEO=0` skips the videos, which without a GPU take most of the time; failures in a batch still get clips.
- The GPU is only needed for cloth, and is shared. Ask before stopping a job that isn't yours.

## Traps in the simulators

- **Held things creep out of closed fingers** unless MuJoCo's `noslip_iterations` is about 10.
- **Shapes are simplified** to their convex hull: a mug is solid unless built from pieces. The arms are built from pieces, within about 15 mm of the real surface.
- **The base can slide sideways.** The real one can't. `homebot/nav.py` and `together.py` only use what it can do.
- **A bare speed command of zero doesn't hold the base.** `Controller` does.
- **Both fingers share the gripper's 40 N (9 lbf):** 20 N (4.5 lbf) each.
- **The robot knows its joints exactly,** the real one to perhaps 0.5 degrees, or 7 mm at the hand.
- **Same seed, same grasp:** check that layouts really differ, and that a changed setting took effect.
- **Cloth:** layers pass through each other if the step is too coarse, stretch too easily and start sliding late. Test the cloth alone first.
- **Sleeping objects** can hang in the air. Wake them before judging.
