# CAD and pictures

| File | What |
| --- | --- |
| `pitch_arm.py`, `params.toml` | Concept CAD ([build123d](https://github.com/gumyr/build123d), [cad-build](https://github.com/tom-f-oconnell/cad-build)) of the swinging arms of modification 2. Writes `robot/aharobot/meshes/pitch/`, which the simulation shows |
| `tray.py` | The [carrying tray](../../sim/carrying_tray/README.md): parts, cut list, weight and `docs/img/tray_drawing.png`, with the simulated tray's sizes |
| [`handheld/`](handheld/README.md) | Printed handle and trigger for using the gripper by hand: print files, tags, assembly steps, screw list |
| [`rear_axle/`](rear_axle/README.md) | Brackets for the optional pivoting rear axle: cutting files, drawing, screw list, assembly steps, fit and strength checks |
| `base_layout.py`, `balance.py` | [What sits in the base](../../docs/base-layout.md): battery, weight plates and electronics, their mount, fit checks, and how steep a slope the robot stands on |
| `robot_base.py` | Pictures of the complete robot and its base |
| `reach.py`, `reach.json` | Searches for the deepest each robot's hand gets onto two high shelves. Robots, lift length and shelf heights are options |
| `render.py` | The README's robot pictures ([cad-render](https://github.com/tom-f-oconnell/cad-render)), from the simulated models. No GPU or display needed |

```bash
pip install -r robot/cad/requirements.txt
python -m robot.cad.pitch_arm && python robot/aharobot/build_pitch_arm.py   # after a change to the arm
python -m robot.cad.reach                                                   # after a change to a robot or the shelves, 3 min
python -m robot.cad.robot_base                                              # docs/img/robot_base*, 15 s
python -m robot.cad.render                                                  # docs/img/robot_*, about 30 s
```

cad-render draws the pictures and the simple animation. Clips of a task being simulated
(contact, cloth, many frames) still use MuJoCo's own renderer.

The arm is a concept for looks and size, not parts to print: nothing is designed for load.
Link lengths come from `build_pitch_arm.py`, motor sizes are published ones, brackets are
estimates. Two things showed up while drawing it:

- The simulated shoulder has its yaw and pitch axes crossing at one point, and lets the
  upper arm swing 100 degrees both up and down. With a yaw motor right below (as drawn) the
  arm would hit the motor before it hangs straight down. A real one needs an offset between
  the axes, or less downward travel. The simulation doesn't model this.
- The shoulder's motor doesn't fit beside the column, so it is drawn inside the upper arm,
  8.5 cm out, walking round a fixed pulley. The simulation puts its 0.36 kg at the shoulder.
