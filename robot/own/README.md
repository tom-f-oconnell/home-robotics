# Our own robot: the sizes its parts share

> **Experimental, at your own risk.** Nobody has built this, tested it under load or checked it for safety, and a robot can badly hurt people and animals. No warranty: [license](../../README.md#license).

The robot is being redrawn so that it needs none of AhaRobot's files. Its parts are designed side by side and meet at the numbers in [`sizes.toml`](sizes.toml):
places of the joints, their zeros and ranges, where each part bolts to the next, outsides, and weights. Nothing here has been built.

| Part | Folder | `by` |
| --- | --- | --- |
| Base, mast, lifts, head | [`robot/cad/mast`](../cad/mast) | `base` |
| Arms, from the lift's carriage to the wrist's turning face | `robot/cad/arm` | `arms` |
| Hands, from the wrist's face on | `robot/cad/belt_hand` | `hands` |
| Simulation model, and what stored poses count on | this folder | `model` |

**Rules:** each number has one owner (`by`), who changes it here when the drawing changes. Read the file again before you rely on a number of somebody else's.

```python
from robot.own import sizes          # or: sys.path to this folder, import sizes
sizes.arm.upper                      # 300.0
sizes.shoulder("l")                  # (x, y, z) of the left shoulder's axis at the lift's lowest place, mm
```

`python robot/own/sizes.py` prints every number that several parts add up to, and complains if they don't fit.

## The chain, from the floor to the fingertips

All joint names are the same as before, so that chores, planning and the phone app work with any robot.

| Joint | Turns or slides | At 0 |
| --- | --- | --- |
| `joint_r1`, `l1` | the lift, straight up | carriage at its lowest place |
| `2`, shoulder | about a vertical axis, positive to the robot's left | upper arm points outwards, 10.6 degrees forwards of that |
| `3`, elbow | about a vertical axis, positive to the left | forearm points straight ahead (with the shoulder at 0) |
| `4`, wrist turns | about a vertical axis below the forearm's end, **positive to the robot's right** | right hand points ahead; the **left one backwards**, so a mirrored pose has `l4 = pi - r4`, or so |
| `5`, wrist bends | about a level axis across the hand | hand level |
| `6`, hand rolls | about the hand's own long axis | fingers open sideways and sit below the axis, the camera above them |
| `7r`, `7l` | the two fingers, along the line they open | closed |
| `joint_head_pan`, `tilt` | turn and nod | ahead, 55 degrees down |

The axes of joints 4, 5 and 6 cross in one point, the wrist's middle.

## The simulated robot

[`model.py`](model.py) builds it from boxes, rods and a few corner lists, with the base's shapes from [`robot/cad/mast`](../cad/mast) and the hand from [`robot/cad/belt_hand`](../cad/belt_hand).
The arms' shapes are stand-ins until `robot/cad/arm` has its own. It has the names of joints, motors, cameras and bodies that the chores use.

- As a robot of its own: `--robot own`, or `own_tray` with the tray, in everything that takes the names in [`variants.py`](../aharobot/variants.py).
- In place of `tall_onepost` everywhere, sizes written into the chores included: `HOMEBOT_OWN=1`. **Not the default yet:** the chores are being compared on both first.
- `python robot/own/model.py` prints its weight and which of its parts can get in each other's way.

**Estimated, not measured:** position gains, damping and rotor inertia of the motors, friction of the fingers (1.5, rubbery pads), and every weight marked as a budget.

**What the first runs showed:**

- **The wrist's bend motor is the weakest link.** With the arm stretched out level the robot holds 1.3 kg (2.9 lb), not the 1.5 kg (3.3 lb) asked for: the hand is heavier than the earlier one (0.48 kg, 1.1 lb, against 0.27 kg, 0.6 lb), and the
  motor gives 2.94 N·m by its data sheet where the earlier model assumed 3.4. `python robot/aharobot/check_model.py --robot own`
- **The point between the fingers is 15 mm behind their tips** on every hand, and `variants.FINGER_X` says where the middle of their width is. Chores take both from there.

## Why two lifts

One motor for both arms would be cheaper. Read from the chores' code and a few recorded runs, without simulating it:

| One lift for both, and | What is lost |
| --- | --- |
| the left arm stays on its 45 cm post | Everything that two level hands do to one thing: the flexible sheet of the print bed, moving a chair, folding laundry, a garment laid into a drawer with two hands, big bowls |
| no post, both arms level | The high shelves: shoulders end at 1.74 m instead of 2.19 m. Dishes go to shelves at 1.55 and 1.83 m, which were chosen for the high arm |

Chores that use one hand at a time need neither, but the idle arm would rise and fall with the working one and have to stay clear of everything at each height.

## Where the numbers come from

- **Kept because chores count on them:** joint names, zeros, ranges, the reach from the wrist to the point between the fingers (195 and 72 mm; the tips are 15 mm further), heights. These say what the robot does, not what its parts look like.
- **Chosen here:** the lengths of the arm from whole pieces of bought profile and the reach that shelves and dishwasher racks need; outsides from the bought parts inside.
- **Bought parts:** servo 45.2 x 24.7 x 35 mm, 55 g, 30 kg·cm stalled and 10 rated at 12 V ([data sheet](https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf), [Seeed](https://files.seeedstudio.com/Bazaar/product_pdf/108090003.pdf)). The older model used 35 kg·cm.
- **Not used:** AhaRobot's CAD, meshes or pictures of its parts.
