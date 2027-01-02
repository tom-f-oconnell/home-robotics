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

## Where the numbers come from

- **Kept because chores count on them:** joint names, zeros, ranges, the reach from the wrist to the fingertips (190 and 72 mm), heights. These say what the robot does, not what its parts look like.
- **Chosen here:** the lengths of the arm from whole pieces of bought profile and the reach that shelves and dishwasher racks need; outsides from the bought parts inside.
- **Bought parts:** servo 45.2 x 24.7 x 35 mm, 55 g, 30 kg·cm stalled and 10 rated at 12 V ([data sheet](https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf), [Seeed](https://files.seeedstudio.com/Bazaar/product_pdf/108090003.pdf)). The older model used 35 kg·cm.
- **Not used:** AhaRobot's CAD, meshes or pictures of its parts.
