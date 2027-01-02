# What is ours and what is borrowed

The project's own work is under the [GNU AGPL, version 3](LICENSE) only ([details](README.md#license)). The parts below come from others or are derived
from their work, and stay under their own terms. Checked on 2027-01-02.

## AhaRobot: no commercial use

[AhaRobot's hardware files](https://github.com/hilookas/astra_hardwares), by Haiqin Cui, Yifu Yuan, Yan Zheng and Jianye Hao (Tianjin University), are under the
GPL 3.0 ([text](robot/aharobot/LICENSE.upstream)) with restrictions that their README adds. In its words: "You may not use the material for commercial purposes",
"Modifications must also prohibit commercial use", and no commercial use "including but not limited to selling products based on this project".

**These files are derived from theirs and stay under exactly those terms.** They were changed here, from 2026-12-28 on:

| Files | What was changed |
| --- | --- |
| `robot/aharobot/meshes/visual/` | Their meshes with fewer triangles |
| `robot/aharobot/meshes/collision/` | Convex pieces cut from those |
| `robot/aharobot/aharobot.xml`, `aharobot.urdf`, `scene.xml` | Their robot description, with motors, limits, cameras, collision shapes and a moving base added |
| `robot/aharobot/aharobot_pitch.xml`, `aharobot_pitch_noyaw.xml` | The same with other arms |
| Pictures and clips that show the robot or its gripper, in `docs/` | Drawn from those models or from their CAD |

Models that the scripts make from these (`variants.py`, `build_model.py`) are under those terms too.

**Written for AhaRobot, but not copied from it.** These are our own code and CAD, under the AGPL. They fit AhaRobot's robot, so they contain sizes that were measured
in its CAD, such as the places of screw holes, but none of its shapes:

- `robot/cad/handheld/`: `build.py`, `pads.py`, `wide_hand.py`, `hand_tags.py`, `light_arm.py`, with their print files. `force_block.py` and `bowl_stand.py` don't depend on AhaRobot
- `robot/cad/`: `arm_sensor.py` and `arm_sensor/`, `rear_axle/old_frame.py`, `base_layout.py`, `tray.py`, `safety.py`
- `robot/aharobot/`: all `.py` files, and `meshes/pitch/`, our drawing of other arms
- `sim/base_rolling/wheeled.py`, and a few numbers from AhaRobot's control programs in `sim/dishwasher_loading/dishwasher_loading/aharobot_loading.py` and `sim/safety/lift_drop.py`

Using them together with AhaRobot's parts or files is still bound by AhaRobot's terms. Nothing of its control software or firmware is in this repository.

## Other work kept in this repository

All of these allow commercial use. The CC BY ones need their makers named. The Apache and Flutter license texts are in [`licenses/`](licenses).

| Files | From | Terms |
| --- | --- | --- |
| `sim/dish_unloading/dish_unloading/assets/rack_067.json` | Wires and tines traced as straight pieces from Dishwasher067, by Lightwheel and the [RoboCasa](https://github.com/robocasa/robocasa) team | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by RoboCasa's own page. The [copy](https://huggingface.co/datasets/IIFAN/robocasa365-lightwheel-fixtures) it was made from says Apache 2.0 |
| `robot/vision/garment_points.onnx` | Our network, trained on outlines of garments from [FoldNet](https://huggingface.co/datasets/Bowie375/FoldNet) by Yuxing Chen, Bowen Xiao and He Wang | Our work under the AGPL; the garments are CC BY 4.0 |
| `robot/vision/floor_kind.npz` | Our classifier, trained on [MatSynth](https://huggingface.co/datasets/gvecchio/MatSynth)'s CC0 pictures as described by CLIP | Our work under the AGPL; the pictures are CC0 |
| `sim/rooms/materials/` | Shrunk pictures from ambientCG, TextureCan, cgbookcase and ShareTextures, by way of MatSynth | CC0 |
| `sim/laundry_folding/lehome_points.json`, and garment names, thresholds and joint frames in `garments.py` and `lehome_grasps.py` there | [LeHome](https://github.com/lehome-official/lehome-challenge) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| `app/fonts/` | Roboto, Google | Apache 2.0 |
| Starter files and icon in `app/android`, `app/ios`, `app/linux` and `app/web` | [Flutter](https://github.com/flutter/flutter/blob/master/LICENSE), copyright 2014 The Flutter Authors | BSD 3-clause. The icon is still Flutter's logo, a Google trademark |
| Pictures of dishes, kitchens and garments in `docs/` | Made with the downloads in the next table | Theirs, as listed there |

## Downloaded when something runs, not kept here

| What | Terms |
| --- | --- |
| Dishes: [Google Scanned Objects](https://github.com/kevinzakka/mujoco_scanned_objects) (Google Research), [YCB](https://www.ycbbenchmarks.com/), [NVIDIA's kitchen objects](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF) | CC BY 4.0 |
| Kitchens and the dishwasher from RoboCasa; garments from FoldNet | CC BY 4.0 |
| Garments and recordings from LeHome | Apache 2.0 |
| [Houses and things from MolmoSpaces](https://huggingface.co/datasets/allenai/molmospaces) (Allen Institute for AI) | CC BY 4.0, except the Objaverse things: each has its own maker's license, **some of them non-commercial** |
| Detectors: OWLv2 and SlimSAM (Apache 2.0), CLIP (MIT), [YOLOv6](https://github.com/meituan/YOLOv6) on the OAK-D | YOLOv6 is GPL 3.0 |
| [GraspGen-X](https://github.com/NVlabs/GraspGenX) | Code Apache 2.0, weights NVIDIA Open Model License |

## Programs it uses

MuJoCo, Newton, OpenCV, build123d and RTAB-Map are installed separately, mostly under the Apache, BSD or MIT licenses, which all go together with the AGPL.
`zeroconf` is LGPL 2.1 or later, and ODrive's firmware for the wheel motors is MIT. Isaac Sim, for one optional route, has NVIDIA's own terms.
