# Running the handheld gripper

The program for the [handheld gripper](../cad/handheld/README.md): squeezing the trigger closes the gripper, never harder than a set force, and
a button starts and stops a recording. **It has only run against simulated servos**, which speak the real servo's protocol.

## Set up once

1. Put [`bridge/bridge.ino`](bridge/bridge.ino) on the Waveshare servo driver with the Arduino IDE (board "ESP32 Dev Module"). It passes the PC's commands on to the servos.
   Waveshare's own program has a "Start Serial Forwarding" button that should do the same, but their page doesn't say whether it survives a restart.
2. Put [`button/button.ino`](button/button.ino) on the other ESP32 board, and wire the button between GPIO 4 and GND. Or skip it and use the Enter key.
3. Number the servos, with only one on the cable at a time: 1 for the gripper, 2 for the trigger.

```bash
pip install pyserial                                             # with load cells and camera also: numpy matplotlib opencv-python imageio imageio-ffmpeg
python -m robot.handheld.gripper --port /dev/ttyUSB0 number 1     # with only the gripper's servo connected
python -m robot.handheld.gripper --port /dev/ttyUSB0 number 2     # with only the trigger's
python -m robot.handheld.gripper --port /dev/ttyUSB0 set-up       # asks for the fingers and the trigger to be moved by hand
```

`set-up` checks that the gripper opens about 12 cm and that neither servo passes its zero. Run it again after taking the gripper apart.

## Run

```bash
python -m robot.handheld.gripper --port /dev/ttyUSB0 run --force 20 --button /dev/ttyUSB1 --out bowls
```

- **Force:** in newtons a finger, 20 (4.5 lbf) unless told otherwise, and 40 (9 lbf) at most. At full power the servo could push about 109 N (25 lbf) with each finger, and the small carriages are
  only rated for about 44 N (10 lbf) there. The setting ignores friction, so [check it with a scale](../cad/handheld/bowl_test.md#before-the-bowls).
- **Above 25 N (5.6 lbf) only briefly:** after 10 s the grip drops to 25 N (5.6 lbf), and the full force is back once the gripper has let go. At 40 N (9 lbf) the servo gives about
  11 kg·cm, a little over the [10 kg·cm it is rated for](https://www.seeedstudio.com/STS3215-30KG-Serial-Servo-p-6340.html). The 10 s are a guess: no figure turned up for how fast it heats.
- **Recording:** one CSV file each, with trigger, opening, force, current and temperature about 50 times a second. Type text and press Enter to add a note, such as "white bowl, wet, slipped".
  Times are the PC's clock, to match with camera pictures later. For camera and force as well, see below.
- **With load cells and the wrist camera:** add `--cells /dev/ttyUSB1 --camera 0`, with [`cells/cells.ino`](cells/cells.ino) on the button's ESP32. Each recording is then a folder in the same form as
  the robot's [practice recordings](../../homebot/practice), and `python -m robot.handheld.align` lines it up in time and marks likely slips. Setup and steps: [the bowl test's addendum](../cad/handheld/bowl_test.md#optional-addendum-load-cells-and-lined-up-recordings).
- **Ctrl-C switches the motor off,** so put down what the gripper holds first.
- **When the servo gets hot** (65 °C), it grips at half force until it has cooled to 55 °C.
- **If the cable comes loose,** the servo keeps gripping at the set force. Unplug the 12 V supply to release it.

With the [wider hand's](../cad/handheld/bowl_test.md#what-carries-over-to-the-robot) racks and gear, use `set-up --hand wide`.

Test: `python -m pytest tests/test_handheld_gripper.py tests/test_handheld_cells.py tests/test_handheld_align.py tests/test_cells_sketch.py`
