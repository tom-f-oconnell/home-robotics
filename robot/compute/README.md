# Where the robot's thinking runs

The robot can be built with either of two computers. The chores' code is the same for both; only where the heavy parts run changes.

| | Raspberry Pi 4 with a helper | Jetson Orin Nano Super, 8 GB |
| --- | --- | --- |
| On the robot | Motors, camera, watching for pets, short plans. Needs 4 GB: with less it can't look for dishes alone, and holds still until the helper is back | Everything |
| On the home network | A desktop with a graphics card of 6 GB or more, switched on while the robot works | Nothing needed. A desktop helps if there is one |
| Price | about $150 with its converter, card and case, [parts](../../BUYING_GUIDE.md#the-robots-computer) | about $450 |
| Without the network | Carries on alone: a 37 minute dish load takes about an hour (est.) | No change |

A newer Pi works the same way, and faster. [What was measured](#what-was-measured) says how the two compare on a chore.

## Setting up the Pi

Flash the **64-bit Raspberry Pi OS based on Debian Trixie** (the current one; Lite is enough), because its Python is 3.13 and every package has a ready-made build for that. Then, on the Pi:

```bash
curl -fsSLO https://raw.githubusercontent.com/tom-f-oconnell/home-robotics/main/robot/compute/setup_pi.sh
bash setup_pi.sh
```

[It](setup_pi.sh) says what it will change before it starts, installs [packages in checked versions](requirements-pi.txt), and ends with what works. It can be run again at any time; `--check` only checks. It hasn't run on a real Pi yet.

## Setting up the helper

**With Docker,** on Linux or Windows. It brings the newest code at every start, so restart it when the robot gets new code:

```bash
git clone --depth 1 https://github.com/tom-f-oconnell/home-robotics && docker build -t homebot-helper home-robotics/robot/compute/docker
# Linux
docker run -it --rm --network host -v homebot-helper:/key homebot-helper --pair
# Windows, with this computer's address in the home network (ipconfig shows it)
docker run -it --rm -p 7410:7410 -p 7411:7411 -v homebot-helper:/key homebot-helper --pair --at 192.168.1.30
```

`--pair` shows a QR code for 2 minutes: scan it in the phone app, under **Helper and connection**. After that, start it without `--pair`. The image uses the processor only, not the graphics card yet.

**Without Docker,** both computers need this repository at the same commit, the same Python version (3.13, say) and the same MuJoCo version; the helper refuses to work otherwise and says why.

```bash
# on the desktop, once: shows the QR code, then goes on working
python robot/compute/helper.py --pair
# on the desktop, whenever the robot works. --nice 10 lets the desktop's other programs go first
python robot/compute/helper.py --nice 10
```

**Without the app:** `--make-key` instead of `--pair`, and copy the file it names to the same place on the robot. Then on the robot:

```bash
export HOMEBOT_HELPER=desktop:7410  HOMEBOT_SLOW=5   # a Pi 4; 2 for a Pi 5
```

| Setting | Meaning |
| --- | --- |
| `HOMEBOT_HELPER` | `name:port` of the helper; `local` to use the robot's own other cores (the Jetson); empty for one thing after another, as in the simulations so far |
| `HOMEBOT_WORKERS` | How many searches to run side by side (4) |
| `HOMEBOT_SLOW` | How many times as long as on a desktop a search on this computer may take: 5 on a Pi 4, 2 on a Pi 5 or the Jetson. From 3 up, the watch for pets also uses smaller head pictures |
| `HOMEBOT_CAT_WATCH` | How the robot watches for pets: `oakd`, `pi` or empty, [see below](#watching-for-the-cat). If it isn't set: `pi` when `HOMEBOT_SLOW` is 3 or more, otherwise empty |
| `HOMEBOT_HELPER_KEY` | Where the key is, if not in `~/.config/home-robotics/helper.key` |

**Safety of the helper itself.** Whoever has the key can run any program on the desktop, so keep it private, and don't open the port to the internet. Every message is encrypted and checked against the key.

## What runs where

| Job | Where | Why |
| --- | --- | --- |
| Emergency stop, bump switches, stopping when the computer hangs | The ESP32s, [never the computer](../../docs/safety.md) | Must work with everything else dead |
| Motor commands, arm and wheel control, putting a dish down | Always on the robot | Must go on without Wi-Fi |
| Watching for pets | Always on the robot, and inside the OAK-D if it has one ([how](#watching-for-the-cat)) | The same, and it can't wait |
| Depth from the head camera | The OAK-D itself | It has a chip for it. With two plain USB cameras instead, the robot's computer needs about 3 s a picture on a Pi 4 (est.) |
| Moving an arm round things | Helper, or the robot if that's quicker | Short, asked for often |
| Where to stand, where a glass fits in the rack | Helper, several at once | Seconds to a minute of searching |
| Finding dishes in a picture | Helper | The vision models need a graphics chip, and 3 GB of memory |
| Learning a new chore with a language model | A desktop or the cloud, [as before](../../docs/task-learning.md#where-things-run) | Not needed while the robot works |

## Keeping the robot moving

- **It thinks ahead.** After taking a picture, the robot drives on while the helper works on it. When it looks along the counter, the first stretches are ready before the last picture is taken.
- **Side by side.** Searches that used to run one after another (ten places for a glass) run at once. The first good one in the same order is taken, so the result doesn't change.
- **The kitchen is sent once**, about 30 MB. After that a question is about 60 kB, and a picture 4 MB. Pictures aren't squeezed harder because that put one knife in 25 dishes 27 mm off.
- **If the helper is silent for 1.5 to 2.5 s**, the robot starts on the job itself and takes whichever answer comes first. It reconnects by itself.

Put down safely: an answer that never comes can't leave the robot stuck with a dish in its hand, because it can always work out the same thing alone.

To make another slow function run there, put `@job()` on it ([farm.py](farm.py) explains how). It must depend only on what it's given and move nothing.

## What was measured

**No Pi, Jetson or mini PC has been tried.** One simulated chore, loading ten dishes found by camera, was recorded with every search and its time. It was then replayed for each computer,
with speeds scaled from published benchmarks. Only the differences between rows are worth much. The robot moves for 34 of these minutes.

| Computer | Whole load | Standing still to think | Pauses over 1 s | Longest |
| --- | --- | --- | --- | --- |
| Jetson alone | 36.7 min | 7% | 16 | 24 s |
| Pi 4 and desktop, good Wi-Fi | 37.3 min | 9% | 16 | 24 s |
| Same, slow Wi-Fi (1.5 MB/s, 50 ms) | 38.0 min | 11% | 17 | 24 s |
| Same, Wi-Fi gone for 10 s every 2 min | 37.6 min | 10% | 17 | 24 s |
| Same, bad Wi-Fi (1 MB/s, 100 ms, gone for 15 s every minute) | 40.0 min | 17% | 25 | 36 s |
| Pi 4 alone | 58 min | 71% | 35 | 210 s |
| Pi 4 that expects a helper, but no Wi-Fi | 65 min | 92% | 35 | 295 s |
| Pi 5 and desktop | 36.0 min | 5% | 15 | 15 s |
| Pi 5 alone | 40.5 min | 19% | 32 | 33 s |
| Used mini PC (i5-8500T) alone | 35.7 min | 4% | 16 | 14 s |

The percentages are of the moving time.

- **A second load agrees:** nine other dishes and places, all nine loaded with the helper, 32.4 min on a Jetson, 32.9 with a Pi 4 and desktop, 52 with a Pi 4 alone.
- **Ordinary looks and moves cost at most about 1.5 s.** The pauses of 10 to 24 s, about five a load, come when it works out where a glass or mug fits in the rack. They are as long on the Jetson, because that search runs on the processor and not on the graphics chip.
- **If a Pi 4 is slower than assumed** (7 times slower than the recording computer instead of 5), the load with a desktop takes 38.4 min.
- **Real runs with a helper, simulated robot:** with good Wi-Fi, all ten dishes of this load were put in by camera (10 of 10 without a helper too). With exact dish positions over a connection that dropped for 12 s every 40 s, with the helper switched off for good while a glass was in the hand, 5 of 6 dishes were loaded. The sixth, a glass, fell over in the same run without a helper too.
- **Watching for pets:** [below](#watching-for-the-cat).

To measure a real Pi: [set it up](#setting-up-the-pi), then run `sim/compute/speed_test.py`. To repeat the table: [trace.py](../../sim/compute/trace.py) records a chore, [replay.py](../../sim/compute/replay.py) replays it.

<a id="watching-for-the-cat"></a>

## Watching for pets

**Only tried with cats:** every test and figure here is for a made-up cat, or photos of real ones. The OAK-D's detector also knows dogs, but nobody has checked how well it finds them.

The robot can look for pets in three ways, chosen with `HOMEBOT_CAT_WATCH`. **Use `oakd` on both computers if the robot has an OAK-D**, on the Jetson too: it knows soonest and leaves the processor alone.

| | `oakd`: the OAK-D finds pets | Empty: Jetson without it | `pi`: Pi 4 without it |
| --- | --- | --- | --- |
| How | A trained detector inside the camera, and the map comparison beside it | Compares every picture with the map | The same, with smaller pictures |
| Looks a second | 10, and 5 each through the front and rear base cameras | 5 | 2 |
| From light to answer: usual, 1 in 20 | 0.11 s, 0.15 s | 0.21 s, 0.31 s | 0.4 s, 0.63 s |
| Age of the last sighting just before the next: usual, 1 in 20 | 0.24 s, 0.35 s | 0.46 s, 0.71 s | 0.98 s, 1.6 s |
| A cat comes into view until it counts, which takes two looks: usual, 1 in 20 | 0.3 s, 0.6 s | 0.6 s, 1.2 s | 1.3 s, 2.6 s |
| Knew where the simulated cat was to 50 cm, with it within 1 m (simulated, 6 layouts) | 71% | 56% | 36% |

The times are estimates by [cat_delay.py](../../sim/compute/cat_delay.py), which lists each step and where its figure comes from, for a robot that is also busy planning. They end when the robot has decided; [the safety plan](../../docs/safety.md) has the motors.

**Two rules for the real robot's software.** Each camera's watch runs as a program of its own, and planning runs at a lower priority (`nice 10`). With every core planning at the same priority, a comparison took twice as long; at a lower one, 15% longer for the head camera.

**Is that fast enough?** For driving, yes, with [the cover and its switches](../../docs/safety.md), and with answers arriving as late as the worst estimate (0.25, 0.35 and 0.70 s). Two tests in simulation, counting only what the robot does and not a cat running into it or jumping on it:

- **A cat suddenly sits in front of the driving robot**, 30 to 80 cm from its edge (12 times each). It stopped in time every time with `oakd` and `pi`. With the Jetson's map comparison it touched it twice, with at most 2.3 N (0.5 lbf). With the switches alone and no looking at all, at 0.2 m/s, it touched it every time and pushed with at most 3 N (0.7 lbf).
- **A minute of driving with a cat that keeps walking up** (6 layouts each). The robot never pushed it with more than 4.3 N (1 lbf).

It works even at 2 looks a second because the base creeps at 0.1 m/s whenever it doesn't know where a pet is. In those tests the simulated cat could slide away; the safety plan has the forces on one held against a wall.

**For hands, no, not without the OAK-D.** A `pi` watch can need 2.6 s to notice a cat that walks up, and nothing on the hands feels a paw. So without an OAK-D, don't play with a cat, and carry knives or work near the floor only with pets shut out of the room.

None of this has run on a real OAK-D, Pi or Jetson. The simulated cat is made up, and so are the detector's hits and misses: as often as it missed real cats of that size in photos, for about a second at a time.

**Can the OAK-D do this beside the depth?** Probably. Its maker lists 64 looks a second for [this detector](https://models.luxonis.com/luxonis/yolov6-nano/face58c4-45ab-42a0-bafc-19f9fee8a034) with the chip to itself, and
[30 or more depth pictures a second](https://docs.luxonis.com/overview/toplevel-features/depth.md) at 640 x 400, and its own examples run both at once. The robot asks for 30 looks and 10 depth pictures. The base's cameras cost the Pi only a smaller copy of each
picture, which it sends to the OAK-D. I found no published figure for all of it together.

**What a detector misses.** On the 184 photos with cats in COCO's 2017 validation set (202 cats), YOLOv6-nano found in one look:

| How big a cat is in the picture (root of its area) | Found | Distance, whole picture | Distance, zoomed |
| --- | --- | --- | --- |
| 160 pixels or more | 97% of 155 | under 0.8 m | under 1.5 m |
| 100 to 160 | 85% of 27 | 0.8 to 1.2 m | 1.5 to 2.5 m |
| 60 to 100 | 85% of 13 | 1.2 to 2 m | 2.5 to 4 m |
| under 60 | 4 of 7 | over 2 m | over 4 m |

So the robot looks twice at each picture: whole, and a quarter of it twice as large, around where it last saw one. It took something else for an animal in 10 of 300 photos of rooms without one, which only makes the robot wait.
Smaller detectors that a Pi 4 could run itself (NanoDet, YOLOX-nano) would take [0.1 to 0.2 s on all four cores](https://github.com/Qengineering/YoloV8-ncnn-Raspberry-Pi-4), so they'd be no faster than the map comparison.
A detector also knows only what it was trained on. The map comparison still runs 1.5 to 3 times a second, for a bag or a child's leg, and for which floor is empty.

**To measure the real parts:** plug the OAK-D into the robot's computer, or a PC, and run [oak_cat.py](../vision/oak_cat.py): three Python packages, about 3 minutes, one line of results. It gives looks a second, the delay, and how old the last answer gets, also with every core busy.
The library it uses, DepthAI, also contacts its maker's servers. [speed_test.py](../../sim/compute/speed_test.py) does the same for the map comparison, and with `--camera 0` for a USB camera.
To repeat the simulations: [watch_kinds.py](../../sim/cat_play/watch_kinds.py) and [in_the_way.py](../../sim/cat_play/in_the_way.py). [touches.py](../../sim/cat_play/touches.py) lists every touch in a saved run and makes a clip of it.
