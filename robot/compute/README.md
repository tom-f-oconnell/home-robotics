# Where the robot's thinking runs

The robot can be built with either of two computers. The chores' code is the same for both; only where the heavy parts run changes.

| | Raspberry Pi 4 with a helper | Jetson Orin Nano Super, 8 GB |
| --- | --- | --- |
| On the robot | Motors, camera, cat watch, short plans. Needs 4 GB: with less it can't look for dishes alone, and holds still until the helper is back | Everything |
| On the home network | A desktop with a graphics card of 6 GB or more, switched on while the robot works | Nothing needed. A desktop helps if there is one |
| Price | about $135 with its converter, card and case, [parts](../../BUYING_GUIDE.md#the-robots-computer) | about $435 |
| Without the network | Carries on alone: a 37 minute dish load takes about an hour (est.) | No change |

A newer Pi works the same way, and faster. [What was measured](#what-was-measured) says how the two compare on a chore.

## Setting up the helper

Both computers need this repository at the same commit, the same Python version (3.13, say) and the same MuJoCo version; the helper refuses to work otherwise and says why.

```bash
# on the desktop, once: makes a key, and prints where it is. Copy that file to the same place on the robot
python robot/compute/helper.py --make-key
# on the desktop, whenever the robot works. --nice 10 lets the desktop's other programs go first
python robot/compute/helper.py --nice 10
# on the robot
export HOMEBOT_HELPER=desktop:7410  HOMEBOT_SLOW=5   # a Pi 4; 2 for a Pi 5
```

| Setting | Meaning |
| --- | --- |
| `HOMEBOT_HELPER` | `name:port` of the helper; `local` to use the robot's own other cores (the Jetson); empty for one thing after another, as in the simulations so far |
| `HOMEBOT_WORKERS` | How many searches to run side by side (4) |
| `HOMEBOT_SLOW` | How many times as long as on a desktop a search on this computer may take: 5 on a Pi 4, 2 on a Pi 5 or the Jetson. From 3 up, the cat watch also uses smaller head pictures |
| `HOMEBOT_HELPER_KEY` | Where the key is, if not in `~/.config/home-robotics/helper.key` |

**Safety of the helper itself.** Whoever has the key can run any program on the desktop, so keep it private, and don't open the port to the internet. Every message is checked against the key, but nothing is
encrypted: somebody already on the Wi-Fi could see the pictures.

## What runs where

| Job | Where | Why |
| --- | --- | --- |
| Emergency stop, bump switches, stopping when the computer hangs | The ESP32s, [never the computer](../../docs/safety.md) | Must work with everything else dead |
| Motor commands, arm and wheel control, putting a dish down | Always on the robot | Must go on without Wi-Fi |
| Watching for the cat | Always on the robot | The same, and it can't wait |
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
- **Watching for the cat:** estimated at 2 looks a second on one core of a Pi 4, perhaps 4 with a core for each camera. The aim is 5. Half-size head pictures, used there to save time, found the cat in 13 of 14 places, as well as full size (12 of 14).
  On the other robot design (`pitch_onepost`) one test fails with them: the robot stays put where it could creep forward. It errs on the careful side.
  The OAK-D could run a cat detector itself, which hasn't been tried.

To measure a real Pi: `python3 sim/compute/speed_test.py`. To repeat the table: [trace.py](../../sim/compute/trace.py) records a chore, [replay.py](../../sim/compute/replay.py) replays it.
