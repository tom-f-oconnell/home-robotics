# The hub: what the phone app talks to

One program on the robot. It starts chores, passes on Pause and Resume, and keeps the map, the things on it, the path and the alerts. The app itself is in [`app`](../../app/README.md).
Everything here has run only with the simulated robot, and the app only in a window on a Linux computer.

## Try it

```bash
pip install -r requirements.txt
python -m homebot.app --pretend     # a dot drives round a made-up flat. Needs no simulator, only aiohttp, numpy and Pillow
python -m homebot.app               # the simulated robot clears a simulated room
```

Then open the address it prints. The page has to be [built](../../app/README.md#build-it) first.

With `--lan`, phones in the same Wi-Fi get in too:

- **The app** scans the QR code that the hub prints, and then may do everything.
- **The page** may only watch, pause and abort there, as anybody in the Wi-Fi can open it. The hub won't serve it at all once there are real motors.

## Try the network without the robot

The real programs for all three, with a dot instead of a robot. Nothing else needs to be connected to the Raspberry Pi.

1. **The robot's computer,** a Raspberry Pi 4 or 5: [set it up](../../robot/compute/README.md#setting-up-the-pi). Then, in `~/home-robotics`, `~/hr/bin/python -m homebot.app --pretend --lan`. It shows a QR code.
2. **The phone:** install the [Android app](../../app/README.md#build-it) and scan that code. Without the app, `python -m homebot.app.phone 'homebot://...'` on any third computer does the same in text.
3. **The helper,** a Linux or Windows computer: [start it in Docker](../../robot/compute/README.md#setting-up-the-helper) with `--pair`. In the app, under **Helper and connection**, scan its code.
4. **Test the connection** in the same place. It times phone to robot, robot to helper, and a picture of 4 MB. To look for drop-outs, `python -m homebot.app.phone --watch 30` asks once a second for half an hour.

Worth trying on purpose: switch the helper off and on, restart the router, walk out of the Wi-Fi and back, and start, pause and abort the made-up chore from the phone.

## How it fits together

```
 phone  <-- WebSocket, JSON -->  hub (hub.py)  <-- socket, JSON lines -->  the chore's program (homebot.run)
                                     |                                        |  homebot/control.py: asked at every step of Controller
                                     +------ the home's folder ---------------+  feed.py: map.json, objects.json
```

- **If the hub crashes,** the chore goes on, and the hub picks it up again when it is back. **If the chore crashes,** the phones are told. **If the phone is lost,** nothing changes.
- **Pause** slows the script's own clock to a stop in 0.25 s, arms and wheels alike, and holds the pose. The chore doesn't notice. With no hub, `Controller.step` does exactly what it did before.
- **Resume and Start expire after 3 s,** so that one stuck in bad Wi-Fi can't move the robot later. A late Pause always counts.
- **Resume is refused** if the hand no longer holds what it held, or the robot was pushed more than 10 cm.
- **Abort** slows down the same way. Then one shared routine ([put_down.py](../put_down.py)) puts what the hands hold into its own holder if the chore has one, else
  onto the nearest clear top, else onto the floor, and folds the arms. What the hand has only just closed on stays where it stands. The robot stays where it is, and the app says what lies where. **Dock** finishes what is in the hand first.
- **Before it holds still,** a chore can have something finished or undone first ([control.section](../control.py)): a running tap is shut, a jug that pours is levelled the way it
  was tilted, a cat toy on its string is lifted.
- **"Always work around it"** keeps the floor chore's hands off a thing from the next look round.

### Pairing

[pairing.py](pairing.py) and the app's [paired.dart](../../app/lib/paired.dart):

- **The QR code** holds the fingerprint of the robot's own certificate and a secret. The app talks only to a server with that certificate, so nobody in between can listen or answer. It proves that it
  knows the secret, and leaves a key of its own, which the phone keeps in its key store.
- **The code on the robot** works for 10 minutes after the robot was switched on, and only while no phone is paired. After that a paired phone lets in the next one, with a code that works once.
- **A phone can be taken away** in the app, under Phones. **All phones lost:** `python -m homebot.app pair` on the robot's computer.
- **Finding it again** after its address has changed: the robot announces itself like a printer does ([network.py](network.py)). Guest networks and some mesh routers block that.

### Into the Wi-Fi by Bluetooth

A robot without a network offers this by itself for 10 minutes after it starts with `--lan`. Scan its code in the app, and choose **Set up its Wi-Fi**. [wifi_setup.py](wifi_setup.py) says how.

- **Encrypted** with a key made from the QR code's secret, for that one time. Bluetooth is off again once the robot has joined.
- **By the Raspberry Pi's own Bluetooth,** not an ESP32, because the Pi is what needs the password. It needs `pip install dbus-fast` and a system with NetworkManager, such as Raspberry Pi OS.
- **After a new router:** `python -m homebot.app wifi` on the robot's computer.

### The dock

Home is the charging dock. It has its own marker on both maps, behind the place where the robot parks, and every chore starts and can end there. The place is kept in `dock.json` in the home's folder. A simulated chore's dock is where its
robot starts; the real dock isn't designed yet.

### The robot on the map

It is drawn to scale: the outline of everything fixed to its base, 65 x 55 cm. The solid violet lines are the left and right edges of what the head camera sees, and turn with the head. They show its angle across, 102 degrees for
the assumed camera and 69 for an OAK-D, not how far it sees. The rear camera of the [safety plan](../../docs/safety.md) gets faint dashed ones, 103 degrees apart.

### Looking through its cameras, and driving it by hand

- **Who:** paired phones only. The open page in the Wi-Fi gets neither. Pictures go from the camera to the phones that watch, and are never written to a file or a log.
- **The cameras** ([cameras.py](cameras.py)): head, front and both hands, up to 8 pictures a second. A slow phone gets fewer, always the newest. Each comes with its number, its time and where the lens was, so that
  a touched point can be turned into a line in the home (`line_of`).
- **Driving** ([drive.py](drive.py)): 0.15 m/s ahead, 0.10 back. The phone says ten times a second that the button is held. If that stops, for whatever reason, the base stands still within 0.7 s and 9 cm.
- **It stops by itself** before zones, walls, furniture and everything else the robot knows of, arms and what they hold included. It doesn't see what has come since: a pet, a new bag.
- **When:** while a chore is paused, or none runs. A paused chore can go on only from within 3 cm of where it paused. One phone drives at a time.
- **Wake it up** starts the robot's program without a chore. It folds its arms in front so that it fits through doors, and takes them low (hands at about 1.0 and 0.6 m), where they hide 4% of the head camera's view instead of 34%. An arm that holds something, or has something under it, stays up. They are then below a counter's top and ahead of the base. Chores keep their own arm heights.

### Alerts

Everything the robot wants to tell is in the app's list. What needs somebody also reaches a locked phone, in one of two ways. Without setting one up, nothing leaves the home:

- **ntfy,** with [its app](https://ntfy.sh) on the phone and no account: [homebot/alerts.py](../alerts.py) says how.
- **This app,** through Google's push service ([push.py](push.py), which says what goes into the two files). It needs a free Firebase project in the user's own Google account, and for an iPhone also a push key from Apple in that project.
  Google sees the title and text of each alert, but no map, pictures or address.

An alarm comes again every 5 minutes until somebody has looked at the list.

### The older chores

The dishwasher, loading the dishes, the detergent and putting clothes away are scripts of their own under `sim/`. [scripts.py](scripts.py) starts them for the hub. Pause, Abort, the map, the cameras and the way home
work as in the others, and the scripts themselves are unchanged. **Abort with detergent in the cup** first pours it into the washer and puts the cup back. **With a folded garment in the hand** it first lays it into the drawer.

### The helper

[helper.py](helper.py) links the home's helper computer by a code from the app, looks every 15 s whether it is there, finds it again at a new address, and hands it to the chores' programs.
The line is encrypted ([wire.py](../../robot/compute/wire.py)). Robot and helper need the same commit; the app says so if they differ.

### The robot vacuum

Once the floor chore has picked up what it can, the robot leaves the room and waits while the floor is vacuumed. Then it puts things back. [vacuum.py](vacuum.py) looks after that.

- **With any vacuum:** the app says that the floor is clear. The person starts the vacuum and taps **The vacuum is done**.
- **With [Home Assistant](https://www.home-assistant.io):** under **Robot vacuum** in the app, give its address and a long-lived access token from the profile page there. The robot asks, starts the vacuum, and sees when it is back on its dock.
  If allowed, it starts it without asking: only with a clear floor, never in the quiet hours, and never twice.
- **Single rooms:** if all clear rooms have the same names as the areas in Home Assistant, it cleans just those. The vacuum's own rooms have to be matched to the areas there first. If that is missing, the robot asks before it sends the vacuum through the whole home.
- **Charging halfway** isn't taken for the end, as long as the battery's level is known. If the vacuum gets stuck or can't be reached, the app says so, and **The vacuum is done** always works.

The token stays on the robot, in a file that only the hub's user can read, and is never sent to a phone. Anybody with it can control everything in Home Assistant, so a user of its own there, without administrator rights, is better.

### Rooms and zones

- **Rooms** ([rooms.py](rooms.py)) are split at the doorways by [robot/mapping/rooms.py](../../robot/mapping/rooms.py). Names, merged and split rooms and moved boundaries are kept, and always win.
- **Zones** ([zones.py](zones.py)): "drop" keeps the whole base 30 cm away, "keep out" 10 cm. "Keep dry" is only left out when it mops. Routes keep away from them, things inside aren't picked up, and just before the wheels a second
  look brakes the base if it would be over half of that margin 0.3 s from now.
- **Stairs going down** are found by the head camera while mapping, and count as a zone at once. Only the person can take one away. **Open stairs need drop sensors or a gate all the same.**
- **Mapped again:** [new_map.py](new_map.py) lays the new map on the old one by its walls. If that doesn't clearly fit, no chore starts until the person has looked at the map.

Not an emergency stop: that is the button on the robot, which needs none of this ([safety](../../docs/safety.md)).

## Results

2027-01-02, `tall_onepost`, simulated. `python -m homebot.app.trial` repeats them.

| What | Result |
| --- | --- |
| 20 pauses at random moments in each of 3 runs of `clear_floor` | Dropped nothing. Stopped within 0.35 s, once 0.53 s |
| The same runs, all checks at the end | 1 of 3 passed. In the other two one to three things without a home weren't put back |
| Without pauses | The same two rooms passed. Started a few micrometres differently, both failed in the same way: so it is the chore, not the pause |
| 20 aborts at random moments of one `clear_floor` run, 11 with something in the hand | 19 went well. A bottle laid on a chair rolled off: chairs aren't used any more |
| Nothing connected, or a hub that nobody presses anything on | The same motion to the last bit |
| Driven at random by hand among four blocks, a drop and the edge of a room, 400 stretches of 1.5 s | Touched nothing, entered nothing |
| Rooms found in 75 made-up homes that nothing was tuned on | 479 of 514 |
| A new map laid on the old one, 30 made-up homes with moved furniture | 26 right, 4 "not sure", none wrong. Never took another home for it |

## What is made up

- **Bluetooth.** The robot's side has talked to a made-up Bluetooth service, and the app's side to a made-up robot, with the same test numbers in both. No radio, Pi or phone has been tried.
- **Push messages** through Google have only reached a stand-in for its servers.
- **The vacuum.** Tried with Home Assistant 2026.12 and a made-up vacuum in it, not with a real one. In simulation, where a vacuum could have driven is worked out at once.

- **The map and the things** come from the simulated scene, as a mapping run would have left them, and so do the photos. Each simulated chore has a room of its own, so the map changes with the chore.
- **The battery** is counted from the average power in [sim/power](../../sim/power/README.md), and charges by the clock.
