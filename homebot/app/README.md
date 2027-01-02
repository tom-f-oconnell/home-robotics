# The hub: what the phone app talks to

One program on the robot. It starts chores, passes on Pause and Resume, and keeps the map, the things on it, the path and the alerts. The app itself is in [`app`](../../app/README.md).
Everything here has run only with the simulated robot, and the app only in a window on a Linux computer.

## Try it

```bash
pip install -r requirements.txt
python -m homebot.app --pretend     # a dot drives round a made-up flat. Needs no simulator, only aiohttp, numpy and Pillow
python -m homebot.app               # the simulated robot clears a simulated room
```

Then open the address it prints. The page has to be [built](../../app/README.md#build-it) first. With `--lan` phones in the same Wi-Fi can open it too, and so can anybody else there, which is why the hub won't serve this page
once there are real motors.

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
- **"Always work around it"** keeps the floor chore's hands off a thing from the next look round.

Not an emergency stop: that is the button on the robot, which needs none of this ([safety](../../docs/safety.md)).

## Results

<!-- results -->

## What is made up

- **The map and the things** come from the simulated scene, as a mapping run would have left them, and so do the photos. Each simulated chore has a room of its own, so the map changes with the chore.
- **The battery** is counted from the average power in [sim/power](../../sim/power/README.md), and charges by the clock.
