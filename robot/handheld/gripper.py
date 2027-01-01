"""Drives the handheld gripper from its trigger, and records what it does.

    pip install pyserial
    python -m robot.handheld.gripper --port /dev/ttyUSB0 number 2      # once per servo, alone on the cable
    python -m robot.handheld.gripper --port /dev/ttyUSB0 set-up        # once, and after taking the gripper apart
    python -m robot.handheld.gripper --port /dev/ttyUSB0 run --force 20

Squeezing the trigger closes the gripper in proportion. The grip never pushes harder than --force
(newtons a finger). The button, or Enter without text, starts and stops a recording: a CSV file in
--out with one line per reading. Text typed before Enter goes into the recording as a note.
Ctrl-C switches the motor off. See README.md.
"""
import argparse
import csv
import json
import select
import sys
import time
from pathlib import Path

from .servo import Bus, NoAnswer

GRIPPER, TRIGGER = 1, 2
STEPS = 4096                            # a turn
GEAR_R = {"stock": 13.5, "wide": 15.0}  # pitch radius, mm
TRAVEL = {"stock": 60.0, "wide": 90.0}  # of each finger, mm
STALL = 2.94                            # N*m, the 12 V STS3215's rated 30 kg*cm
MAX_FORCE = 40.0                        # N a finger. 44 N at the pads' middle is all the small carriages are rated for
STEADY = 25.0                           # N a finger for as long as needed: 7 of the 10 kg*cm the servo is rated for, and about half the carriages' limit
BRIEF = 10.0                            # s above that, such as for pulling a dishwasher open. A guess: no figure found for how fast the servo heats
SQUEEZE = 10.0                          # mm past closed that a full squeeze asks for, so that thin things are gripped too
RATE = 50.0                             # readings a second
SPEED = 200.0                           # mm a second of opening, the fastest the goal moves
WARM, HOT = 55, 65                      # degrees C
SETTINGS = Path.home() / ".homebot_handheld.json"
COLUMNS = ("time", "trigger", "goal_mm", "opening_mm", "load", "force_n", "amps", "volts", "temp", "note")


def force_to_share(force, hand="stock"):
    """Torque limit for a push of `force` N by each finger. Friction isn't counted, so check it with a scale."""
    return 2 * force * GEAR_R[hand] / 1000 / STALL


def mm_per_step(hand):
    return 2 * GEAR_R[hand] * 2 * 3.14159265 / STEPS


class Gripper:
    def __init__(self, bus, settings, force=20.0, clock=time.time):
        if not 0 < force <= MAX_FORCE:
            raise ValueError(f"the force must be above 0 and at most {MAX_FORCE:.0f} N a finger")
        self.bus, self.s, self.clock = bus, settings, clock
        self.hand = settings["hand"]
        self.sign = 1 if settings["open"] > settings["closed"] else -1
        self.share = force_to_share(force, self.hand)
        self.goal = self.last = None
        self.hot, self.tired, self.hard_since = False, False, None

    def allowed(self):
        """The torque limit now. A weaker grip rather than a sudden drop: half when hot, and STEADY after BRIEF seconds above it."""
        share = self.share / 2 if self.hot else self.share
        return min(share, force_to_share(STEADY, self.hand)) if self.tired else share

    def to_mm(self, steps):
        return self.sign * (steps - self.s["closed"]) * mm_per_step(self.hand)

    def to_steps(self, mm):
        return self.s["closed"] + self.sign * mm / mm_per_step(self.hand)

    def squeeze(self):
        """How far the trigger is pulled, 0 to 1."""
        a, b = self.s["released"], self.s["squeezed"]
        return min(1.0, max(0.0, (self.bus.position(TRIGGER) - a) / (b - a)))

    def start(self):
        s = self.bus.state(GRIPPER)
        if not 10.5 <= s["volts"] <= 13.5:
            raise RuntimeError(f"the servo sees {s['volts']:.1f} V, and it needs 12 V")
        if self.squeeze() > 0.1:
            raise RuntimeError("let go of the trigger first")
        self.bus.torque(TRIGGER, False)
        self.bus.limit(GRIPPER, self.share)
        self.goal, self.last = self.to_mm(s["position"]), self.clock()
        self.bus.goal(GRIPPER, self.to_steps(self.goal))        # stay, before the motor comes on
        self.bus.torque(GRIPPER, True)

    def step(self):
        now = self.clock()
        squeeze = self.squeeze()
        full = 2 * TRAVEL[self.hand]
        want = full - squeeze * (full + SQUEEZE)
        reach = SPEED * min(0.1, max(0.0, now - self.last))
        self.goal += max(-reach, min(reach, want - self.goal))
        self.last = now
        self.bus.goal(GRIPPER, self.to_steps(self.goal))
        s = self.bus.state(GRIPPER)
        was = self.allowed()
        if s["temp"] >= HOT:
            self.hot = True
        elif s["temp"] < WARM:
            self.hot = False
        steady = force_to_share(STEADY, self.hand)
        if abs(s["load"]) <= steady * 1.05:
            self.hard_since = None
        elif self.hard_since is None:
            self.hard_since = now
        elif now - self.hard_since > BRIEF:
            self.tired = True
        if abs(s["load"]) < steady / 2:                 # let go, so the full force is there again
            self.tired = False
        if self.allowed() != was:
            self.bus.limit(GRIPPER, self.allowed())
        return dict(time=now, trigger=squeeze, goal_mm=self.goal, opening_mm=self.to_mm(s["position"]), load=s["load"],
                    force_n=abs(s["load"]) * STALL / 2 / GEAR_R[self.hand] * 1000, amps=s["amps"], volts=s["volts"],
                    temp=s["temp"], faults=s["faults"], hot=self.hot, tired=self.tired)

    def stop(self):
        self.bus.torque(GRIPPER, False)


class Recording:
    def __init__(self, folder, force):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y%m%d_%H%M%S")
        k = 0
        while (path := folder / f"{stem}{'' if not k else f'_{k}'}_{force:.0f}N.csv").exists():
            k += 1
        self.path = path
        self.file = open(self.path, "w", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(COLUMNS)

    def add(self, row, note=""):
        self.csv.writerow([f"{row[c]:.4f}" if isinstance(row[c], float) else row[c] for c in COLUMNS[:-1]] + [note])

    def close(self):
        self.file.close()


def typed():
    """A line that was typed, or None. Doesn't wait."""
    return sys.stdin.readline().rstrip("\n") if select.select([sys.stdin], [], [], 0)[0] else None


class Button:
    """The ESP32 running button/button.ino."""

    def __init__(self, port):
        self.port, self.text = port, b""

    def pressed(self):
        if not self.port:
            return False
        self.text += self.port.read(self.port.in_waiting)
        *lines, self.text = self.text.split(b"\n")
        self.text = self.text[-100:]
        return any(line.strip() == b"button down" for line in lines)    # not the board's own start-up text


def opened(name, baud, timeout):
    """A serial port, with the two lines left alone that would restart an ESP32 board."""
    import serial
    port = serial.Serial(baudrate=baud, timeout=timeout)
    port.port, port.dtr, port.rts = name, False, False
    port.open()
    return port


def loop(grip, button, out, force, lines=typed, sleep=time.sleep, say=print, until=lambda: False, make=Recording):
    """Runs until Ctrl-C. Returns the recordings' paths."""
    rec, paths, note, missed, told = None, [], "", 0, 0.0
    try:
        grip.start()
        say("Ready. Button or Enter: start or stop a recording. Text and Enter: a note. Ctrl-C: end.")
        while not until():
            began = time.monotonic()
            line = lines()
            if button.pressed() or line == "":
                if rec:
                    rec.close()
                    say(f"saved {rec.path}")
                    rec = None
                else:
                    rec = make(out, force)
                    paths.append(rec.path)
                    say("recording")
            elif line:
                note = line
                if not rec:
                    say("not recording, so the note is lost")
            try:
                row = grip.step()
                missed = 0
            except NoAnswer:
                missed += 1
                if missed >= 10:
                    raise
                continue
            if rec:
                rec.add(row, note)
            note = ""
            if (row["hot"] or row["faults"] or row["tired"]) and began - told > 5:
                told = began
                say("hot: gripping at half force" if row["hot"] else f"{BRIEF:.0f} s at high force: down to {STEADY:.0f} N until the gripper opens" if not row["faults"] else f"servo reports: {', '.join(row['faults'])}")
            sleep(max(0.0, 1 / RATE - (time.monotonic() - began)))
    finally:
        if rec:
            rec.close()
        try:
            grip.stop()
        except NoAnswer:
            say("The servo doesn't answer. Unplug the 12 V supply.")
    return paths


def set_up(bus, hand, ask=input, say=print):
    """Moves both servos' ranges away from zero, then learns the ends of their travel. All by hand, motor off."""
    for n, name in ((GRIPPER, "gripper"), (TRIGGER, "trigger")):
        if not bus.ping(n):
            raise NoAnswer(f"servo {n} ({name}) doesn't answer: check its number, the cable and the 12 V supply")
        bus.torque(n, False)
    ask("Push the fingers about half open, slowly, and let go of the trigger. Then press Enter. ")
    bus.centre(GRIPPER)
    bus.centre(TRIGGER)
    s = {"hand": hand}
    for key, servo, what in (("closed", GRIPPER, "Push the fingers fully closed"), ("open", GRIPPER, "Pull the fingers fully open"),
                             ("released", TRIGGER, "Let go of the trigger"), ("squeezed", TRIGGER, "Squeeze the trigger fully and hold it")):
        ask(f"{what}, then press Enter. ")
        s[key] = bus.position(servo)
    opening = abs(s["open"] - s["closed"]) * mm_per_step(hand)
    say(f"The gripper opens {opening:.0f} mm, and the trigger turns {abs(s['squeezed'] - s['released']) * 360 / STEPS:.0f} degrees.")
    full = 2 * TRAVEL[hand]
    if abs(opening - full) > 0.1 * full:
        raise RuntimeError(f"the opening should be about {full:.0f} mm. Start again, and check that the gear sits tight on the servo")
    if abs(s["squeezed"] - s["released"]) < 150:
        raise RuntimeError("the trigger should turn about 29 degrees. Check that it's screwed to the servo")
    over = s["closed"] - (1 if s["open"] > s["closed"] else -1) * SQUEEZE / mm_per_step(hand)
    if not all(0 <= v < STEPS for v in (over, s["closed"], s["open"])):
        raise RuntimeError("the gripper's travel passes the servo's zero. Start again, with the fingers nearer half open")
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="the servo driver, such as /dev/ttyUSB0 or COM3")
    ap.add_argument("--baud", type=int, default=115200, help="default: 115200, as bridge/bridge.ino and Waveshare's own program use")
    ap.add_argument("--settings", type=Path, default=SETTINGS)
    do = ap.add_subparsers(dest="do", required=True)
    p = do.add_parser("number", help="give the one servo on the cable its number: 1 gripper, 2 trigger")
    p.add_argument("new", type=int, choices=(GRIPPER, TRIGGER))
    p.add_argument("--old", type=int, default=1, help="its present number; new ones are 1")
    p = do.add_parser("set-up", help="learn the ends of the gripper's and the trigger's travel")
    p.add_argument("--hand", choices=tuple(TRAVEL), default="stock", help="wide: 250 mm rails with the racks and gear of wide_hand.py")
    p = do.add_parser("run")
    p.add_argument("--force", type=float, default=20.0, help=f"N a finger, at most {MAX_FORCE:.0f}")
    p.add_argument("--button", help="port of the ESP32 with the button; without it, use Enter")
    p.add_argument("--out", type=Path, default=Path("handheld_runs"))
    p.add_argument("--cells", help="port of the ESP32 running cells/cells.ino, which also has the button: records force too")
    p.add_argument("--camera", help="with --cells: number or path of the wrist camera, such as 0. Records everything together, see record.py")
    a = ap.parse_args()
    with opened(a.port, a.baud, 0.05) as port:
        time.sleep(1.5)                 # in case the board restarted anyway
        bus = Bus(port)
        if a.do == "number":
            bus.renumber(a.old, a.new)
            print(f"This servo is now number {a.new}.")
        elif a.do == "set-up":
            a.settings.write_text(json.dumps(set_up(bus, a.hand), indent=1))
            print(f"saved {a.settings}")
        else:
            if not a.settings.exists():
                sys.exit("Run set-up first.")
            extra = opened(a.button, 115200, 0) if a.button else None
            button, make, eye = Button(extra), Recording, None
            if a.cells:
                from . import record
                from .cells import BAUD
                extra = opened(a.cells, BAUD, 0.02)
                button = record.Board(extra)
                eye = record.Camera(a.camera) if a.camera is not None else None
                make = record.maker(button, eye)
            try:
                loop(Gripper(bus, json.loads(a.settings.read_text()), a.force), button, a.out, a.force, make=make)
            except KeyboardInterrupt:
                print("\nmotor off")
            finally:
                if a.cells:
                    button.stop()
                if eye:
                    eye.stop()
                if extra:
                    extra.close()


if __name__ == "__main__":
    main()
