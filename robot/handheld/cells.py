"""Real grip force and pad friction, from load cells in the printed blocks of robot/cad/handheld/force_block.py.

    python -m robot.handheld.cells --port /dev/ttyUSB1 weigh 2.00                     # once per cell: hang a known weight (kg) on it
    python -m robot.handheld.cells --port /dev/ttyUSB1 pinch --setting 20             # the gripper squeezes the block
    python -m robot.handheld.cells --port /dev/ttyUSB1 pull --setting 20 --bowl 0.45 --note "white, wet"
    python -m robot.handheld.cells --port /dev/ttyUSB1 drift --hours 8                # a weight stays on the cell
    python -m robot.handheld.cells --port /dev/ttyUSB1 delay                          # how old a reading is: set a wired weight down on the block
    python -m robot.handheld.cells results                                            # every pull so far

--setting is the --force that robot.handheld.gripper runs with at the same time. Pull works out friction with the grip that
pinch measured at that setting, so do pinch first. --cell 2 is the second amplifier. Everything is saved in --out. Ctrl-C ends a test.
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

G = 9.81
BAUD = 460800                   # as in cells.ino
RATED = 196.0                   # N, 20 kg
SLIP = 0.15                     # a pull has slipped when the force falls by this share of its peak
REST = 2.0                      # N: below this nothing is pulling


class Cells:
    def __init__(self, port, cell=1):
        self.port, self.cell, self.text, self.touches = port, cell, b"", []

    def read(self, wait=2.0):
        """(seconds on the board's clock, raw number) of the next reading."""
        end = time.monotonic() + wait
        while time.monotonic() < end:
            *lines, self.text = (self.text + self.port.read(max(1, self.port.in_waiting))).split(b"\n")
            self.text = self.text[-200:] if not lines else self.text
            for k, line in enumerate(lines):
                w = line.split()
                if len(w) == 2 and w[0] == b"press" and w[1].isdigit():
                    self.touches.append(int(w[1]) / 1000)
                if len(w) == 4 and w[0] == b"cells" and w[1 + self.cell] != b"-":
                    self.text = b"\n".join(lines[k + 1:] + [self.text])
                    try:
                        return int(w[1]) / 1000, int(w[1 + self.cell])
                    except ValueError:
                        break
        raise RuntimeError(f"no readings from cell {self.cell}: check the amplifier's four wires, and that cells.ino is on the board")

    def mean(self, n=20):
        got = [self.read()[1] for _ in range(n)]
        mid = statistics.median(got)
        return statistics.fmean(sorted(got, key=lambda v: abs(v - mid))[:max(1, n * 3 // 4)])


def pulls(rows):
    """[(start, peak N, slid)] in (seconds, N) rows. A pull begins above REST and ends when the force is back below it.
    slid: the force fell but stayed above REST. Without that the thing came out at once, or the person let go: force alone can't tell."""
    out, at, top, slipped = [], None, 0.0, False
    for t, f in rows:
        if at is None:
            if f > REST:
                at, top, slipped = t, f, False
            continue
        if not slipped:
            top = max(top, f)
            slipped = REST < f < top * (1 - SLIP) and top > 2 * REST
        if f < REST:
            out.append((at, top, slipped))
            at = None
    if at is not None:
        out.append((at, top, slipped))
    return [p for p in out if p[1] > 2 * REST]


def friction(peak, grip, bowl=0.0):
    """peak: N when it slipped; grip: N that each finger presses with; bowl: kg that hangs from the fingers too."""
    return (peak + bowl * G) / (2 * grip)


def settled(rows):
    """(peak, mean from 1 to 3 s after it, mean of the last 2 s) of one squeeze."""
    top = max(f for _, f in rows)
    start = next(t for t, f in rows if f > 0.9 * top)
    early = [f for t, f in rows if start + 1 <= t <= start + 3] or [top]
    end = max(t for t, f in rows if f > 0.5 * top)
    late = [f for t, f in rows if end - 2.5 <= t <= end - 0.5 and f > 0.5 * top] or early
    return top, statistics.fmean(early), statistics.fmean(late)


class Bench:
    def __init__(self, cells, out, clock=time.time, say=print):
        self.cells, self.out, self.clock, self.say = cells, Path(out), clock, say
        self.out.mkdir(parents=True, exist_ok=True)
        self.file = self.out / "cells.json"
        self.s = json.loads(self.file.read_text()) if self.file.exists() else {"scale": {}, "pinch": {}}

    def save(self):
        self.file.write_text(json.dumps(self.s, indent=1))

    def weigh(self, kg, ask=input):
        ask("Nothing on the cell. Press Enter. ")
        a = self.cells.mean(40)
        ask(f"Hang or put {kg:g} kg on it, wait until it's still, and press Enter. ")
        b = self.cells.mean(40)
        if abs(b - a) < 1000:
            raise RuntimeError("the reading hardly changed: check the white and green wires, and that the plates are on opposite ends")
        self.s["scale"][str(self.cells.cell)] = kg * G / (b - a)
        self.save()
        return kg * G / (b - a)

    def rows(self, name, until, ask=input):
        """Logs newtons until Ctrl-C or until(seconds) says so. Returns [(seconds, N)]. Push and pull both count as positive."""
        scale = self.s["scale"].get(str(self.cells.cell))
        if not scale:
            raise RuntimeError("weigh a known weight with this cell first")
        ask("Nothing touching the block. Press Enter to set zero. ")
        zero = self.cells.mean()
        path = self.out / f"{time.strftime('%Y%m%d_%H%M%S')}_{name}.csv"
        got, first, loud = [], None, 0.0
        self.say("Go. Ctrl-C ends it.")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("time", "seconds", "newtons"))
            try:
                while True:
                    t, raw = self.cells.read()
                    first = t if first is None else first
                    n = (raw - zero) * scale
                    got.append((t - first, n))
                    w.writerow((f"{self.clock():.3f}", f"{t - first:.3f}", f"{n:.3f}"))
                    if abs(n) > 0.8 * RATED and t - loud > 1:
                        loud = t
                        self.say(f"STOP: {abs(n):.0f} N, close to the cell's limit")
                    if until(t - first):
                        break
            except KeyboardInterrupt:
                pass
        if got and -min(n for _, n in got) > max(n for _, n in got):        # pulled instead of pushed, or wired the other way round
            got = [(t, -n) for t, n in got]
        self.say(f"saved {path}")
        return got

    def pinch(self, setting, until=lambda t: False, ask=input):
        rows = self.rows(f"pinch_{setting:g}N", until, ask)
        if not rows or max(f for _, f in rows) < REST:
            raise RuntimeError("the block wasn't squeezed")
        top, early, late = settled(rows)
        self.s["pinch"][f"{setting:g}"] = early
        self.save()
        self.say(f"Set to {setting:g} N: each finger presses with {early:.1f} N, {late:.1f} N at the end, {top:.1f} N at most.")
        return early

    def grip(self, setting):
        """N a finger at this setting, between measured ones if need be."""
        have = sorted((float(k), v) for k, v in self.s["pinch"].items())
        for (a, fa), (b, fb) in zip(have, have[1:] + have[-1:]):
            if a <= setting <= b:
                return fa if a == b else fa + (fb - fa) * (setting - a) / (b - a)
        raise RuntimeError(f"do pinch --setting {setting:g} first")

    def pull(self, setting, bowl=0.0, note="", until=lambda t: False, ask=input):
        grip, rows = self.grip(setting), self.rows(f"pull_{setting:g}N", until, ask)
        new = not (self.out / "pulls.csv").exists()
        done = []
        with open(self.out / "pulls.csv", "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(("day", "note", "setting_n", "grip_n", "bowl_kg", "peak_n", "friction", "slid"))
            for at, peak, slipped in pulls(rows):
                mu = friction(peak, grip, bowl)
                done.append((mu, slipped))
                w.writerow((time.strftime("%Y-%m-%d"), note, f"{setting:g}", f"{grip:.1f}", bowl, f"{peak:.1f}", f"{mu:.2f}", int(slipped)))
                self.say(f"  {at:5.1f} s: {peak:.1f} N, friction {'' if slipped else 'at least '}{mu:.2f}{'' if slipped else ' (came out at once, or let go)'}")
        return done

    def results(self):
        by = {}
        with open(self.out / "pulls.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["slid"] == "1":
                    by.setdefault((r["note"], r["setting_n"]), []).append(float(r["friction"]))
        for (note, setting), mu in sorted(by.items()):
            self.say(f"{note or '-'} at {setting} N: friction {statistics.median(mu):.2f}, lowest {min(mu):.2f}, {len(mu)} slips. Pulls that came out at once or were let go are left out")
        return by

    def delay(self, times=20, ask=input):
        """How long after a touch the amplifier shows it. Foil on the block goes to GND, foil on a weight (0.5 kg or more) to GPIO 4."""
        scale = self.s["scale"].get(str(self.cells.cell))
        if not scale:
            raise RuntimeError("weigh a known weight with this cell first")
        ask(f"Nothing on the block. Press Enter, then set the weight down on it quickly {times} times, leaving it for a second and lifting it for a second. ")
        zero = self.cells.mean()
        self.cells.touches.clear()
        rows, touches = [], []
        while len(touches) < times or rows[-1][0] < touches[-1] + 0.9:
            t, raw = self.cells.read()
            rows.append((t, abs((raw - zero) * scale)))
            while self.cells.touches:
                at = self.cells.touches.pop(0)
                if not touches or at - touches[-1] > 1.0:       # not the weight bouncing
                    touches.append(at)
        half, most = [], []
        for at in touches:
            near = [(t - at, f) for t, f in rows if -0.05 <= t - at <= 0.8]
            top = statistics.median(f for t, f in near if t >= 0.4)
            if top > 3:
                half.append(next(t for t, f in near if t > 0 and f > top / 2))
                most.append(next(t for t, f in near if t > 0 and f > 0.9 * top))
        if len(half) < times / 2:
            raise RuntimeError("too few good ones: use a heavier weight, and leave it on for a second each time")
        self.s.setdefault("late", {})[str(self.cells.cell)] = statistics.median(half)
        self.save()
        usual, worst = (round(1000 * v, 1) for v in (statistics.median(most), max(most)))
        self.say(f"{len(half)} times: half the weight shows after {1000 * statistics.median(half):.0f} ms, 90% after {usual:.0f} ms, at worst {worst:.0f} ms.")
        self.say("For the robot's speed limits, in ~/.config/homebot/delays.json: " + json.dumps({"touch_mount": {"load cells and amplifier": [usual, worst]}}))
        return statistics.median(half), usual, worst

    def drift(self, hours, until=None, ask=input):
        rows = self.rows("drift", until or (lambda t: t > hours * 3600), lambda q: ask("Put the weight on and leave it. Press Enter; changes count from now. "))
        far = max(abs(f) for _, f in rows)
        self.say(f"In {rows[-1][0] / 3600:.1f} h the reading moved by at most {far:.2f} N, and ended {rows[-1][1]:+.2f} N off.")
        return far


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="the ESP32 running cells/cells.ino")
    ap.add_argument("--cell", type=int, choices=(1, 2), default=1)
    ap.add_argument("--out", type=Path, default=Path("handheld_runs"))
    do = ap.add_subparsers(dest="do", required=True)
    do.add_parser("weigh").add_argument("kg", type=float)
    p = do.add_parser("pinch")
    p.add_argument("--setting", type=float, required=True, help="the gripper's --force")
    p = do.add_parser("pull")
    p.add_argument("--setting", type=float, required=True, help="the gripper's --force")
    p.add_argument("--bowl", type=float, default=0.0, help="kg of the bowl, if it hangs from the fingers")
    p.add_argument("--note", default="", help="what is pulled, such as 'white bowl, wet'")
    do.add_parser("drift").add_argument("--hours", type=float, default=8.0)
    do.add_parser("delay").add_argument("--times", type=int, default=20)
    do.add_parser("results")
    a = ap.parse_args()
    if a.do == "results":
        Bench(None, a.out).results()
        return
    if not a.port:
        ap.error("--port is needed")
    from .gripper import opened
    with opened(a.port, BAUD, 0.05) as port:
        time.sleep(1.5)
        port.reset_input_buffer()
        b = Bench(Cells(port, a.cell), a.out)
        if a.do == "weigh":
            print(f"saved: {abs(b.weigh(a.kg)) * 1000:.3f} N per 1,000 counts")
        elif a.do == "pinch":
            b.pinch(a.setting)
        elif a.do == "pull":
            b.pull(a.setting, a.bowl, a.note)
        elif a.do == "delay":
            b.delay(a.times)
        else:
            b.drift(a.hours)


if __name__ == "__main__":
    main()
