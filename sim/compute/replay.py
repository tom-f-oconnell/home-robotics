"""How long a chore takes, and how often the robot stands still to think, with other computers than the one it was recorded on.

    python sim/compute/replay.py TRACE.json [...]      # traces made by trace.py with HOMEBOT_HELPER set

The trace says what the robot worked out itself, what it asked for, when, how large it was, and when it needed the answer.
This plays it again with each computer's speed and the network's, in the same order. How fast the boards are is an
ESTIMATE from public benchmarks (BOARDS), until speed_test.py has been run on a real one.
"""

from __future__ import annotations

import json
import sys

import numpy as np

TILE = 5.4  # s the recording computer took to look for dishes in one 768 x 768 piece of a picture (two cores of a cloud Xeon, HOMEBOT_VISION_THREADS=2)
# core: how many times as long one core takes as the recording computer's (Geekbench 6, single core: 1,700 assumed for that one).
# models: the same for the vision models, from the seconds a piece of a picture takes
BOARDS = {
    "Pi 4": dict(core=5.0, models=40 / TILE),  # all on the processor
    "Pi 5": dict(core=2.3, models=13 / TILE),
    "Jetson": dict(core=2.1, models=0.7 / TILE),
    "desktop": dict(core=1.0, models=0.25 / TILE),  # with an RTX 2070 or 3060; a 3090 was measured at 0.14
    "office PC": dict(core=1.2, models=4.0 / TILE),  # i5-8500T, no graphics card
}
WIFI = {  # bytes/s, one-way delay in s, (every so many s, it's gone for so long)
    "good": dict(rate=12e6, delay=0.005, gone=None),
    "poor": dict(rate=1.5e6, delay=0.05, gone=None),
    "drops": dict(rate=6e6, delay=0.02, gone=(120.0, 10.0)),
    "bad": dict(rate=1.0e6, delay=0.1, gone=(60.0, 15.0)),
    "none": dict(rate=6e6, delay=0.0, gone=(1e-9, 1e9)),
}


class Wifi:
    def __init__(self, rate, delay, gone):
        self.rate, self.delay, self.gone, self.free = rate, delay, gone, 0.0

    def up_again(self, t):
        if self.gone is None:
            return t
        every, long = self.gone
        k = t % (every + long)
        return t if k < every else t + every + long - k + 1e-3

    def gone_for(self, t):
        every, long = self.gone
        return max(t % (every + long) - every, 0.0)

    def send(self, t, size, wait=True):
        """When something sent at t has arrived. A break in the middle starts it again.
        wait: until what was sent before has gone; not for answers, which are small."""
        t = self.up_again(max(t, self.free) if wait else t)
        while True:
            end = t + size / self.rate
            if self.gone is None or self.up_again(end) == end and end - t < self.gone[0] - t % sum(self.gone):
                break
            if size / self.rate > self.gone[0]:
                return np.inf
            t = self.up_again(t + self.gone[0] - t % sum(self.gone) + 1e-6)
        if wait:
            self.free = end
        return end + self.delay


def replay(trace, robot, helper=None, wifi=None, workers=3):
    """(chore time in s, [how long each pause was]). helper None: the robot's own other cores do the jobs."""
    me, net = BOARDS[robot], Wifi(**WIFI[wifi]) if helper else None
    other = BOARDS[helper] if helper else me
    cost = lambda b, seconds, eyes: max(seconds - eyes, 0) * b["core"] + eyes * b["models"]  # noqa: E731
    lanes, own = {"eyes": [0.0], "plan": [0.0] * workers}, {"eyes": [0.0], "plan": [0.0] * min(workers, 3 if helper else workers)}
    jobs = sorted(trace["jobs"], key=lambda j: j["t0"])
    ready, wall, before, pauses = {}, 0.0, 0.0, []

    def run(pool, at, seconds):
        k = int(np.argmin(pool))
        pool[k] = max(pool[k], at) + seconds
        return pool[k]

    for g in trace["gaps"]:
        wall += g["at"] - before  # moving
        before, start = g["at"], wall
        here = [("ask", j["t0"], i) for i, j in enumerate(jobs) if g["t0"] <= j["t0"] < g["t1"]]
        here += [("need", j["t1"], i) for i, j in enumerate(jobs) if g["t0"] <= j["t1"] < g["t1"]]
        t = g["t0"] + g["drawing"]
        left, chip = g["eyes"], g["parts"].get("stereo depth", 0.0)  # an OAK-D works out the depth itself, while the robot does nothing else
        for what, at, i in sorted(here, key=lambda x: x[1]) + [("end", g["t1"], -1)]:
            dt = max(at - t, 0)
            e = min(left, dt)
            left -= e
            off = min(chip, dt - e)
            chip -= off
            wall += cost(me, dt - off, e) + (0.1 if off else 0.0)
            t = max(t, at)
            if what == "end":
                break
            j = jobs[i]
            inline = j["where"] == "here"
            if what == "ask":
                if inline:  # done on the spot, and already counted
                    ready[i] = 0
                elif helper:
                    there = net.send(wall, j["bytes"] * 0.95)
                    ready[i] = (net.send(run(lanes[j["lane"]], there, cost(other, j["seconds"], j["eyes"])), j["bytes"] * 0.05, False)
                                if np.isfinite(there) else np.inf)
                else:
                    ready[i] = run(own[j["lane"]], wall, cost(me, j["seconds"], j["eyes"]))
            elif not inline:
                if helper and ready[i] > wall + 1.0 and net.gone and net.up_again(wall) > wall:  # starts on it itself
                    notices = wall + max(2.5 - net.gone_for(wall), 0.05)  # 1.5 s of silence, and 1 s to be sure
                    alone = run(own[j["lane"]], notices, cost(me, j["seconds"], j["eyes"]))
                    ready[i] = min(ready[i], alone)
                wall = max(wall, ready[i])
                t = max(t, j["t1"] + j["waited"])
        pauses.append(wall - start)
    return wall + trace["sim_s"] - before, np.array(pauses)


def main():
    for f in sys.argv[1:]:
        tr = json.load(open(f))
        print(f"{f}: {tr['sim_s']:.0f} s of moving")
        ways = [("Jetson", None, None, 4), ("Jetson", None, None, 2)]
        ways += [("Pi 4", "desktop", w, 4) for w in WIFI] + [("Pi 4", "office PC", "good", 4), ("Pi 5", "desktop", "good", 4), ("Pi 4", "Jetson", "good", 4)]
        ways += [("Pi 4", None, None, 3), ("Pi 5", None, None, 3)]
        for robot, helper, wifi, n in ways:
            total, p = replay(tr, robot, helper, wifi, n)
            name = f"{robot} + {helper}, Wi-Fi {wifi}" if helper else f"{robot} alone, {n} at once"
            print(f"  {name:36} {total / 60:5.1f} min, {100 * (total / tr['sim_s'] - 1):4.0f}% thinking; pauses over 0.5/1/3 s: "
                  f"{(p > 0.5).sum()}/{(p > 1).sum()}/{(p > 3).sum()}, longest {p.max(initial=0):.0f} s")


if __name__ == "__main__":
    main()
